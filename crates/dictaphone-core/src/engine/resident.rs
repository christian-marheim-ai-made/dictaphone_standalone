//! Resident engine (PLAN-NORWEGIAN-INTEGRATION S3): whisper.cpp's `whisper-server` kept running with
//! its model loaded, so a dictation pays for recognition only — measured 0.74 s warm for 11 s of
//! speech on the RTX 3090, against ~3.5 s for a per-run `whisper-cli` that reloads the model every
//! time (and minutes when the model comes cold off the D: HDD).
//!
//! One server per model, started on demand (or warmed up at app start), on a loopback port. The
//! owner ruled "two or more residents … assuming we have room on gpu" (SI-4), so on a GPU build a
//! resident starts only when free VRAM minus the model's estimate stays above a reserve, and stops
//! after an idle timeout. Every server is bound to the app's lifetime (`jobobject`), so a crashed
//! dictaphone cannot leave models squatting on the card.
//!
//! Instrumented at every lifecycle edge (start, ready, refused, failed, served, idle-stop, died): one
//! log line each, carrying its numbers, and the same facts in [`ResidentStatus`] for the page, the
//! API and the tests. The READY line measures the real VRAM a model took, which is what calibrates
//! the estimate.
//!
//! Facts about whisper-server v1.9.1 this adapter relies on (read in its source, 2026-09-23):
//! it binds its port only after the model is loaded; `GET /health` is 200 when ready; every
//! decoding knob is a per-request form field reset to the server defaults on each request (sent
//! explicitly — they differ from the CLI's); it forces 60-character segments (`split_on_word` keeps
//! cuts on word boundaries); verbose_json `words[]` are tokens with `probability` = token p (the
//! CLI's calibration) — and their timestamps are on the VAD-trimmed timeline, so only segment times
//! are used; the model's own `no_speech_prob` and `avg_logprob` come per segment; language
//! probabilities cost one extra encoder pass and are only computed when asked for.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use wait_timeout::ChildExt;

use super::params::DecodeParams;
use super::whisper_cli::{probe_version, sidecar_sha256};
use super::{TranscribeOpts, Transcriber};
use crate::transcript::model::{EngineInfo, LanguageProbe, RawTranscript, Segment, Token};

// --------------------------------------------------------------------------------------------
// Settings, VRAM probe, status
// --------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ResidentSettings {
    pub model_id: String,
    pub server_binary: PathBuf,
    pub model: PathBuf,
    pub vad_model: Option<PathBuf>,
    pub threads: usize,
    /// The server's stdout/stderr, rewritten at every start (`data/<profile>/engines/<id>.log`).
    pub log_path: PathBuf,
    /// Stop after this long without a transcription (`None` = never).
    pub idle: Option<Duration>,
    /// How long a start may take to load the model before it is given up (cold loads off an HDD
    /// take minutes).
    pub load_timeout: Duration,
    /// VRAM (MB) to leave free for everything else on the card.
    pub vram_reserve_mb: u64,
    /// Ask the server which language it heard (one extra encoder pass) — feeds the wrong-language
    /// check.
    pub language_check: bool,
}

impl ResidentSettings {
    /// A GPU build ships `ggml-cuda.dll` next to the server; the CPU-only engine does not.
    pub fn uses_gpu(&self) -> bool {
        self.server_binary.parent().map(|d| d.join("ggml-cuda.dll").exists()).unwrap_or(false)
    }

    /// VRAM a resident of this model is expected to take, in MiB: the weights plus the CUDA
    /// context, KV caches and compute buffers (see [`vram_estimate_for`]). A model file that cannot
    /// be read counts as 3 000 MiB of weights.
    pub fn vram_estimate_mb(&self) -> u64 {
        vram_estimate_for(std::fs::metadata(&self.model).map(|m| m.len()).unwrap_or(3_000 * 1024 * 1024))
    }
}

/// The VRAM (MiB) a whisper-server resident takes once it has served requests, for a model file of
/// `model_bytes`: weights `w` (MiB) + `w/4` + 600. Calibrated on the RTX 3090 on 2026-09-25
/// (whisper.cpp 1.9.1 cuBLAS, flash attention on): large-v3-shaped models (w = 2 951) measured
/// 4 233–4 240 MiB, nb-medium (w = 1 462) 2 400 MiB; the formula gives 4 288 and 2 427. The READY
/// line sees 350–550 MiB less, because the first request adds it (REGISTER 29). The first estimate,
/// `w + w/10 + 700`, was 290 MiB short for a large model.
pub fn vram_estimate_for(model_bytes: u64) -> u64 {
    let w = model_bytes / (1024 * 1024);
    w + w / 4 + 600
}

/// Free VRAM, as far as the app can tell. `None` = unknown, which is treated as NO room.
pub trait VramProbe: Send + Sync {
    fn free_mb(&self) -> Option<u64>;
}

/// `nvidia-smi --query-gpu=memory.free` on the first GPU. A probe that does not answer within
/// 10 s (a driver reset) counts as an unknown card — never as free, and never as a hang of the job
/// worker waiting on it.
pub struct NvidiaSmi;

impl VramProbe for NvidiaSmi {
    fn free_mb(&self) -> Option<u64> {
        let mut child = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        if child.wait_timeout(Duration::from_secs(10)).ok()?.is_none() {
            let _ = child.kill();
            let _ = child.wait();
            tracing::warn!("nvidia-smi did not answer within 10 s; the card counts as unknown (no room)");
            return None;
        }
        let mut out = String::new();
        child.stdout.take()?.read_to_string(&mut out).ok()?;
        out.lines().next()?.trim().parse().ok()
    }
}

/// The GPU memory the residents of one registry have claimed but not allocated yet. A start
/// reserves its estimate before it spawns and releases it once the model is loaded (the card's free
/// memory shows it from then on) or the start ended — so two starts at the same moment cannot both
/// pass the guard with the same free memory.
pub struct GpuBudget {
    probe: Arc<dyn VramProbe>,
    reserved_mb: Mutex<u64>,
}

impl GpuBudget {
    pub fn new(probe: Arc<dyn VramProbe>) -> Arc<GpuBudget> {
        Arc::new(GpuBudget { probe, reserved_mb: Mutex::new(0) })
    }

    pub fn free_mb(&self) -> Option<u64> {
        self.probe.free_mb()
    }

    /// Claim `estimate` MB, keeping `reserve_mb` free for everything else. The error is the
    /// sentence the recording shows.
    fn reserve(self: &Arc<Self>, estimate: u64, reserve_mb: u64) -> Result<Reservation, String> {
        let mut reserved = self.reserved_mb.lock().unwrap();
        let Some(free) = self.probe.free_mb() else {
            return Err("could not read free VRAM (nvidia-smi); not starting a resident on an unknown card".to_string());
        };
        if free.saturating_sub(*reserved) < estimate + reserve_mb {
            return Err(if *reserved == 0 {
                format!("no room on the GPU: {free} MB free, needs ≈{estimate} MB plus the {reserve_mb} MB reserve")
            } else {
                format!(
                    "no room on the GPU: {free} MB free, of which {} MB is claimed by a model still loading; needs ≈{estimate} MB plus the {reserve_mb} MB reserve",
                    *reserved
                )
            });
        }
        *reserved += estimate;
        Ok(Reservation { budget: self.clone(), mb: estimate, free_before: free })
    }
}

/// One start's claim on the [`GpuBudget`]; released when dropped.
struct Reservation {
    budget: Arc<GpuBudget>,
    mb: u64,
    free_before: u64,
}

impl Reservation {
    /// No other model claimed memory in the meantime — only then is "free before minus free after"
    /// this model's own footprint.
    fn alone(&self) -> bool {
        *self.budget.reserved_mb.lock().unwrap() == self.mb
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut reserved = self.budget.reserved_mb.lock().unwrap();
        *reserved = reserved.saturating_sub(self.mb);
    }
}

/// A fixed answer (tests; CPU-only engines never ask).
pub struct FixedVram(pub Option<u64>);

impl VramProbe for FixedVram {
    fn free_mb(&self) -> Option<u64> {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Not running (never started, idle-stopped, unloaded, or died).
    Stopped,
    /// Loading the model.
    Starting,
    /// Loaded and answering.
    Ready,
    /// Not started: no room on the GPU.
    Refused,
    /// The last start failed (bad binary, crashed while loading, load timeout).
    Failed,
}

/// What the page, the API and the tests see about one resident.
#[derive(Clone, Debug, Serialize)]
pub struct ResidentStatus {
    pub model_id: String,
    pub phase: Phase,
    /// `gpu` or `cpu`.
    pub device: &'static str,
    pub pid: Option<u32>,
    pub port: Option<u16>,
    pub ready_since: Option<DateTime<Utc>>,
    /// How long the last start took to load the model.
    pub load_ms: Option<u64>,
    /// Transcriptions served since it became ready.
    pub requests: u64,
    pub idle_secs: Option<u64>,
    pub vram_estimate_mb: Option<u64>,
    /// Measured: free VRAM before the start minus free VRAM once ready (approximate — anything
    /// else on the card moves it too).
    pub vram_used_mb: Option<u64>,
    /// Why it is stopped / refused / failed.
    pub reason: Option<String>,
    pub log: String,
}

// --------------------------------------------------------------------------------------------
// The resident transcriber
// --------------------------------------------------------------------------------------------

struct State {
    phase: Phase,
    /// The server process — stored as soon as it is spawned, so a load in progress has a pid and
    /// can be cancelled (unload, shutdown).
    child: Option<Child>,
    port: Option<u16>,
    ready_since: Option<DateTime<Utc>>,
    last_used: Option<Instant>,
    load_ms: Option<u64>,
    requests: u64,
    /// Requests being answered right now: the idle reaper never stops a server that is working.
    in_flight: u32,
    vram_used_mb: Option<u64>,
    reason: Option<String>,
    /// When the last start failed — a failed start is not retried more than once a minute.
    failed_at: Option<Instant>,
    /// Numbers each start, so a request that waited on a load can tell it was cancelled.
    load_id: u64,
    /// Set by an unload while loading; the loading thread gives up when it sees it.
    cancel: Option<String>,
    /// The last load that was cancelled, and why — waiters on that load fail with the reason
    /// instead of starting the model again behind the owner's back.
    cancelled: Option<(u64, String)>,
}

/// Why a transcription could not reach a resident.
enum Unavailable {
    /// No room on the GPU: fail fast with the numbers (a per-run fallback would need the same VRAM).
    NoRoom(String),
    /// Any other start failure: the per-run CLI takes the job.
    Failed(String),
    /// The model was unloaded while it was loading: fail with that reason — neither restart it nor
    /// hand the job to the per-run CLI, which would load the same model.
    Unloaded(String),
}

/// A request's claim on a ready server. While any lease is held the idle reaper leaves the server
/// alone; dropping it marks the server as used just now.
struct Lease<'a> {
    owner: &'a WhisperServerTranscriber,
    port: u16,
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        let mut st = self.owner.state.lock().unwrap();
        st.in_flight = st.in_flight.saturating_sub(1);
        st.last_used = Some(Instant::now());
    }
}

pub struct WhisperServerTranscriber {
    s: ResidentSettings,
    gpu: bool,
    budget: Arc<GpuBudget>,
    /// The per-run CLI for the same model, used when the server cannot be started.
    fallback: Arc<dyn Transcriber>,
    state: Mutex<State>,
    changed: Condvar,
    agent: ureq::Agent,
    version: OnceLock<String>,
}

const RETRY_FAILED_AFTER: Duration = Duration::from_secs(60);

impl WhisperServerTranscriber {
    /// A resident with its own GPU budget (tests, a single model).
    pub fn new(s: ResidentSettings, probe: Arc<dyn VramProbe>, fallback: Arc<dyn Transcriber>) -> Self {
        Self::with_budget(s, GpuBudget::new(probe), fallback)
    }

    /// A resident that shares `budget` with the other residents of its registry, so starts running
    /// at the same time cannot all pass the GPU guard on the same free memory.
    pub fn with_budget(s: ResidentSettings, budget: Arc<GpuBudget>, fallback: Arc<dyn Transcriber>) -> Self {
        let config = ureq::Agent::config_builder().http_status_as_error(false).build();
        WhisperServerTranscriber {
            gpu: s.uses_gpu(),
            s,
            budget,
            fallback,
            state: Mutex::new(State {
                phase: Phase::Stopped,
                child: None,
                port: None,
                ready_since: None,
                last_used: None,
                load_ms: None,
                requests: 0,
                in_flight: 0,
                vram_used_mb: None,
                reason: None,
                failed_at: None,
                load_id: 0,
                cancel: None,
                cancelled: None,
            }),
            changed: Condvar::new(),
            agent: ureq::Agent::new_with_config(config),
            version: OnceLock::new(),
        }
    }

    fn device(&self) -> &'static str {
        if self.gpu {
            "gpu"
        } else {
            "cpu"
        }
    }

    fn params(&self, opts: &TranscribeOpts) -> DecodeParams {
        DecodeParams::hardened(opts.language, opts.prompt(), self.s.threads, self.s.vad_model.is_some())
    }

    fn model_name(&self) -> String {
        self.s.model.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
    }

    /// Whether this request asks for the language-probability table: only when the check is on AND
    /// the caller asked (the judging model's own transcriptions) — it costs an encoder pass.
    fn wants_probe(&self, opts: &TranscribeOpts) -> bool {
        self.s.language_check && opts.language_probe
    }

    fn engine_info(&self, language: &str, params: &DecodeParams, probe: bool) -> EngineInfo {
        let size = std::fs::metadata(&self.s.model).map(|m| m.len()).ok();
        let version = self
            .version
            .get_or_init(|| server_version(&self.s.server_binary))
            .clone();
        let mut flags = params.display();
        flags.push("--split-on-word".into());
        flags.push("(server: 60-char segments)".into());
        if probe {
            flags.push("(language probe)".into());
        }
        EngineInfo {
            name: "whisper.cpp".into(),
            model: self.model_name(),
            model_id: None,
            model_sha256: size.map(|n| sidecar_sha256(&self.s.model, n).map(|h| format!("sha256:{h}")).unwrap_or(format!("size:{n}"))),
            engine_version: Some(version),
            flags,
            language: language.to_string(),
        }
    }

    /// A snapshot of the resident for the page / API / tests. A server that died since its last
    /// request is reported as stopped, with the reason — never as ready.
    pub fn status(&self) -> ResidentStatus {
        let mut st = self.state.lock().unwrap();
        if st.phase == Phase::Ready {
            if let Some(status) = st.child.as_mut().and_then(|c| c.try_wait().ok().flatten()) {
                let why = format!("exited on its own ({status}); log tail: {}", log_tail(&self.s.log_path, 600));
                tracing::warn!(model = %self.s.model_id, "resident: DIED — {why}");
                st.phase = Phase::Stopped;
                st.child = None;
                st.port = None;
                st.reason = Some(why);
            }
        }
        ResidentStatus {
            model_id: self.s.model_id.clone(),
            phase: st.phase,
            device: self.device(),
            pid: st.child.as_ref().map(|c| c.id()),
            port: st.port,
            ready_since: st.ready_since,
            load_ms: st.load_ms,
            requests: st.requests,
            idle_secs: st.last_used.map(|t| t.elapsed().as_secs()),
            vram_estimate_mb: self.gpu.then(|| self.s.vram_estimate_mb()),
            vram_used_mb: st.vram_used_mb,
            reason: st.reason.clone(),
            log: self.s.log_path.display().to_string(),
        }
    }

    /// Wait until the server answers, starting it if needed, and claim it for one request.
    /// Requests arriving while it loads wait for that load rather than starting a second copy.
    fn ensure_ready(&self) -> Result<Lease<'_>, Unavailable> {
        let mut st = self.state.lock().unwrap();
        loop {
            match st.phase {
                Phase::Ready => {
                    let exited = st.child.as_mut().and_then(|c| c.try_wait().ok().flatten());
                    if let Some(status) = exited {
                        let why = format!("exited on its own ({status}); log tail: {}", log_tail(&self.s.log_path, 600));
                        tracing::warn!(model = %self.s.model_id, "resident: DIED — {why}; restarting");
                        st.phase = Phase::Stopped;
                        st.child = None;
                        st.port = None;
                        st.reason = Some(why);
                        continue;
                    }
                    st.in_flight += 1;
                    st.last_used = Some(Instant::now());
                    let port = st.port.expect("a ready resident has a port");
                    return Ok(Lease { owner: self, port });
                }
                Phase::Starting => {
                    let waiting_on = st.load_id;
                    st = self.changed.wait_timeout(st, Duration::from_millis(500)).unwrap().0;
                    if st.phase != Phase::Starting {
                        if let Some((cancelled, why)) = &st.cancelled {
                            if *cancelled == waiting_on {
                                return Err(Unavailable::Unloaded(why.clone()));
                            }
                        }
                    }
                }
                Phase::Failed if st.failed_at.map(|t| t.elapsed() < RETRY_FAILED_AFTER).unwrap_or(false) => {
                    return Err(Unavailable::Failed(st.reason.clone().unwrap_or_default()));
                }
                Phase::Stopped | Phase::Refused | Phase::Failed => {
                    st.phase = Phase::Starting;
                    st.reason = None;
                    st.cancel = None;
                    st.load_id += 1;
                    let ticket = st.load_id;
                    drop(st); // loading can take minutes; never hold the lock across it
                    let result = self.start();
                    st = self.state.lock().unwrap();
                    // An unload that arrived after the model answered /health still wins.
                    let result = match (result, st.cancel.take()) {
                        (Ok(_), Some(why)) => {
                            if let Some(mut child) = st.child.take() {
                                let _ = child.kill();
                                let _ = child.wait();
                            }
                            st.port = None;
                            Err(Unavailable::Unloaded(format!("{} was unloaded while loading ({why})", self.s.model_id)))
                        }
                        (result, _) => result,
                    };
                    let out = match result {
                        Ok(started) => {
                            st.phase = Phase::Ready;
                            st.ready_since = Some(Utc::now());
                            st.load_ms = Some(started.load_ms);
                            st.requests = 0;
                            st.vram_used_mb = started.vram_used_mb;
                            st.failed_at = None;
                            st.in_flight += 1;
                            st.last_used = Some(Instant::now());
                            Ok(Lease { owner: self, port: started.port })
                        }
                        Err(Unavailable::NoRoom(why)) => {
                            st.phase = Phase::Refused;
                            st.reason = Some(why.clone());
                            Err(Unavailable::NoRoom(why))
                        }
                        Err(Unavailable::Failed(why)) => {
                            st.phase = Phase::Failed;
                            st.reason = Some(why.clone());
                            st.failed_at = Some(Instant::now());
                            Err(Unavailable::Failed(why))
                        }
                        Err(Unavailable::Unloaded(why)) => {
                            tracing::info!(model = %self.s.model_id, "resident: CANCELLED — {why}");
                            st.phase = Phase::Stopped;
                            st.reason = Some(why.clone());
                            st.cancelled = Some((ticket, why.clone()));
                            Err(Unavailable::Unloaded(why))
                        }
                    };
                    self.changed.notify_all();
                    return out;
                }
            }
        }
    }

    fn start(&self) -> Result<Started, Unavailable> {
        let s = &self.s;
        let estimate = s.vram_estimate_mb();
        // On the GPU the estimate is claimed before anything is spawned (see GpuBudget).
        let reservation = if self.gpu {
            match self.budget.reserve(estimate, s.vram_reserve_mb) {
                Ok(r) => Some(r),
                Err(why) => {
                    tracing::warn!(model = %s.model_id, "resident: NOT STARTED — {why}");
                    return Err(Unavailable::NoRoom(why));
                }
            }
        } else {
            None
        };

        let fail = |why: String| {
            tracing::warn!(model = %s.model_id, "resident: FAILED — {why}");
            Unavailable::Failed(why)
        };
        let port = free_port().map_err(|e| fail(format!("no free loopback port: {e}")))?;
        if let Some(dir) = s.log_path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let log = File::create(&s.log_path).map_err(|e| fail(format!("cannot write {}: {e}", s.log_path.display())))?;
        let log_err = log.try_clone().map_err(|e| fail(format!("log handle: {e}")))?;

        let mut cmd = Command::new(&s.server_binary);
        cmd.arg("-m").arg(&s.model);
        cmd.args(["--host", "127.0.0.1", "--port", &port.to_string(), "-t", &s.threads.to_string()]);
        if let Some(vad) = &s.vad_model {
            cmd.arg("--vad").arg("-vm").arg(vad);
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::from(log)).stderr(Stdio::from(log_err));
        let started_at = Instant::now();
        let child = cmd
            .spawn()
            .map_err(|e| fail(format!("could not launch {}: {e}", s.server_binary.display())))?;
        let bound = super::jobobject::bind_to_app_lifetime(&child);
        tracing::info!(
            model = %s.model_id,
            pid = child.id(),
            port,
            device = self.device(),
            vram_free_mb = ?reservation.as_ref().map(|r| r.free_before),
            vram_estimate_mb = self.gpu.then_some(estimate),
            dies_with_app = bound,
            "resident: STARTING {}",
            s.model.display()
        );
        {
            // From here on the load has a pid in the status, and an unload can cancel it.
            let mut st = self.state.lock().unwrap();
            st.child = Some(child);
            st.port = Some(port);
        }

        loop {
            {
                let mut st = self.state.lock().unwrap();
                if let Some(why) = st.cancel.take() {
                    if let Some(mut child) = st.child.take() {
                        let _ = child.kill();
                        let _ = child.wait();
                    }
                    st.port = None;
                    return Err(Unavailable::Unloaded(format!("{} was unloaded while loading ({why})", s.model_id)));
                }
                match st.child.as_mut().map(|c| c.try_wait()) {
                    None => {
                        st.port = None;
                        return Err(Unavailable::Unloaded(format!("{} was unloaded while loading", s.model_id)));
                    }
                    Some(Ok(Some(status))) => {
                        st.child = None;
                        st.port = None;
                        return Err(fail(format!(
                            "exited while loading ({status}); log tail: {}",
                            log_tail(&s.log_path, 600)
                        )));
                    }
                    _ => {}
                }
            }
            if self.health(port) {
                break;
            }
            if started_at.elapsed() > s.load_timeout {
                let mut st = self.state.lock().unwrap();
                if let Some(mut child) = st.child.take() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                st.port = None;
                return Err(fail(format!("did not become ready within {} s", s.load_timeout.as_secs())));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let load_ms = started_at.elapsed().as_millis() as u64;
        // "Free before minus free after" is this model's footprint only if no other model loaded in
        // the meantime; otherwise it would be credited with both, so it is not reported.
        let overlapped = reservation.as_ref().is_some_and(|r| !r.alone());
        let vram_used_mb = match &reservation {
            Some(r) if !overlapped => self.budget.free_mb().map(|after| r.free_before.saturating_sub(after)),
            _ => None,
        };
        drop(reservation);
        let pid = self.state.lock().unwrap().child.as_ref().map(|c| c.id());
        tracing::info!(
            model = %s.model_id,
            pid = ?pid,
            port,
            load_ms,
            vram_used_mb = ?vram_used_mb,
            vram_estimate_mb = self.gpu.then_some(estimate),
            vram_not_measured = ?overlapped.then_some("another model was loading at the same time"),
            "resident: READY"
        );
        Ok(Started { port, load_ms, vram_used_mb })
    }

    fn health(&self, port: u16) -> bool {
        self.agent
            .get(&format!("http://127.0.0.1:{port}/health"))
            .config()
            .timeout_global(Some(Duration::from_secs(2)))
            .build()
            .call()
            .map(|r| r.status().as_u16() == 200)
            .unwrap_or(false)
    }

    /// Stop the server (unload / idle / shutdown) — or, while it is still loading, cancel the load:
    /// the loading thread sees the cancel, cleans up and reports it. Returns whether there was
    /// anything to stop.
    pub fn stop(&self, why: &str) -> bool {
        let mut st = self.state.lock().unwrap();
        if st.phase == Phase::Starting {
            st.cancel = Some(why.to_string());
            if let Some(mut child) = st.child.take() {
                let pid = child.id();
                let _ = child.kill();
                let _ = child.wait();
                tracing::info!(model = %self.s.model_id, pid, "resident: CANCELLING the load — {why}");
            }
            self.changed.notify_all();
            return true;
        }
        self.stop_locked(&mut st, why)
    }

    fn stop_locked(&self, st: &mut State, why: &str) -> bool {
        let Some(mut child) = st.child.take() else {
            return false;
        };
        let pid = child.id();
        let _ = child.kill();
        let _ = child.wait();
        st.phase = Phase::Stopped;
        st.port = None;
        st.reason = Some(why.to_string());
        tracing::info!(
            model = %self.s.model_id,
            pid,
            requests = st.requests,
            in_flight = st.in_flight,
            "resident: STOPPED — {why}"
        );
        self.changed.notify_all();
        true
    }

    /// Stop the server if nobody has used it for longer than the idle timeout — never while a
    /// request is being answered: a long CPU transcription is work, not idleness. Decided and done
    /// under one lock, so a request cannot be handed this server in between.
    pub fn stop_if_idle(&self) -> bool {
        let Some(limit) = self.s.idle else { return false };
        let mut st = self.state.lock().unwrap();
        if st.phase != Phase::Ready || st.in_flight > 0 {
            return false;
        }
        match st.last_used.map(|t| t.elapsed()) {
            Some(d) if d >= limit => {
                let why = format!("idle for {} min", d.as_secs() / 60);
                self.stop_locked(&mut st, &why)
            }
            _ => false,
        }
    }

    fn post(&self, port: u16, wav_path: &Path, opts: &TranscribeOpts, params: &DecodeParams) -> anyhow::Result<ServerJson> {
        let mut fields = params.form_fields();
        fields.push(("response_format", "verbose_json".into()));
        fields.push(("no_language_probabilities", (!self.wants_probe(opts)).to_string()));
        self.post_fields(port, wav_path, opts.timeout, &fields)
    }

    /// Claim the loaded server for one request — without starting it.
    fn lease_if_ready(&self) -> anyhow::Result<Lease<'_>> {
        let mut st = self.state.lock().unwrap();
        let alive = st.child.as_mut().map(|c| matches!(c.try_wait(), Ok(None))).unwrap_or(false);
        match (st.phase, st.port) {
            (Phase::Ready, Some(port)) if alive => {
                st.in_flight += 1;
                st.last_used = Some(Instant::now());
                Ok(Lease { owner: self, port })
            }
            (phase, _) => bail!("{} is not loaded ({phase:?})", self.s.model_id),
        }
    }

    fn post_fields(&self, port: u16, wav_path: &Path, timeout: Duration, fields: &[(&str, String)]) -> anyhow::Result<ServerJson> {
        let audio = std::fs::read(wav_path).with_context(|| format!("reading {}", wav_path.display()))?;
        let boundary = format!("dictaphone-{}", uuid::Uuid::new_v4().simple());
        let body = multipart(&boundary, fields, "audio.wav", &audio);
        let mut resp = self
            .agent
            .post(&format!("http://127.0.0.1:{port}/inference"))
            .config()
            .timeout_global(Some(timeout))
            .build()
            .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"))
            .send(&body[..])
            .map_err(|e| anyhow!("whisper-server did not answer: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp
            .body_mut()
            .with_config()
            .limit(64 * 1024 * 1024)
            .read_to_string()
            .map_err(|e| anyhow!("reading whisper-server's answer: {e}"))?;
        if status != 200 {
            bail!("whisper-server answered {status}: {}", text.chars().take(400).collect::<String>());
        }
        serde_json::from_str(&text).context("parsing whisper-server verbose_json")
    }
}

/// A load that finished (the child itself already sits in the state).
struct Started {
    port: u16,
    load_ms: u64,
    vram_used_mb: Option<u64>,
}

impl Drop for WhisperServerTranscriber {
    fn drop(&mut self) {
        self.stop("the app is shutting down");
    }
}

impl Transcriber for WhisperServerTranscriber {
    fn describe(&self, opts: &TranscribeOpts) -> EngineInfo {
        self.engine_info(opts.language.code(), &self.params(opts), self.wants_probe(opts))
    }

    fn transcribe(&self, wav_path: &Path, opts: &TranscribeOpts) -> anyhow::Result<RawTranscript> {
        let lease = match self.ensure_ready() {
            Ok(lease) => lease,
            Err(Unavailable::NoRoom(why)) => bail!("{why} — close something that uses the GPU and press Retry, or run on the CPU"),
            Err(Unavailable::Unloaded(why)) => bail!("{why} — press Retry to load it again"),
            Err(Unavailable::Failed(why)) => {
                tracing::warn!(model = %self.s.model_id, "resident unavailable ({why}); transcribing with a per-run whisper-cli instead");
                return self.fallback.transcribe(wav_path, opts);
            }
        };
        let params = self.params(opts);
        let started = Instant::now();
        let parsed = self.post(lease.port, wav_path, opts, &params)?;
        self.state.lock().unwrap().requests += 1;
        drop(lease);
        let secs = parsed.duration.unwrap_or(0.0);
        tracing::info!(
            model = %self.s.model_id,
            language = %opts.language,
            audio_s = format!("{secs:.1}"),
            ms = started.elapsed().as_millis() as u64,
            segments = parsed.segments.len(),
            "resident: served"
        );
        let language = full_name_to_code(parsed.language.as_deref()).unwrap_or(opts.language.code()).to_string();
        Ok(RawTranscript {
            engine: self.engine_info(&language, &params, self.wants_probe(opts)),
            segments: map_segments(&parsed),
            created_at: Utc::now(),
            language_probe: language_probe(&parsed),
        })
    }

    /// A detect-only request (`detect_language=true`): the server identifies the language and stops,
    /// no transcription. With the probability table it costs two encoder passes (26.3 s on the CPU
    /// engine for large-v3, a fraction of a second on the GPU) — measured 2026-09-24.
    fn identify_language(&self, wav_path: &Path, opts: &TranscribeOpts) -> anyhow::Result<LanguageProbe> {
        if !self.s.language_check {
            bail!("the language check is off (DICTAPHONE_LANGUAGE_CHECK=0)");
        }
        let lease = self.lease_if_ready()?;
        let started = Instant::now();
        let fields = [
            ("language", "auto".to_string()),
            ("detect_language", "true".to_string()),
            ("response_format", "verbose_json".to_string()),
            ("no_language_probabilities", "false".to_string()),
        ];
        let parsed = self.post_fields(lease.port, wav_path, opts.timeout, &fields)?;
        self.state.lock().unwrap().requests += 1;
        drop(lease);
        let probe = language_probe(&parsed).ok_or_else(|| anyhow!("{} returned no language probabilities", self.s.model_id))?;
        tracing::info!(
            model = %self.s.model_id,
            heard = %probe.detected,
            p = format!("{:.3}", probe.probability),
            ms = started.elapsed().as_millis() as u64,
            "resident: identified the language"
        );
        Ok(probe)
    }

    fn can_identify_language(&self) -> bool {
        self.s.language_check
    }

    fn resident_status(&self) -> Option<ResidentStatus> {
        Some(self.status())
    }

    fn warm_up(&self) -> anyhow::Result<()> {
        match self.ensure_ready() {
            Ok(_lease) => Ok(()),
            Err(Unavailable::NoRoom(why)) | Err(Unavailable::Failed(why)) | Err(Unavailable::Unloaded(why)) => Err(anyhow!(why)),
        }
    }

    fn unload(&self, why: &str) -> bool {
        self.stop(why)
    }

    fn reap_if_idle(&self) {
        self.stop_if_idle();
    }
}

// --------------------------------------------------------------------------------------------
// HTTP bits and the verbose_json schema
// --------------------------------------------------------------------------------------------

/// A free loopback port (bound and released; the server binds it a moment later).
fn free_port() -> std::io::Result<u16> {
    Ok(TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port())
}

/// A `multipart/form-data` body: the text fields, then the audio file.
pub fn multipart(boundary: &str, fields: &[(&str, String)], file_name: &str, file: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(file.len() + 2048);
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").as_bytes());
    }
    body.extend_from_slice(
        format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes(),
    );
    body.extend_from_slice(file);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    body
}

fn log_tail(path: &Path, max: usize) -> String {
    let mut s = String::new();
    if let Ok(mut f) = File::open(path) {
        let _ = f.read_to_string(&mut s);
    }
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(max);
    chars[start..].iter().collect::<String>().replace('\n', " | ")
}

#[derive(Debug, Deserialize)]
pub struct ServerJson {
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub duration: Option<f64>,
    #[serde(default)]
    pub segments: Vec<ServerSegment>,
    #[serde(default)]
    pub detected_language: Option<String>,
    #[serde(default)]
    pub detected_language_probability: Option<f32>,
    #[serde(default)]
    pub language_probabilities: Option<BTreeMap<String, f32>>,
}

#[derive(Debug, Deserialize)]
pub struct ServerSegment {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub start: f64,
    #[serde(default)]
    pub end: f64,
    #[serde(default)]
    pub words: Vec<ServerWord>,
    #[serde(default)]
    pub avg_logprob: Option<f32>,
    #[serde(default)]
    pub no_speech_prob: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub struct ServerWord {
    #[serde(default)]
    pub word: String,
    #[serde(default)]
    pub probability: f32,
}

/// whisper's full language names as the server reports them → its codes (only the ones this tool
/// dictates in; anything else keeps the requested code).
fn full_name_to_code(name: Option<&str>) -> Option<&'static str> {
    match name? {
        "english" => Some("en"),
        "norwegian" => Some("no"),
        "nynorsk" => Some("nn"),
        _ => None,
    }
}

/// Segments from verbose_json. Timing comes from the SEGMENT start/end (on the original timeline);
/// the per-word times are on the VAD-trimmed timeline and are not used.
pub fn map_segments(parsed: &ServerJson) -> Vec<Segment> {
    parsed
        .segments
        .iter()
        .enumerate()
        .map(|(index, s)| {
            let tokens: Vec<Token> = s
                .words
                .iter()
                .filter(|w| {
                    let t = w.word.trim();
                    !(t.starts_with("[_") || t.starts_with("<|"))
                })
                .map(|w| Token { text: w.word.clone(), prob: w.probability })
                .collect();
            let avg_prob = if tokens.is_empty() { 0.0 } else { tokens.iter().map(|t| t.prob).sum::<f32>() / tokens.len() as f32 };
            Segment {
                index,
                text: s.text.clone(),
                t0_ms: (s.start * 1000.0).round() as i64,
                t1_ms: (s.end * 1000.0).round() as i64,
                no_speech_prob: 0.0, // the pipeline fills the audio-energy judgment
                avg_prob,
                tokens,
                model_no_speech_prob: s.no_speech_prob,
                avg_logprob: s.avg_logprob,
            }
        })
        .collect()
}

/// The language the model heard, from the probabilities (their keys are the short codes).
/// The engine version stamped on every resident transcript. `whisper-server` 1.9.1 has no
/// `--version` (it prints its usage), so when the server does not answer, the version is read from
/// the `whisper-cli` shipped beside it — the same release bundle. Never guessed: with no answering
/// sibling the stamp says `unknown-server`.
pub fn server_version(server: &Path) -> String {
    if let Some(v) = probe_version(server) {
        return format!("v{v}-server");
    }
    let cli = server.with_file_name(if cfg!(windows) { "whisper-cli.exe" } else { "whisper-cli" });
    match cli.exists().then(|| probe_version(&cli)).flatten() {
        Some(v) => {
            tracing::info!(server = %server.display(), cli = %cli.display(), version = %v,
                "resident: the server has no --version; the version is the bundle's, read from its whisper-cli");
            format!("v{v}-server")
        }
        None => {
            tracing::warn!(server = %server.display(), "resident: no version from the server or a sibling whisper-cli");
            "unknown-server".into()
        }
    }
}

pub fn language_probe(parsed: &ServerJson) -> Option<LanguageProbe> {
    let probs = parsed.language_probabilities.as_ref()?;
    let mut top: Vec<(String, f32)> = probs.iter().map(|(k, v)| (k.clone(), *v)).collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    // Keep every language worth adding up: the wrong-language rule sums whole families (no, nn, da,
    // sv), and a top-five cut can drop a family member that tips the sum (review 2026-09-24).
    let (detected, probability) = top.first().cloned()?;
    top.retain(|(_, p)| *p >= 0.001);
    Some(LanguageProbe { detected, probability, top, model_id: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    const EN: &str = include_str!("fixtures/server_verbose_jfk_en.json");
    const NO: &str = include_str!("fixtures/server_verbose_jfk_no.json");

    /// Real whisper-server v1.9.1 output (CPU engine, ggml-large-v3, jfk.wav, 2026-09-24).
    #[test]
    fn parses_real_server_output() {
        let parsed: ServerJson = serde_json::from_str(EN).unwrap();
        let segs = map_segments(&parsed);
        assert_eq!(segs.len(), 3, "the server cuts at 60 characters");
        assert_eq!(segs[0].text.trim(), "And so, my fellow Americans, ask not what your country can");
        // Segment times are on the original timeline — the third segment starts at 8.19 s even
        // though its first word is stamped 5.84 s on the VAD-trimmed timeline.
        assert_eq!((segs[2].t0_ms, segs[2].t1_ms), (8190, 10370));
        assert!(segs.iter().all(|s| s.avg_prob > 0.8), "{:?}", segs.iter().map(|s| s.avg_prob).collect::<Vec<_>>());
        assert!(segs[0].model_no_speech_prob.unwrap() < 0.001, "the model is sure this is speech: {:?}", segs[0].model_no_speech_prob);
        assert!(segs[0].avg_logprob.unwrap() < 0.0);
        let text: Vec<&str> = segs.iter().map(|s| s.text.trim()).collect();
        assert_eq!(text.join(" "), "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.");
    }

    /// The wrong-language signal is in the real output: told to write Norwegian, the model still
    /// reports it heard English at 0.98.
    #[test]
    fn the_language_probe_reports_what_was_heard_not_what_was_asked() {
        let parsed: ServerJson = serde_json::from_str(NO).unwrap();
        assert_eq!(parsed.language.as_deref(), Some("norwegian"));
        let p = language_probe(&parsed).unwrap();
        assert_eq!(p.detected, "en");
        assert!(p.probability > 0.95, "{}", p.probability);
        assert_eq!(p.top[0].0, "en");
        // The whole table down to 0.1 %, highest first — not a top-five cut, which could drop a
        // family member the wrong-language rule adds up (this real output has seven such entries).
        assert!(p.top.windows(2).all(|w| w[0].1 >= w[1].1));
        assert!(p.top.iter().all(|(_, v)| *v >= 0.001));
        assert!(p.top.len() > 5, "{:?}", p.top);
        assert_eq!(full_name_to_code(parsed.language.as_deref()), Some("no"));
    }

    #[test]
    fn multipart_body_is_well_formed() {
        let body = multipart("B", &[("language", "no".into())], "audio.wav", b"RIFFxxxx");
        let s = String::from_utf8_lossy(&body);
        assert!(s.starts_with("--B\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nno\r\n"));
        assert!(s.contains("name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFFxxxx\r\n--B--\r\n"));
    }

    #[test]
    fn the_estimate_is_weights_plus_overhead() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("m.bin");
        std::fs::write(&model, vec![0u8; 10 * 1024 * 1024]).unwrap();
        let s = ResidentSettings {
            model_id: "m".into(),
            server_binary: dir.path().join("whisper-server.exe"),
            model,
            vad_model: None,
            threads: 1,
            log_path: dir.path().join("m.log"),
            idle: None,
            load_timeout: Duration::from_secs(1),
            vram_reserve_mb: 0,
            language_check: false,
        };
        assert_eq!(s.vram_estimate_mb(), 10 + 2 + 600);
        assert!(!s.uses_gpu(), "no ggml-cuda.dll next to the binary");
    }

    #[test]
    fn the_estimate_covers_the_footprints_measured_on_the_card() {
        // (model, file bytes, MiB the resident took on the RTX 3090 after serving requests, 2026-09-25)
        let measured = [
            ("large-v3", 3_095_033_483_u64, 4_234_u64),
            ("nb-large", 3_095_033_483, 4_233),
            ("nb-large-verbatim", 3_095_033_483, 4_240),
            ("nb-medium", 1_533_763_076, 2_400),
        ];
        for (model, bytes, took) in measured {
            let estimate = vram_estimate_for(bytes);
            assert!(estimate >= took, "{model}: the estimate {estimate} MiB is below the measured {took} MiB");
            assert!(
                estimate <= took + took / 20,
                "{model}: the estimate {estimate} MiB is more than 5 % above the measured {took} MiB"
            );
        }
    }
}
