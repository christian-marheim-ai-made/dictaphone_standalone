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

    /// VRAM a resident of this model is expected to take: the weights plus the CUDA context and
    /// compute buffers. A first estimate (RECALL-level: weights ×1.1 + 700 MB); the READY line logs
    /// the measured figure, which is what this should be calibrated against.
    pub fn vram_estimate_mb(&self) -> u64 {
        let weights = std::fs::metadata(&self.model).map(|m| m.len() / (1024 * 1024)).unwrap_or(3_000);
        weights + weights / 10 + 700
    }
}

/// Free VRAM, as far as the app can tell. `None` = unknown, which is treated as NO room.
pub trait VramProbe: Send + Sync {
    fn free_mb(&self) -> Option<u64>;
}

/// `nvidia-smi --query-gpu=memory.free` on the first GPU.
pub struct NvidiaSmi;

impl VramProbe for NvidiaSmi {
    fn free_mb(&self) -> Option<u64> {
        let out = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
            .stdin(Stdio::null())
            .output()
            .ok()?;
        String::from_utf8_lossy(&out.stdout).lines().next()?.trim().parse().ok()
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
    child: Option<Child>,
    port: Option<u16>,
    ready_since: Option<DateTime<Utc>>,
    last_used: Option<Instant>,
    load_ms: Option<u64>,
    requests: u64,
    vram_used_mb: Option<u64>,
    reason: Option<String>,
    /// When the last start failed — a failed start is not retried more than once a minute.
    failed_at: Option<Instant>,
}

/// Why a transcription could not reach a resident.
enum Unavailable {
    /// No room on the GPU: fail fast with the numbers (a per-run fallback would need the same VRAM).
    NoRoom(String),
    /// Any other start failure: the per-run CLI takes the job.
    Failed(String),
}

pub struct WhisperServerTranscriber {
    s: ResidentSettings,
    gpu: bool,
    probe: Arc<dyn VramProbe>,
    /// The per-run CLI for the same model, used when the server cannot be started.
    fallback: Arc<dyn Transcriber>,
    state: Mutex<State>,
    changed: Condvar,
    agent: ureq::Agent,
    version: OnceLock<String>,
}

const RETRY_FAILED_AFTER: Duration = Duration::from_secs(60);

impl WhisperServerTranscriber {
    pub fn new(s: ResidentSettings, probe: Arc<dyn VramProbe>, fallback: Arc<dyn Transcriber>) -> Self {
        let config = ureq::Agent::config_builder().http_status_as_error(false).build();
        WhisperServerTranscriber {
            gpu: s.uses_gpu(),
            s,
            probe,
            fallback,
            state: Mutex::new(State {
                phase: Phase::Stopped,
                child: None,
                port: None,
                ready_since: None,
                last_used: None,
                load_ms: None,
                requests: 0,
                vram_used_mb: None,
                reason: None,
                failed_at: None,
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

    /// A snapshot of the resident for the page / API / tests.
    pub fn status(&self) -> ResidentStatus {
        let st = self.state.lock().unwrap();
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

    /// Wait until the server answers, starting it if needed. Requests arriving while it loads wait
    /// for that load rather than starting a second copy.
    fn ensure_ready(&self) -> Result<u16, Unavailable> {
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
                    st.last_used = Some(Instant::now());
                    return Ok(st.port.expect("a ready resident has a port"));
                }
                Phase::Starting => {
                    st = self.changed.wait_timeout(st, Duration::from_millis(500)).unwrap().0;
                }
                Phase::Failed if st.failed_at.map(|t| t.elapsed() < RETRY_FAILED_AFTER).unwrap_or(false) => {
                    return Err(Unavailable::Failed(st.reason.clone().unwrap_or_default()));
                }
                Phase::Stopped | Phase::Refused | Phase::Failed => {
                    st.phase = Phase::Starting;
                    st.reason = None;
                    drop(st); // loading can take minutes; never hold the lock across it
                    let result = self.start();
                    st = self.state.lock().unwrap();
                    let out = match result {
                        Ok(started) => {
                            let port = started.port;
                            st.phase = Phase::Ready;
                            st.child = Some(started.child);
                            st.port = Some(port);
                            st.ready_since = Some(Utc::now());
                            st.last_used = Some(Instant::now());
                            st.load_ms = Some(started.load_ms);
                            st.requests = 0;
                            st.vram_used_mb = started.vram_used_mb;
                            st.failed_at = None;
                            Ok(port)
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
        let free_before = if self.gpu {
            match self.probe.free_mb() {
                None => {
                    let why = "could not read free VRAM (nvidia-smi); not starting a resident on an unknown card".to_string();
                    tracing::warn!(model = %s.model_id, "resident: NOT STARTED — {why}");
                    return Err(Unavailable::NoRoom(why));
                }
                Some(free) if free < estimate + s.vram_reserve_mb => {
                    let why = format!(
                        "no room on the GPU: {free} MB free, needs ≈{estimate} MB plus the {} MB reserve",
                        s.vram_reserve_mb
                    );
                    tracing::warn!(model = %s.model_id, "resident: NOT STARTED — {why}");
                    return Err(Unavailable::NoRoom(why));
                }
                Some(free) => Some(free),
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
        let mut child = cmd
            .spawn()
            .map_err(|e| fail(format!("could not launch {}: {e}", s.server_binary.display())))?;
        let bound = super::jobobject::bind_to_app_lifetime(&child);
        tracing::info!(
            model = %s.model_id,
            pid = child.id(),
            port,
            device = self.device(),
            vram_free_mb = ?free_before,
            vram_estimate_mb = self.gpu.then_some(estimate),
            dies_with_app = bound,
            "resident: STARTING {}",
            s.model.display()
        );

        loop {
            if let Ok(Some(status)) = child.try_wait() {
                return Err(fail(format!(
                    "exited while loading ({status}); log tail: {}",
                    log_tail(&s.log_path, 600)
                )));
            }
            if self.health(port) {
                break;
            }
            if started_at.elapsed() > s.load_timeout {
                let _ = child.kill();
                let _ = child.wait();
                return Err(fail(format!("did not become ready within {} s", s.load_timeout.as_secs())));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let load_ms = started_at.elapsed().as_millis() as u64;
        let vram_used_mb = match (free_before, self.gpu.then(|| self.probe.free_mb()).flatten()) {
            (Some(before), Some(after)) => Some(before.saturating_sub(after)),
            _ => None,
        };
        tracing::info!(
            model = %s.model_id,
            pid = child.id(),
            port,
            load_ms,
            vram_used_mb = ?vram_used_mb,
            vram_estimate_mb = self.gpu.then_some(estimate),
            "resident: READY"
        );
        Ok(Started { child, port, load_ms, vram_used_mb })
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

    /// Stop the server (unload / idle / shutdown). Returns whether one was running.
    pub fn stop(&self, why: &str) -> bool {
        let mut st = self.state.lock().unwrap();
        let Some(mut child) = st.child.take() else {
            return false;
        };
        let pid = child.id();
        let _ = child.kill();
        let _ = child.wait();
        st.phase = Phase::Stopped;
        st.port = None;
        st.reason = Some(why.to_string());
        tracing::info!(model = %self.s.model_id, pid, requests = st.requests, "resident: STOPPED — {why}");
        self.changed.notify_all();
        true
    }

    /// Stop the server if it has been idle longer than the configured timeout.
    pub fn stop_if_idle(&self) -> bool {
        let Some(limit) = self.s.idle else { return false };
        let idle = {
            let st = self.state.lock().unwrap();
            if st.phase != Phase::Ready {
                return false;
            }
            st.last_used.map(|t| t.elapsed())
        };
        match idle {
            Some(d) if d >= limit => self.stop(&format!("idle for {} min", d.as_secs() / 60)),
            _ => false,
        }
    }

    fn post(&self, port: u16, wav_path: &Path, opts: &TranscribeOpts, params: &DecodeParams) -> anyhow::Result<ServerJson> {
        let mut fields = params.form_fields();
        fields.push(("response_format", "verbose_json".into()));
        fields.push(("no_language_probabilities", (!self.wants_probe(opts)).to_string()));
        self.post_fields(port, wav_path, opts.timeout, &fields)
    }

    /// The loaded server's port — without starting it (a language check never loads a model).
    fn port_if_ready(&self) -> anyhow::Result<u16> {
        let mut st = self.state.lock().unwrap();
        let alive = st.child.as_mut().map(|c| matches!(c.try_wait(), Ok(None))).unwrap_or(false);
        match (st.phase, st.port) {
            (Phase::Ready, Some(port)) if alive => Ok(port),
            (phase, _) => bail!("{} is not loaded ({phase:?}); not starting it just to check the language", self.s.model_id),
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

struct Started {
    child: Child,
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
        let port = match self.ensure_ready() {
            Ok(port) => port,
            Err(Unavailable::NoRoom(why)) => bail!("{why} — close something that uses the GPU and press Retry, or run on the CPU"),
            Err(Unavailable::Failed(why)) => {
                tracing::warn!(model = %self.s.model_id, "resident unavailable ({why}); transcribing with a per-run whisper-cli instead");
                return self.fallback.transcribe(wav_path, opts);
            }
        };
        let params = self.params(opts);
        let started = Instant::now();
        let parsed = self.post(port, wav_path, opts, &params)?;
        {
            let mut st = self.state.lock().unwrap();
            st.requests += 1;
            st.last_used = Some(Instant::now());
        }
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
        let port = self.port_if_ready()?;
        let started = Instant::now();
        let fields = [
            ("language", "auto".to_string()),
            ("detect_language", "true".to_string()),
            ("response_format", "verbose_json".to_string()),
            ("no_language_probabilities", "false".to_string()),
        ];
        let parsed = self.post_fields(port, wav_path, opts.timeout, &fields)?;
        {
            let mut st = self.state.lock().unwrap();
            st.requests += 1;
            st.last_used = Some(Instant::now());
        }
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

    fn resident_status(&self) -> Option<ResidentStatus> {
        Some(self.status())
    }

    fn warm_up(&self) -> anyhow::Result<()> {
        match self.ensure_ready() {
            Ok(_) => Ok(()),
            Err(Unavailable::NoRoom(why)) | Err(Unavailable::Failed(why)) => Err(anyhow!(why)),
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
    top.truncate(5);
    let (detected, probability) = top.first().cloned()?;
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
        assert!(p.top.len() <= 5 && p.top[0].0 == "en");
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
        assert_eq!(s.vram_estimate_mb(), 10 + 1 + 700);
        assert!(!s.uses_gpu(), "no ggml-cuda.dll next to the binary");
    }
}
