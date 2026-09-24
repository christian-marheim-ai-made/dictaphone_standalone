//! Resident-engine lifecycle (S3), driven against `fake-whisper-server` — a real child process
//! speaking the whisper-server protocol — so every row exercises the real process management, HTTP
//! and state machine with no model and no GPU. Rows read the resident's own instrument: its status
//! snapshot and the fake's `<model>.starts` counter.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use dictaphone_core::audio::wav;
use dictaphone_core::engine::fake::FakeTranscriber;
use dictaphone_core::engine::resident::{
    server_version, FixedVram, Phase, ResidentSettings, VramProbe, WhisperServerTranscriber,
};
use dictaphone_core::engine::{TranscribeOpts, Transcriber};
use dictaphone_core::transcript::lang::Lang;

const FAKE: &str = env!("CARGO_BIN_EXE_fake-whisper-server");

struct Rig {
    dir: tempfile::TempDir,
    model: PathBuf,
    wav: PathBuf,
}

/// A temp dir with a "model" (the fake's behaviour script) and a short WAV to transcribe.
fn rig(behaviour: &str) -> Rig {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("fake-model.bin");
    std::fs::write(&model, behaviour).unwrap();
    let wav = dir.path().join("clip.wav");
    wav::write_wav_pcm16(&wav, &vec![0.1f32; 16_000]).unwrap();
    Rig { dir, model, wav }
}

fn settings(rig: &Rig, server: &Path, idle: Option<Duration>) -> ResidentSettings {
    ResidentSettings {
        model_id: "fake".into(),
        server_binary: server.to_path_buf(),
        model: rig.model.clone(),
        vad_model: None,
        threads: 1,
        log_path: rig.dir.path().join("engines").join("fake.log"),
        idle,
        load_timeout: Duration::from_secs(20),
        vram_reserve_mb: 2048,
        language_check: true,
    }
}

fn resident(rig: &Rig, server: &Path, idle: Option<Duration>, probe: Arc<dyn VramProbe>) -> WhisperServerTranscriber {
    WhisperServerTranscriber::new(settings(rig, server, idle), probe, Arc::new(FakeTranscriber::named("per-run-cli")))
}

fn opts(rig: &Rig, language: Lang) -> TranscribeOpts {
    TranscribeOpts {
        language,
        glossary: vec!["Tokio".into()],
        timeout: Duration::from_secs(20),
        work_dir: rig.dir.path().to_path_buf(),
        language_probe: false,
    }
}

fn starts(rig: &Rig) -> usize {
    std::fs::read_to_string(format!("{}.starts", rig.model.display())).map(|s| s.lines().count()).unwrap_or(0)
}

fn no_gpu() -> Arc<dyn VramProbe> {
    Arc::new(FixedVram(None))
}

#[test]
fn a_resident_loads_once_and_serves_many() {
    let rig = rig("load_ms=300\n");
    let r = resident(&rig, Path::new(FAKE), None, no_gpu());
    assert_eq!(r.status().phase, Phase::Stopped);

    let first = r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    let pid = r.status().pid;
    let second = r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();

    let s = r.status();
    assert_eq!(s.phase, Phase::Ready);
    assert_eq!(s.pid, pid, "the same server answered both");
    assert_eq!(s.requests, 2);
    assert!(s.load_ms.unwrap() >= 300, "load time measured: {:?}", s.load_ms);
    assert_eq!(s.device, "cpu", "no ggml-cuda.dll next to the fake");
    assert_eq!(starts(&rig), 1, "one server for both requests");
    assert_eq!(first.text(), "This is a test from the fake server.");
    assert_eq!(second.engine.engine_version.as_deref(), Some("vfake-server"));
    assert!(first.engine.flags.contains(&"--split-on-word".to_string()));
}

#[test]
fn the_requested_language_reaches_the_server_and_the_probe_comes_back() {
    let rig = rig("detect=en\n");
    let r = resident(&rig, Path::new(FAKE), None, no_gpu());
    let raw = r.transcribe(&rig.wav, &TranscribeOpts { language_probe: true, ..opts(&rig, Lang::No) }).unwrap();
    assert_eq!(raw.text(), "Dette er en test fra den falske serveren.", "language=no was sent");
    assert_eq!(raw.engine.language, "no");
    assert!(raw.engine.flags.contains(&"(language probe)".to_string()), "the stamp says the table was asked for");
    let probe = raw.language_probe.expect("language probe parsed");
    assert_eq!(probe.detected, "en");
    assert!((probe.probability - 0.95).abs() < 1e-6);
    let seg = &raw.segments[0];
    assert_eq!((seg.t0_ms, seg.t1_ms), (500, 2900));
    assert_eq!(seg.model_no_speech_prob, Some(0.02));
}

#[test]
fn requests_arriving_while_it_loads_wait_for_the_same_server() {
    let rig = rig("load_ms=1500\n");
    let r = Arc::new(resident(&rig, Path::new(FAKE), None, no_gpu()));
    let handles: Vec<_> = (0..3)
        .map(|_| {
            let r = r.clone();
            let (wav, o) = (rig.wav.clone(), opts(&rig, Lang::En));
            std::thread::spawn(move || r.transcribe(&wav, &o).map(|t| t.text()))
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap().unwrap(), "This is a test from the fake server.");
    }
    assert_eq!(starts(&rig), 1, "three concurrent requests, one model load");
    assert_eq!(r.status().requests, 3);
}

#[test]
fn an_idle_resident_stops_and_comes_back_on_next_use() {
    let rig = rig("");
    let r = resident(&rig, Path::new(FAKE), Some(Duration::from_millis(200)), no_gpu());
    r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    let first_pid = r.status().pid.unwrap();
    assert!(!r.stop_if_idle(), "not idle long enough yet");
    std::thread::sleep(Duration::from_millis(400));
    assert!(r.stop_if_idle());
    let s = r.status();
    assert_eq!(s.phase, Phase::Stopped);
    assert!(s.reason.as_deref().unwrap_or("").starts_with("idle for"), "{:?}", s.reason);
    assert!(!is_running(first_pid), "the idle server process is gone");

    r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    assert_eq!(r.status().phase, Phase::Ready);
    assert_ne!(r.status().pid, Some(first_pid));
    assert_eq!(starts(&rig), 2);
}

/// A server that dies is shown as stopped, with why — the Engines panel must not keep calling a
/// dead pid "ready" (review 2026-09-24) — and the next request starts a new one.
#[test]
fn a_crashed_server_shows_as_stopped_and_is_restarted_on_the_next_request() {
    let rig = rig("die_after=1\n");
    let r = resident(&rig, Path::new(FAKE), None, no_gpu());
    r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    // The fake exits right after answering.
    wait_until(|| r.status().phase == Phase::Stopped, Duration::from_secs(5));
    let s = r.status();
    assert_eq!((s.phase, s.pid), (Phase::Stopped, None), "a dead server is not reported as ready");
    assert!(s.reason.as_deref().unwrap_or("").starts_with("exited on its own"), "{:?}", s.reason);
    let again = r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    assert_eq!(again.text(), "This is a test from the fake server.");
    assert_eq!(r.status().phase, Phase::Ready);
    assert_eq!(starts(&rig), 2, "restarted once");
}

/// A copy of the fake next to an (empty) ggml-cuda.dll: the resident then treats it as a GPU build
/// and runs the VRAM guard.
fn gpu_looking_server(rig: &Rig) -> PathBuf {
    let dir = rig.dir.path().join("gpu-build");
    std::fs::create_dir_all(&dir).unwrap();
    let exe = dir.join("whisper-server.exe");
    std::fs::copy(FAKE, &exe).unwrap();
    std::fs::write(dir.join("ggml-cuda.dll"), b"").unwrap();
    exe
}

#[test]
fn with_no_room_on_the_gpu_it_refuses_with_the_numbers_and_starts_nothing() {
    let rig = rig("");
    let server = gpu_looking_server(&rig);
    let r = resident(&rig, &server, None, Arc::new(FixedVram(Some(1_000))));
    let err = r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap_err().to_string();
    assert!(err.contains("no room on the GPU: 1000 MB free, needs ≈700 MB plus the 2048 MB reserve"), "{err}");
    assert_eq!(r.status().phase, Phase::Refused);
    assert_eq!(starts(&rig), 0, "no server was started");

    // An unreadable card counts as no room.
    let r = resident(&rig, &server, None, Arc::new(FixedVram(None)));
    let err = r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap_err().to_string();
    assert!(err.contains("could not read free VRAM"), "{err}");
    assert_eq!(starts(&rig), 0);

    // With room it starts, and says so in its status.
    let r = resident(&rig, &server, None, Arc::new(FixedVram(Some(100_000))));
    r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    let s = r.status();
    assert_eq!((s.phase, s.device), (Phase::Ready, "gpu"));
    assert_eq!(s.vram_estimate_mb, Some(700));
    assert_eq!(s.vram_used_mb, Some(0), "a fixed probe measures no change");
}

#[test]
fn a_server_that_cannot_start_hands_the_job_to_the_per_run_cli() {
    let rig = rig("");
    let r = resident(&rig, &rig.dir.path().join("no-such-server.exe"), None, no_gpu());
    let raw = r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    assert_eq!(raw.engine.model, "per-run-cli", "the fallback engine answered");
    let s = r.status();
    assert_eq!(s.phase, Phase::Failed);
    assert!(s.reason.as_deref().unwrap_or("").contains("could not launch"), "{:?}", s.reason);
}

/// Within a minute a broken start is not retried on every request — each queued job would
/// otherwise sit through another failed load before falling back. Counted, not timed: a server
/// that counts its start and dies (the review showed the old timing assertion could not fail).
#[test]
fn a_failed_start_is_not_retried_within_a_minute() {
    let rig = rig("exit_at_start=1\n");
    let r = resident(&rig, Path::new(FAKE), None, no_gpu());
    let first = r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    assert_eq!(first.engine.model, "per-run-cli");
    assert_eq!(r.status().phase, Phase::Failed);
    assert_eq!(starts(&rig), 1);
    let second = r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    assert_eq!(second.engine.model, "per-run-cli");
    assert_eq!(starts(&rig), 1, "the failed start was tried again within the minute");
}

#[test]
fn dropping_the_engine_stops_its_server() {
    let rig = rig("");
    let r = resident(&rig, Path::new(FAKE), None, no_gpu());
    r.transcribe(&rig.wav, &opts(&rig, Lang::En)).unwrap();
    let pid = r.status().pid.unwrap();
    assert!(is_running(pid));
    drop(r);
    assert!(!is_running(pid), "the server went with the engine");
}

/// Kill-on-close: a process bound to the app's job dies when the app dies — even by a hard kill,
/// which is what a crash looks like to Windows.
#[cfg(windows)]
#[test]
fn a_bound_child_dies_when_its_parent_is_killed() {
    let dir = tempfile::tempdir().unwrap();
    let marker = dir.path().join("child.txt");
    // Null stdio: a leaked process must never hold the test harness's output pipe open (a mutant
    // run once hung the whole suite that way), and guards clean up even if an assertion panics.
    let parent = std::process::Command::new(FAKE)
        .arg("--jobobject-demo")
        .arg(&marker)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let mut parent = KillOnDrop(parent);
    wait_until(|| marker.exists() && std::fs::read_to_string(&marker).map(|s| s.contains(' ')).unwrap_or(false), Duration::from_secs(10));
    let content = std::fs::read_to_string(&marker).unwrap();
    let mut parts = content.split(' ');
    let child: u32 = parts.next().unwrap().parse().unwrap();
    let _child_guard = KillPidOnDrop(child);
    assert_eq!(parts.next(), Some("true"), "the child was bound to the job");
    assert!(is_running(child));
    parent.0.kill().unwrap(); // TerminateProcess — no clean shutdown code runs
    let _ = parent.0.wait();
    wait_until(|| !is_running(child), Duration::from_secs(5));
    assert!(!is_running(child), "the child outlived its killed parent");
}

/// Kills the child when the test ends, however it ends.
struct KillOnDrop(std::process::Child);

impl Drop for KillOnDrop {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Kills a process by pid when the test ends (a no-op if it is already gone).
#[cfg(windows)]
struct KillPidOnDrop(u32);

#[cfg(windows)]
impl Drop for KillPidOnDrop {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{OpenProcess, TerminateProcess, PROCESS_TERMINATE};
        unsafe {
            let h = OpenProcess(PROCESS_TERMINATE, 0, self.0);
            if !h.is_null() {
                TerminateProcess(h, 1);
                CloseHandle(h);
            }
        }
    }
}

fn wait_until(mut done: impl FnMut() -> bool, limit: Duration) {
    let t = Instant::now();
    while !done() && t.elapsed() < limit {
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[cfg(windows)]
fn is_running(pid: u32) -> bool {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    const STILL_ACTIVE: u32 = 259;
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return false;
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(h, &mut code);
        CloseHandle(h);
        ok != 0 && code == STILL_ACTIVE
    }
}

#[cfg(not(windows))]
fn is_running(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// whisper-server 1.9.1 rejects `--version` (measured on the real binary 2026-09-24), so every
/// resident transcript was stamped `unknown-server`. The stamp is now the bundle's version, read from
/// the whisper-cli beside the server — and still `unknown-server` when there is none (never a guess).
#[test]
fn the_version_comes_from_the_bundles_cli_when_the_server_has_none() {
    let rig = rig("");
    let exe = if cfg!(windows) { ".exe" } else { "" };
    let bundle = tempfile::tempdir().unwrap();
    let server = bundle.path().join(format!("whisper-server{exe}"));
    std::fs::copy(FAKE, &server).unwrap();
    std::fs::write(format!("{}.noversion", server.display()), "").unwrap();

    assert_eq!(server_version(&server), "unknown-server", "no sibling cli: no version, never a guess");

    std::fs::copy(FAKE, bundle.path().join(format!("whisper-cli{exe}"))).unwrap();
    assert_eq!(server_version(&server), "vfake-server");
    // …and that is what a transcript from this resident is stamped with.
    let r = resident(&rig, &server, None, no_gpu());
    assert_eq!(r.describe(&opts(&rig, Lang::No)).engine_version.as_deref(), Some("vfake-server"));
}

fn requests(rig: &Rig) -> Vec<String> {
    std::fs::read_to_string(format!("{}.requests", rig.model.display()))
        .map(|s| s.lines().map(str::to_string).collect())
        .unwrap_or_default()
}

/// The language table costs an encoder pass (13 s on the CPU engine, measured 2026-09-24), so a
/// transcription asks for it only when told to — the judging model's own recordings (S5b).
#[test]
fn a_transcription_asks_for_the_language_table_only_when_told_to() {
    let rig = rig("detect=en\n");
    let r = resident(&rig, Path::new(FAKE), None, no_gpu());
    let plain = r.transcribe(&rig.wav, &opts(&rig, Lang::No)).unwrap();
    let asked = r.transcribe(&rig.wav, &TranscribeOpts { language_probe: true, ..opts(&rig, Lang::En) }).unwrap();
    assert_eq!(requests(&rig), vec!["transcribe language=no table=false", "transcribe language=en table=true"]);
    assert!(plain.language_probe.is_none() && !plain.engine.flags.contains(&"(language probe)".to_string()));
    assert!(asked.language_probe.is_some());
}

/// The judge's check is a detect-only request, and it never loads a model to answer: before the
/// server runs it says why it cannot tell; once loaded it identifies the language without a
/// transcript. With the check switched off it is never asked.
#[test]
fn identify_language_is_detect_only_and_never_loads_a_model() {
    let rig = rig("detect=en\n");
    let r = resident(&rig, Path::new(FAKE), None, no_gpu());
    let err = r.identify_language(&rig.wav, &opts(&rig, Lang::No)).unwrap_err().to_string();
    assert!(err.contains("not loaded"), "{err}");
    assert_eq!(starts(&rig), 0, "a language check must not start a server");

    r.warm_up().unwrap();
    let probe = r.identify_language(&rig.wav, &opts(&rig, Lang::No)).unwrap();
    assert_eq!(probe.detected, "en");
    assert_eq!(requests(&rig), vec!["detect table=true"], "one detect-only request, no transcription");
    assert_eq!(r.status().requests, 1);

    let off = WhisperServerTranscriber::new(
        ResidentSettings { language_check: false, ..settings(&rig, Path::new(FAKE), None) },
        no_gpu(),
        Arc::new(FakeTranscriber::named("per-run-cli")),
    );
    off.warm_up().unwrap();
    assert!(off.identify_language(&rig.wav, &opts(&rig, Lang::No)).unwrap_err().to_string().contains("off"));
    assert_eq!(requests(&rig), vec!["detect table=true"], "the switched-off resident sent nothing");
}

/// The idle reaper never stops a server that is answering: a long transcription (CPU engine, a
/// long import) is work, not idleness (review 2026-09-24: it was killed mid-request).
#[test]
fn the_idle_reaper_never_stops_a_server_that_is_answering() {
    let rig = rig("infer_ms=1500\n");
    let r = Arc::new(resident(&rig, Path::new(FAKE), Some(Duration::from_millis(200)), no_gpu()));
    r.warm_up().unwrap();
    let worker = {
        let (r, wav, o) = (r.clone(), rig.wav.clone(), opts(&rig, Lang::En));
        std::thread::spawn(move || r.transcribe(&wav, &o).map(|t| t.text()))
    };
    std::thread::sleep(Duration::from_millis(700)); // the request is in flight, well past the limit
    assert!(!r.stop_if_idle(), "the reaper stopped a server in the middle of a request");
    assert_eq!(r.status().phase, Phase::Ready);
    assert_eq!(worker.join().unwrap().unwrap(), "This is a test from the fake server.");
    std::thread::sleep(Duration::from_millis(300)); // now it really is idle
    assert!(r.stop_if_idle());
    assert_eq!(r.status().phase, Phase::Stopped);
}

/// Two starts at the same moment cannot both pass the GPU guard on the same free memory: the
/// first claims its estimate before it spawns, and the second sees the claim.
#[test]
fn starts_at_the_same_time_cannot_both_pass_the_gpu_guard() {
    use dictaphone_core::engine::resident::GpuBudget;
    let a_rig = rig("load_ms=1500\n");
    let b_rig = rig("load_ms=1500\n");
    // 3000 MB free; each needs ≈700 MB plus the 2048 MB reserve — one fits, two do not.
    let budget = GpuBudget::new(Arc::new(FixedVram(Some(3000))));
    let make = |rig: &Rig| {
        let server = gpu_looking_server(rig);
        Arc::new(WhisperServerTranscriber::with_budget(
            settings(rig, &server, None),
            budget.clone(),
            Arc::new(FakeTranscriber::named("per-run-cli")),
        ))
    };
    let (a, b) = (make(&a_rig), make(&b_rig));
    let ta = { let a = a.clone(); std::thread::spawn(move || a.warm_up()) };
    let tb = { let b = b.clone(); std::thread::spawn(move || b.warm_up()) };
    let outcomes = [ta.join().unwrap(), tb.join().unwrap()];
    let phases = [a.status().phase, b.status().phase];
    assert_eq!(phases.iter().filter(|p| **p == Phase::Ready).count(), 1, "{phases:?} {outcomes:?}");
    assert_eq!(phases.iter().filter(|p| **p == Phase::Refused).count(), 1, "{phases:?}");
    let refused = if phases[0] == Phase::Refused { a.status() } else { b.status() };
    assert!(
        refused.reason.as_deref().unwrap_or("").contains("claimed by a model still loading"),
        "{:?}",
        refused.reason
    );
}

/// Unloading a model while it loads cancels the load: the process is killed, the model does not
/// become resident afterwards, and a request that was waiting on that load fails with the reason
/// instead of starting it again behind the owner's back (review 2026-09-24).
#[test]
fn unloading_a_model_while_it_loads_cancels_the_load() {
    let rig = rig("load_ms=4000\n");
    let r = Arc::new(resident(&rig, Path::new(FAKE), None, no_gpu()));
    let loader = { let r = r.clone(); std::thread::spawn(move || r.warm_up()) };
    wait_until(|| r.status().pid.is_some(), Duration::from_secs(5));
    let s = r.status();
    assert_eq!(s.phase, Phase::Starting);
    let pid = s.pid.expect("a load in progress shows its pid");
    let waiter = {
        let (r, wav, o) = (r.clone(), rig.wav.clone(), opts(&rig, Lang::En));
        std::thread::spawn(move || r.transcribe(&wav, &o).map(|t| t.text()))
    };
    std::thread::sleep(Duration::from_millis(300)); // the request is waiting on the load

    assert!(r.unload("unloaded from the page"), "there was a load to cancel");
    let loaded = loader.join().unwrap();
    assert!(loaded.unwrap_err().to_string().contains("unloaded while loading"));
    let waited = waiter.join().unwrap();
    assert!(waited.unwrap_err().to_string().contains("unloaded while loading"));
    let s = r.status();
    assert_eq!(s.phase, Phase::Stopped);
    assert!(s.reason.as_deref().unwrap_or("").contains("unloaded while loading"), "{:?}", s.reason);
    wait_until(|| !is_running(pid), Duration::from_secs(5));
    assert!(!is_running(pid), "the loading server was killed");
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(starts(&rig), 1, "nothing started the model again");
}

/// The Engines panel reads the resident's status by its JSON names and values (web/app.js):
/// pinned here, because the HTTP contract test runs on fakes whose `resident` is null.
#[test]
fn the_status_json_is_what_the_engines_panel_reads() {
    let rig = rig("load_ms=1200\n");
    let r = Arc::new(resident(&rig, Path::new(FAKE), None, no_gpu()));
    let loader = { let r = r.clone(); std::thread::spawn(move || r.warm_up()) };
    wait_until(|| r.status().pid.is_some(), Duration::from_secs(5));
    let starting = serde_json::to_value(r.status()).unwrap();
    assert_eq!(starting["phase"], "starting");
    assert!(starting["pid"].is_u64() && starting["port"].is_u64(), "{starting}");
    loader.join().unwrap().unwrap();

    let v = serde_json::to_value(r.status()).unwrap();
    assert_eq!(v["phase"], "ready");
    assert_eq!(v["device"], "cpu");
    assert_eq!(v["model_id"], "fake");
    for key in ["pid", "port", "load_ms", "requests", "idle_secs"] {
        assert!(v[key].is_u64(), "{key}: {v}");
    }
    for key in ["vram_estimate_mb", "vram_used_mb", "reason"] {
        assert!(v[key].is_null(), "{key}: {v}");
    }
    assert!(v["log"].is_string() && v["ready_since"].is_string(), "{v}");

    r.unload("unloaded from the page");
    let v = serde_json::to_value(r.status()).unwrap();
    assert_eq!((v["phase"].as_str(), v["reason"].as_str()), (Some("stopped"), Some("unloaded from the page")));
}
