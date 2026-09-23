//! Dictaphone — a local, hardened speech-to-text dictaphone (no listener).
//!
//! Composition root: wires config → store → engine → job runner → HTTP, and serves the local web UI
//! on loopback only. Everything but HTTP lives in the `dictaphone-core` library crate. See
//! `docs/PLAN.md` for the full design and decisions log.

mod api;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Context;
use tracing_subscriber::EnvFilter;

use dictaphone_core::audio::{analysis, wav};
use dictaphone_core::bench;
use dictaphone_core::build_engines;
use dictaphone_core::config::Config;
use dictaphone_core::engine::TranscribeOpts;
use dictaphone_core::jobs::manager::JobManager;
use dictaphone_core::memory;
use dictaphone_core::transcript::flags::compute_flags;
use dictaphone_core::transcript::lang::Lang;
use dictaphone_core::transcript::model::EngineInfo;
use dictaphone_core::transcript::store::TranscriptStore;

/// Shared application state (behind an `Arc`, used as axum state).
pub struct AppState {
    pub config: Config,
    pub store: Arc<TranscriptStore>,
    pub jobs: JobManager,
    /// The single capture slot (Idle / Starting / Recording).
    pub capture: Mutex<api::CaptureSlot>,
    /// Personal glossary + learned corrections.
    pub memory: Arc<memory::MemoryStore>,
    /// Static description of the active engine (for the UI).
    pub engine_info: EngineInfo,
    /// Serializes Verbatim saves' memory reconciliation (see `api::put_verbatim`).
    pub learn_lock: Mutex<()>,
}

pub type Shared = Arc<AppState>;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| EnvFilter::new("dictaphone=info,tower_http=warn")),
        )
        .init();

    let mut config = Config::from_env();

    // `--lang <en|no|nn>` anywhere on the command line overrides DICTAPHONE_LANG (the default
    // language for new recordings, and the language of `transcribe` / `bench`).
    let mut args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--lang") {
        let value = args.get(i + 1).cloned().context("usage: --lang <en|no|nn>")?;
        config.language = Lang::parse(&value)
            .with_context(|| format!("unknown language {value:?} (use en, no or nn)"))?;
        args.drain(i..=i + 1);
    }

    // One-shot headless mode: `dictaphone transcribe <wav> [--lang no]` — transcribe a file and
    // print the result (text, per-segment confidence, review flags). Handy on its own and the
    // real-engine smoke test.
    if args.get(1).map(String::as_str) == Some("transcribe") {
        let path = args.get(2).context("usage: dictaphone transcribe <wav-file>")?;
        return run_oneshot(&config, Path::new(path));
    }
    if args.get(1).map(String::as_str) == Some("bench") {
        // dictaphone bench <corpus-dir> [--lang en|no|nn] [--model <ggml-file>]...
        let mut models = Vec::new();
        while let Some(i) = args.iter().position(|a| a == "--model") {
            let m = args.get(i + 1).cloned().context("usage: --model <ggml-file>")?;
            models.push(PathBuf::from(m));
            args.drain(i..=i + 1);
        }
        let dir = args
            .get(2)
            .context("usage: dictaphone bench <corpus-dir> [--lang en|no|nn] [--model <ggml-file>]...")?;
        let opts = bench::BenchOptions { language: config.language, models };
        return bench::run_bench(&config, Path::new(dir), &opts);
    }
    if args.get(1).map(String::as_str) == Some("bench-record") {
        let dir = args.get(2).context("usage: dictaphone bench-record <dir> [prompts-file]")?;
        let prompts = args.get(3).map(|p| Path::new(p.as_str()));
        return bench::record_corpus(&config, Path::new(dir), prompts);
    }

    std::fs::create_dir_all(&config.data_dir)
        .with_context(|| format!("creating data dir {}", config.data_dir.display()))?;

    let store = Arc::new(TranscriptStore::open(config.recordings_dir())?);

    // One-time migration: earlier builds kept memory per-profile at <data>/memory.json. If the
    // shared file doesn't exist yet but a per-profile one does, carry it over.
    let legacy_memory = config.data_dir.join("memory.json");
    if !config.memory_path.exists() && legacy_memory.exists() {
        if let Some(parent) = config.memory_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        match std::fs::copy(&legacy_memory, &config.memory_path) {
            Ok(_) => tracing::info!(
                "migrated per-profile memory {} -> shared {}",
                legacy_memory.display(),
                config.memory_path.display()
            ),
            Err(e) => tracing::warn!(error = %e, "could not migrate per-profile memory"),
        }
    }
    let memory = Arc::new(memory::MemoryStore::open(config.memory_path.clone())?);

    let engines = Arc::new(build_engines(&config));
    // What a recording in the default language would run with (the status badge shows this).
    let mut default_glossary = config.glossary.clone();
    default_glossary.extend(memory.prompt_terms());
    let default_model = engines.for_language(config.language);
    let mut engine_info = default_model.engine.describe(&TranscribeOpts {
        language: config.language,
        glossary: default_glossary,
        timeout: Duration::from_secs(config.transcribe_timeout_secs),
        work_dir: config.data_dir.clone(),
        language_probe: false,
    });
    engine_info.model_id = Some(default_model.id.clone());

    // Residents (when DICTAPHONE_WHISPER_SERVER_BIN is set): stop idle ones, and load the models
    // that serve a language now, so the first dictation does not wait for a model load.
    dictaphone_core::Engines::start_reaper(&engines);
    if let dictaphone_core::config::EngineConfig::Whisper(w) = &config.engine {
        if w.server_binary.is_some() && w.resident_warm {
            dictaphone_core::Engines::warm_up_in_background(&engines);
        }
    }

    let jobs = JobManager::new(store.clone(), engines.clone(), config.clone(), memory.clone());
    // Resume anything left mid-flight by a previous run.
    jobs.recover_incomplete();

    let state: Shared = Arc::new(AppState {
        config: config.clone(),
        store,
        jobs,
        capture: Mutex::new(api::CaptureSlot::Idle),
        memory,
        engine_info: engine_info.clone(),
        learn_lock: Mutex::new(()),
    });

    let web_dir = std::env::var_os("DICTAPHONE_WEB")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("web"));

    let app = api::router(state, web_dir);

    let listener = tokio::net::TcpListener::bind(&config.bind_addr)
        .await
        .with_context(|| format!("binding {}", config.bind_addr))?;

    tracing::info!("dictaphone listening on http://{}", config.bind_addr);
    tracing::info!(
        "engine: {} / model {} ({}) / default language {}",
        engine_info.name,
        engine_info.model,
        config.engine_kind(),
        config.language
    );
    if config.engine_kind() == "fake" {
        tracing::warn!(
            "running with the FAKE engine (no model installed). Set DICTAPHONE_WHISPER_BIN and \
             DICTAPHONE_WHISPER_MODEL to enable real transcription."
        );
    }

    axum::serve(listener, app).await?;
    Ok(())
}

/// Transcribe a single WAV and print the result — headless one-shot mode + real-engine smoke test.
fn run_oneshot(config: &Config, wav_path: &Path) -> anyhow::Result<()> {
    let engines = build_engines(config);
    let model = engines.for_language(config.engine_language());
    let transcriber = model.engine.clone();
    let work = std::env::temp_dir().join(format!("dictaphone-oneshot-{}", std::process::id()));
    let opts = TranscribeOpts {
        language: config.engine_language(),
        glossary: config.glossary.clone(),
        timeout: Duration::from_secs(config.transcribe_timeout_secs),
        work_dir: work.clone(),
        language_probe: false,
    };
    let info = transcriber.describe(&opts);
    println!("engine: {} / model {} ({}) / language {}", info.name, model.id, info.model, opts.language);
    if config.engine_kind() == "fake" {
        eprintln!("(fake engine — set DICTAPHONE_WHISPER_BIN + DICTAPHONE_WHISPER_MODEL for real transcription)");
    }

    let samples =
        wav::read_wav_16k_mono(wav_path).with_context(|| format!("reading {}", wav_path.display()))?;
    let q = analysis::analyze(&samples);
    println!(
        "audio: {:.1}s  rms={:.3} peak={:.2} speech={:.0}%{}",
        q.duration_ms as f32 / 1000.0,
        q.rms,
        q.peak,
        q.speech_ratio * 100.0,
        if q.near_silent { "  [near-silent]" } else { "" }
    );

    std::fs::create_dir_all(&work)?;
    let canon = work.join("audio.wav");
    wav::write_wav_pcm16(&canon, &samples)?;

    let started = std::time::Instant::now();
    let mut raw = transcriber.transcribe(&canon, &opts)?;
    let ms = started.elapsed().as_millis();

    let silence = analysis::SilenceProxy::new(&samples);
    for seg in &mut raw.segments {
        seg.no_speech_prob = silence.no_speech(seg.t0_ms, seg.t1_ms);
    }
    let flags = compute_flags(&raw, opts.language.pack(), &config.glossary, config.low_confidence_threshold);

    println!("\n--- TRANSCRIPT ({ms} ms) ---\n{}\n", raw.text());
    println!("--- SEGMENTS ---");
    for s in &raw.segments {
        println!(
            "  [{:>6} ms] conf={:>3.0}% nsp={:.2}  {}",
            s.t0_ms,
            s.avg_prob * 100.0,
            s.no_speech_prob,
            s.text.trim()
        );
    }
    println!("\n--- REVIEW FLAGS ({}) ---", flags.len());
    for f in &flags {
        println!("  {:<14} '{}'  — {}", format!("{:?}", f.kind), f.snippet, f.note);
    }

    let _ = std::fs::remove_dir_all(&work);
    Ok(())
}
