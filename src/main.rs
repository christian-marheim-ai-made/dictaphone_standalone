//! Dictaphone — a local, hardened speech-to-text dictaphone (no listener).
//!
//! Composition root: opens the [`Dictaphone`] facade from the environment and serves it over HTTP
//! with the local web UI, on loopback only. Everything but HTTP lives in the `dictaphone-core`
//! library crate. See `docs/PLAN.md` for the full design and decisions log.

mod api;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Context;
use tracing_subscriber::EnvFilter;

use dictaphone_core::audio::{analysis, wav};
use dictaphone_core::bench;
use dictaphone_core::build_engines;
use dictaphone_core::config::Config;
use dictaphone_core::engine::TranscribeOpts;
use dictaphone_core::transcript::flags::compute_flags;
use dictaphone_core::transcript::lang::Lang;
use dictaphone_core::Dictaphone;

/// The facade, shared by every HTTP handler (axum state).
pub type Shared = Arc<Dictaphone>;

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

    // The whole dictaphone — data dir, store, the shared voice memory, the engines (residents are
    // reaped when idle and, unless DICTAPHONE_RESIDENT_WARM=0, start loading now), the job runner and
    // any job a previous run left mid-flight — is the library facade; this binary serves it.
    let dictaphone = Dictaphone::open(config.clone())?;
    let engine_info = dictaphone.engine_info().clone();
    let state: Shared = Arc::new(dictaphone);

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
