//! Runtime configuration. Everything is local; there are no secrets here.
//!
//! Config is resolved from a few environment variables (all optional) with sane defaults, so the
//! tool runs with zero setup. The real whisper.cpp engine only turns on when the model + binary
//! paths are present; otherwise the app falls back to the built-in fake engine so it always runs.

use std::path::PathBuf;

use crate::transcript::lang::Lang;

/// Canonical sample rate every recording is normalized to before recognition. Whisper models are
/// trained on 16 kHz mono audio.
pub const CANONICAL_SAMPLE_RATE: u32 = 16_000;

/// `DICTAPHONE_LANG` (en / no / nn, or a name such as `nynorsk`), defaulting to English. An
/// unrecognized value is logged and ignored rather than guessed at.
fn default_language() -> Lang {
    match std::env::var("DICTAPHONE_LANG") {
        Ok(v) => Lang::parse(&v).unwrap_or_else(|| {
            tracing::warn!(value = %v, "DICTAPHONE_LANG not recognized (use en, no or nn); using en");
            Lang::En
        }),
        Err(_) => Lang::En,
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Where recordings, transcripts, and approved text live (per mic profile).
    pub data_dir: PathBuf,
    /// The voice memory (glossary + learned corrections + markers). What's learned is text-level —
    /// your vocabulary, not the microphone — so by default this is SHARED across mic profiles:
    /// a sibling `memory-shared.json` next to the profile dirs. Override with `DICTAPHONE_MEMORY`.
    pub memory_path: PathBuf,
    /// Loopback bind address. Deliberately 127.0.0.1 — this tool never listens on the network.
    pub bind_addr: String,
    /// Hard cap on a single recording's length (defense against runaway captures).
    pub max_recording_secs: u64,
    /// Hard cap on how long a recognition subprocess may run before it is killed.
    pub transcribe_timeout_secs: u64,
    /// Per-segment average-probability below which a segment is highlighted for review.
    pub low_confidence_threshold: f32,
    /// Domain vocabulary fed to whisper as an initial prompt to bias tricky terms.
    pub glossary: Vec<String>,
    /// Default dictation language for new recordings (each recording carries its own; recognition is
    /// always forced to it, never auto-detected, so a quiet clip can't flip languages).
    pub language: Lang,
    /// Which recognition engine to use.
    pub engine: EngineConfig,
}

#[derive(Clone, Debug)]
pub enum EngineConfig {
    /// Deterministic built-in engine — no model, no subprocess. Used for tests and for running the
    /// whole app before any model is downloaded.
    Fake,
    /// Real whisper.cpp driven as a subprocess.
    WhisperCli(WhisperCliConfig),
}

#[derive(Clone, Debug)]
pub struct WhisperCliConfig {
    /// Path to `whisper-cli.exe` (whisper.cpp).
    pub binary: PathBuf,
    /// Path to the GGML model file (e.g. ggml-large-v3-turbo.bin).
    pub model: PathBuf,
    /// Optional Silero VAD GGML model for `--vad`. When present, VAD is enabled.
    pub vad_model: Option<PathBuf>,
    /// Recognition threads.
    pub threads: usize,
}

impl Config {
    /// Resolve config from environment with defaults. Never fails; missing engine files simply
    /// select the fake engine.
    pub fn from_env() -> Self {
        let data_dir = std::env::var_os("DICTAPHONE_DATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("data"));

        let bind_addr =
            std::env::var("DICTAPHONE_BIND").unwrap_or_else(|_| "127.0.0.1:7867".to_string());

        let memory_path = std::env::var_os("DICTAPHONE_MEMORY").map(PathBuf::from).unwrap_or_else(
            || match data_dir.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => parent.join("memory-shared.json"),
                _ => data_dir.join("memory.json"),
            },
        );

        let engine = resolve_engine();

        Config {
            data_dir,
            memory_path,
            bind_addr,
            max_recording_secs: env_u64("DICTAPHONE_MAX_RECORDING_SECS", 3_600),
            transcribe_timeout_secs: env_u64("DICTAPHONE_TRANSCRIBE_TIMEOUT_SECS", 1_800),
            low_confidence_threshold: env_f32("DICTAPHONE_LOW_CONF", 0.55),
            glossary: default_glossary(),
            language: default_language(),
            engine,
        }
    }

    pub fn recordings_dir(&self) -> PathBuf {
        self.data_dir.join("recordings")
    }

    pub fn approved_dir(&self) -> PathBuf {
        self.data_dir.join("approved")
    }

    /// The default dictation language for new recordings.
    pub fn engine_language(&self) -> Lang {
        self.language
    }

    /// Human-readable engine kind for the UI ("fake" until a model is installed).
    pub fn engine_kind(&self) -> &'static str {
        match self.engine {
            EngineConfig::Fake => "fake",
            EngineConfig::WhisperCli(_) => "whisper.cpp",
        }
    }
}

/// Select the real engine only when both the binary and the model exist on disk; otherwise fake.
fn resolve_engine() -> EngineConfig {
    let binary = std::env::var_os("DICTAPHONE_WHISPER_BIN").map(PathBuf::from);
    let model = std::env::var_os("DICTAPHONE_WHISPER_MODEL").map(PathBuf::from);
    let vad_model = std::env::var_os("DICTAPHONE_VAD_MODEL").map(PathBuf::from);

    match (binary, model) {
        (Some(binary), Some(model)) if binary.exists() && model.exists() => {
            EngineConfig::WhisperCli(WhisperCliConfig {
                binary,
                model,
                vad_model: vad_model.filter(|p| p.exists()),
                threads: default_threads(),
            })
        }
        _ => EngineConfig::Fake,
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).max(1))
        .unwrap_or(4)
}

/// A starter glossary biased toward this owner's domain (Rust tooling + Nordic names). Editable at
/// runtime later; hard-coded defaults for now keep v1 dependency-free.
fn default_glossary() -> Vec<String> {
    [
        "Rust", "Tokio", "Postgres", "PostgreSQL", "SQLite", "Bevy", "Cargo", "clippy", "async",
        "WGSL", "GPU", "whisper.cpp", "Whisper", "Anthropic", "Claude",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

fn env_u64(key: &str, default: u64) -> u64 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
