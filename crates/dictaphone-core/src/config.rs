//! Runtime configuration. Everything is local; there are no secrets here.
//!
//! Config is resolved from a few environment variables (all optional) with sane defaults, so the
//! tool runs with zero setup. The real whisper.cpp engine only turns on when a binary and at least
//! one model are present on disk; otherwise the app falls back to the built-in fake engine so it
//! always runs. Library users build a [`Config`] directly instead of going through the environment.
//!
//! Engine environment (PLAN-NORWEGIAN-INTEGRATION S2/S3):
//!
//! | variable | meaning |
//! |---|---|
//! | `DICTAPHONE_WHISPER_BIN` | `whisper-cli.exe` (required for the real engine) |
//! | `DICTAPHONE_WHISPER_MODEL` | one model; its id is the file stem without `ggml-` (e.g. `large-v3`) |
//! | `DICTAPHONE_MODELS` | more models: `id=path;id=path` (e.g. `nb-large=D:\…\nb-whisper-large.bin`) |
//! | `DICTAPHONE_MODEL_EN` / `_NO` / `_NN` | the model id serving each language (default: the first model) |
//! | `DICTAPHONE_WHISPER_SERVER_BIN` | `whisper-server.exe`: keep models resident instead of one process per run |
//! | `DICTAPHONE_VAD_MODEL` | Silero VAD model (VAD on when set) |
//! | `DICTAPHONE_THREADS` | recognition threads (default: all cores but one) |
//! | `DICTAPHONE_VRAM_RESERVE_MB` | VRAM to leave free for everything else when starting residents (2048) |
//! | `DICTAPHONE_RESIDENT_IDLE_MINS` | stop a resident after this many idle minutes (0 = never, the default: the models live as long as the app — owner, 2026-09-25) |
//! | `DICTAPHONE_RESIDENT_LOAD_TIMEOUT_SECS` | give up a resident whose model has not loaded after this (1800) |
//! | `DICTAPHONE_RESIDENT_WARM` | load the models that serve a language when the app starts (1; 0 = on first use) |
//! | `DICTAPHONE_LANGUAGE_CHECK` | ask the model serving English which language a recording is spoken in — the wrong-language flag (1; 0 = off) |
//! | `DICTAPHONE_CLIPBOARD` | copy approved text to the clipboard (1; 0 = the approved file only) |
//! | `DICTAPHONE_SCRIPTS` | the folder of recording scripts the page's script panel offers (`record-*.txt`, `bench-prompts-*.txt`; none = no panel) |
//! | `DICTAPHONE_BENCH` | where a script's takes are saved, one corpus folder per script (none = no panel) |

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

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
    /// Copy approved text to the system clipboard (`DICTAPHONE_CLIPBOARD`, default on). Off, the
    /// approved file is the only handoff — tests and headless consumers must never overwrite the
    /// user's clipboard.
    pub clipboard: bool,
    /// The recording scripts the page's script panel offers (`DICTAPHONE_SCRIPTS`; see
    /// [`crate::script`]). `None` with `bench_dir` `None` = no script panel.
    pub scripts_dir: Option<PathBuf>,
    /// Where a script's takes are saved, one corpus folder per script (`DICTAPHONE_BENCH`).
    pub bench_dir: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub enum EngineConfig {
    /// Deterministic built-in engine — no model, no subprocess. Used for tests and for running the
    /// whole app before any model is downloaded.
    Fake,
    /// Real whisper.cpp: one or more models, each reachable per run (CLI) and optionally resident.
    Whisper(WhisperConfig),
}

/// One recognition model.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSpec {
    /// Short stable id used by the API, the page and recordings (`large-v3`, `nb-large`).
    pub id: String,
    /// The GGML model file.
    pub path: PathBuf,
}

#[derive(Clone, Debug)]
pub struct WhisperConfig {
    /// `whisper-cli.exe` — one process per transcription; always available.
    pub cli_binary: PathBuf,
    /// `whisper-server.exe` — when set, models are kept resident (loaded once, warm per request).
    pub server_binary: Option<PathBuf>,
    /// Optional Silero VAD GGML model for `--vad`. When present, VAD is enabled.
    pub vad_model: Option<PathBuf>,
    /// Recognition threads.
    pub threads: usize,
    /// Every configured model (at least one), in priority order — the first is the default for any
    /// language without an explicit mapping, and the first to be made resident.
    pub models: Vec<ModelSpec>,
    /// Which model id serves each language.
    pub model_for: BTreeMap<Lang, String>,
    /// VRAM (MB) to leave free for everything else on the card when starting a resident.
    pub vram_reserve_mb: u64,
    /// Stop a resident after this many seconds without a transcription (0 = never).
    pub resident_idle_secs: u64,
    /// Give up a start whose model has not loaded after this many seconds (cold loads off an HDD
    /// take minutes).
    pub resident_load_timeout_secs: u64,
    /// Load the models that serve a language when the app starts, instead of on first use.
    pub resident_warm: bool,
    /// Ask residents which language they heard (one extra encoder pass per transcription).
    pub language_check: bool,
}

/// The per-run CLI configuration for one model (what `WhisperCliTranscriber` needs).
#[derive(Clone, Debug)]
pub struct WhisperCliConfig {
    /// Path to `whisper-cli.exe` (whisper.cpp).
    pub binary: PathBuf,
    /// Path to the GGML model file (e.g. ggml-large-v3.bin).
    pub model: PathBuf,
    /// Optional Silero VAD GGML model for `--vad`. When present, VAD is enabled.
    pub vad_model: Option<PathBuf>,
    /// Recognition threads.
    pub threads: usize,
}

impl WhisperConfig {
    /// The per-run CLI configuration for `model`.
    pub fn cli_for(&self, model: &ModelSpec) -> WhisperCliConfig {
        WhisperCliConfig {
            binary: self.cli_binary.clone(),
            model: model.path.clone(),
            vad_model: self.vad_model.clone(),
            threads: self.threads,
        }
    }

    pub fn model(&self, id: &str) -> Option<&ModelSpec> {
        self.models.iter().find(|m| m.id == id)
    }

    /// The model serving `lang` (its mapping, else the first model).
    pub fn model_for_language(&self, lang: Lang) -> &ModelSpec {
        self.model_for
            .get(&lang)
            .and_then(|id| self.model(id))
            .unwrap_or(&self.models[0])
    }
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
            clipboard: env_u64("DICTAPHONE_CLIPBOARD", 1) != 0,
            scripts_dir: std::env::var_os("DICTAPHONE_SCRIPTS").map(PathBuf::from),
            bench_dir: std::env::var_os("DICTAPHONE_BENCH").map(PathBuf::from),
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
            EngineConfig::Whisper(_) => "whisper.cpp",
        }
    }

    /// A whisper-cli configuration that runs `model`: the configured engine with its model swapped,
    /// or — when only `DICTAPHONE_WHISPER_BIN` is set — a fresh one (VAD from `DICTAPHONE_VAD_MODEL`).
    /// `None` when no whisper binary is available. Used by the benchmark's `--model`.
    pub fn cli_config_for_model(&self, model: PathBuf) -> Option<WhisperCliConfig> {
        match &self.engine {
            EngineConfig::Whisper(w) => Some(WhisperCliConfig {
                binary: w.cli_binary.clone(),
                model,
                vad_model: w.vad_model.clone(),
                threads: w.threads,
            }),
            EngineConfig::Fake => {
                let binary = env_path("DICTAPHONE_WHISPER_BIN").filter(|p| p.exists())?;
                let vad_model = env_path("DICTAPHONE_VAD_MODEL").filter(|p| p.exists());
                Some(WhisperCliConfig { binary, model, vad_model, threads: default_threads() })
            }
        }
    }
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).filter(|v| !v.is_empty()).map(PathBuf::from)
}

/// A model id from its file: the stem without a leading `ggml-` (`ggml-large-v3.bin` → `large-v3`).
pub fn model_id_from_path(path: &Path) -> String {
    let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "model".into());
    sanitize_id(stem.strip_prefix("ggml-").unwrap_or(&stem))
}

/// Model ids appear in file names and URLs: keep letters, digits, `-`, `_`, `.`; map the rest to `-`.
pub fn sanitize_id(id: &str) -> String {
    let s: String = id
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '-' })
        .collect();
    if s.is_empty() { "model".into() } else { s }
}

/// Parse `DICTAPHONE_MODELS` (`id=path;id=path`, `;` because Windows paths contain `:`). Entries
/// without `=` take their id from the file name. Returns the specs in order; existence is checked
/// by the caller.
pub fn parse_models_list(list: &str) -> Vec<ModelSpec> {
    list.split(';')
        .map(str::trim)
        .filter(|e| !e.is_empty())
        .map(|e| match e.split_once('=') {
            Some((id, path)) => ModelSpec { id: sanitize_id(id), path: PathBuf::from(path.trim()) },
            None => ModelSpec { id: model_id_from_path(Path::new(e)), path: PathBuf::from(e) },
        })
        .collect()
}

/// Select the real engine only when the binary and at least one model exist on disk; otherwise fake.
/// Every decision is logged (cold path: configuration is exactly where a silent default hurts).
fn resolve_engine() -> EngineConfig {
    let Some(cli_binary) = env_path("DICTAPHONE_WHISPER_BIN") else {
        return EngineConfig::Fake;
    };
    if !cli_binary.exists() {
        tracing::warn!(path = %cli_binary.display(), "DICTAPHONE_WHISPER_BIN does not exist; using the fake engine");
        return EngineConfig::Fake;
    }

    let mut candidates: Vec<ModelSpec> = Vec::new();
    if let Some(p) = env_path("DICTAPHONE_WHISPER_MODEL") {
        candidates.push(ModelSpec { id: model_id_from_path(&p), path: p });
    }
    if let Ok(list) = std::env::var("DICTAPHONE_MODELS") {
        candidates.extend(parse_models_list(&list));
    }
    let mut models: Vec<ModelSpec> = Vec::new();
    for m in candidates {
        if !m.path.exists() {
            tracing::warn!(id = %m.id, path = %m.path.display(), "model file not found; skipped");
        } else if models.iter().any(|x| x.id == m.id || x.path == m.path) {
            tracing::warn!(id = %m.id, path = %m.path.display(), "model listed twice; keeping the first");
        } else {
            models.push(m);
        }
    }
    if models.is_empty() {
        tracing::warn!("a whisper binary is set but no model file exists; using the fake engine");
        return EngineConfig::Fake;
    }

    let mut model_for = BTreeMap::new();
    for (lang, key) in [(Lang::En, "DICTAPHONE_MODEL_EN"), (Lang::No, "DICTAPHONE_MODEL_NO"), (Lang::Nn, "DICTAPHONE_MODEL_NN")] {
        if let Ok(id) = std::env::var(key) {
            let id = sanitize_id(&id);
            if models.iter().any(|m| m.id == id) {
                model_for.insert(lang, id);
            } else {
                tracing::warn!(%lang, id = %id, "{key} names an unknown model; the first model serves {lang}");
            }
        }
    }

    let server_binary = env_path("DICTAPHONE_WHISPER_SERVER_BIN").filter(|p| {
        let ok = p.exists();
        if !ok {
            tracing::warn!(path = %p.display(), "DICTAPHONE_WHISPER_SERVER_BIN does not exist; no residents");
        }
        ok
    });

    let cfg = WhisperConfig {
        cli_binary,
        server_binary,
        vad_model: env_path("DICTAPHONE_VAD_MODEL").filter(|p| p.exists()),
        threads: default_threads(),
        models,
        model_for,
        vram_reserve_mb: env_u64("DICTAPHONE_VRAM_RESERVE_MB", 2_048),
        resident_idle_secs: env_u64("DICTAPHONE_RESIDENT_IDLE_MINS", 0) * 60,
        resident_load_timeout_secs: env_u64("DICTAPHONE_RESIDENT_LOAD_TIMEOUT_SECS", 1_800),
        resident_warm: env_u64("DICTAPHONE_RESIDENT_WARM", 1) != 0,
        language_check: env_u64("DICTAPHONE_LANGUAGE_CHECK", 1) != 0,
    };
    for m in &cfg.models {
        let serves: Vec<String> = Lang::ALL
            .iter()
            .filter(|l| cfg.model_for_language(**l).id == m.id)
            .map(|l| l.to_string())
            .collect();
        tracing::info!(id = %m.id, path = %m.path.display(), serves = %serves.join(","), "engine: model configured");
    }
    tracing::info!(
        cli = %cfg.cli_binary.display(),
        server = %cfg.server_binary.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "none (per-run CLI)".into()),
        vad = cfg.vad_model.is_some(),
        threads = cfg.threads,
        "engine: whisper.cpp configured"
    );
    EngineConfig::Whisper(cfg)
}

/// Recognition threads: `DICTAPHONE_THREADS` if set (e.g. fewer while the machine is busy), else
/// all cores but one.
fn default_threads() -> usize {
    if let Some(n) = std::env::var("DICTAPHONE_THREADS").ok().and_then(|v| v.parse::<usize>().ok()) {
        return n.max(1);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_ids_come_from_file_names_or_are_given() {
        assert_eq!(model_id_from_path(Path::new("C:/m/ggml-large-v3.bin")), "large-v3");
        assert_eq!(model_id_from_path(Path::new("D:/m/nb-whisper-large.bin")), "nb-whisper-large");
        let m = parse_models_list(r"nb-large=D:\dictaphone\models\nb-whisper-large.bin; D:\m\nb-whisper-medium.bin ;");
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].id, "nb-large");
        assert_eq!(m[0].path, PathBuf::from(r"D:\dictaphone\models\nb-whisper-large.bin"));
        assert_eq!(m[1].id, "nb-whisper-medium");
        assert_eq!(sanitize_id("nb large/../x"), "nb-large-..-x");
    }

    #[test]
    fn a_language_without_a_mapping_uses_the_first_model() {
        let w = WhisperConfig {
            cli_binary: "cli".into(),
            server_binary: None,
            vad_model: None,
            threads: 1,
            models: vec![
                ModelSpec { id: "large-v3".into(), path: "a.bin".into() },
                ModelSpec { id: "nb-large".into(), path: "b.bin".into() },
            ],
            model_for: BTreeMap::from([(Lang::No, "nb-large".to_string()), (Lang::Nn, "missing".to_string())]),
            vram_reserve_mb: 0,
            resident_idle_secs: 0,
            resident_load_timeout_secs: 1,
            resident_warm: false,
            language_check: false,
        };
        assert_eq!(w.model_for_language(Lang::No).id, "nb-large");
        assert_eq!(w.model_for_language(Lang::En).id, "large-v3");
        assert_eq!(w.model_for_language(Lang::Nn).id, "large-v3", "an unknown id falls back too");
    }
}
