//! The recognition seam.
//!
//! Everything downstream depends only on the [`Transcriber`] trait and the engine-neutral
//! [`RawTranscript`] type, so the engine can be swapped without touching jobs, storage, flagging, or
//! the UI (PLAN §10, Risk 9). Two implementations ship:
//!
//! * [`fake::FakeTranscriber`] — deterministic, no model, no subprocess. The whole app builds and
//!   is testable with zero downloads.
//! * [`whisper_cli::WhisperCliTranscriber`] — real whisper.cpp driven as an isolated subprocess.
//!
//! A future in-process `whisper-rs` backend can implement the same trait (and would additionally
//! expose the model's own per-segment `no_speech_prob`, which the CLI's JSON omits).

pub mod fake;
pub mod params;
pub mod registry;
pub mod whisper_cli;

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::transcript::lang::Lang;
use crate::transcript::model::{EngineInfo, RawTranscript};

/// Per-run recognition options.
#[derive(Clone, Debug)]
pub struct TranscribeOpts {
    /// Forced dictation language for this recording (never auto-detected).
    pub language: Lang,
    /// Domain vocabulary, fed to the recognizer as an initial prompt (in `language`'s pack
    /// sentence) to bias tricky terms.
    pub glossary: Vec<String>,
    /// Kill the recognizer if it runs longer than this.
    pub timeout: Duration,
    /// A writable directory the engine may use for scratch output (the CLI writes its JSON here).
    pub work_dir: PathBuf,
}

impl TranscribeOpts {
    /// The initial prompt for this run, from the language pack and the glossary.
    pub fn prompt(&self) -> Option<String> {
        self.language.pack().prompt(&self.glossary)
    }
}

/// A recognition engine. Object-safe and `Send + Sync` so it can live in shared app state and be
/// called from a blocking worker thread.
pub trait Transcriber: Send + Sync {
    /// Describe exactly what a run with `opts` would do (name, model, the full flag list, language)
    /// without running it. `transcribe` stamps the same description onto its result.
    fn describe(&self, opts: &TranscribeOpts) -> EngineInfo;

    /// Transcribe a 16 kHz mono WAV file into an engine-neutral raw transcript.
    fn transcribe(&self, wav_path: &Path, opts: &TranscribeOpts) -> anyhow::Result<RawTranscript>;
}
