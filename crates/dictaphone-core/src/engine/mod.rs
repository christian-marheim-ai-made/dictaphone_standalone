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
pub mod jobobject;
pub mod params;
pub mod registry;
pub mod resident;
pub mod whisper_cli;

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::transcript::lang::Lang;
use crate::transcript::model::{EngineInfo, LanguageProbe, RawTranscript};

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
    /// Also report which language the audio sounds like (a resident's language-probability table —
    /// one extra encoder pass, ≈13 s on the CPU engine). Asked only of the model that judges the
    /// language, never of NB-Whisper, which cannot recognise English (REGISTER row 20).
    pub language_probe: bool,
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

    /// Which language the audio sounds like, by this model's own language identification — no
    /// transcription. The wrong-language check asks the model that serves English (S5b). An error
    /// says why this engine cannot tell right now (a per-run engine, a resident that is not loaded,
    /// the check switched off); the caller logs it and skips the check.
    fn identify_language(&self, _wav_path: &Path, _opts: &TranscribeOpts) -> anyhow::Result<LanguageProbe> {
        anyhow::bail!("this engine cannot identify a language without transcribing (no resident server)")
    }

    /// Whether this engine can judge a language at all (a resident with the check on). When the
    /// judge can, a check that fails is shown on the recording; when it cannot (per-run engines,
    /// `DICTAPHONE_LANGUAGE_CHECK=0`) there is no check, by design.
    fn can_identify_language(&self) -> bool {
        false
    }

    /// Resident engines report their server's state; per-run engines have none.
    fn resident_status(&self) -> Option<resident::ResidentStatus> {
        None
    }

    /// Load the model ahead of the first transcription (resident engines only).
    fn warm_up(&self) -> anyhow::Result<()> {
        Ok(())
    }

    /// Stop a resident server now; `true` if one was running.
    fn unload(&self, _why: &str) -> bool {
        false
    }

    /// Stop a resident server that has been idle past its timeout (called periodically).
    fn reap_if_idle(&self) {}
}
