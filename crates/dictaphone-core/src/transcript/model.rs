//! Core domain types.
//!
//! The load-bearing decision (PLAN §6) is the **three text layers**:
//!   1. [`RawTranscript`]      — exactly what the recognizer returned. Written once, never edited.
//!   2. [`VerbatimRevision`]   — what you actually said, recognition errors fixed.
//!   3. [`EditorialRevision`]  — what you mean to send, reworded/trimmed.
//!
//! Only the (raw → verbatim) pair is ever evidence the recognizer misheard; editorial edits are
//! never treated that way. Keeping them separate types makes it impossible to mix them by accident.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::jobs::state::JobState;
use crate::transcript::lang::Lang;

/// Metadata about the recognition run that produced a [`RawTranscript`]. Stamped onto every raw
/// transcript so a later behavior change (new model, new flags) is always traceable (PLAN Risk 13).
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct EngineInfo {
    pub name: String,
    pub model: String,
    /// The registry id of the model that ran (`large-v3`, `nb-large`); absent in transcripts written
    /// before the registry existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    pub model_sha256: Option<String>,
    pub engine_version: Option<String>,
    pub flags: Vec<String>,
    pub language: String,
}

/// A single recognized token with its model probability (confidence signal).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Token {
    pub text: String,
    /// Model probability in [0,1]. Lower = less certain.
    pub prob: f32,
}

/// One recognized segment (an utterance-sized chunk), with timing and uncertainty signals.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Segment {
    pub index: usize,
    pub text: String,
    pub t0_ms: i64,
    pub t1_ms: i64,
    /// Probability the model assigns to "this is not speech". High + low `avg_prob` ⇒ likely
    /// hallucination over silence (PLAN §5).
    pub no_speech_prob: f32,
    /// Mean token probability across the segment.
    pub avg_prob: f32,
    pub tokens: Vec<Token>,
    /// The model's own no-speech probability for this segment (resident engine only; the CLI's
    /// JSON does not carry it). `no_speech_prob` above stays the audio-energy judgment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_no_speech_prob: Option<f32>,
    /// Mean log-probability of the segment's tokens (resident engine only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_logprob: Option<f32>,
}

/// Which language a model thinks the audio is spoken in, independent of the language the transcript
/// was written in (a resident's language identification over the first 30 s of speech). Drives the
/// wrong-language check; `model_id` says whose opinion it is — the model serving English, because
/// NB-Whisper cannot recognise English (REGISTER row 20).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LanguageProbe {
    /// Whisper's code for the most likely spoken language (`en`, `no`, `nn`, `da`, `sv`, …).
    pub detected: String,
    pub probability: f32,
    /// The languages with their probabilities, highest first — every one at 0.1 % or more, so a
    /// language family can be added up.
    pub top: Vec<(String, f32)>,
    /// The model that identified the language (absent in transcripts from before S5b).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
}

/// Layer 1: immutable recognizer output.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RawTranscript {
    pub engine: EngineInfo,
    pub segments: Vec<Segment>,
    pub created_at: DateTime<Utc>,
    /// What language the audio sounded like to the model that judges it — the evidence the
    /// wrong-language flag was computed from (resident engines only; see [`LanguageProbe`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language_probe: Option<LanguageProbe>,
}

impl RawTranscript {
    /// The full recognized text (segments joined). Trimmed of the leading spaces whisper emits.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for seg in &self.segments {
            let t = seg.text.trim();
            if t.is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(t);
        }
        out
    }
}

/// Layer 2: the user's correction of what was *misheard*.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerbatimRevision {
    pub text: String,
    pub updated_at: DateTime<Utc>,
}

/// Layer 3: the user's rewrite of what they *mean to send*.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EditorialRevision {
    pub text: String,
    pub updated_at: DateTime<Utc>,
}

/// Which layer a piece of text came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layer {
    Raw,
    Verbatim,
    Editorial,
}

/// Snapshot of exactly what was handed off, and from where. Immutable audit of what left the tool.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Approval {
    pub text: String,
    pub source_layer: Layer,
    pub approved_at: DateTime<Utc>,
    /// Path of the saved `approved/*.txt` file.
    pub file: String,
}

/// Cheap signal-level quality report computed before recognition (PLAN §5).
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct QualityReport {
    pub duration_ms: i64,
    /// Root-mean-square level in [0,1].
    pub rms: f32,
    /// Peak absolute sample in [0,1].
    pub peak: f32,
    /// Fraction of samples at/near full scale (clipping indicator).
    pub clipping_ratio: f32,
    /// Fraction of frames whose energy is above the speech floor.
    pub speech_ratio: f32,
    /// True if the recording looks essentially silent (little/no speech energy).
    pub near_silent: bool,
    /// True if a meaningful fraction of samples clip.
    pub clipped: bool,
    /// The recording's speech level: p90 of its 20 ms frame RMS. Silence is judged relative to it
    /// (0 in reports written before 2026-09-23).
    #[serde(default)]
    pub speech_level: f32,
}

/// A place in the transcript worth the user's eye before approval.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReviewFlag {
    pub kind: FlagKind,
    /// Segment this flag falls in, when applicable.
    pub segment_index: Option<usize>,
    /// Character range within the full raw text (best-effort; for UI highlighting).
    pub char_start: usize,
    pub char_end: usize,
    pub snippet: String,
    pub note: String,
    /// For `Correction` suggestions: the corrected form to apply (one-click). `None` otherwise.
    #[serde(default)]
    pub replacement: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlagKind {
    /// Segment the model was unsure about (low average probability).
    LowConfidence,
    /// A number/quantity — high impact if misheard (15 vs 50).
    Number,
    /// A date/time expression.
    Date,
    /// A negation (not/no/never/n't) — dropping one reverses meaning.
    Negation,
    /// A term from the personal glossary.
    GlossaryTerm,
    /// Repeated n-gram — a classic Whisper loop artifact.
    Repetition,
    /// A segment that is probably non-speech (silence hallucination candidate).
    Silence,
    /// A word you previously corrected — surfaced as a suggestion (never auto-applied).
    Correction,
    /// The audio sounds like another language than the one it was transcribed in (the toggle was
    /// probably wrong) — `replacement` holds the suggested language code.
    WrongLanguage,
    /// The language could not be checked (the model that judges it could not be loaded or asked):
    /// a missing wrong-language flag here means nothing — say so instead of looking checked.
    LanguageUnchecked,
}

/// The central persisted record for one recording (`meta.json`). Ties together capture facts, job
/// state, quality, engine metadata, review flags, and the approval snapshot.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordingMeta {
    pub id: Uuid,
    pub created_at: DateTime<Utc>,
    pub device_name: String,
    /// Original capture sample rate (before normalization to 16 kHz).
    pub source_sample_rate: u32,
    pub source_channels: u16,
    /// The dictation language chosen for this recording (never auto-detected; PLAN D19 as amended
    /// by PLAN-NORWEGIAN-INTEGRATION §4.1). Records written before languages existed are English.
    #[serde(default)]
    pub language: Lang,
    pub state: JobState,
    pub quality: QualityReport,
    pub engine: Option<EngineInfo>,
    /// Review flags computed from the raw transcript.
    #[serde(default)]
    pub flags: Vec<ReviewFlag>,
    pub has_verbatim: bool,
    pub has_editorial: bool,
    /// What this recording's Verbatim text has taught the voice memory so far (reconciled on each
    /// save, so autosaves never double-count; see `MemoryStore::relearn`).
    #[serde(default)]
    pub learned: Vec<crate::memory::LearnedPair>,
    pub approval: Option<Approval>,
    /// If the job failed, why (kept for display + retry).
    pub failure_reason: Option<String>,
    /// Wall-clock milliseconds spent in recognition.
    pub transcribe_ms: Option<i64>,
}

impl RecordingMeta {
    pub fn new(id: Uuid, device_name: String, source_sample_rate: u32, source_channels: u16) -> Self {
        RecordingMeta {
            id,
            created_at: Utc::now(),
            device_name,
            source_sample_rate,
            source_channels,
            language: Lang::default(),
            state: JobState::Recorded,
            quality: QualityReport::default(),
            engine: None,
            flags: Vec::new(),
            has_verbatim: false,
            has_editorial: false,
            learned: Vec::new(),
            approval: None,
            failure_reason: None,
            transcribe_ms: None,
        }
    }
}

/// A read-only transcription of the same audio by another model (compare, S2). It never replaces
/// RAW, never becomes a revision, and never feeds the voice memory — it is there to be looked at
/// (and, if the owner chooses, copied by hand into the Verbatim editor).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Alternate {
    pub model_id: String,
    pub language: Lang,
    pub created_at: DateTime<Utc>,
    /// Wall-clock milliseconds the model took (for the CLI engine this includes loading it).
    pub transcribe_ms: Option<i64>,
    /// The model's transcript; `None` when it failed (see `error`).
    pub transcript: Option<RawTranscript>,
    pub error: Option<String>,
}
