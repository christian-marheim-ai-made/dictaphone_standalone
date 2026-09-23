//! Deterministic fake engine. Returns a fixed, structured transcript that deliberately exercises
//! every review-flag path (low confidence, number, negation, glossary term, repetition, and a
//! silence/hallucination segment) so the whole pipeline — jobs, flagging, UI, handoff — can be built
//! and tested with no model download and no microphone.
//!
//! The transcript is in the requested language: English (unchanged since the walking skeleton),
//! Bokmål, or Nynorsk — each ending in that language's stock silence hallucination, so the
//! language-specific hardening is exercised end to end as well.

use std::path::Path;

use chrono::Utc;

use super::{TranscribeOpts, Transcriber};
use crate::transcript::lang::Lang;
use crate::transcript::model::{EngineInfo, RawTranscript, Segment, Token};

/// The fake engine. `label` is what it reports as its model, so tests can tell two fake "models"
/// apart (e.g. one per language).
#[derive(Clone, Debug)]
pub struct FakeTranscriber {
    pub label: String,
}

impl Default for FakeTranscriber {
    fn default() -> Self {
        FakeTranscriber { label: "fake-deterministic".to_string() }
    }
}

impl FakeTranscriber {
    pub fn named(label: &str) -> Self {
        FakeTranscriber { label: label.to_string() }
    }
}

fn tokens(text: &str, prob: f32) -> Vec<Token> {
    text.split_whitespace()
        .map(|w| Token { text: format!(" {w}"), prob })
        .collect()
}

fn seg(index: usize, text: &str, t0_ms: i64, t1_ms: i64, no_speech_prob: f32, avg_prob: f32) -> Segment {
    Segment {
        index,
        text: format!(" {}", text.trim()),
        t0_ms,
        t1_ms,
        no_speech_prob,
        avg_prob,
        tokens: tokens(text, avg_prob),
    }
}

/// The four lines per language: an ordinary sentence with a glossary term, one with a negation, a
/// number and a month, a repetition loop, and a stock hallucination over (supposedly) quiet audio.
fn script(language: Lang) -> [&'static str; 4] {
    match language {
        Lang::En => [
            "We should possibly use Tokio for the async runtime.",
            "I am not sure we need more than 15 workers by March.",
            "the the the the plan",
            "Thank you.",
        ],
        Lang::No => [
            "Vi bør kanskje bruke Tokio som async-runtime.",
            "Jeg er ikke sikker på at vi trenger mer enn 15 arbeidere innen mars.",
            "planen planen planen planen",
            "Teksting av Nicolai Winther",
        ],
        Lang::Nn => [
            "Vi bør kanskje bruke Tokio som async-runtime.",
            "Eg er ikkje sikker på at vi treng meir enn 15 arbeidarar innan mars.",
            "planen planen planen planen",
            "Teksting av Nicolai Winther",
        ],
    }
}

impl Transcriber for FakeTranscriber {
    fn describe(&self, opts: &TranscribeOpts) -> EngineInfo {
        EngineInfo {
            name: "fake".to_string(),
            model: self.label.clone(),
            model_id: None,
            model_sha256: None,
            engine_version: Some("0".to_string()),
            flags: vec!["deterministic".to_string()],
            language: opts.language.code().to_string(),
        }
    }

    fn transcribe(&self, _wav_path: &Path, opts: &TranscribeOpts) -> anyhow::Result<RawTranscript> {
        let [a, b, c, d] = script(opts.language);
        let segments = vec![
            seg(0, a, 0, 3200, 0.02, 0.94),
            seg(1, b, 3200, 7000, 0.03, 0.71),
            seg(2, c, 7000, 8600, 0.05, 0.41),
            // A near-silent tail that the model "heard" as a stock hallucination phrase.
            seg(3, d, 8600, 11000, 0.88, 0.55),
        ];
        Ok(RawTranscript { engine: self.describe(opts), segments, created_at: Utc::now() })
    }
}
