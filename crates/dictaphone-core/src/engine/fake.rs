//! Deterministic fake engine. Returns a fixed, structured transcript that deliberately exercises
//! every review-flag path (low confidence, number, negation, glossary term, repetition, and a
//! silence/hallucination segment) so the whole pipeline — jobs, flagging, UI, handoff — can be built
//! and tested with no model download and no microphone.

use std::path::Path;

use chrono::Utc;

use super::{TranscribeOpts, Transcriber};
use crate::transcript::model::{EngineInfo, RawTranscript, Segment, Token};

pub struct FakeTranscriber;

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

impl Transcriber for FakeTranscriber {
    fn describe(&self) -> EngineInfo {
        EngineInfo {
            name: "fake".to_string(),
            model: "fake-deterministic".to_string(),
            model_sha256: None,
            engine_version: Some("0".to_string()),
            flags: vec!["deterministic".to_string()],
            language: "en".to_string(),
        }
    }

    fn transcribe(&self, _wav_path: &Path, opts: &TranscribeOpts) -> anyhow::Result<RawTranscript> {
        let segments = vec![
            seg(0, "We should possibly use Tokio for the async runtime.", 0, 3200, 0.02, 0.94),
            seg(1, "I am not sure we need more than 15 workers by March.", 3200, 7000, 0.03, 0.71),
            seg(2, "the the the the plan", 7000, 8600, 0.05, 0.41),
            // A near-silent tail that the model "heard" as a stock hallucination phrase.
            seg(3, "Thank you.", 8600, 11000, 0.88, 0.55),
        ];
        Ok(RawTranscript {
            engine: EngineInfo {
                language: opts.language.clone(),
                ..self.describe()
            },
            segments,
            created_at: Utc::now(),
        })
    }
}
