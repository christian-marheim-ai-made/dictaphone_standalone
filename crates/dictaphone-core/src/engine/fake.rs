//! Deterministic fake engine. Returns a fixed, structured transcript that deliberately exercises
//! every review-flag path (low confidence, number, negation, glossary term, repetition, and a
//! silence/hallucination segment) so the whole pipeline — jobs, flagging, UI, handoff — can be built
//! and tested with no model download and no microphone.
//!
//! The transcript is in the requested language: English (unchanged since the walking skeleton),
//! Bokmål, or Nynorsk — each ending in that language's stock silence hallucination, so the
//! language-specific hardening is exercised end to end as well.

use std::path::Path;
use std::sync::{Arc, Mutex};

use chrono::Utc;

use super::{TranscribeOpts, Transcriber};
use crate::transcript::lang::Lang;
use crate::transcript::model::{EngineInfo, LanguageProbe, RawTranscript, Segment, Token};

/// The fake engine. `label` is what it reports as its model, so tests can tell two fake "models"
/// apart (e.g. one per language).
#[derive(Clone, Debug)]
pub struct FakeTranscriber {
    pub label: String,
    /// When set, the fake reports it heard this language (like a resident's language probe) —
    /// so the wrong-language check can be exercised without a model. Like the real server it reports
    /// it only when asked (`opts.language_probe`, or [`Transcriber::identify_language`]).
    pub hears: Option<String>,
    /// What this fake was asked, in order — `transcribe no table=false`, `identify` — so a test can
    /// see which model was asked for what (shared by clones).
    pub calls: Arc<Mutex<Vec<String>>>,
    /// When set, the fake can judge a language but every attempt fails with this reason (a judge
    /// that is not loaded and cannot be).
    pub identify_error: Option<String>,
}

impl Default for FakeTranscriber {
    fn default() -> Self {
        FakeTranscriber::named("fake-deterministic")
    }
}

impl FakeTranscriber {
    pub fn named(label: &str) -> Self {
        FakeTranscriber { label: label.to_string(), hears: None, calls: Arc::default(), identify_error: None }
    }

    /// A fake judge whose language checks all fail with `why`.
    pub fn refusing_to_identify(label: &str, why: &str) -> Self {
        FakeTranscriber { identify_error: Some(why.to_string()), ..FakeTranscriber::named(label) }
    }

    /// A fake that reports hearing `code` (e.g. "en") whatever it was asked to write.
    pub fn hearing(label: &str, code: &str) -> Self {
        FakeTranscriber { hears: Some(code.to_string()), ..FakeTranscriber::named(label) }
    }

    /// The calls so far (see [`FakeTranscriber::calls`]).
    pub fn calls(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }

    fn note(&self, call: String) {
        self.calls.lock().unwrap().push(call);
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
        model_no_speech_prob: None,
        avg_logprob: None,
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
        self.note(format!("transcribe {} table={}", opts.language.code(), opts.language_probe));
        let [a, b, c, d] = script(opts.language);
        let segments = vec![
            seg(0, a, 0, 3200, 0.02, 0.94),
            seg(1, b, 3200, 7000, 0.03, 0.71),
            seg(2, c, 7000, 8600, 0.05, 0.41),
            // A near-silent tail that the model "heard" as a stock hallucination phrase.
            seg(3, d, 8600, 11000, 0.88, 0.55),
        ];
        let language_probe = if opts.language_probe { self.probe() } else { None };
        Ok(RawTranscript { engine: self.describe(opts), segments, created_at: Utc::now(), language_probe })
    }

    fn identify_language(&self, _wav_path: &Path, _opts: &TranscribeOpts) -> anyhow::Result<LanguageProbe> {
        self.note("identify".into());
        if let Some(why) = &self.identify_error {
            anyhow::bail!("{why}");
        }
        self.probe().ok_or_else(|| anyhow::anyhow!("fake {} has no scripted language opinion", self.label))
    }

    fn can_identify_language(&self) -> bool {
        self.hears.is_some() || self.identify_error.is_some()
    }
}

impl FakeTranscriber {
    fn probe(&self) -> Option<LanguageProbe> {
        self.hears.as_ref().map(|c| LanguageProbe {
            detected: c.clone(),
            probability: 0.97,
            top: vec![(c.clone(), 0.97), ("xx".to_string(), 0.03)],
            model_id: None,
        })
    }
}
