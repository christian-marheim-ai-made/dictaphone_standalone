//! Review flagging — the hardening that pulls the eye to exactly the words where a mishearing
//! changes meaning, and to spans the model was unsure about (PLAN §5).
//!
//! Everything here is deterministic and dependency-free (no regex crate): we scan the recognized
//! text and the model's own uncertainty signals. Over-flagging is fine — a flag is an invitation to
//! look, never an automatic edit.

use crate::transcript::model::{FlagKind, RawTranscript, ReviewFlag};

const NEGATIONS: &[&str] = &[
    "no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor", "cannot",
    "without", "unless",
];

const MONTHS: &[&str] = &[
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec",
];

const WEEKDAYS: &[&str] = &[
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "today",
    "tomorrow", "yesterday",
];

const NUMBER_WORDS: &[&str] = &[
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "billion",
];

/// Phrases Whisper is well known to hallucinate over silence/noise (from its training on captioned
/// media). Matched case-insensitively against a whole segment; only flagged when the underlying
/// audio is also quiet, so a genuinely spoken "thank you" is not flagged.
const HALLUCINATION_PHRASES: &[&str] = &[
    "thank you", "thank you.", "thanks for watching", "thanks for watching!",
    "thank you for watching", "please subscribe", "like and subscribe", "you", "bye",
    "see you next time", "subtitles by the amara.org community",
];

fn is_common_hallucination(text: &str) -> bool {
    let t = text.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
    HALLUCINATION_PHRASES
        .iter()
        .any(|p| p.trim_end_matches(['.', '!', '?']) == t)
}

/// A whitespace-delimited word with its character offsets in the full text.
struct Word {
    start: usize,
    end: usize,
    text: String,
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '\'' | '.' | '+' | '/' | ':' | '-')
}

/// Tokenize into words carrying character offsets (Unicode scalar counts, ~matching JS indices for
/// BMP text).
fn tokenize(full: &str) -> Vec<Word> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut start = 0usize;
    for (ci, c) in full.chars().enumerate() {
        if is_word_char(c) {
            if cur.is_empty() {
                start = ci;
            }
            cur.push(c);
        } else if !cur.is_empty() {
            words.push(Word { start, end: ci, text: std::mem::take(&mut cur) });
        }
    }
    if !cur.is_empty() {
        let end = full.chars().count();
        words.push(Word { start, end, text: cur });
    }
    words
}

/// Trim surrounding punctuation for matching, keeping inner marks (so "don't", "whisper.cpp",
/// "PostgreSQL" survive).
fn core(word: &str) -> String {
    word.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')'))
        .to_lowercase()
}

fn looks_like_date(w: &str) -> bool {
    let c = core(w);
    if MONTHS.contains(&c.as_str()) || WEEKDAYS.contains(&c.as_str()) {
        return true;
    }
    // hh:mm, dd/mm, mm/dd/yyyy
    if (c.contains(':') || c.contains('/')) && c.chars().any(|ch| ch.is_ascii_digit()) {
        return true;
    }
    // bare 4-digit year
    if c.len() == 4 && c.chars().all(|ch| ch.is_ascii_digit()) {
        if let Ok(y) = c.parse::<i32>() {
            return (1900..=2100).contains(&y);
        }
    }
    false
}

fn looks_like_number(w: &str) -> bool {
    let c = core(w);
    if c.chars().any(|ch| ch.is_ascii_digit()) {
        return true;
    }
    NUMBER_WORDS.contains(&c.as_str())
}

fn is_negation(w: &str) -> bool {
    let c = core(w);
    NEGATIONS.contains(&c.as_str()) || c.ends_with("n't")
}

/// Build the full text plus each segment's [start,end) char range within it, using the same joining
/// rule as [`RawTranscript::text`].
fn full_text_with_ranges(raw: &RawTranscript) -> (String, Vec<(usize, usize, usize)>) {
    let mut out = String::new();
    let mut ranges = Vec::new();
    let mut char_len = 0usize;
    for seg in &raw.segments {
        let t = seg.text.trim();
        if t.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
            char_len += 1;
        }
        let start = char_len;
        out.push_str(t);
        char_len += t.chars().count();
        ranges.push((seg.index, start, char_len));
    }
    (out, ranges)
}

fn segment_at(ranges: &[(usize, usize, usize)], pos: usize) -> Option<usize> {
    ranges.iter().find(|(_, s, e)| pos >= *s && pos < *e).map(|(idx, _, _)| *idx)
}

/// Compute all review flags for a raw transcript. `glossary` biases proper-noun flagging;
/// `low_conf` is the average-probability threshold below which a segment is flagged for review.
pub fn compute_flags(raw: &RawTranscript, glossary: &[String], low_conf: f32) -> Vec<ReviewFlag> {
    let (full, ranges) = full_text_with_ranges(raw);
    let mut flags = Vec::new();

    // --- Segment-level uncertainty signals ---
    for seg in &raw.segments {
        let range = ranges.iter().find(|(idx, _, _)| *idx == seg.index).copied();
        let (start, end) = match range {
            Some((_, s, e)) => (s, e),
            None => continue,
        };
        let snippet = seg.text.trim().to_string();
        // Likely non-speech: high non-speech signal, or a stock hallucination phrase over quiet
        // audio. These are the classic "text that was never spoken" cases (PLAN §5).
        let phrase_halluc = is_common_hallucination(&snippet);
        if seg.no_speech_prob >= 0.60 || (phrase_halluc && seg.no_speech_prob >= 0.40) {
            let why = if phrase_halluc {
                format!(
                    "stock hallucination phrase over quiet audio (no_speech={:.2})",
                    seg.no_speech_prob
                )
            } else {
                format!("possible non-speech (no_speech={:.2})", seg.no_speech_prob)
            };
            flags.push(ReviewFlag {
                kind: FlagKind::Silence,
                segment_index: Some(seg.index),
                char_start: start,
                char_end: end,
                snippet: snippet.clone(),
                note: why,
                replacement: None,
            });
        } else if seg.avg_prob < low_conf {
            flags.push(ReviewFlag {
                kind: FlagKind::LowConfidence,
                segment_index: Some(seg.index),
                char_start: start,
                char_end: end,
                snippet,
                note: format!("low confidence (avg_prob={:.2})", seg.avg_prob),
                replacement: None,
            });
        }
    }

    // --- Word-level high-impact terms ---
    let words = tokenize(&full);
    for w in &words {
        let seg = segment_at(&ranges, w.start);
        let (kind, note) = if looks_like_date(&w.text) {
            (FlagKind::Date, "date/time — verify")
        } else if looks_like_number(&w.text) {
            (FlagKind::Number, "number — verify (e.g. 15 vs 50)")
        } else if is_negation(&w.text) {
            (FlagKind::Negation, "negation — a dropped 'not' reverses meaning")
        } else if glossary.iter().any(|g| g.to_lowercase() == core(&w.text)) {
            (FlagKind::GlossaryTerm, "glossary term — check spelling/case")
        } else {
            continue;
        };
        flags.push(ReviewFlag {
            kind,
            segment_index: seg,
            char_start: w.start,
            char_end: w.end,
            snippet: w.text.clone(),
            note: note.to_string(),
            replacement: None,
        });
    }

    // --- Repetition loops (classic Whisper artifact) ---
    flags.extend(detect_repetition(&full, &words, &ranges));

    flags
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use crate::transcript::model::{EngineInfo, RawTranscript, Segment};
    use chrono::Utc;

    fn seg(index: usize, text: &str, avg_prob: f32, no_speech: f32) -> Segment {
        Segment {
            index,
            text: format!(" {}", text.trim()),
            t0_ms: 0,
            t1_ms: 1000,
            no_speech_prob: no_speech,
            avg_prob,
            tokens: vec![],
        }
    }

    fn raw(segs: Vec<Segment>) -> RawTranscript {
        RawTranscript { engine: EngineInfo::default(), segments: segs, created_at: Utc::now() }
    }

    fn kinds(fs: &[ReviewFlag]) -> Vec<FlagKind> {
        fs.iter().map(|f| f.kind).collect()
    }

    #[test]
    fn flags_numbers_negations_glossary_dates() {
        let r = raw(vec![seg(0, "We use Tokio and need 15 workers by March, not 50.", 0.95, 0.0)]);
        let f = compute_flags(&r, &["Tokio".to_string()], 0.55);
        let k = kinds(&f);
        assert!(k.contains(&FlagKind::GlossaryTerm), "Tokio should flag");
        assert!(k.contains(&FlagKind::Number), "15/50 should flag");
        assert!(k.contains(&FlagKind::Negation), "'not' should flag");
        assert!(k.contains(&FlagKind::Date), "March should flag");
    }

    #[test]
    fn flags_low_confidence_and_repetition() {
        let r = raw(vec![seg(0, "the the the the plan", 0.30, 0.0)]);
        let f = compute_flags(&r, &[], 0.55);
        let k = kinds(&f);
        assert!(k.contains(&FlagKind::LowConfidence), "low avg_prob should flag");
        assert!(k.contains(&FlagKind::Repetition), "repeated word should flag");
    }

    #[test]
    fn silence_takes_precedence_over_low_confidence() {
        // High no_speech + a stock hallucination phrase => Silence, not LowConfidence.
        let r = raw(vec![seg(0, "Thank you.", 0.50, 0.9)]);
        let f = compute_flags(&r, &[], 0.55);
        let k = kinds(&f);
        assert!(k.contains(&FlagKind::Silence));
        assert!(!k.contains(&FlagKind::LowConfidence));
    }

    #[test]
    fn clean_confident_speech_has_no_uncertainty_flags() {
        let r = raw(vec![seg(0, "Let us proceed with the plan today.", 0.96, 0.0)]);
        let f = compute_flags(&r, &[], 0.55);
        let k = kinds(&f);
        assert!(!k.contains(&FlagKind::LowConfidence));
        assert!(!k.contains(&FlagKind::Silence));
        // "today" is a date-ish token — acceptable to flag; just assert no false negation/number.
        assert!(!k.contains(&FlagKind::Negation));
        assert!(!k.contains(&FlagKind::Number));
    }

    #[test]
    fn word_flag_offsets_slice_back_to_the_snippet() {
        // Each word flag's char offsets must index RawTranscript::text() exactly (a future UI relies
        // on this to highlight the right span, so the tokenizer + full-text reconstruction must agree).
        let r = raw(vec![
            seg(0, "We use Tokio here.", 0.95, 0.0),
            seg(1, "Not 15 workers.", 0.95, 0.0),
        ]);
        let full: Vec<char> = r.text().chars().collect();
        let flags = compute_flags(&r, &["Tokio".to_string()], 0.55);
        let word_kinds =
            [FlagKind::Number, FlagKind::Date, FlagKind::Negation, FlagKind::GlossaryTerm];
        let mut checked = 0;
        for f in &flags {
            if word_kinds.contains(&f.kind) {
                let sliced: String = full[f.char_start..f.char_end].iter().collect();
                assert_eq!(sliced, f.snippet, "offset must slice back to snippet for {:?}", f.kind);
                checked += 1;
            }
        }
        assert!(checked >= 3, "expected Tokio/Not/15 word flags, got {checked}");
    }
}

/// Detect immediate repeated unigrams (≥4×) and bigrams (≥3×) — the shape of a decoder loop.
fn detect_repetition(
    _full: &str,
    words: &[Word],
    ranges: &[(usize, usize, usize)],
) -> Vec<ReviewFlag> {
    let mut flags = Vec::new();
    let lower: Vec<String> = words.iter().map(|w| core(&w.text)).collect();
    let n = words.len();

    // Unigram runs.
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && !lower[i].is_empty() && lower[j] == lower[i] {
            j += 1;
        }
        let run = j - i;
        if run >= 4 && lower[i].chars().any(|c| c.is_alphanumeric()) {
            flags.push(ReviewFlag {
                kind: FlagKind::Repetition,
                segment_index: segment_at(ranges, words[i].start),
                char_start: words[i].start,
                char_end: words[j - 1].end,
                snippet: format!("{} ×{}", words[i].text, run),
                note: "repeated word — possible recognition loop".to_string(),
                replacement: None,
            });
            i = j;
            continue;
        }
        i += 1;
    }

    // Bigram runs.
    let mut i = 0;
    while i + 1 < n {
        let pair = (&lower[i], &lower[i + 1]);
        let mut reps = 1;
        let mut k = i + 2;
        while k + 1 < n && (&lower[k], &lower[k + 1]) == pair {
            reps += 1;
            k += 2;
        }
        if reps >= 3 {
            flags.push(ReviewFlag {
                kind: FlagKind::Repetition,
                segment_index: segment_at(ranges, words[i].start),
                char_start: words[i].start,
                char_end: words[k.min(n) - 1].end,
                snippet: format!("{} {} ×{}", words[i].text, words[i + 1].text, reps),
                note: "repeated phrase — possible recognition loop".to_string(),
                replacement: None,
            });
            i = k;
            continue;
        }
        i += 1;
    }

    flags
}
