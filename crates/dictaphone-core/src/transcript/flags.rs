//! Review flagging — the hardening that pulls the eye to exactly the words where a mishearing
//! changes meaning, and to spans the model was unsure about (PLAN §5).
//!
//! Everything here is deterministic and dependency-free (no regex crate): we scan the recognized
//! text and the model's own uncertainty signals. Over-flagging is fine — a flag is an invitation to
//! look, never an automatic edit. Which words count as negations, numbers, dates and stock
//! hallucinations comes from the recording's [`LanguagePack`] (`transcript::lang`).

use crate::transcript::lang::LanguagePack;
use crate::transcript::model::{FlagKind, RawTranscript, ReviewFlag};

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

/// `4.3`, `04.03`, `04.03.2026` — day.month[.year] (the Norwegian way of writing dates).
fn looks_like_dotted_date(c: &str) -> bool {
    let parts: Vec<&str> = c.split('.').collect();
    if !(2..=3).contains(&parts.len()) || parts.iter().any(|p| p.is_empty() || !p.chars().all(|ch| ch.is_ascii_digit())) {
        return false;
    }
    let day: u32 = parts[0].parse().unwrap_or(0);
    let month: u32 = parts[1].parse().unwrap_or(0);
    let year_ok = parts.get(2).map(|y| y.len() == 2 || y.len() == 4).unwrap_or(true);
    (1..=31).contains(&day) && (1..=12).contains(&month) && year_ok
}

fn looks_like_date(w: &str, pack: &LanguagePack) -> bool {
    let c = core(w);
    if pack.is_date_word(&c) {
        return true;
    }
    // hh:mm, dd/mm, mm/dd/yyyy
    if (c.contains(':') || c.contains('/')) && c.chars().any(|ch| ch.is_ascii_digit()) {
        return true;
    }
    if pack.dotted_dates && looks_like_dotted_date(&c) {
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

fn looks_like_number(w: &str, pack: &LanguagePack) -> bool {
    let c = core(w);
    if c.chars().any(|ch| ch.is_ascii_digit()) {
        return true;
    }
    pack.is_number_word(&c)
}

fn is_negation(w: &str, pack: &LanguagePack) -> bool {
    pack.is_negation(&core(w))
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

/// Length of the first phrase in `phrases` whose word cores match the words starting at `i`.
fn phrase_at(cores: &[String], i: usize, phrases: &[&[&str]]) -> Option<usize> {
    phrases.iter().find_map(|p| {
        let n = p.len();
        (n > 0 && i + n <= cores.len() && (0..n).all(|k| cores[i + k] == p[k])).then_some(n)
    })
}

/// Compute all review flags for a raw transcript. `pack` is the recording's language; `glossary`
/// biases proper-noun flagging; `low_conf` is the average-probability threshold below which a
/// segment is flagged for review.
pub fn compute_flags(
    raw: &RawTranscript,
    pack: &LanguagePack,
    glossary: &[String],
    low_conf: f32,
) -> Vec<ReviewFlag> {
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
        let phrase_halluc = pack.is_hallucination_phrase(&snippet);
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
    let cores: Vec<String> = words.iter().map(|w| core(&w.text)).collect();
    let chars: Vec<char> = full.chars().collect();
    let mut i = 0;
    while i < words.len() {
        // Multi-word terms first ("i morgen", "med mindre"); their words are not re-checked alone.
        let phrase = phrase_at(&cores, i, pack.date_phrases)
            .map(|n| (n, FlagKind::Date, "date/time — verify"))
            .or_else(|| {
                phrase_at(&cores, i, pack.negation_phrases)
                    .map(|n| (n, FlagKind::Negation, "negation — a dropped negation reverses meaning"))
            });
        if let Some((n, kind, note)) = phrase {
            let (s, e) = (words[i].start, words[i + n - 1].end);
            flags.push(ReviewFlag {
                kind,
                segment_index: segment_at(&ranges, s),
                char_start: s,
                char_end: e,
                snippet: chars[s..e].iter().collect(),
                note: note.to_string(),
                replacement: None,
            });
            i += n;
            continue;
        }

        let w = &words[i];
        let seg = segment_at(&ranges, w.start);
        let (kind, note) = if looks_like_date(&w.text, pack) {
            (FlagKind::Date, "date/time — verify")
        } else if looks_like_number(&w.text, pack) {
            (FlagKind::Number, "number — verify (e.g. 15 vs 50)")
        } else if is_negation(&w.text, pack) {
            (FlagKind::Negation, "negation — a dropped 'not' reverses meaning")
        } else if glossary.iter().any(|g| g.to_lowercase() == cores[i]) {
            (FlagKind::GlossaryTerm, "glossary term — check spelling/case")
        } else {
            i += 1;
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
        i += 1;
    }

    // --- Repetition loops (classic Whisper artifact) ---
    flags.extend(detect_repetition(&full, &words, &ranges));

    flags
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::*;
    use crate::transcript::lang::{Lang, EN, NN, NO};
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
            model_no_speech_prob: None,
            avg_logprob: None,
        }
    }

    fn raw(segs: Vec<Segment>) -> RawTranscript {
        RawTranscript { engine: EngineInfo::default(), segments: segs, created_at: Utc::now(), language_probe: None }
    }

    fn kinds(fs: &[ReviewFlag]) -> Vec<FlagKind> {
        fs.iter().map(|f| f.kind).collect()
    }

    fn pairs(fs: &[ReviewFlag]) -> Vec<(FlagKind, String)> {
        fs.iter().map(|f| (f.kind, f.snippet.clone())).collect()
    }

    #[test]
    fn flags_numbers_negations_glossary_dates() {
        let r = raw(vec![seg(0, "We use Tokio and need 15 workers by March, not 50.", 0.95, 0.0)]);
        let f = compute_flags(&r, &EN, &["Tokio".to_string()], 0.55);
        let k = kinds(&f);
        assert!(k.contains(&FlagKind::GlossaryTerm), "Tokio should flag");
        assert!(k.contains(&FlagKind::Number), "15/50 should flag");
        assert!(k.contains(&FlagKind::Negation), "'not' should flag");
        assert!(k.contains(&FlagKind::Date), "March should flag");
    }

    /// Review 2026-09-24: numbers from 21 to 99 written as words — one word in Norwegian, hyphenated
    /// in English — never got the Number flag, so a tjuefem/tjueni mishearing went unpointed.
    #[test]
    fn compound_number_words_are_flagged_as_numbers() {
        let numbers = |text: &str, pack| {
            let f = compute_flags(&raw(vec![seg(0, text, 0.95, 0.0)]), pack, &[], 0.55);
            pairs(&f)
                .into_iter()
                .filter(|(k, _)| *k == FlagKind::Number)
                .map(|(_, s)| s.trim_end_matches(|c: char| c.is_ascii_punctuation()).to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(numbers("Vi trenger tjuefem servere, ikke tjueni.", &NO), vec!["tjuefem", "tjueni"]);
        assert_eq!(numbers("Det er tjueen igjen.", &NO), vec!["tjueen"]);
        assert_eq!(numbers("Vi treng femtiåtte serverar.", &NN), vec!["femtiåtte"]);
        assert_eq!(numbers("We need twenty-five servers, not twenty-nine.", &EN), vec!["twenty-five", "twenty-nine"]);
        // …and ordinary words that merely start like a number do not.
        assert!(numbers("Vi trenger totalt seks, tretti prosent treffer, en tiende del.", &NO).iter().all(|w| w == "seks" || w == "tretti"));
        assert!(numbers("A tenant and a well-known one-off.", &EN).is_empty(), "{:?}", numbers("A tenant and a well-known one-off.", &EN));
    }

    #[test]
    fn flags_low_confidence_and_repetition() {
        let r = raw(vec![seg(0, "the the the the plan", 0.30, 0.0)]);
        let f = compute_flags(&r, &EN, &[], 0.55);
        let k = kinds(&f);
        assert!(k.contains(&FlagKind::LowConfidence), "low avg_prob should flag");
        assert!(k.contains(&FlagKind::Repetition), "repeated word should flag");
    }

    #[test]
    fn silence_takes_precedence_over_low_confidence() {
        // High no_speech + a stock hallucination phrase => Silence, not LowConfidence.
        let r = raw(vec![seg(0, "Thank you.", 0.50, 0.9)]);
        let f = compute_flags(&r, &EN, &[], 0.55);
        let k = kinds(&f);
        assert!(k.contains(&FlagKind::Silence));
        assert!(!k.contains(&FlagKind::LowConfidence));
    }

    #[test]
    fn clean_confident_speech_has_no_uncertainty_flags() {
        let r = raw(vec![seg(0, "Let us proceed with the plan today.", 0.96, 0.0)]);
        let f = compute_flags(&r, &EN, &[], 0.55);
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
        let flags = compute_flags(&r, &EN, &["Tokio".to_string()], 0.55);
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

    /// ISOLATION ROW (S1): the English flags for the fake engine's transcript are exactly the list
    /// the tool produced before language packs existed (captured from `dictaphone transcribe` on
    /// the fake engine, 2026-09-23, with the default glossary).
    #[test]
    fn english_flags_for_the_fake_transcript_are_unchanged_by_language_packs() {
        let r = raw(vec![
            seg(0, "We should possibly use Tokio for the async runtime.", 0.94, 0.00),
            seg(1, "I am not sure we need more than 15 workers by March.", 0.71, 0.00),
            seg(2, "the the the the plan", 0.41, 0.00),
            seg(3, "Thank you.", 0.55, 0.00),
        ]);
        let glossary: Vec<String> = [
            "Rust", "Tokio", "Postgres", "PostgreSQL", "SQLite", "Bevy", "Cargo", "clippy", "async",
            "WGSL", "GPU", "whisper.cpp", "Whisper", "Anthropic", "Claude",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let got = pairs(&compute_flags(&r, Lang::En.pack(), &glossary, 0.55));
        let want: Vec<(FlagKind, String)> = vec![
            (FlagKind::LowConfidence, "the the the the plan".into()),
            (FlagKind::GlossaryTerm, "Tokio".into()),
            (FlagKind::GlossaryTerm, "async".into()),
            (FlagKind::Negation, "not".into()),
            (FlagKind::Number, "15".into()),
            (FlagKind::Date, "March.".into()),
            (FlagKind::Repetition, "the ×4".into()),
        ];
        assert_eq!(got, want);
    }

    #[test]
    fn bokmal_numbers_negations_and_dates_flag() {
        let r = raw(vec![seg(
            0,
            "Vi trenger femten servere, ikke femti, og lanseringen er fjerde mars klokka halv ti.",
            0.95,
            0.0,
        )]);
        let p = pairs(&compute_flags(&r, &NO, &[], 0.55));
        assert!(p.contains(&(FlagKind::Number, "femten".into())), "{p:?}");
        assert!(p.contains(&(FlagKind::Number, "femti".into())), "{p:?}");
        assert!(p.contains(&(FlagKind::Negation, "ikke".into())), "{p:?}");
        assert!(p.contains(&(FlagKind::Date, "mars".into())), "{p:?}");
        assert!(p.contains(&(FlagKind::Date, "klokka".into())), "{p:?}");
        assert!(p.contains(&(FlagKind::Number, "ti.".into())), "{p:?}");
    }

    #[test]
    fn bergensk_nynorsk_negations_and_relative_days_flag() {
        // What NN mode writes for a Bergensk speaker: ikkje / inga, and a two-word relative day.
        let r = raw(vec![seg(0, "Eg vil ikkje ha inga endring før måndag, eller i morgon.", 0.95, 0.0)]);
        let p = pairs(&compute_flags(&r, &NN, &[], 0.55));
        assert!(p.contains(&(FlagKind::Negation, "ikkje".into())), "{p:?}");
        assert!(p.contains(&(FlagKind::Negation, "inga".into())), "{p:?}");
        assert!(p.contains(&(FlagKind::Date, "måndag".into())), "{p:?}");
        // The two-word phrase is one flag spanning both words (its full stop is a word character).
        assert_eq!(p.iter().filter(|(k, s)| *k == FlagKind::Date && s == "i morgon.").count(), 1, "{p:?}");
        // The same text judged as English has none of these.
        let en = pairs(&compute_flags(&r, &EN, &[], 0.55));
        assert!(!en.iter().any(|(k, _)| matches!(k, FlagKind::Negation | FlagKind::Date)), "{en:?}");
    }

    #[test]
    fn negation_phrase_and_dotted_date_are_norwegian_only() {
        let r = raw(vec![seg(0, "Det går bra med mindre fristen er 04.03.2026.", 0.95, 0.0)]);
        let p = pairs(&compute_flags(&r, &NO, &[], 0.55));
        assert!(p.contains(&(FlagKind::Negation, "med mindre".into())), "{p:?}");
        assert!(p.contains(&(FlagKind::Date, "04.03.2026.".into())), "{p:?}");
        // "går" alone is a verb ("det går bra") and must not flag as a date.
        assert!(!p.iter().any(|(_, s)| s == "går"), "{p:?}");

        // English keeps "3.5" a number (a version, a decimal), never a date.
        let r = raw(vec![seg(0, "Upgrade to 3.5 next.", 0.95, 0.0)]);
        let p = pairs(&compute_flags(&r, &EN, &[], 0.55));
        assert!(p.contains(&(FlagKind::Number, "3.5".into())), "{p:?}");
        assert!(!p.iter().any(|(k, _)| *k == FlagKind::Date), "{p:?}");
    }

    #[test]
    fn nicolai_winther_over_quiet_audio_is_silence_in_norwegian() {
        let r = raw(vec![seg(0, "Teksting av Nicolai Winther", 0.62, 0.45)]);
        let no = compute_flags(&r, &NO, &[], 0.55);
        let s = no.iter().find(|f| f.kind == FlagKind::Silence).expect("silence flag in `no`");
        assert!(s.note.contains("stock hallucination phrase"), "{}", s.note);
        // The same text judged as English is not a known phrase, and 0.45 is below the plain
        // no-speech bar, so it is not flagged as silence there.
        let en = compute_flags(&r, &EN, &[], 0.55);
        assert!(!en.iter().any(|f| f.kind == FlagKind::Silence));
    }

    #[test]
    fn phrase_offsets_slice_back_to_the_snippet() {
        let r = raw(vec![seg(0, "Vi tar det i morgen, med mindre noe skjer.", 0.95, 0.0)]);
        let full: Vec<char> = r.text().chars().collect();
        for f in compute_flags(&r, &NO, &[], 0.55) {
            if f.segment_index.is_some() && f.char_end > f.char_start && f.kind != FlagKind::Repetition {
                let sliced: String = full[f.char_start..f.char_end].iter().collect();
                assert_eq!(sliced, f.snippet, "{:?}", f.kind);
            }
        }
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

// --------------------------------------------------------------------------------------------
// Wrong language (S5)
// --------------------------------------------------------------------------------------------

/// Languages whose detection counts as "Norwegian" for the toggle check: whisper's language
/// detector often labels Norwegian dialect speech as Danish or Swedish.
const SCANDINAVIAN: [&str; 4] = ["no", "nn", "da", "sv"];

/// The language the audio sounded like when it clearly disagrees with the recording's: English
/// heard on a NO/NN recording, or Scandinavian heard on an EN recording — with more than half the
/// probability and more than the recording's own family. Returns the suggested language and the
/// probability behind it.
pub fn heard_other_language(
    lang: crate::transcript::lang::Lang,
    probe: &crate::transcript::model::LanguageProbe,
) -> Option<(crate::transcript::lang::Lang, f32)> {
    use crate::transcript::lang::Lang;
    let p = |codes: &[&str]| probe.top.iter().filter(|(c, _)| codes.contains(&c.as_str())).map(|(_, v)| *v).sum::<f32>();
    let english = p(&["en"]);
    let scandinavian = p(&SCANDINAVIAN);
    match lang {
        Lang::En if scandinavian > 0.5 && scandinavian > english => Some((Lang::No, scandinavian)),
        Lang::No | Lang::Nn if english > 0.5 && english > scandinavian => Some((Lang::En, english)),
        _ => None,
    }
}

/// A review flag for a transcript whose audio sounds like another language than its own, judged by
/// the model that serves English (S5b; NB-Whisper cannot recognise English). Only resident engines
/// can identify a language, so with per-run engines this never fires.
pub fn wrong_language_flag(
    lang: crate::transcript::lang::Lang,
    probe: Option<&crate::transcript::model::LanguageProbe>,
) -> Option<ReviewFlag> {
    let probe = probe?;
    let (heard, p) = heard_other_language(lang, probe)?;
    Some(ReviewFlag {
        kind: FlagKind::WrongLanguage,
        segment_index: None,
        char_start: 0,
        char_end: 0,
        snippet: String::new(),
        note: format!(
            "this sounds like {} ({:.0} %{}) but was transcribed as {} — the text may be a translation; re-transcribe as {}?",
            heard.label(),
            p * 100.0,
            probe.model_id.as_deref().map(|m| format!(", heard by {m}")).unwrap_or_default(),
            lang.label(),
            heard.label()
        ),
        replacement: Some(heard.code().to_string()),
    })
}

#[cfg(test)]
mod wrong_language_tests {
    use super::*;
    use crate::transcript::lang::Lang;
    use crate::transcript::model::LanguageProbe;

    fn probe(top: &[(&str, f32)]) -> LanguageProbe {
        LanguageProbe {
            detected: top[0].0.to_string(),
            probability: top[0].1,
            top: top.iter().map(|(c, p)| (c.to_string(), *p)).collect(),
            model_id: None,
        }
    }

    /// The note names whose ear it was, so the owner can weigh it (S5b: the model serving English).
    #[test]
    fn the_note_names_the_model_that_heard_it() {
        let p = LanguageProbe { model_id: Some("large-v3".into()), ..probe(&[("en", 0.98), ("no", 0.01)]) };
        let f = wrong_language_flag(Lang::No, Some(&p)).expect("flagged");
        assert!(f.note.contains("English (98 %, heard by large-v3)"), "{}", f.note);
    }

    #[test]
    fn english_heard_on_a_norwegian_recording_is_flagged() {
        // The real case (server fixture): told to write Norwegian, the model heard English at 0.98.
        let f = wrong_language_flag(Lang::No, Some(&probe(&[("en", 0.98), ("es", 0.004)]))).expect("flag");
        assert_eq!(f.kind, FlagKind::WrongLanguage);
        assert_eq!(f.replacement.as_deref(), Some("en"));
        assert!(f.note.contains("English (98 %)") && f.note.contains("Norsk (bokmål)"), "{}", f.note);
        assert!(wrong_language_flag(Lang::Nn, Some(&probe(&[("en", 0.9)]))).is_some());
    }

    #[test]
    fn scandinavian_heard_on_an_english_recording_is_flagged_as_norwegian() {
        // Dialect speech is often detected as Danish or Swedish; together they are "Norwegian" here.
        let f = wrong_language_flag(Lang::En, Some(&probe(&[("da", 0.40), ("no", 0.25), ("en", 0.2)]))).expect("flag");
        assert_eq!(f.replacement.as_deref(), Some("no"));
    }

    #[test]
    fn a_matching_or_unsure_detection_raises_nothing() {
        assert!(wrong_language_flag(Lang::No, Some(&probe(&[("da", 0.7), ("no", 0.2)]))).is_none(), "Danish-sounding Norwegian is fine");
        assert!(wrong_language_flag(Lang::En, Some(&probe(&[("en", 0.95)]))).is_none());
        assert!(wrong_language_flag(Lang::No, Some(&probe(&[("en", 0.45), ("sv", 0.30), ("no", 0.20)]))).is_none(), "not over half");
        assert!(wrong_language_flag(Lang::No, None).is_none(), "per-run engines report no probe");
    }
}
