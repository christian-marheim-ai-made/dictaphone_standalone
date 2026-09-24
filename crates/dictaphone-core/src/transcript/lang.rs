//! Dictation languages and their word lists (PLAN-NORWEGIAN-INTEGRATION §4.1, S1).
//!
//! A [`Lang`] is chosen per recording and never auto-detected for recognition (PLAN D19: a quiet
//! clip must not flip languages). Everything language-specific the pipeline needs — the recognizer's
//! initial-prompt sentence, the negation / number / date words the review flags look for, the stock
//! phrases Whisper hallucinates over silence, and the think-aloud marker phrases — lives in that
//! language's [`LanguagePack`], so adding a language is one pack, not edits across five modules.
//!
//! The English pack holds exactly the lists the tool shipped with before packs existed, so English
//! behaviour does not move. Isolation rows pin it: `flags::english_flags_for_the_fake_transcript_*`
//! (the review flags) and `params::english_display_*` / `params::english_cli_args_*` (the decode).
//!
//! Norwegian: `no` writes Bokmål, `nn` writes Nynorsk — both from the same speech, which is what
//! the owner needs ("i write bokmål but speak more like nynorsk"; dialect: Bergensk). The Norwegian
//! word lists therefore carry Bokmål, Nynorsk AND common spoken/dialect spellings (`ikkje`, `itj`,
//! `inga`, `utan`, `måndag` …): Nynorsk output writes them, and dialect forms can leak into Bokmål
//! output. Over-flagging is fine — a flag is an invitation to look, never an edit.

use serde::{Deserialize, Serialize};

/// A dictation language. Serialized as its Whisper language code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Lang {
    /// English.
    #[default]
    En,
    /// Norwegian, written as Bokmål (Whisper code `no`).
    No,
    /// Norwegian, written as Nynorsk (Whisper code `nn`).
    Nn,
}

impl Lang {
    pub const ALL: [Lang; 3] = [Lang::En, Lang::No, Lang::Nn];

    /// The Whisper language code passed to the recognizer (`-l` / `language=`).
    pub fn code(self) -> &'static str {
        match self {
            Lang::En => "en",
            Lang::No => "no",
            Lang::Nn => "nn",
        }
    }

    /// A human label for UIs.
    pub fn label(self) -> &'static str {
        match self {
            Lang::En => "English",
            Lang::No => "Norsk (bokmål)",
            Lang::Nn => "Nynorsk",
        }
    }

    /// Parse a language name or code, case-insensitively. Accepts the Whisper codes plus the ISO
    /// Bokmål/Nynorsk codes and plain names (`nb`, `nob`, `bokmål`, `nno`, `nynorsk`, `english`).
    pub fn parse(s: &str) -> Option<Lang> {
        match s.trim().to_lowercase().as_str() {
            "en" | "eng" | "english" => Some(Lang::En),
            "no" | "nb" | "nob" | "norwegian" | "norsk" | "bokmål" | "bokmal" => Some(Lang::No),
            "nn" | "nno" | "nynorsk" => Some(Lang::Nn),
            _ => None,
        }
    }

    /// This language's word lists and prompt.
    pub fn pack(self) -> &'static LanguagePack {
        match self {
            Lang::En => &EN,
            Lang::No => &NO,
            Lang::Nn => &NN,
        }
    }
}

impl std::fmt::Display for Lang {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}

/// Everything language-specific the pipeline needs. All matching is done on word *cores*
/// (lower-cased, surrounding punctuation stripped — see `transcript::flags`).
#[derive(Debug)]
pub struct LanguagePack {
    pub lang: Lang,
    /// Single words that negate ("not", "ikke", "ikkje").
    pub negations: &'static [&'static str],
    /// Word endings that negate ("n't").
    pub negation_suffixes: &'static [&'static str],
    /// Multi-word negations ("med mindre" = unless).
    pub negation_phrases: &'static [&'static [&'static str]],
    /// Spelled-out numbers ("fifteen", "femten"). Digits are always numbers in every language.
    pub number_words: &'static [&'static str],
    /// Month and weekday names and single-word relative days.
    pub date_words: &'static [&'static str],
    /// Multi-word relative days ("i morgen", "i går").
    pub date_phrases: &'static [&'static [&'static str]],
    /// Whether `4.3.` / `04.03.2026` style dotted dates are dates here (Norwegian) rather than
    /// decimals (English keeps them as numbers).
    pub dotted_dates: bool,
    /// Whole-segment phrases Whisper is known to produce over silence in this language.
    pub hallucination_phrases: &'static [&'static str],
    /// Default think-aloud marker phrases for this language (seeded into the voice memory).
    pub default_markers: &'static [&'static str],
    /// The recognizer's initial-prompt sentence; `{vocabulary}` is replaced by the glossary.
    /// Whisper mimics the prompt's style, so it is a well-punctuated sentence in the target
    /// language and orthography, never a bare list.
    pub prompt_template: &'static str,
}

impl LanguagePack {
    /// The initial prompt for this language, or `None` when there is no vocabulary to bias
    /// (no prompt is sent then — unchanged from the pre-pack behaviour).
    pub fn prompt(&self, glossary: &[String]) -> Option<String> {
        if glossary.is_empty() {
            return None;
        }
        Some(self.prompt_template.replace("{vocabulary}", &glossary.join(", ")))
    }

    /// Is this word core a negation (word list or suffix)?
    pub fn is_negation(&self, core: &str) -> bool {
        self.negations.contains(&core) || self.negation_suffixes.iter().any(|s| core.ends_with(s))
    }

    pub fn is_number_word(&self, core: &str) -> bool {
        if self.number_words.contains(&core) {
            return true;
        }
        // English writes 21–99 hyphenated: every part a number word ("twenty-five").
        if core.contains('-') {
            return core.split('-').all(|p| self.number_words.contains(&p));
        }
        // Norwegian writes them as one word: a tens word, then a unit ("tjuefem", "femtiåtte",
        // "tjueen"). Review 2026-09-24: no number from 21 to 99 was ever flagged.
        const TENS_ENDINGS: [&str; 4] = ["ti", "tjue", "tyve", "tredve"];
        const ARTICLE_LIKE_UNITS: [&str; 3] = ["en", "ein", "ei"];
        self.number_words.iter().any(|tens| {
            tens.len() > 2
                && TENS_ENDINGS.iter().any(|e| tens.ends_with(e))
                && core.len() > tens.len()
                && core.starts_with(tens)
                && {
                    let unit = &core[tens.len()..];
                    self.number_words.contains(&unit) || ARTICLE_LIKE_UNITS.contains(&unit)
                }
        })
    }

    pub fn is_date_word(&self, core: &str) -> bool {
        self.date_words.contains(&core)
    }

    /// Does this whole segment text match a stock silence hallucination for this language?
    /// Compared case-insensitively with trailing `. ! ?` ignored on both sides.
    pub fn is_hallucination_phrase(&self, text: &str) -> bool {
        let t = text.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
        self.hallucination_phrases
            .iter()
            .any(|p| p.trim_end_matches(['.', '!', '?']).to_lowercase() == t)
    }
}

// --------------------------------------------------------------------------------------------
// English — the lists the tool shipped with (unchanged).
// --------------------------------------------------------------------------------------------

const EN_NEGATIONS: &[&str] = &[
    "no", "not", "never", "none", "nobody", "nothing", "nowhere", "neither", "nor", "cannot",
    "without", "unless",
];

const EN_MONTHS_AND_DAYS: &[&str] = &[
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "today", "tomorrow", "yesterday",
];

const EN_NUMBER_WORDS: &[&str] = &[
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "billion",
];

/// Phrases Whisper is well known to hallucinate over silence/noise (from its training on captioned
/// media). Only flagged when the underlying audio is also quiet, so a spoken "thank you" is not.
const EN_HALLUCINATIONS: &[&str] = &[
    "thank you", "thank you.", "thanks for watching", "thanks for watching!",
    "thank you for watching", "please subscribe", "like and subscribe", "you", "bye",
    "see you next time", "subtitles by the amara.org community",
];

pub static EN: LanguagePack = LanguagePack {
    lang: Lang::En,
    negations: EN_NEGATIONS,
    negation_suffixes: &["n't"],
    negation_phrases: &[],
    number_words: EN_NUMBER_WORDS,
    date_words: EN_MONTHS_AND_DAYS,
    date_phrases: &[],
    dotted_dates: false,
    hallucination_phrases: EN_HALLUCINATIONS,
    default_markers: &[
        "so what i want you to do",
        "here's what i want",
        "the actual point is",
        "my request is",
    ],
    prompt_template: "This is a clearly punctuated, properly capitalized dictation. Vocabulary: {vocabulary}.",
};

// --------------------------------------------------------------------------------------------
// Norwegian — shared by Bokmål (`no`) and Nynorsk (`nn`).
// --------------------------------------------------------------------------------------------

/// Bokmål + Nynorsk + common spoken forms. `ikkje` is Nynorsk and western/Bergensk speech; `itj`
/// Trøndersk. Left out on purpose: `ei` (also the feminine article), `en`/`ein`/`eit` (articles).
const NO_NEGATIONS: &[&str] = &[
    "ikke", "ikkje", "itj", "aldri", "ingen", "inga", "ingenting", "inkje", "intet", "verken",
    "hverken", "korkje", "uten", "utan", "nei", "ingensteds", "ingenstad",
];

/// Spelled-out numbers. `ett` / `eitt` / `én` / `éin` are the numeral (the articles `et` / `eit` /
/// `en` / `ein` are left out); `fire`, `to`, `tre`, `null` also have other meanings — acceptable
/// over-flagging next to what a `femten`/`femti` mishearing costs.
const NO_NUMBER_WORDS: &[&str] = &[
    "null", "ett", "eitt", "én", "éin", "éi", "to", "tre", "fire", "fem", "seks", "sju", "syv",
    "åtte", "ni", "ti", "elleve", "tolv", "tretten", "fjorten", "femten", "seksten", "sytten",
    "atten", "nitten", "tjue", "tyve", "tretti", "tredve", "førti", "femti", "seksti", "sytti",
    "åtti", "nitti", "hundre", "tusen", "million", "millioner", "milliard", "milliarder",
    "halvannen", "halvanna",
];

/// Months, weekdays (Bokmål + Nynorsk), single-word relative days and clock words.
const NO_DATE_WORDS: &[&str] = &[
    "januar", "februar", "mars", "april", "mai", "juni", "juli", "august", "september", "oktober",
    "november", "desember", "jan", "feb", "apr", "jun", "jul", "aug", "sep", "sept", "okt", "nov",
    "des", "mandag", "tirsdag", "onsdag", "torsdag", "fredag", "lørdag", "søndag", "måndag",
    "tysdag", "laurdag", "sundag", "idag", "imorgen", "imorgon", "igår", "ikveld", "overmorgen",
    "overmorgon", "forgårs", "klokka", "klokken", "kl",
];

const NO_DATE_PHRASES: &[&[&str]] = &[
    &["i", "dag"],
    &["i", "morgen"],
    &["i", "morgon"],
    &["i", "går"],
    &["i", "kveld"],
    &["i", "natt"],
    &["i", "fjor"],
    &["i", "overmorgen"],
    &["i", "overmorgon"],
    &["i", "forgårs"],
];

const NO_NEGATION_PHRASES: &[&[&str]] = &[&["med", "mindre"]];

/// Norwegian silence hallucinations. VERIFIED (reported for Whisper on empty audio, 2026-09-23
/// search): "Teksting av Nicolai Winther". RECALL — the common subtitle-credit / sign-off family,
/// kept because the check only fires over quiet audio: the rest of this list.
const NO_HALLUCINATIONS: &[&str] = &[
    "teksting av nicolai winther",
    "tekstet av nicolai winther",
    "undertekster av amara.org-fellesskapet",
    "takk for at du så på",
    "takk for at dere så på",
    "takk for at du såg på",
    "takk for meg",
    "takk",
    "ha det",
    "ha det bra",
];

pub static NO: LanguagePack = LanguagePack {
    lang: Lang::No,
    negations: NO_NEGATIONS,
    negation_suffixes: &[],
    negation_phrases: NO_NEGATION_PHRASES,
    number_words: NO_NUMBER_WORDS,
    date_words: NO_DATE_WORDS,
    date_phrases: NO_DATE_PHRASES,
    dotted_dates: true,
    hallucination_phrases: NO_HALLUCINATIONS,
    default_markers: &[
        "så det jeg vil at du skal gjøre",
        "det jeg vil at du skal gjøre",
        "det jeg egentlig vil",
        "det jeg vil ha er",
        "poenget er",
    ],
    prompt_template: "Dette er en diktering på norsk bokmål, med tydelig tegnsetting og riktig bruk av store bokstaver. Ordliste: {vocabulary}.",
};

pub static NN: LanguagePack = LanguagePack {
    lang: Lang::Nn,
    negations: NO_NEGATIONS,
    negation_suffixes: &[],
    negation_phrases: NO_NEGATION_PHRASES,
    number_words: NO_NUMBER_WORDS,
    date_words: NO_DATE_WORDS,
    date_phrases: NO_DATE_PHRASES,
    dotted_dates: true,
    hallucination_phrases: NO_HALLUCINATIONS,
    default_markers: &[
        "så det eg vil at du skal gjere",
        "det eg vil at du skal gjere",
        "det eg eigentleg vil",
        "det eg vil ha er",
        "poenget er",
    ],
    prompt_template: "Dette er ei diktering på nynorsk, med tydeleg teiknsetjing og rett bruk av store bokstavar. Ordliste: {vocabulary}.",
};

/// Every pack's default markers, de-duplicated, in pack order (English first). This is what a fresh
/// voice memory is seeded with; markers are language-agnostic phrases, so one merged list serves
/// all languages (an English marker simply never matches Norwegian text).
pub fn all_default_markers() -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for lang in Lang::ALL {
        for m in lang.pack().default_markers {
            if !out.iter().any(|x| x.eq_ignore_ascii_case(m)) {
                out.push(m.to_string());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_round_trip_and_serialize_lowercase() {
        for l in Lang::ALL {
            assert_eq!(Lang::parse(l.code()), Some(l));
            assert_eq!(serde_json::to_string(&l).unwrap(), format!("\"{}\"", l.code()));
            let back: Lang = serde_json::from_str(&format!("\"{}\"", l.code())).unwrap();
            assert_eq!(back, l);
        }
        assert_eq!(Lang::parse("NB"), Some(Lang::No));
        assert_eq!(Lang::parse("Nynorsk"), Some(Lang::Nn));
        assert_eq!(Lang::parse("bokmål"), Some(Lang::No));
        assert_eq!(Lang::parse("klingon"), None);
        assert_eq!(Lang::default(), Lang::En);
    }

    #[test]
    fn english_prompt_is_the_pre_pack_sentence() {
        // Isolation row: the English prompt must be byte-identical to what the CLI adapter sent
        // before language packs existed.
        let p = EN.prompt(&["Tokio".to_string(), "Bevy".to_string()]).unwrap();
        assert_eq!(p, "This is a clearly punctuated, properly capitalized dictation. Vocabulary: Tokio, Bevy.");
        assert_eq!(EN.prompt(&[]), None, "no vocabulary, no prompt");
    }

    #[test]
    fn norwegian_prompts_are_in_the_target_orthography() {
        let g = vec!["Tokio".to_string()];
        let bm = NO.prompt(&g).unwrap();
        assert!(bm.contains("norsk bokmål") && bm.contains("tegnsetting") && bm.ends_with("Ordliste: Tokio."));
        let nn = NN.prompt(&g).unwrap();
        assert!(nn.contains("nynorsk") && nn.contains("teiknsetjing") && nn.ends_with("Ordliste: Tokio."));
    }

    #[test]
    fn bergensk_and_nynorsk_negations_are_first_class() {
        for w in ["ikke", "ikkje", "aldri", "inga", "utan", "korkje"] {
            assert!(NO.is_negation(w) && NN.is_negation(w), "{w}");
        }
        assert!(!NO.is_negation("ei"), "`ei` is also the feminine article");
        assert!(EN.is_negation("don't") && !NO.is_negation("don't"));
    }

    #[test]
    fn nicolai_winther_is_a_norwegian_hallucination_not_an_english_one() {
        assert!(NO.is_hallucination_phrase("Teksting av Nicolai Winther."));
        assert!(NN.is_hallucination_phrase("teksting av nicolai winther"));
        assert!(!EN.is_hallucination_phrase("Teksting av Nicolai Winther"));
        assert!(EN.is_hallucination_phrase("Thank you."));
    }

    #[test]
    fn default_markers_merge_all_languages_without_duplicates() {
        let all = all_default_markers();
        assert!(all.contains(&"so what i want you to do".to_string()));
        assert!(all.contains(&"så det jeg vil at du skal gjøre".to_string()));
        assert!(all.contains(&"så det eg vil at du skal gjere".to_string()));
        assert_eq!(all.iter().filter(|m| m.as_str() == "poenget er").count(), 1);
    }
}
