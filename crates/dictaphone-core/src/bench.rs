//! Accuracy benchmark harness (Arc B; extended for the model bake-off in S0).
//!
//! WER alone isn't enough for dictation — mishearing `Tokio` as `Tokyo`, dropping `not`/`ikke`, or
//! turning `15` into `50` matters far more than a missed article. So `dictaphone bench <dir>`
//! reports word error rate **plus** class-specific error rates (numbers, negations, glossary terms)
//! and a hallucination-on-silence check — per model, so models can be compared on the same clips:
//!
//! ```text
//! dictaphone bench <dir> [--lang en|no|nn] [--model <ggml-file>]...
//! ```
//!
//! Scoring is fair across models (SI-10): reference and hypothesis go through the SAME
//! [`normalize`] — lower-cased word cores, hyphenated compounds split, and spelled-out numbers turned
//! into digits in English and Norwegian ("fifteen", "femten", "tjuefem", "tre hundre og femti") — so
//! a model that writes "15" is not penalized against a reference that says "femten".
//!
//! Corpus format: a directory of `<name>.wav` clips, each with a `<name>.txt` reference transcript
//! (an empty `.txt` marks a silence/no-speech clip — its hypothesis should be empty). For `--lang nn`
//! a `<name>.nn.txt` Nynorsk reference is preferred when present, so ONE recording session scores
//! against both written forms.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::audio::capture::Recorder;
use crate::audio::wav;
use crate::config::Config;
use crate::engine::whisper_cli::WhisperCliTranscriber;
use crate::engine::{TranscribeOpts, Transcriber};
use crate::transcript::lang::Lang;

/// What to compare: the dictation language (selects references and the recognizer's language) and
/// the models (GGML files; empty = the configured engine).
#[derive(Clone, Debug, Default)]
pub struct BenchOptions {
    pub language: Lang,
    pub models: Vec<PathBuf>,
}

fn core(word: &str) -> String {
    word.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')'))
        .to_lowercase()
}

// --------------------------------------------------------------------------------------------
// Normalization (both sides of every comparison)
// --------------------------------------------------------------------------------------------

/// Normalize text for scoring: lower-cased word cores, hyphenated compounds split into their parts,
/// and spelled-out numbers turned into digits for `lang`.
pub fn normalize(text: &str, lang: Lang) -> Vec<String> {
    let mut toks = Vec::new();
    for w in text.split_whitespace() {
        for part in w.split('-') {
            let c = core(part);
            // The accent only stresses the article ("for én bruker"): a model writing plain "en"
            // wrote the same word — not a number miss (review 2026-09-24: 40 % number errors on a
            // perfect transcript of the shipped Norwegian corpus).
            let c = match c.as_str() {
                "én" => "en".to_string(),
                "éin" => "ein".to_string(),
                "éi" => "ei".to_string(),
                _ => c,
            };
            if !c.is_empty() {
                toks.push(c);
            }
        }
    }
    numbers_to_digits(&toks, lang)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Num {
    /// 0–99
    Small(u64),
    /// hundred / thousand / million / billion
    Scale(u64),
}

const EN_UNITS: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
];
const EN_TENS: [(&str, u64); 8] = [
    ("twenty", 20), ("thirty", 30), ("forty", 40), ("fifty", 50), ("sixty", 60), ("seventy", 70),
    ("eighty", 80), ("ninety", 90),
];
const NO_UNITS: [(&str, u64); 25] = [
    ("null", 0), ("ett", 1), ("eitt", 1), ("én", 1), ("éin", 1), ("éi", 1), ("to", 2), ("tre", 3),
    ("fire", 4), ("fem", 5), ("seks", 6), ("sju", 7), ("syv", 7), ("åtte", 8), ("ni", 9),
    ("ti", 10), ("elleve", 11), ("tolv", 12), ("tretten", 13), ("fjorten", 14), ("femten", 15),
    ("seksten", 16), ("sytten", 17), ("atten", 18), ("nitten", 19),
];
const NO_TENS: [(&str, u64); 10] = [
    ("tjue", 20), ("tyve", 20), ("tretti", 30), ("tredve", 30), ("førti", 40), ("femti", 50),
    ("seksti", 60), ("sytti", 70), ("åtti", 80), ("nitti", 90),
];
/// Articles that mean "one" only in front of a scale word ("en million", "ei tusen" …).
const NO_ONE_BEFORE_SCALE: [&str; 5] = ["en", "ei", "ein", "eit", "et"];

fn no_unit_1_9(s: &str) -> Option<u64> {
    match s {
        "en" | "ein" | "ett" | "eitt" | "én" => Some(1),
        "to" => Some(2),
        "tre" => Some(3),
        "fire" => Some(4),
        "fem" => Some(5),
        "seks" => Some(6),
        "sju" | "syv" => Some(7),
        "åtte" => Some(8),
        "ni" => Some(9),
        _ => None,
    }
}

fn no_tens(s: &str) -> Option<u64> {
    NO_TENS.iter().find(|(t, _)| *t == s).map(|(_, v)| *v)
}

fn num_token(w: &str, lang: Lang) -> Option<Num> {
    match lang {
        Lang::En => {
            if let Some(i) = EN_UNITS.iter().position(|u| *u == w) {
                return Some(Num::Small(i as u64));
            }
            if let Some((_, v)) = EN_TENS.iter().find(|(t, _)| *t == w) {
                return Some(Num::Small(*v));
            }
            match w {
                "hundred" => Some(Num::Scale(100)),
                "thousand" => Some(Num::Scale(1_000)),
                "million" => Some(Num::Scale(1_000_000)),
                "billion" => Some(Num::Scale(1_000_000_000)),
                _ => None,
            }
        }
        Lang::No | Lang::Nn => {
            if let Some((_, v)) = NO_UNITS.iter().find(|(u, _)| *u == w) {
                return Some(Num::Small(*v));
            }
            if let Some(v) = no_tens(w) {
                return Some(Num::Small(v));
            }
            // Written as one word: tens + unit ("tjuefem" = 25) …
            for (t, tv) in NO_TENS {
                if let Some(u) = w.strip_prefix(t).and_then(no_unit_1_9) {
                    return Some(Num::Small(tv + u));
                }
            }
            // … or the old way, unit + "og" + tens ("femogtjue" = 25), still heard in some dialects.
            if let Some((a, b)) = w.split_once("og") {
                if let (Some(u), Some(t)) = (no_unit_1_9(a), no_tens(b)) {
                    return Some(Num::Small(t + u));
                }
            }
            match w {
                "hundre" => Some(Num::Scale(100)),
                "tusen" => Some(Num::Scale(1_000)),
                "million" | "millioner" => Some(Num::Scale(1_000_000)),
                "milliard" | "milliarder" => Some(Num::Scale(1_000_000_000)),
                _ => None,
            }
        }
    }
}

/// Parse the longest number phrase at the start of `toks`: its value and how many tokens it used.
fn parse_number(toks: &[String], lang: Lang, in_range: bool) -> Option<(u64, usize)> {
    #[derive(PartialEq)]
    enum Last {
        None,
        Small,
        Scale,
    }
    let (mut total, mut current) = (0u64, 0u64);
    let mut last = Last::None;
    let mut used = 0;
    let mut i = 0;
    let norwegian = lang != Lang::En;
    while i < toks.len() {
        let w = toks[i].as_str();
        match num_token(w, lang) {
            Some(Num::Small(v)) => {
                let joins = match last {
                    Last::None | Last::Scale => true,
                    // "twenty five" / "tjue fem": a round ten followed by a unit
                    Last::Small => current % 100 >= 20 && current % 10 == 0 && v < 10,
                };
                if !joins {
                    break;
                }
                current += v;
                last = Last::Small;
                i += 1;
                used = i;
            }
            Some(Num::Scale(s)) => {
                if s == 100 {
                    current = current.max(1) * 100;
                } else {
                    total += current.max(1) * s;
                    current = 0;
                }
                last = Last::Scale;
                i += 1;
                used = i;
            }
            None => {
                let next = toks.get(i + 1).map(|n| num_token(n, lang));
                // "en million", "ei tusen": an article meaning one, in front of a scale word.
                if norwegian && last == Last::None && NO_ONE_BEFORE_SCALE.contains(&w) && matches!(next, Some(Some(Num::Scale(_)))) {
                    current = 1;
                    last = Last::Small;
                    i += 1;
                    continue;
                }
                // "tre hundre og femti", "one hundred and five": "og"/"and" after a scale word.
                if last == Last::Scale && (w == "og" || w == "and") {
                    if let Some(Some(Num::Small(v))) = next {
                        current += v;
                        last = Last::Small;
                        i += 2;
                        used = i;
                        continue;
                    }
                }
                // Old counting "fem og tjue" = 25: a unit, "og", a round ten — but not in a range,
                // where "mellom fem og tjue" means between 5 and 20 (review 2026-09-24).
                if norwegian && !in_range && last == Last::Small && w == "og" && (1..=9).contains(&(current % 100)) {
                    if let Some(t) = toks.get(i + 1).and_then(|n| no_tens(n)) {
                        current += t;
                        i += 2;
                        used = i;
                        continue;
                    }
                }
                break;
            }
        }
    }
    (used > 0).then_some((total + current, used))
}

fn numbers_to_digits(toks: &[String], lang: Lang) -> Vec<String> {
    let mut out = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        let in_range = i > 0 && matches!(toks[i - 1].as_str(), "mellom" | "fra" | "between" | "from");
        match parse_number(&toks[i..], lang, in_range) {
            Some((value, used)) => {
                out.push(value.to_string());
                i += used;
            }
            None => {
                out.push(toks[i].clone());
                i += 1;
            }
        }
    }
    out
}

// --------------------------------------------------------------------------------------------
// Scoring
// --------------------------------------------------------------------------------------------

/// Word-level edit distance / reference length.
fn word_error_rate(reference: &[String], hyp: &[String]) -> f32 {
    let n = reference.len();
    let m = hyp.len();
    if n == 0 {
        return if m == 0 { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut cur = vec![0usize; m + 1];
    for i in 1..=n {
        cur[0] = i;
        for j in 1..=m {
            let cost = if reference[i - 1] == hyp[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m] as f32 / n as f32
}

fn is_number(w: &str) -> bool {
    w.chars().any(|c| c.is_ascii_digit())
}

/// Recall-based error rate for a class of reference tokens: of the reference tokens matching
/// `pred`, the fraction NOT present in the hypothesis. Returns None if the class is absent from the
/// reference (so it's excluded from the aggregate rather than counted as a perfect score).
fn class_error(reference: &[String], hyp: &[String], pred: impl Fn(&str) -> bool) -> Option<(u32, u32)> {
    let refs: Vec<&String> = reference.iter().filter(|w| pred(w)).collect();
    if refs.is_empty() {
        return None;
    }
    let hyp_set: std::collections::HashSet<&String> = hyp.iter().collect();
    let missing = refs.iter().filter(|w| !hyp_set.contains(**w)).count();
    Some((missing as u32, refs.len() as u32))
}

pub struct ClipResult {
    pub name: String,
    pub ref_word_count: usize,
    pub wer: f32,
    pub number_err: Option<(u32, u32)>,
    pub negation_err: Option<(u32, u32)>,
    pub glossary_err: Option<(u32, u32)>,
    pub hallucinated_on_silence: bool,
    /// Wall-clock seconds for this clip (for the CLI engine this includes loading the model).
    pub secs: f32,
    pub reference: String,
    pub hyp: String,
}

/// Dropped negations: how many of the reference's negations have no counterpart in the hypothesis,
/// counting every form the language pack knows (so "ask not" → "don't ask" is a rephrasing, not a
/// dropped negation — WER still charges the wording). `None` when the reference has none.
fn negation_error(reference: &[String], hyp: &[String], lang: Lang) -> Option<(u32, u32)> {
    let pack = lang.pack();
    let count = |ws: &[String]| ws.iter().filter(|w| pack.is_negation(w)).count() as u32;
    let r = count(reference);
    (r > 0).then(|| (r.saturating_sub(count(hyp)), r))
}

/// Score one hypothesis against its reference.
fn score(name: &str, reference: &str, hyp: &str, lang: Lang, glossary_lower: &[String], secs: f32) -> ClipResult {
    let ref_w = normalize(reference, lang);
    let hyp_w = normalize(hyp, lang);
    ClipResult {
        name: name.to_string(),
        ref_word_count: ref_w.len(),
        wer: word_error_rate(&ref_w, &hyp_w),
        number_err: class_error(&ref_w, &hyp_w, is_number),
        negation_err: negation_error(&ref_w, &hyp_w, lang),
        glossary_err: class_error(&ref_w, &hyp_w, |w| glossary_lower.iter().any(|g| g.as_str() == w)),
        hallucinated_on_silence: ref_w.is_empty() && !hyp_w.is_empty(),
        secs,
        reference: reference.trim().to_string(),
        hyp: hyp.trim().to_string(),
    }
}

/// The reference for a clip: `<stem>.nn.txt` when benchmarking Nynorsk and it exists, else
/// `<stem>.txt` (missing = silence clip).
pub fn reference_for(wav_path: &Path, lang: Lang) -> String {
    if lang == Lang::Nn {
        let nn = wav_path.with_extension("nn.txt");
        if let Ok(s) = std::fs::read_to_string(&nn) {
            return s;
        }
    }
    std::fs::read_to_string(wav_path.with_extension("txt")).unwrap_or_default()
}

// --------------------------------------------------------------------------------------------
// Running
// --------------------------------------------------------------------------------------------

/// The engine to benchmark: the model the registry uses for `lang`, a configured model by id, or
/// whisper-cli with a model file swapped in.
fn engine_for(config: &Config, model: Option<&Path>, lang: Lang) -> Result<(String, Arc<dyn Transcriber>)> {
    let engines = crate::build_engines(config);
    match model {
        None => {
            let m = engines.for_language(lang);
            Ok((m.id.clone(), m.engine.clone()))
        }
        Some(path) => {
            if let Some(m) = path.to_str().and_then(|id| engines.get(id)) {
                return Ok((m.id.clone(), m.engine.clone()));
            }
            if !path.exists() {
                bail!("not a configured model id and no such model file: {}", path.display());
            }
            let cfg = config.cli_config_for_model(path.to_path_buf()).context(
                "--model needs a whisper.cpp binary: set DICTAPHONE_WHISPER_BIN (bin\\whisper-cpu\\whisper-cli.exe never touches the GPU)",
            )?;
            let label = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
            Ok((label, Arc::new(WhisperCliTranscriber::new(cfg))))
        }
    }
}

/// Transcribe one WAV and return (text, seconds).
fn transcribe_file(t: &dyn Transcriber, config: &Config, wav_path: &Path, lang: Lang) -> Result<(String, f32)> {
    let samples = wav::read_wav_16k_mono(wav_path)
        .with_context(|| format!("reading {}", wav_path.display()))?;
    let work = std::env::temp_dir().join(format!("dictaphone-bench-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&work)?;
    let canon = work.join("audio.wav");
    wav::write_wav_pcm16(&canon, &samples)?;
    let opts = TranscribeOpts {
        language: lang,
        glossary: config.glossary.clone(),
        timeout: Duration::from_secs(config.transcribe_timeout_secs),
        work_dir: work.clone(),
        language_probe: false,
    };
    let started = Instant::now();
    let raw = t.transcribe(&canon, &opts);
    let secs = started.elapsed().as_secs_f32();
    let _ = std::fs::remove_dir_all(&work);
    Ok((raw?.text(), secs))
}

/// Run the benchmark over a corpus directory for each model and print per-clip results and a
/// comparison table.
pub fn run_bench(config: &Config, dir: &Path, opts: &BenchOptions) -> Result<()> {
    let glossary_lower: Vec<String> = config.glossary.iter().map(|g| g.to_lowercase()).collect();
    let lang = opts.language;

    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading benchmark dir {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "wav").unwrap_or(false))
        .collect();
    entries.sort();
    if entries.is_empty() {
        bail!("no .wav clips found in {}", dir.display());
    }

    let models: Vec<Option<&Path>> =
        if opts.models.is_empty() { vec![None] } else { opts.models.iter().map(|m| Some(m.as_path())).collect() };
    println!(
        "bench: {} · {} clip(s) · language {} ({}) · {} model(s)",
        dir.display(),
        entries.len(),
        lang,
        lang.label(),
        models.len()
    );

    let mut table: Vec<(String, Vec<ClipResult>)> = Vec::new();
    for model in models {
        let (label, engine) = engine_for(config, model, lang)?;
        println!("\n--- {label} ---");
        let mut clips = Vec::new();
        for wav_path in &entries {
            let name = wav_path.file_stem().unwrap_or_default().to_string_lossy().to_string();
            let reference = reference_for(wav_path, lang);
            match transcribe_file(engine.as_ref(), config, wav_path, lang) {
                Ok((hyp, secs)) => {
                    let r = score(&name, &reference, &hyp, lang, &glossary_lower, secs);
                    print_clip(&r);
                    clips.push(r);
                }
                Err(e) => println!("  {name}: TRANSCRIBE ERROR: {e}"),
            }
        }
        table.push((label, clips));
    }

    print_summary(dir, lang, &table);
    Ok(())
}

fn fmt_class(c: &Option<(u32, u32)>) -> String {
    match c {
        Some((miss, total)) => format!("{}/{} ({:.0}%)", miss, total, 100.0 * *miss as f32 / *total as f32),
        None => "—".to_string(),
    }
}

fn print_clip(r: &ClipResult) {
    if r.ref_word_count == 0 {
        println!(
            "  {:<18} silence clip — {}  ({:.1}s)",
            r.name,
            if r.hallucinated_on_silence { "HALLUCINATED (non-empty output!)" } else { "ok (empty)" },
            r.secs
        );
    } else {
        println!(
            "  {:<18} WER {:>5.1}%  numbers {}  negations {}  glossary {}  ({:.1}s)",
            r.name,
            r.wer * 100.0,
            fmt_class(&r.number_err),
            fmt_class(&r.negation_err),
            fmt_class(&r.glossary_err),
            r.secs
        );
    }
    if r.wer > 0.0 || r.hallucinated_on_silence {
        println!("      ref: {}", r.reference);
    }
    println!("      hyp: {}", r.hyp);
}

fn sum_class(clips: &[ClipResult], sel: impl Fn(&ClipResult) -> Option<(u32, u32)>) -> String {
    let (mut miss, mut total) = (0u32, 0u32);
    for c in clips {
        if let Some((m, t)) = sel(c) {
            miss += m;
            total += t;
        }
    }
    if total == 0 {
        "—".to_string()
    } else {
        format!("{}/{} ({:.0}%)", miss, total, 100.0 * miss as f32 / total as f32)
    }
}

/// Word-weighted mean WER over the spoken clips.
fn mean_wer(clips: &[ClipResult]) -> (f32, usize) {
    let (mut werr, mut wtot) = (0.0f32, 0usize);
    for c in clips.iter().filter(|c| c.ref_word_count > 0) {
        werr += c.wer * c.ref_word_count as f32;
        wtot += c.ref_word_count;
    }
    (if wtot == 0 { 0.0 } else { werr / wtot as f32 }, wtot)
}

fn print_summary(dir: &Path, lang: Lang, table: &[(String, Vec<ClipResult>)]) {
    println!("\n=== SUMMARY · {} · language {} ===", dir.display(), lang);
    println!("| model | clips | WER (word-weighted) | numbers | negations | glossary | silence hallucinations | s/clip |");
    println!("|---|---|---|---|---|---|---|---|");
    for (label, clips) in table {
        let (wer, words) = mean_wer(clips);
        let silence = clips.iter().filter(|c| c.ref_word_count == 0).count();
        let halluc = clips.iter().filter(|c| c.hallucinated_on_silence).count();
        let secs = if clips.is_empty() { 0.0 } else { clips.iter().map(|c| c.secs).sum::<f32>() / clips.len() as f32 };
        println!(
            "| {label} | {} | {:.1}% of {words} words | {} | {} | {} | {} | {:.1} |",
            clips.len(),
            wer * 100.0,
            sum_class(clips, |c| c.number_err),
            sum_class(clips, |c| c.negation_err),
            sum_class(clips, |c| c.glossary_err),
            if silence == 0 { "—".to_string() } else { format!("{halluc}/{silence}") },
            secs
        );
    }
    println!("(s/clip is wall time per clip; with the whisper-cli engine it includes loading the model)");
}

// --- corpus recording helper (`dictaphone bench-record <dir> [prompts-file]`) ---

struct Prompt {
    name: &'static str,
    guidance: &'static str,
    text: &'static str,
}

/// A default prompt set covering the categories the benchmark cares about (PLAN Arc 4A). References
/// are readable starting points — after recording, run `bench` and tune any `.txt` to match what you
/// actually said (the reference should be your ground-truth verbatim).
const PROMPTS: &[Prompt] = &[
    Prompt { name: "ordinary-01", guidance: "Ordinary speech", text: "The meeting is scheduled for tomorrow afternoon in the main office." },
    Prompt { name: "ordinary-02", guidance: "Ordinary speech", text: "I think we should take a short break before we continue the review." },
    Prompt { name: "rust-terms", guidance: "Rust / async terminology", text: "We use Tokio for async, Serde for serialization, and Axum for the web server." },
    Prompt { name: "tooling", guidance: "Tooling", text: "Run cargo clippy and cargo test before you push to the main branch." },
    Prompt { name: "libraries", guidance: "Library names", text: "The pipeline depends on Symphonia, Rubato, and Whisper." },
    Prompt { name: "nordic-01", guidance: "Nordic names and places", text: "Håkon and Sigrid travelled from Trondheim to Göteborg last Tuesday." },
    Prompt { name: "nordic-02", guidance: "Nordic names and places", text: "Bjørn met Åse near the Jökulsárlón lagoon in southern Iceland." },
    Prompt { name: "numbers", guidance: "Numbers (careful: fifteen vs fifty)", text: "We need fifteen servers, not fifty, and the budget is three hundred euros." },
    Prompt { name: "dates", guidance: "Dates and times", text: "The release is on the fourth of March, at nine thirty in the morning." },
    Prompt { name: "negations-01", guidance: "Negations", text: "Do not deploy this yet; it is not ready and we cannot risk downtime." },
    Prompt { name: "negations-02", guidance: "Negations", text: "Neither the cache nor the queue should ever be empty during peak hours." },
    Prompt { name: "quiet", guidance: "Speak QUIETLY, close to the mic", text: "Please keep this configuration change confidential for now." },
    Prompt { name: "fast", guidance: "Speak QUICKLY", text: "Let us iterate quickly, ship the fix, measure the impact, and move on." },
    Prompt { name: "slow", guidance: "Speak SLOWLY and clearly", text: "Every model execution records the model name, checksum, and options." },
    Prompt { name: "self-correction", guidance: "Read verbatim, including the correction", text: "We should use Postgres, no wait, SQLite is enough for a single user." },
    Prompt { name: "silence", guidance: "SILENCE test — say nothing at all", text: "" },
];

/// One prompt to record: a clip name, guidance, the reference text (empty = silence clip), and an
/// optional second reference in Nynorsk (written as `<name>.nn.txt`).
#[derive(Clone, Debug, PartialEq)]
pub struct PromptLine {
    pub name: String,
    pub guidance: String,
    pub text: String,
    pub nynorsk: Option<String>,
}

fn read_line() -> String {
    let mut s = String::new();
    let _ = std::io::stdin().read_line(&mut s);
    s.trim().to_string()
}

fn prompt_flush(msg: &str) {
    use std::io::Write;
    print!("{msg}");
    let _ = std::io::stdout().flush();
}

/// Guide the user through recording a benchmark corpus into `dir`.
pub fn record_corpus(config: &Config, dir: &Path, prompts_file: Option<&Path>) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let prompts: Vec<PromptLine> = match prompts_file {
        Some(f) => load_prompts_file(f)?,
        None => PROMPTS
            .iter()
            .map(|p| PromptLine {
                name: p.name.to_string(),
                guidance: p.guidance.to_string(),
                text: p.text.to_string(),
                nynorsk: None,
            })
            .collect(),
    };

    println!("Recording a benchmark corpus into {}", dir.display());
    println!("For each prompt: Enter = start, read it aloud, Enter = stop.  (s = skip, q = quit)");
    println!("Speak the way you normally do — in your own dialect. The written reference is what the");
    println!("dictaphone should produce from it.\n");

    // Clip names already written this session (a redo overwrites, it does not add).
    let mut saved = std::collections::BTreeSet::new();
    // The input device, said at the first take and again if it changes: a corpus recorded on the
    // wrong microphone is not visible from the file names.
    let mut microphone: Option<String> = None;
    let mut i = 0;
    while i < prompts.len() {
        let p = &prompts[i];
        println!("[{}/{}] {}", i + 1, prompts.len(), p.guidance);
        if p.text.is_empty() {
            println!("    (stay SILENT for ~4 seconds)");
        } else {
            println!("    Read: \"{}\"", p.text);
        }
        prompt_flush(if i > 0 {
            "    Enter=start  s=skip  r=redo the previous one  q=quit > "
        } else {
            "    Enter=start  s=skip  q=quit > "
        });
        match read_line().as_str() {
            "q" => break,
            "s" => {
                println!();
                i += 1;
                continue;
            }
            "r" if i > 0 => {
                println!();
                i -= 1;
                continue;
            }
            _ => {}
        }

        let recorder = match Recorder::start(None, config.max_recording_secs) {
            Ok(r) => r,
            Err(e) => {
                println!("    could not open microphone: {e}\n");
                i += 1;
                continue;
            }
        };
        prompt_flush("    ● recording…  Enter=stop > ");
        let _ = read_line();
        let captured = recorder.stop();
        if microphone.as_deref() != Some(captured.info.device_name.as_str()) {
            println!("    microphone: {}", captured.info.device_name);
            microphone = Some(captured.info.device_name.clone());
        }

        let samples = wav::to_canonical(
            &captured.interleaved,
            captured.info.channels,
            captured.info.sample_rate,
        );
        wav::write_wav_pcm16(&dir.join(format!("{}.wav", p.name)), &samples)?;
        std::fs::write(dir.join(format!("{}.txt", p.name)), &p.text)?;
        if let Some(nn) = &p.nynorsk {
            std::fs::write(dir.join(format!("{}.nn.txt", p.name)), nn)?;
        }
        let q = crate::audio::analysis::analyze(&samples);
        println!(
            "    saved {}.wav ({:.1}s, peak {:.2}, speech {:.0}%) + reference(s)",
            p.name,
            samples.len() as f32 / 16_000.0,
            q.peak,
            q.speech_ratio * 100.0
        );
        if !p.text.is_empty() && q.near_silent {
            println!("    ! this take is nearly silent: check the microphone above, then r to redo it");
        }
        if q.clipped {
            println!("    ! this take clips: move back from the microphone, then r to redo it");
        }
        println!();
        saved.insert(p.name.clone());
        i += 1;
    }

    println!("\nDone — {} clip(s) in {}.", saved.len(), dir.display());
    println!("Tune any .txt / .nn.txt to match what you actually said, then measure with:");
    println!("    dictaphone bench {} --lang no --model <model.bin> --model <other.bin>", dir.display());
    Ok(())
}

/// Parse a prompts file. One prompt per non-empty, non-`#` line:
/// * `Bokmål sentence || Nynorsk sentence` — two references for one recording (`.txt`, `.nn.txt`);
/// * a plain sentence — one reference;
/// * `<silence>` — a silence clip (empty reference; the hallucination check).
pub fn parse_prompts(content: &str) -> Vec<PromptLine> {
    let mut out: Vec<PromptLine> = Vec::new();
    // A `#` comment directly above a prompt line (no blank line between) is that prompt's guidance
    // on screen: "speak QUIETLY, close to the mic" is an instruction, not decoration.
    let mut guidance: Option<String> = None;
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() {
            guidance = None;
            continue;
        }
        if let Some(comment) = line.strip_prefix('#') {
            let comment = comment.trim();
            guidance = (!comment.is_empty()).then(|| comment.to_string());
            continue;
        }
        let guidance = guidance.take().unwrap_or_else(|| "Read aloud (in your own dialect)".into());
        let name = format!("clip{:02}", out.len() + 1);
        if line.eq_ignore_ascii_case("<silence>") {
            out.push(PromptLine {
                name,
                guidance: "SILENCE test — say nothing at all".into(),
                text: String::new(),
                nynorsk: Some(String::new()),
            });
            continue;
        }
        let (text, nynorsk) = match line.split_once("||") {
            Some((a, b)) => (a.trim().to_string(), Some(b.trim().to_string())),
            None => (line.to_string(), None),
        };
        out.push(PromptLine { name, guidance, text, nynorsk });
    }
    out
}

fn load_prompts_file(f: &Path) -> Result<Vec<PromptLine>> {
    let content =
        std::fs::read_to_string(f).with_context(|| format!("reading prompts {}", f.display()))?;
    let out = parse_prompts(&content);
    if out.is_empty() {
        bail!("no prompts found in {}", f.display());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(s: &str, lang: Lang) -> Vec<String> {
        normalize(s, lang)
    }

    fn v(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn wer_basic() {
        let r = n("the cat sat on the mat", Lang::En);
        assert_eq!(word_error_rate(&r, &r), 0.0);
        let h = n("the dog sat on the mat", Lang::En); // 1 substitution / 6
        assert!((word_error_rate(&r, &h) - 1.0 / 6.0).abs() < 1e-4);
        // empty reference, empty hyp
        assert_eq!(word_error_rate(&[], &[]), 0.0);
    }

    #[test]
    fn class_error_counts_missing() {
        let r = n("we need 15 workers not 50", Lang::En);
        let h = n("we need 50 workers not 50", Lang::En); // 15 missing, 50 present
        // numbers in ref: 15, 50 -> 15 missing => 1/2
        assert_eq!(class_error(&r, &h, is_number), Some((1, 2)));
        // negations in ref: not -> present => 0/1
        let neg = Lang::En.pack().negations;
        assert_eq!(class_error(&r, &h, |w| neg.contains(&w)), Some((0, 1)));
        // no glossary tokens in ref -> None
        assert_eq!(class_error(&r, &h, |w| ["tokio"].contains(&w)), None);
    }

    #[test]
    fn english_number_words_become_digits() {
        assert_eq!(n("We need fifteen servers, not fifty.", Lang::En), v(&["we", "need", "15", "servers", "not", "50"]));
        assert_eq!(n("three hundred euros", Lang::En), v(&["300", "euros"]));
        assert_eq!(n("twenty-five", Lang::En), v(&["25"]));
        assert_eq!(n("one hundred and five", Lang::En), v(&["105"]));
        assert_eq!(n("two three", Lang::En), v(&["2", "3"]), "two numbers in a row stay two");
        assert_eq!(n("go to the shop", Lang::En), v(&["go", "to", "the", "shop"]));
    }

    #[test]
    fn norwegian_number_words_become_digits() {
        assert_eq!(n("femten servere, ikke femti", Lang::No), v(&["15", "servere", "ikke", "50"]));
        assert_eq!(n("tjuefem", Lang::No), v(&["25"]));
        assert_eq!(n("tre hundre og femti euro", Lang::No), v(&["350", "euro"]));
        assert_eq!(n("fem og tjue", Lang::Nn), v(&["25"]), "old counting");
        assert_eq!(n("femogtjue", Lang::Nn), v(&["25"]));
        assert_eq!(n("en million", Lang::No), v(&["1000000"]));
        assert_eq!(n("eitt hundre og tjueto", Lang::Nn), v(&["122"]));
        assert_eq!(n("to tusen og tjuefem", Lang::No), v(&["2025"]));
        assert_eq!(n("en bil", Lang::No), v(&["en", "bil"]), "an article alone stays a word");
    }

    /// Review 2026-09-24: a stressed article ("én bruker") against a model's plain "en bruker"
    /// scored as a number miss; and "mellom fem og tjue" (between 5 and 20) became 25.
    #[test]
    fn a_stressed_article_is_the_same_word_and_a_range_is_not_old_counting() {
        assert_eq!(n("SQLite holder for én bruker.", Lang::No), n("SQLite holder for en bruker.", Lang::No));
        assert_eq!(n("éin brukar", Lang::Nn), v(&["ein", "brukar"]));
        assert_eq!(n("mellom fem og tjue servere", Lang::No), v(&["mellom", "5", "og", "20", "servere"]));
        assert_eq!(n("fra fem og tjue", Lang::No), v(&["fra", "5", "og", "20"]));
        assert_eq!(n("ca. fem og tjue servere", Lang::No), v(&["ca", "25", "servere"]), "old counting outside a range still counts");
        let g: Vec<String> = Vec::new();
        let perfect = score("x", "SQLite holder for én bruker.", "SQLite holder for en bruker.", Lang::No, &g, 0.0);
        assert_eq!(perfect.wer, 0.0);
        assert!(matches!(perfect.number_err, None | Some((0, _))), "{:?}", perfect.number_err);
    }

    /// SI-10: a model that writes digits is not penalized against a spelled-out reference, and
    /// compounds written with or without the hyphen score the same.
    #[test]
    fn digits_and_words_score_the_same() {
        let g: Vec<String> = Vec::new();
        let r = score("x", "Vi trenger femten servere, ikke femti.", "Vi trenger 15 servere, ikke 50.", Lang::No, &g, 0.0);
        assert_eq!(r.wer, 0.0);
        assert_eq!(r.number_err, Some((0, 2)), "both numbers counted as numbers, both present");
        let r = score("x", "Kjør clippy før du pusher til main-branchen.", "Kjør clippy før du pusher til main branchen.", Lang::No, &g, 0.0);
        assert_eq!(r.wer, 0.0);
        let r = score("x", "We need fifteen servers.", "We need 50 servers.", Lang::En, &g, 0.0);
        assert_eq!(r.number_err, Some((1, 1)), "a wrong number is still caught");
    }

    /// Measured on jfk.wav (2026-09-23): NB-Whisper medium wrote "Don't ask" for "ask not". That is
    /// a rephrased negation, not a dropped one; only a negation that disappears is the dangerous kind.
    #[test]
    fn a_rephrased_negation_is_not_a_dropped_one() {
        let g: Vec<String> = Vec::new();
        let r = score("x", "Ask not what your country can do", "Don't ask what your country can do", Lang::En, &g, 0.0);
        assert_eq!(r.negation_err, Some((0, 1)));
        assert!(r.wer > 0.0, "the wording still costs WER");
        let r = score("x", "Ask not what your country can do", "Ask what your country can do", Lang::En, &g, 0.0);
        assert_eq!(r.negation_err, Some((1, 1)), "a dropped negation is caught");
        let r = score("x", "Det er ikke klart", "Det er ikkje klart", Lang::No, &g, 0.0);
        assert_eq!(r.negation_err, Some((0, 1)), "a dialect form still negates");
    }

    #[test]
    fn prompt_lines_carry_dual_references_and_silence() {
        let p = parse_prompts(
            "# comment\n\nIkke deploy dette ennå. || Ikkje deploy dette enno.\nPlain line\n<silence>\n",
        );
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].name, "clip01");
        assert_eq!(p[0].text, "Ikke deploy dette ennå.");
        assert_eq!(p[0].nynorsk.as_deref(), Some("Ikkje deploy dette enno."));
        assert_eq!(p[1].nynorsk, None);
        assert!(p[2].text.is_empty() && p[2].guidance.starts_with("SILENCE"));
    }

    #[test]
    fn nynorsk_bench_prefers_the_nn_reference() {
        let dir = tempfile::tempdir().unwrap();
        let wav = dir.path().join("clip01.wav");
        std::fs::write(dir.path().join("clip01.txt"), "Ikke nå").unwrap();
        std::fs::write(dir.path().join("clip01.nn.txt"), "Ikkje no").unwrap();
        assert_eq!(reference_for(&wav, Lang::Nn), "Ikkje no");
        assert_eq!(reference_for(&wav, Lang::No), "Ikke nå");
        std::fs::remove_file(dir.path().join("clip01.nn.txt")).unwrap();
        assert_eq!(reference_for(&wav, Lang::Nn), "Ikke nå", "falls back to the Bokmål reference");
    }

    #[test]
    fn the_shipped_norwegian_prompt_file_parses() {
        let content = include_str!("../../../fixtures/bench-prompts-no.txt");
        let p = parse_prompts(content);
        assert!(p.len() >= 18, "{} prompts", p.len());
        assert!(p.iter().filter(|x| !x.text.is_empty()).all(|x| x.nynorsk.is_some()), "every spoken line has a Nynorsk reference");
        assert!(p.iter().any(|x| x.text.is_empty()), "a silence clip is included");
        for instruction in ["QUIETLY", "QUICKLY", "SLOWLY", "self-correction"] {
            assert!(p.iter().any(|x| x.guidance.contains(instruction)), "the {instruction} prompt shows its instruction");
        }
    }

    #[test]
    fn a_comment_right_above_a_prompt_is_its_guidance() {
        let p = parse_prompts(
            "# header\n\n# speak QUIETLY\nEn setning. || Ein setning.\nNeste. || Neste.\n# silence\n<silence>\n",
        );
        assert_eq!(p.len(), 3);
        assert_eq!(p[0].guidance, "speak QUIETLY");
        assert_eq!(p[1].guidance, "Read aloud (in your own dialect)", "a comment guides only the line under it");
        assert!(p[2].guidance.starts_with("SILENCE"), "the silence clip keeps its own instruction");
        let q = parse_prompts("# header\n\nEn setning.\n");
        assert_eq!(q[0].guidance, "Read aloud (in your own dialect)", "a comment across a blank line is not guidance");
    }
}
