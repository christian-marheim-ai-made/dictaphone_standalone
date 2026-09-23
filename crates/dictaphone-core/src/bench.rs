//! Accuracy benchmark harness (Arc B).
//!
//! WER alone isn't enough for dictation — mishearing `Tokio` as `Tokyo`, dropping `not`, or turning
//! `15` into `50` matters far more than a missed article. So `dictaphone bench <dir>` reports word
//! error rate **plus** class-specific error rates (numbers, negations, glossary terms) and a
//! hallucination-on-silence check.
//!
//! Corpus format: a directory of `<name>.wav` clips, each with a `<name>.txt` reference transcript
//! (an empty `.txt` marks a silence/no-speech clip — its hypothesis should be empty).

use std::path::Path;

use anyhow::{Context, Result};

use crate::audio::capture::Recorder;
use crate::audio::wav;
use crate::config::Config;

fn core(word: &str) -> String {
    word.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')'))
        .to_lowercase()
}

fn words(s: &str) -> Vec<String> {
    s.split_whitespace().map(core).filter(|w| !w.is_empty()).collect()
}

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
    pub hyp: String,
}

/// Transcribe one WAV with the configured engine and return the raw text.
fn transcribe_file(config: &Config, wav_path: &Path) -> Result<String> {
    use crate::engine::TranscribeOpts;
    use std::time::Duration;

    let transcriber = crate::build_transcriber(config);
    let samples = wav::read_wav_16k_mono(wav_path)
        .with_context(|| format!("reading {}", wav_path.display()))?;
    let work = std::env::temp_dir().join(format!("dictaphone-bench-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&work)?;
    let canon = work.join("audio.wav");
    wav::write_wav_pcm16(&canon, &samples)?;
    let opts = TranscribeOpts {
        language: config.engine_language(),
        glossary: config.glossary.clone(),
        timeout: Duration::from_secs(config.transcribe_timeout_secs),
        work_dir: work.clone(),
    };
    let raw = transcriber.transcribe(&canon, &opts);
    let _ = std::fs::remove_dir_all(&work);
    Ok(raw?.text())
}

/// Run the benchmark over a corpus directory and print a report.
pub fn run_bench(config: &Config, dir: &Path) -> Result<()> {
    let glossary_lower: Vec<String> = config.glossary.iter().map(|g| g.to_lowercase()).collect();
    // Negations are counted with the language pack's word list (the English list is the one this
    // bench always used; suffixes such as "n't" are deliberately not counted here).
    let pack = config.engine_language().pack();

    let mut clips = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("reading benchmark dir {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "wav").unwrap_or(false))
        .collect();
    entries.sort();

    if entries.is_empty() {
        anyhow::bail!("no .wav clips found in {}", dir.display());
    }

    println!("engine: {} / {}\n", config.engine_kind(), config.engine_language());
    for wav_path in &entries {
        let txt_path = wav_path.with_extension("txt");
        let reference = std::fs::read_to_string(&txt_path).unwrap_or_default();
        let name = wav_path.file_stem().unwrap_or_default().to_string_lossy().to_string();

        let hyp = match transcribe_file(config, wav_path) {
            Ok(h) => h,
            Err(e) => {
                println!("  {name}: TRANSCRIBE ERROR: {e}");
                continue;
            }
        };

        let ref_w = words(&reference);
        let hyp_w = words(&hyp);
        let is_silence_clip = ref_w.is_empty();

        let result = ClipResult {
            name: name.clone(),
            ref_word_count: ref_w.len(),
            wer: word_error_rate(&ref_w, &hyp_w),
            number_err: class_error(&ref_w, &hyp_w, is_number),
            negation_err: class_error(&ref_w, &hyp_w, |w| pack.negations.contains(&w)),
            glossary_err: class_error(&ref_w, &hyp_w, |w| glossary_lower.iter().any(|g| g.as_str() == w)),
            hallucinated_on_silence: is_silence_clip && !hyp_w.is_empty(),
            hyp,
        };
        print_clip(&result);
        clips.push(result);
    }

    print_summary(&clips);
    Ok(())
}

fn fmt_class(c: &Option<(u32, u32)>) -> String {
    match c {
        Some((miss, total)) => format!("{}/{} ({:.0}%)", miss, total, 100.0 * *miss as f32 / *total as f32),
        None => "—".to_string(),
    }
}

fn print_clip(r: &ClipResult) {
    println!("  {}", r.name);
    if r.ref_word_count == 0 {
        println!(
            "    silence clip — {}",
            if r.hallucinated_on_silence { "HALLUCINATED (non-empty output!)" } else { "ok (empty)" }
        );
    } else {
        println!(
            "    WER {:.1}%  |  numbers {}  negations {}  glossary {}",
            r.wer * 100.0,
            fmt_class(&r.number_err),
            fmt_class(&r.negation_err),
            fmt_class(&r.glossary_err),
        );
    }
    println!("    hyp: {}", r.hyp.trim());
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
        format!("{}/{} ({:.1}%)", miss, total, 100.0 * miss as f32 / total as f32)
    }
}

fn print_summary(clips: &[ClipResult]) {
    let spoken: Vec<&ClipResult> = clips.iter().filter(|c| c.ref_word_count > 0).collect();
    // Word-weighted mean WER.
    let (mut werr, mut wtot) = (0.0f32, 0usize);
    for c in &spoken {
        werr += c.wer * c.ref_word_count as f32;
        wtot += c.ref_word_count;
    }
    let mean_wer = if wtot == 0 { 0.0 } else { werr / wtot as f32 };
    let silence_clips = clips.iter().filter(|c| c.ref_word_count == 0).count();
    let hallucinations = clips.iter().filter(|c| c.hallucinated_on_silence).count();

    println!("\n=== SUMMARY ({} clips) ===", clips.len());
    println!("  WER (word-weighted): {:.1}%   over {} reference words", mean_wer * 100.0, wtot);
    println!("  number errors:    {}", sum_class(clips, |c| c.number_err));
    println!("  negation errors:  {}", sum_class(clips, |c| c.negation_err));
    println!("  glossary errors:  {}", sum_class(clips, |c| c.glossary_err));
    if silence_clips > 0 {
        println!("  silence clips: {silence_clips}, hallucinations: {hallucinations}");
    }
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
    let prompts: Vec<(String, String, String)> = match prompts_file {
        Some(f) => load_prompts_file(f)?,
        None => PROMPTS
            .iter()
            .map(|p| (p.name.to_string(), p.guidance.to_string(), p.text.to_string()))
            .collect(),
    };

    println!("Recording a benchmark corpus into {}", dir.display());
    println!("For each prompt: Enter = start, read it aloud, Enter = stop.  (s = skip, q = quit)\n");

    let mut saved = 0;
    for (i, (name, guidance, text)) in prompts.iter().enumerate() {
        println!("[{}/{}] {}", i + 1, prompts.len(), guidance);
        if text.is_empty() {
            println!("    (stay SILENT for ~4 seconds)");
        } else {
            println!("    Read: \"{text}\"");
        }
        prompt_flush("    Enter=start  s=skip  q=quit > ");
        match read_line().as_str() {
            "q" => break,
            "s" => {
                println!();
                continue;
            }
            _ => {}
        }

        let recorder = match Recorder::start(None, config.max_recording_secs) {
            Ok(r) => r,
            Err(e) => {
                println!("    could not open microphone: {e}\n");
                continue;
            }
        };
        prompt_flush("    ● recording…  Enter=stop > ");
        let _ = read_line();
        let captured = recorder.stop();

        let samples = wav::to_canonical(
            &captured.interleaved,
            captured.info.channels,
            captured.info.sample_rate,
        );
        wav::write_wav_pcm16(&dir.join(format!("{name}.wav")), &samples)?;
        std::fs::write(dir.join(format!("{name}.txt")), text)?;
        println!("    saved {name}.wav ({:.1}s) + {name}.txt\n", samples.len() as f32 / 16_000.0);
        saved += 1;
    }

    println!("\nDone — {saved} clip(s) in {}.", dir.display());
    println!("Tune any .txt to match what you actually said, then measure with:");
    println!("    dictaphone bench {}", dir.display());
    Ok(())
}

/// A custom prompts file: one reference sentence per non-empty, non-`#` line.
fn load_prompts_file(f: &Path) -> Result<Vec<(String, String, String)>> {
    let content =
        std::fs::read_to_string(f).with_context(|| format!("reading prompts {}", f.display()))?;
    let mut out = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        out.push((format!("clip{:02}", out.len() + 1), "Read aloud".to_string(), line.to_string()));
    }
    if out.is_empty() {
        anyhow::bail!("no prompts found in {}", f.display());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wer_basic() {
        let r = words("the cat sat on the mat");
        assert_eq!(word_error_rate(&r, &r), 0.0);
        let h = words("the dog sat on the mat"); // 1 substitution / 6
        assert!((word_error_rate(&r, &h) - 1.0 / 6.0).abs() < 1e-4);
        // empty reference, empty hyp
        assert_eq!(word_error_rate(&[], &[]), 0.0);
    }

    #[test]
    fn class_error_counts_missing() {
        let r = words("we need 15 workers not 50");
        let h = words("we need 50 workers not 50"); // 15 missing, 50 present
        // numbers in ref: 15, 50 -> 15 missing => 1/2
        assert_eq!(class_error(&r, &h, is_number), Some((1, 2)));
        // negations in ref: not -> present => 0/1
        let neg = crate::transcript::lang::Lang::En.pack().negations;
        assert_eq!(class_error(&r, &h, |w| neg.contains(&w)), Some((0, 1)));
        // no glossary tokens in ref -> None
        assert_eq!(class_error(&r, &h, |w| ["tokio"].contains(&w)), None);
    }
}
