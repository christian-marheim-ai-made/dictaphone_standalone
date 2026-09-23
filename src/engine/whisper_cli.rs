//! Real engine: whisper.cpp driven as an isolated subprocess (`whisper-cli.exe`).
//!
//! Flag spellings and the JSON schema below are pinned to whisper.cpp **v1.9.1** (verified against
//! source). Two facts about the stock CLI shape this adapter:
//!
//! * `-ojf` writes full JSON to a **file** (`<-of base>.json`), not stdout. We read that file.
//! * The JSON carries per-token probability `p` but **not** per-segment `no_speech_prob` or
//!   `avg_logprob`. So we derive segment confidence from the mean token probability, and leave
//!   `no_speech_prob = 0` here — the job pipeline fills it from ground-truth audio energy instead.
//!
//! Hardening flags applied (PLAN §5): force English (`-l en`), disable prior-context carryover
//! (`-mc 0`, the anti-repetition-loop lever), no-speech / logprob / entropy thresholds, temperature
//! fallback, beam search, suppress non-speech tokens, an initial-prompt glossary, and Silero VAD
//! (`--vad`) when a VAD model is configured. The GPU is used by default (a prebuilt cuBLAS binary
//! needs only the NVIDIA driver).

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{bail, Context};
use chrono::Utc;
use serde::Deserialize;
use wait_timeout::ChildExt;

use super::{TranscribeOpts, Transcriber};
use crate::config::WhisperCliConfig;
use crate::transcript::model::{EngineInfo, RawTranscript, Segment, Token};

pub struct WhisperCliTranscriber {
    cfg: WhisperCliConfig,
}

impl WhisperCliTranscriber {
    pub fn new(cfg: WhisperCliConfig) -> Self {
        WhisperCliTranscriber { cfg }
    }

    fn model_name(&self) -> String {
        self.cfg
            .model
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| self.cfg.model.to_string_lossy().to_string())
    }

    /// Cheap drift fingerprint (full sha256 of a multi-GB model each run is not worth it for a
    /// single-user local tool; file size changing is a strong enough "the model changed" signal).
    fn model_fingerprint(&self) -> Option<String> {
        std::fs::metadata(&self.cfg.model).ok().map(|m| format!("size:{}", m.len()))
    }

    fn engine_info(&self, language: &str, flags: Vec<String>) -> EngineInfo {
        EngineInfo {
            name: "whisper.cpp".to_string(),
            model: self.model_name(),
            model_sha256: self.model_fingerprint(),
            engine_version: Some("v1.9.1-cli".to_string()),
            flags,
            language: language.to_string(),
        }
    }

    /// The hardening flag set (recorded on every transcript for reproducibility/drift detection).
    fn hardening_flags(&self, opts: &TranscribeOpts) -> Vec<String> {
        let mut f = vec![
            format!("-l {}", opts.language),
            "-mc 0".into(),   // max-context 0: no prior-text carryover (anti-loop)
            "-nth 0.60".into(),
            "-lpt -1.00".into(),
            "-et 2.40".into(),
            "-tp 0.00".into(),
            "-tpi 0.20".into(),
            "-bs 5".into(),
            "-bo 5".into(),
            "-sns".into(),
            format!("-t {}", self.cfg.threads),
        ];
        if !opts.glossary.is_empty() {
            f.push("--prompt <glossary>".into());
        }
        if self.cfg.vad_model.is_some() {
            f.push("--vad".into());
        }
        f
    }
}

impl Transcriber for WhisperCliTranscriber {
    fn describe(&self) -> EngineInfo {
        let mut flags = vec![
            "-l en".into(),
            "-mc 0".into(),
            "-sns".into(),
            "-ojf".into(),
        ];
        if self.cfg.vad_model.is_some() {
            flags.push("--vad".into());
        }
        self.engine_info("en", flags)
    }

    fn transcribe(&self, wav_path: &Path, opts: &TranscribeOpts) -> anyhow::Result<RawTranscript> {
        let out_base: PathBuf = opts.work_dir.join("whisper_out");
        let json_path = opts.work_dir.join("whisper_out.json");
        let log_path = opts.work_dir.join("whisper_run.log");
        // Fresh scratch each run.
        let _ = std::fs::remove_file(&json_path);

        let mut cmd = Command::new(&self.cfg.binary);
        cmd.arg("-m").arg(&self.cfg.model);
        cmd.args(["-l", &opts.language]);
        cmd.args(["-mc", "0"]);
        cmd.args(["-nth", "0.60"]);
        cmd.args(["-lpt", "-1.00"]);
        cmd.args(["-et", "2.40"]);
        cmd.args(["-tp", "0.00"]);
        cmd.args(["-tpi", "0.20"]);
        cmd.args(["-bs", "5"]);
        cmd.args(["-bo", "5"]);
        cmd.arg("-sns");
        cmd.args(["-t", &self.cfg.threads.to_string()]);
        if !opts.glossary.is_empty() {
            // Whisper mimics the initial prompt's style: a bare comma-list suppresses punctuation
            // and casing in the output, so phrase the glossary as a well-punctuated sentence.
            let prompt = format!(
                "This is a clearly punctuated, properly capitalized dictation. Vocabulary: {}.",
                opts.glossary.join(", ")
            );
            cmd.args(["--prompt", &prompt]);
        }
        if let Some(vad) = &self.cfg.vad_model {
            cmd.arg("--vad").arg("-vm").arg(vad);
        }
        cmd.arg("-ojf");
        cmd.arg("-of").arg(&out_base);
        cmd.arg(wav_path);

        // Redirect all console output to a log file (avoids pipe-buffer deadlock on long audio while
        // we enforce the timeout; preserves diagnostics on failure).
        let log = File::create(&log_path).context("create whisper log")?;
        let log_err = log.try_clone().context("clone whisper log")?;
        cmd.stdout(Stdio::from(log)).stderr(Stdio::from(log_err));

        let mut child = cmd.spawn().with_context(|| {
            format!("failed to launch whisper-cli at {}", self.cfg.binary.display())
        })?;

        match child.wait_timeout(opts.timeout).context("waiting for whisper-cli")? {
            Some(status) => {
                if !status.success() {
                    let tail = read_tail(&log_path, 2000);
                    bail!("whisper-cli exited with {status}. Log tail:\n{tail}");
                }
            }
            None => {
                let _ = child.kill();
                let _ = child.wait();
                bail!(
                    "whisper-cli exceeded the {}s timeout and was killed",
                    opts.timeout.as_secs()
                );
            }
        }

        // VAD can legitimately find no speech at all (e.g. a silent clip), in which case whisper
        // may write no JSON. Treat that as an empty transcript, not an error.
        if !json_path.exists() {
            return Ok(RawTranscript {
                engine: self.engine_info(&opts.language, self.hardening_flags(opts)),
                segments: Vec::new(),
                created_at: Utc::now(),
            });
        }

        let json = std::fs::read_to_string(&json_path)
            .with_context(|| format!("reading whisper JSON at {}", json_path.display()))?;
        let parsed: CliJson =
            serde_json::from_str(&json).context("parsing whisper-cli JSON output")?;

        let language = parsed
            .result
            .as_ref()
            .and_then(|r| r.language.clone())
            .unwrap_or_else(|| opts.language.clone());

        let segments = map_segments(&parsed);
        let _ = std::fs::remove_file(&json_path);

        Ok(RawTranscript {
            engine: self.engine_info(&language, self.hardening_flags(opts)),
            segments,
            created_at: Utc::now(),
        })
    }
}

/// Map the CLI JSON into engine-neutral segments, deriving `avg_prob` from token probabilities.
fn map_segments(parsed: &CliJson) -> Vec<Segment> {
    parsed
        .transcription
        .iter()
        .enumerate()
        .map(|(index, s)| {
            let tokens: Vec<Token> = s
                .tokens
                .iter()
                .filter(|t| !is_special(&t.text))
                .map(|t| Token { text: t.text.clone(), prob: t.p })
                .collect();
            let avg_prob = if tokens.is_empty() {
                0.0
            } else {
                tokens.iter().map(|t| t.prob).sum::<f32>() / tokens.len() as f32
            };
            Segment {
                index,
                text: s.text.clone(),
                t0_ms: s.offsets.from,
                t1_ms: s.offsets.to,
                no_speech_prob: 0.0, // not in CLI JSON; filled from audio energy by the job pipeline
                avg_prob,
                tokens,
            }
        })
        .collect()
}

/// whisper special tokens look like `[_BEG_]`, `[_TT_123]`, etc. Exclude from confidence math.
fn is_special(text: &str) -> bool {
    let t = text.trim();
    t.starts_with("[_") || t.starts_with("<|")
}

fn read_tail(path: &Path, max: usize) -> String {
    match std::fs::read_to_string(path) {
        Ok(s) => {
            if s.len() > max {
                // Advance to a UTF-8 char boundary — the log carries multibyte text (transcribed
                // names, the echoed glossary), and byte-slicing mid-codepoint would panic on the
                // very failure path whose diagnostic we're trying to preserve.
                let mut start = s.len() - max;
                while start < s.len() && !s.is_char_boundary(start) {
                    start += 1;
                }
                s[start..].to_string()
            } else {
                s
            }
        }
        Err(_) => "<no log>".to_string(),
    }
}

// --- whisper-cli v1.9.1 full-JSON schema (only the fields we use) ---

#[derive(Debug, Deserialize)]
struct CliJson {
    #[serde(default)]
    result: Option<CliResult>,
    #[serde(default)]
    transcription: Vec<CliSeg>,
}

#[derive(Debug, Deserialize)]
struct CliResult {
    #[serde(default)]
    language: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CliSeg {
    offsets: CliOffsets,
    #[serde(default)]
    text: String,
    #[serde(default)]
    tokens: Vec<CliToken>,
}

#[derive(Debug, Deserialize)]
struct CliOffsets {
    from: i64,
    to: i64,
}

#[derive(Debug, Deserialize)]
struct CliToken {
    #[serde(default)]
    text: String,
    #[serde(default)]
    p: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    // Shaped exactly like real whisper-cli v1.9.1 `-ojf` output (captured from ggml-large-v3 on
    // jfk.wav): a leading `[_BEG_]` special token, per-token `p`, ms offsets, plus a compact
    // second segment. Guards the parser + confidence math against silent drift.
    const SAMPLE: &str = r#"{
      "systeminfo": "WHISPER : CUDA = 1",
      "model": { "type": "large" },
      "params": { "model": "ggml-large-v3.bin", "language": "en", "translate": false },
      "result": { "language": "en" },
      "transcription": [
        {
          "timestamps": { "from": "00:00:00,000", "to": "00:00:03,000" },
          "offsets": { "from": 0, "to": 3000 },
          "text": " And so, my fellow Americans,",
          "tokens": [
            { "text": "[_BEG_]", "id": 50365, "p": 0.264, "t_dtw": -1 },
            { "text": " And", "id": 400, "p": 0.88, "t_dtw": -1 },
            { "text": " so", "id": 370, "p": 0.92, "t_dtw": -1 }
          ]
        },
        {
          "offsets": { "from": 8190, "to": 11000 },
          "text": " Ask what you can do for your country.",
          "tokens": [
            { "text": " Ask", "id": 1, "p": 1.0 },
            { "text": " country", "id": 2, "p": 1.0 }
          ]
        }
      ]
    }"#;

    #[test]
    fn parses_real_shaped_json() {
        let parsed: CliJson = serde_json::from_str(SAMPLE).expect("parse");
        let segs = map_segments(&parsed);
        assert_eq!(segs.len(), 2);

        // Offsets map to ms; text preserved verbatim.
        assert_eq!(segs[0].t0_ms, 0);
        assert_eq!(segs[0].t1_ms, 3000);
        assert_eq!(segs[0].text, " And so, my fellow Americans,");

        // The [_BEG_] special token is excluded from avg_prob; mean of 0.88 and 0.92 = 0.90.
        assert_eq!(segs[0].tokens.len(), 2, "special token filtered out");
        assert!((segs[0].avg_prob - 0.90).abs() < 1e-4, "avg_prob = {}", segs[0].avg_prob);
        assert!((segs[1].avg_prob - 1.0).abs() < 1e-4);

        // no_speech_prob is not in CLI JSON — left 0.0 here (filled from audio energy downstream).
        assert_eq!(segs[0].no_speech_prob, 0.0);
    }

    #[test]
    fn segment_with_only_special_tokens_has_zero_confidence() {
        let json = r#"{ "result": {"language":"en"},
          "transcription": [ { "offsets": {"from":0,"to":100}, "text": "", "tokens": [
            { "text": "[_BEG_]", "p": 0.3 }, { "text": "[_TT_50]", "p": 0.1 } ] } ] }"#;
        let parsed: CliJson = serde_json::from_str(json).unwrap();
        let segs = map_segments(&parsed);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].tokens.len(), 0);
        assert_eq!(segs[0].avg_prob, 0.0, "no usable tokens => 0, not NaN");
    }

    #[test]
    fn is_special_matches_whisper_markers() {
        assert!(is_special("[_BEG_]"));
        assert!(is_special(" [_TT_120]"));
        assert!(is_special("<|endoftext|>"));
        assert!(!is_special(" And"));
        assert!(!is_special("country."));
    }
}
