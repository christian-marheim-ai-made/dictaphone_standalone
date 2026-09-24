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
//! The hardening settings (PLAN §5) come from the one list in [`super::params::DecodeParams`] — the
//! recording's forced language, no prior-context carryover (`-mc 0`, the anti-repetition-loop
//! lever), no-speech / logprob / entropy thresholds, temperature fallback, beam search, suppressed
//! non-speech tokens, an initial prompt in the recording's language, and Silero VAD (`--vad`) when a
//! VAD model is configured — and `EngineInfo.flags` is rendered from that same list, so a transcript
//! records exactly what was run. The GPU is used by default (a prebuilt cuBLAS binary needs only the
//! NVIDIA driver); the CPU-only engine from `tools/make-cpu-engine.ps1` never touches it.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{bail, Context};
use chrono::Utc;
use serde::Deserialize;
use wait_timeout::ChildExt;

use super::params::DecodeParams;
use super::{TranscribeOpts, Transcriber};
use crate::config::WhisperCliConfig;
use crate::transcript::model::{EngineInfo, RawTranscript, Segment, Token};

pub struct WhisperCliTranscriber {
    cfg: WhisperCliConfig,
    /// `v<version>-cli`, probed from the binary once (SI-8).
    version: OnceLock<String>,
}

impl WhisperCliTranscriber {
    pub fn new(cfg: WhisperCliConfig) -> Self {
        WhisperCliTranscriber { cfg, version: OnceLock::new() }
    }

    fn model_name(&self) -> String {
        self.cfg
            .model
            .file_name()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| self.cfg.model.to_string_lossy().to_string())
    }

    /// The model's identity for every transcript: `sha256:<hex>` when a `<model>.provenance.json`
    /// sidecar verified the file (and its recorded size still matches), else the cheap `size:<n>`
    /// drift fingerprint (hashing a multi-GB model on every run is not worth it).
    fn model_fingerprint(&self) -> Option<String> {
        let size = std::fs::metadata(&self.cfg.model).ok()?.len();
        Some(match sidecar_sha256(&self.cfg.model, size) {
            Some(hex) => format!("sha256:{hex}"),
            None => format!("size:{size}"),
        })
    }

    /// The version the binary reports about itself, in the format transcripts have always carried
    /// (`v1.9.1-cli`); `unknown-cli` if the probe fails.
    fn engine_version(&self) -> String {
        self.version
            .get_or_init(|| {
                probe_version(&self.cfg.binary)
                    .map(|v| format!("v{v}-cli"))
                    .unwrap_or_else(|| "unknown-cli".to_string())
            })
            .clone()
    }

    fn params(&self, opts: &TranscribeOpts) -> DecodeParams {
        DecodeParams::hardened(opts.language, opts.prompt(), self.cfg.threads, self.cfg.vad_model.is_some())
    }

    fn engine_info(&self, language: &str, params: &DecodeParams) -> EngineInfo {
        EngineInfo {
            name: "whisper.cpp".to_string(),
            model: self.model_name(),
            model_id: None,
            model_sha256: self.model_fingerprint(),
            engine_version: Some(self.engine_version()),
            flags: params.display(),
            language: language.to_string(),
        }
    }

    /// The full argument vector for one run (everything after the binary name).
    fn command_args(&self, params: &DecodeParams, out_base: &Path, wav_path: &Path) -> Vec<std::ffi::OsString> {
        let mut args: Vec<std::ffi::OsString> = vec!["-m".into(), self.cfg.model.clone().into()];
        // Whisper mimics the initial prompt's style: a bare comma-list suppresses punctuation and
        // casing in the output, so the language pack phrases the glossary as a punctuated sentence.
        args.extend(params.cli_args().into_iter().map(Into::into));
        if let Some(vad) = &self.cfg.vad_model {
            args.push("-vm".into());
            args.push(vad.clone().into());
        }
        args.push("-ojf".into());
        args.push("-of".into());
        args.push(out_base.as_os_str().to_owned());
        args.push(wav_path.as_os_str().to_owned());
        args
    }
}

/// The verified sha256 recorded in `<model>.provenance.json` (the sidecar format of
/// `D:\dictaphone\models` and `D:\CodingModels`), if the sidecar says PASS and its byte count still
/// matches the file.
pub fn sidecar_sha256(model: &Path, size: u64) -> Option<String> {
    let mut sidecar = model.as_os_str().to_owned();
    sidecar.push(".provenance.json");
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(PathBuf::from(sidecar)).ok()?).ok()?;
    let integrity = v.get("integrity")?;
    if integrity.get("bytes")?.as_u64()? != size || integrity.get("verdict")?.as_str()? != "PASS" {
        return None;
    }
    integrity.get("sha256_local_verified")?.as_str().map(str::to_string)
}

/// Ask a whisper.cpp binary for its version (`--version`). The probe runs with
/// `CUDA_VISIBLE_DEVICES=-1`, so even a cuBLAS build sees no GPU and cannot touch it, and it is
/// killed if it has not answered within 10 s.
pub fn probe_version(binary: &Path) -> Option<String> {
    let mut child = Command::new(binary)
        .arg("--version")
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    if child.wait_timeout(Duration::from_secs(10)).ok()?.is_none() {
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }
    let mut text = String::new();
    if let Some(mut out) = child.stdout.take() {
        let _ = out.read_to_string(&mut text);
    }
    if let Some(mut err) = child.stderr.take() {
        let _ = err.read_to_string(&mut text);
    }
    parse_version(&text)
}

fn parse_version(text: &str) -> Option<String> {
    text.lines()
        .find_map(|l| l.trim().strip_prefix("whisper.cpp version:").map(|v| v.trim().to_string()))
        .filter(|v| !v.is_empty())
}

impl Transcriber for WhisperCliTranscriber {
    fn describe(&self, opts: &TranscribeOpts) -> EngineInfo {
        self.engine_info(opts.language.code(), &self.params(opts))
    }

    fn transcribe(&self, wav_path: &Path, opts: &TranscribeOpts) -> anyhow::Result<RawTranscript> {
        let out_base: PathBuf = opts.work_dir.join("whisper_out");
        let json_path = opts.work_dir.join("whisper_out.json");
        let log_path = opts.work_dir.join("whisper_run.log");
        // Fresh scratch each run.
        let _ = std::fs::remove_file(&json_path);

        let params = self.params(opts);
        let mut cmd = Command::new(&self.cfg.binary);
        cmd.args(self.command_args(&params, &out_base, wav_path));
        tracing::info!(
            model = %self.model_name(),
            language = %opts.language,
            flags = %params.display().join(" "),
            "whisper-cli: starting run"
        );

        // Redirect all console output to a log file (avoids pipe-buffer deadlock on long audio while
        // we enforce the timeout; preserves diagnostics on failure).
        let log = File::create(&log_path).context("create whisper log")?;
        let log_err = log.try_clone().context("clone whisper log")?;
        cmd.stdout(Stdio::from(log)).stderr(Stdio::from(log_err));

        let mut child = cmd.spawn().with_context(|| {
            format!("failed to launch whisper-cli at {}", self.cfg.binary.display())
        })?;
        // Like the resident servers: if the app dies (even killed), this recognizer dies with it —
        // it is also the fallback that takes a job when a resident cannot start.
        super::jobobject::bind_to_app_lifetime(&child);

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
                engine: self.engine_info(opts.language.code(), &params),
                segments: Vec::new(),
                created_at: Utc::now(),
                language_probe: None,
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
            .unwrap_or_else(|| opts.language.code().to_string());

        let segments = map_segments(&parsed);
        let _ = std::fs::remove_file(&json_path);

        Ok(RawTranscript {
            engine: self.engine_info(&language, &params),
            segments,
            created_at: Utc::now(),
            language_probe: None,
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
                model_no_speech_prob: None,
                avg_logprob: None,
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
    use crate::transcript::lang::Lang;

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

    fn transcriber() -> WhisperCliTranscriber {
        WhisperCliTranscriber::new(WhisperCliConfig {
            binary: PathBuf::from("does-not-exist/whisper-cli.exe"),
            model: PathBuf::from("models/ggml-large-v3.bin"),
            vad_model: Some(PathBuf::from("models/ggml-silero-v5.1.2.bin")),
            threads: 15,
        })
    }

    fn opts(language: Lang) -> TranscribeOpts {
        TranscribeOpts {
            language,
            glossary: vec!["Tokio".into()],
            timeout: Duration::from_secs(1),
            work_dir: PathBuf::from("work"),
            language_probe: false,
        }
    }

    /// PLAN §18 row 9, closed: what `describe()` reports IS what a run is launched with — both come
    /// from the same `DecodeParams`, for every language.
    #[test]
    fn describe_reports_the_flags_the_command_line_runs() {
        let t = transcriber();
        for lang in Lang::ALL {
            let o = opts(lang);
            let info = t.describe(&o);
            assert_eq!(info.language, lang.code());
            assert!(info.flags.contains(&format!("-l {}", lang.code())), "{:?}", info.flags);
            let args: Vec<String> = t
                .command_args(&t.params(&o), Path::new("out"), Path::new("in.wav"))
                .iter()
                .map(|a| a.to_string_lossy().to_string())
                .collect();
            // Every recorded flag appears in the argument vector, in order.
            let mut pos = 0;
            for shown in &info.flags {
                let flag = shown.split(' ').next().unwrap();
                let at = args[pos..].iter().position(|a| a == flag).map(|p| p + pos);
                assert!(at.is_some(), "{flag} recorded but not run: {args:?}");
                pos = at.unwrap() + 1;
            }
        }
    }

    #[test]
    fn a_norwegian_run_sends_the_norwegian_prompt() {
        let t = transcriber();
        let args: Vec<String> = t
            .command_args(&t.params(&opts(Lang::No)), Path::new("out"), Path::new("in.wav"))
            .iter()
            .map(|a| a.to_string_lossy().to_string())
            .collect();
        let i = args.iter().position(|a| a == "--prompt").expect("prompt sent");
        assert!(args[i + 1].starts_with("Dette er en diktering på norsk bokmål"), "{}", args[i + 1]);
        assert_eq!(args[args.iter().position(|a| a == "-l").unwrap() + 1], "no");
    }

    #[test]
    fn a_verified_provenance_sidecar_names_the_model_by_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("nb-whisper-large.bin");
        std::fs::write(&model, b"0123456789").unwrap();
        let sidecar = dir.path().join("nb-whisper-large.bin.provenance.json");
        std::fs::write(&sidecar, r#"{"integrity":{"bytes":10,"verdict":"PASS","sha256_local_verified":"abc123"}}"#).unwrap();
        assert_eq!(sidecar_sha256(&model, 10).as_deref(), Some("abc123"));
        assert_eq!(sidecar_sha256(&model, 11), None, "a file that changed size is not the verified file");
        std::fs::write(&sidecar, r#"{"integrity":{"bytes":10,"verdict":"FAIL","sha256_local_verified":"abc123"}}"#).unwrap();
        assert_eq!(sidecar_sha256(&model, 10), None);
        let t = WhisperCliTranscriber::new(WhisperCliConfig { binary: "x".into(), model: model.clone(), vad_model: None, threads: 1 });
        assert_eq!(t.model_fingerprint().as_deref(), Some("size:10"), "no PASS sidecar -> size fingerprint");
    }

    #[test]
    fn version_is_parsed_from_the_banner_and_a_missing_binary_is_unknown() {
        let banner = "whisper.cpp version: 1.9.1\nload_backend: loaded CPU backend from x.dll\n";
        assert_eq!(parse_version(banner).as_deref(), Some("1.9.1"));
        assert_eq!(parse_version("nothing here"), None);
        assert_eq!(transcriber().engine_version(), "unknown-cli");
    }
}
