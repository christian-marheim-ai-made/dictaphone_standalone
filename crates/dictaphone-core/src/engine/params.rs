//! The ONE hardening list (PLAN-NORWEGIAN-INTEGRATION L3).
//!
//! Every recognition knob the dictaphone sets lives in [`DecodeParams`] and is rendered from here:
//! the `whisper-cli` argument vector, and the human-readable list stamped into
//! `EngineInfo.flags` on every transcript. Because both come from the same value, what a transcript
//! says was run is what was run — the gap PLAN §18 row 9 recorded (a `describe()` with its own
//! hard-coded list) cannot reopen.
//!
//! The values are the hardening set of PLAN §5, verified against whisper.cpp 1.9.1: forced language,
//! no prior-text carryover (`-mc 0`, the anti-repetition-loop lever), the no-speech / logprob /
//! entropy thresholds, temperature fallback, beam search 5/5, suppressed non-speech tokens, an
//! initial prompt in the recording's language, and Silero VAD when a VAD model is configured.

use crate::transcript::lang::Lang;

#[derive(Clone, Debug, PartialEq)]
pub struct DecodeParams {
    pub language: Lang,
    /// Initial prompt (the language pack's sentence around the glossary), if any.
    pub prompt: Option<String>,
    /// 0 = no prior-text carryover between windows (anti-repetition-loop lever).
    pub max_context: i32,
    pub no_speech_thold: f32,
    pub logprob_thold: f32,
    pub entropy_thold: f32,
    pub temperature: f32,
    pub temperature_inc: f32,
    pub beam_size: i32,
    pub best_of: i32,
    pub suppress_nst: bool,
    pub threads: usize,
    /// Run Silero VAD before decoding (needs a VAD model; the path is engine configuration).
    pub vad: bool,
}

impl DecodeParams {
    /// The dictaphone's hardened decode settings for one run.
    pub fn hardened(language: Lang, prompt: Option<String>, threads: usize, vad: bool) -> Self {
        DecodeParams {
            language,
            prompt,
            max_context: 0,
            no_speech_thold: 0.60,
            logprob_thold: -1.00,
            entropy_thold: 2.40,
            temperature: 0.00,
            temperature_inc: 0.20,
            beam_size: 5,
            best_of: 5,
            suppress_nst: true,
            threads,
            vad,
        }
    }

    /// `(flag, value)` pairs in the order the CLI has always received them. The prompt's value is
    /// the real prompt; [`Self::display`] redacts it.
    fn pairs(&self) -> Vec<(&'static str, Option<String>)> {
        let mut v: Vec<(&'static str, Option<String>)> = vec![
            ("-l", Some(self.language.code().to_string())),
            ("-mc", Some(self.max_context.to_string())),
            ("-nth", Some(format!("{:.2}", self.no_speech_thold))),
            ("-lpt", Some(format!("{:.2}", self.logprob_thold))),
            ("-et", Some(format!("{:.2}", self.entropy_thold))),
            ("-tp", Some(format!("{:.2}", self.temperature))),
            ("-tpi", Some(format!("{:.2}", self.temperature_inc))),
            ("-bs", Some(self.beam_size.to_string())),
            ("-bo", Some(self.best_of.to_string())),
        ];
        if self.suppress_nst {
            v.push(("-sns", None));
        }
        v.push(("-t", Some(self.threads.to_string())));
        if let Some(p) = &self.prompt {
            v.push(("--prompt", Some(p.clone())));
        }
        if self.vad {
            v.push(("--vad", None));
        }
        v
    }

    /// The `whisper-cli` arguments for these settings (the caller adds `-m`, `-vm`, output and
    /// input paths).
    pub fn cli_args(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (flag, value) in self.pairs() {
            out.push(flag.to_string());
            if let Some(v) = value {
                out.push(v);
            }
        }
        out
    }

    /// The same settings as `whisper-server` `/inference` form fields (verified against the v1.9.1
    /// server source: every one is a per-request field, and each request starts from the server's
    /// defaults — which differ from the CLI's, so every value is sent explicitly). `split_on_word`
    /// is server-only: the server forces 60-character segments and this keeps the cuts on word
    /// boundaries. `vad` needs the server to have been started with `-vm`.
    pub fn form_fields(&self) -> Vec<(&'static str, String)> {
        let mut f: Vec<(&'static str, String)> = vec![
            ("language", self.language.code().to_string()),
            ("max_context", self.max_context.to_string()),
            ("no_speech_thold", format!("{:.2}", self.no_speech_thold)),
            ("logprob_thold", format!("{:.2}", self.logprob_thold)),
            ("entropy_thold", format!("{:.2}", self.entropy_thold)),
            ("temperature", format!("{:.2}", self.temperature)),
            ("temperature_inc", format!("{:.2}", self.temperature_inc)),
            ("beam_size", self.beam_size.to_string()),
            ("best_of", self.best_of.to_string()),
            ("suppress_nst", self.suppress_nst.to_string()),
            ("vad", self.vad.to_string()),
            ("split_on_word", "true".to_string()),
        ];
        if let Some(p) = &self.prompt {
            f.push(("prompt", p.clone()));
        }
        f
    }

    /// The list recorded in `EngineInfo.flags`: one `"flag value"` string per setting, with the
    /// prompt text redacted to `<glossary>` (it can be long and it is reproducible from the
    /// language pack + glossary).
    pub fn display(&self) -> Vec<String> {
        self.pairs()
            .into_iter()
            .map(|(flag, value)| match (flag, value) {
                ("--prompt", Some(_)) => "--prompt <glossary>".to_string(),
                (f, Some(v)) => format!("{f} {v}"),
                (f, None) => f.to_string(),
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ISOLATION ROW (S1): English settings render exactly the flag list real transcripts carried
    /// before this module existed (copied from `raw.json` of the 2026-07-19 laptop recordings).
    #[test]
    fn english_display_matches_the_pre_s1_engine_flags() {
        let p = DecodeParams::hardened(Lang::En, Some("x".into()), 15, true);
        let want = [
            "-l en", "-mc 0", "-nth 0.60", "-lpt -1.00", "-et 2.40", "-tp 0.00", "-tpi 0.20",
            "-bs 5", "-bo 5", "-sns", "-t 15", "--prompt <glossary>", "--vad",
        ];
        assert_eq!(p.display(), want);
    }

    /// ISOLATION ROW (S1): the English argument vector is the one the adapter always built.
    #[test]
    fn english_cli_args_match_the_pre_s1_command_line() {
        let prompt = "This is a clearly punctuated, properly capitalized dictation. Vocabulary: Tokio.";
        let p = DecodeParams::hardened(Lang::En, Some(prompt.into()), 8, true);
        let want: Vec<String> = [
            "-l", "en", "-mc", "0", "-nth", "0.60", "-lpt", "-1.00", "-et", "2.40", "-tp", "0.00",
            "-tpi", "0.20", "-bs", "5", "-bo", "5", "-sns", "-t", "8", "--prompt", prompt, "--vad",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(p.cli_args(), want);
    }

    /// The server gets the same hardening as the CLI, field for field (L3: one list, two renderings).
    #[test]
    fn server_form_fields_carry_every_cli_setting() {
        let p = DecodeParams::hardened(Lang::No, Some("Ordliste: Tokio.".into()), 8, true);
        let f: std::collections::BTreeMap<&str, String> = p.form_fields().into_iter().collect();
        assert_eq!(f["language"], "no");
        assert_eq!(f["max_context"], "0");
        assert_eq!(f["no_speech_thold"], "0.60");
        assert_eq!(f["logprob_thold"], "-1.00");
        assert_eq!(f["entropy_thold"], "2.40");
        assert_eq!(f["temperature"], "0.00");
        assert_eq!(f["temperature_inc"], "0.20");
        assert_eq!(f["beam_size"], "5");
        assert_eq!(f["best_of"], "5");
        assert_eq!(f["suppress_nst"], "true");
        assert_eq!(f["vad"], "true");
        assert_eq!(f["prompt"], "Ordliste: Tokio.");
    }

    #[test]
    fn norwegian_run_asks_for_its_own_language_and_drops_absent_options() {
        let p = DecodeParams::hardened(Lang::Nn, None, 4, false);
        let args = p.cli_args();
        assert_eq!(&args[..2], ["-l", "nn"]);
        assert!(!args.iter().any(|a| a == "--prompt" || a == "--vad"));
        assert!(p.display().contains(&"-l nn".to_string()));
    }
}
