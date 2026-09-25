//! Recording scripts — the page's script panel (owner, 2026-09-25: "build the script panel in the
//! webapp"). A script is a prompts file in `bench::parse_prompts`'s format; the page shows it one line
//! at a time, and each recording made while it is open becomes that line's take. The take is saved
//! into the script's corpus folder exactly as `dictaphone bench-record` writes one — `<clip>.wav`
//! (16 kHz mono), `<clip>.txt`, and `<clip>.nn.txt` for a line with a Nynorsk reference — with the
//! same clip names (clip01, clip02, …), so `tools/command_bench.py` and `dictaphone bench` read
//! either recorder's output.
//!
//! All of the logic lives here: which files are scripts, where their takes go, which line is next,
//! resuming where a folder left off. The page only renders a [`ScriptState`] (the thin-view rule).

use std::path::{Path, PathBuf};

use serde::Serialize;
use uuid::Uuid;

use crate::bench::{parse_prompts, PromptLine};
use crate::transcript::lang::Lang;

/// A script the page can open.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ScriptFile {
    /// What to open it by: its path under the scripts folder, with `/` (`commands/record-no.txt`).
    pub name: String,
    /// The language its lines are spoken in, when the file name says (`…-no.txt`).
    pub language: Option<Lang>,
    /// The folder its takes go to, under the bench folder (`commands-no`).
    pub corpus: String,
    /// How many lines it has.
    pub lines: usize,
}

/// One line to say.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ScriptLine {
    pub clip: String,
    pub guidance: String,
    pub text: String,
}

/// The take saved last.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ScriptTake {
    pub clip: String,
    pub text: String,
    pub recording_id: Uuid,
}

/// Everything the page shows about the open script.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ScriptState {
    pub name: String,
    pub language: Option<Lang>,
    /// The corpus folder on disk.
    pub corpus: String,
    /// The line the next take is for (0-based); equal to `total` when every line has been passed.
    pub index: usize,
    pub total: usize,
    /// The line to say now; `None` at the end.
    pub current: Option<ScriptLine>,
    /// Lines with a take in the corpus folder (this session or an earlier one).
    pub saved: usize,
    pub last: Option<ScriptTake>,
}

/// An open script.
pub struct Script {
    file: ScriptFile,
    lines: Vec<PromptLine>,
    corpus: PathBuf,
    index: usize,
    last: Option<ScriptTake>,
}

/// The scripts under `dir`: files named `record-*.txt` or `bench-prompts-*.txt` in it or one folder
/// down, that hold at least one line. Anything else (a transcript reference such as
/// `trades_think_aloud.txt`) is not a script. Sorted by name.
pub fn list(dir: &Path) -> Vec<ScriptFile> {
    let mut found = Vec::new();
    let mut visit = |folder: &Path, prefix: Option<&str>| {
        let Ok(entries) = std::fs::read_dir(folder) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()).map(str::to_string) else { continue };
            if !path.is_file() || script_stem(&file_name).is_none() {
                continue;
            }
            let Ok(content) = std::fs::read_to_string(&path) else { continue };
            let lines = parse_prompts(&content).len();
            if lines == 0 {
                continue;
            }
            let name = match prefix {
                Some(p) => format!("{p}/{file_name}"),
                None => file_name.clone(),
            };
            found.push(ScriptFile { language: language_of(&file_name), corpus: corpus_name(&name), name, lines });
        }
    };
    visit(dir, None);
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if let Some(sub) = path.file_name().and_then(|n| n.to_str()) {
                    visit(&path, Some(sub));
                }
            }
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

/// `record-no.txt` → `no`, `bench-prompts-en.txt` → `en`; `None` for any other file.
fn script_stem(file_name: &str) -> Option<&str> {
    let stem = file_name.strip_suffix(".txt")?;
    stem.strip_prefix("record-").or_else(|| stem.strip_prefix("bench-prompts-")).filter(|s| !s.is_empty())
}

/// The language a script's file name ends with (`…-no.txt`, `…-nn.txt`, `…-en.txt`).
fn language_of(file_name: &str) -> Option<Lang> {
    match file_name.strip_suffix(".txt")?.rsplit('-').next()? {
        "no" => Some(Lang::No),
        "nn" => Some(Lang::Nn),
        "en" => Some(Lang::En),
        _ => None,
    }
}

/// Where a script's takes go, under the bench folder: `commands/record-no.txt` → `commands-no`,
/// `bench-prompts-no.txt` → `no` (the folders the README and `bench-record` use).
fn corpus_name(name: &str) -> String {
    let (folder, file_name) = match name.rsplit_once('/') {
        Some((f, n)) => (Some(f), n),
        None => (None, name),
    };
    let stem = script_stem(file_name).unwrap_or(file_name);
    match folder {
        Some(f) => format!("{f}-{stem}"),
        None => stem.to_string(),
    }
}

impl Script {
    /// Open the script called `name` — one of [`list`]'s names, and nothing else, so a name can never
    /// reach outside the scripts folder. The next line is the first one whose take is not in the
    /// corpus folder yet: a session that stopped half-way picks up where it left off.
    pub fn open(scripts_dir: &Path, bench_dir: &Path, name: &str) -> Result<Script, String> {
        let file = list(scripts_dir)
            .into_iter()
            .find(|f| f.name == name)
            .ok_or_else(|| format!("no script named {name:?}: pick one from the list"))?;
        let path = scripts_dir.join(name.replace('/', std::path::MAIN_SEPARATOR_STR));
        let content = std::fs::read_to_string(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
        let lines = parse_prompts(&content);
        let corpus = bench_dir.join(&file.corpus);
        let index = lines.iter().position(|l| !corpus.join(format!("{}.wav", l.name)).exists()).unwrap_or(lines.len());
        tracing::info!(script = %name, corpus = %corpus.display(), index, total = lines.len(), "script: opened");
        Ok(Script { file, lines, corpus, index, last: None })
    }

    pub fn state(&self) -> ScriptState {
        let current = self.lines.get(self.index).map(|l| ScriptLine {
            clip: l.name.clone(),
            guidance: l.guidance.clone(),
            text: l.text.clone(),
        });
        ScriptState {
            name: self.file.name.clone(),
            language: self.file.language,
            corpus: self.corpus.display().to_string(),
            index: self.index,
            total: self.lines.len(),
            current,
            saved: self.lines.iter().filter(|l| self.corpus.join(format!("{}.wav", l.name)).exists()).count(),
            last: self.last.clone(),
        }
    }

    /// Save the recording whose canonical audio is `audio` as the current line's take, then move to
    /// the next line. A take for a line that has one already replaces it (redo).
    pub fn take(&mut self, audio: &Path, recording_id: Uuid) -> Result<ScriptState, String> {
        let line = self
            .lines
            .get(self.index)
            .ok_or("every line has been passed: go back a line (B) to redo one, or close the script")?;
        if !audio.exists() {
            return Err(format!("the recording has no audio to save ({})", audio.display()));
        }
        std::fs::create_dir_all(&self.corpus).map_err(|e| format!("creating {}: {e}", self.corpus.display()))?;
        let wav = self.corpus.join(format!("{}.wav", line.name));
        std::fs::copy(audio, &wav).map_err(|e| format!("saving {}: {e}", wav.display()))?;
        std::fs::write(self.corpus.join(format!("{}.txt", line.name)), &line.text)
            .map_err(|e| format!("saving {}.txt: {e}", line.name))?;
        if let Some(nn) = &line.nynorsk {
            std::fs::write(self.corpus.join(format!("{}.nn.txt", line.name)), nn)
                .map_err(|e| format!("saving {}.nn.txt: {e}", line.name))?;
        }
        tracing::info!(script = %self.file.name, clip = %line.name, %recording_id, "script: take saved");
        self.last = Some(ScriptTake { clip: line.name.clone(), text: line.text.clone(), recording_id });
        self.index += 1;
        Ok(self.state())
    }

    /// Go to a line (redo the previous one, skip one); past the end means finished.
    pub fn goto(&mut self, index: usize) -> ScriptState {
        self.index = index.min(self.lines.len());
        self.state()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCRIPT: &str = "# header\n\n# command: attack — take 1 of 2\nangrip\n# command: attack — take 2 of 2\nangrip\nSi hei. || Sei hei.\n# must NOT fire\nikke angrip\n";

    fn folders() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let root = tempfile::tempdir().unwrap();
        let scripts = root.path().join("fixtures");
        std::fs::create_dir_all(scripts.join("commands")).unwrap();
        std::fs::write(scripts.join("commands").join("record-no.txt"), SCRIPT).unwrap();
        std::fs::write(scripts.join("bench-prompts-no.txt"), "Hei.\n").unwrap();
        std::fs::write(scripts.join("trades_think_aloud.txt"), "a reference transcript, not a script\n").unwrap();
        std::fs::write(scripts.join("record-empty.txt"), "# only comments\n").unwrap();
        let bench = root.path().join("benchmark");
        (root, scripts, bench)
    }

    fn audio(dir: &Path, bytes: &[u8]) -> PathBuf {
        let p = dir.join(format!("{}.wav", Uuid::new_v4()));
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn only_named_scripts_with_lines_are_listed_with_their_language_and_folder() {
        let (_root, scripts, _bench) = folders();
        let files = list(&scripts);
        assert_eq!(
            files,
            vec![
                ScriptFile { name: "bench-prompts-no.txt".into(), language: Some(Lang::No), corpus: "no".into(), lines: 1 },
                ScriptFile { name: "commands/record-no.txt".into(), language: Some(Lang::No), corpus: "commands-no".into(), lines: 4 },
            ],
            "the transcript reference and the comment-only file are not scripts"
        );
    }

    #[test]
    fn a_name_that_is_not_listed_is_refused() {
        let (_root, scripts, bench) = folders();
        for name in ["nope.txt", "../fixtures/commands/record-no.txt", "trades_think_aloud.txt", "commands\\record-no.txt"] {
            let err = Script::open(&scripts, &bench, name).err().expect(name);
            assert!(err.starts_with("no script named"), "{name}: {err}");
        }
    }

    #[test]
    fn a_take_is_saved_as_the_current_line_and_the_script_moves_on() {
        let (root, scripts, bench) = folders();
        let mut s = Script::open(&scripts, &bench, "commands/record-no.txt").unwrap();
        let first = s.state();
        assert_eq!((first.index, first.total, first.saved), (0, 4, 0));
        assert_eq!(first.current.as_ref().unwrap().clip, "clip01");
        assert_eq!(first.current.as_ref().unwrap().guidance, "command: attack — take 1 of 2");

        let id = Uuid::new_v4();
        let after = s.take(&audio(root.path(), b"RIFF-one"), id).unwrap();
        let corpus = bench.join("commands-no");
        assert_eq!(std::fs::read(corpus.join("clip01.wav")).unwrap(), b"RIFF-one");
        assert_eq!(std::fs::read_to_string(corpus.join("clip01.txt")).unwrap(), "angrip");
        assert!(!corpus.join("clip01.nn.txt").exists(), "no Nynorsk reference on this line");
        assert_eq!((after.index, after.saved), (1, 1));
        assert_eq!(after.current.unwrap().clip, "clip02");
        assert_eq!(after.last, Some(ScriptTake { clip: "clip01".into(), text: "angrip".into(), recording_id: id }));
    }

    #[test]
    fn a_line_with_a_nynorsk_reference_saves_both() {
        let (root, scripts, bench) = folders();
        let mut s = Script::open(&scripts, &bench, "commands/record-no.txt").unwrap();
        s.goto(2);
        s.take(&audio(root.path(), b"RIFF"), Uuid::new_v4()).unwrap();
        let corpus = bench.join("commands-no");
        assert_eq!(std::fs::read_to_string(corpus.join("clip03.txt")).unwrap(), "Si hei.");
        assert_eq!(std::fs::read_to_string(corpus.join("clip03.nn.txt")).unwrap(), "Sei hei.");
    }

    #[test]
    fn redo_replaces_the_take_and_is_counted_once() {
        let (root, scripts, bench) = folders();
        let mut s = Script::open(&scripts, &bench, "commands/record-no.txt").unwrap();
        s.take(&audio(root.path(), b"first"), Uuid::new_v4()).unwrap();
        let back = s.goto(0);
        assert_eq!((back.index, back.saved), (0, 1));
        let again = s.take(&audio(root.path(), b"second"), Uuid::new_v4()).unwrap();
        assert_eq!(std::fs::read(bench.join("commands-no").join("clip01.wav")).unwrap(), b"second");
        assert_eq!((again.index, again.saved), (1, 1));
    }

    #[test]
    fn a_reopened_script_starts_at_the_first_line_without_a_take() {
        let (root, scripts, bench) = folders();
        let mut s = Script::open(&scripts, &bench, "commands/record-no.txt").unwrap();
        s.take(&audio(root.path(), b"a"), Uuid::new_v4()).unwrap();
        s.take(&audio(root.path(), b"b"), Uuid::new_v4()).unwrap();
        let reopened = Script::open(&scripts, &bench, "commands/record-no.txt").unwrap().state();
        assert_eq!((reopened.index, reopened.saved), (2, 2));
        assert_eq!(reopened.current.unwrap().clip, "clip03");
    }

    #[test]
    fn past_the_last_line_there_is_nothing_to_take() {
        let (root, scripts, bench) = folders();
        let mut s = Script::open(&scripts, &bench, "commands/record-no.txt").unwrap();
        let end = s.goto(99);
        assert_eq!((end.index, end.total), (4, 4));
        assert!(end.current.is_none());
        let err = s.take(&audio(root.path(), b"x"), Uuid::new_v4()).unwrap_err();
        assert!(err.starts_with("every line has been passed"), "{err}");
    }

    #[test]
    fn a_recording_without_audio_is_not_a_take() {
        let (root, scripts, bench) = folders();
        let mut s = Script::open(&scripts, &bench, "commands/record-no.txt").unwrap();
        let err = s.take(&root.path().join("gone.wav"), Uuid::new_v4()).unwrap_err();
        assert!(err.starts_with("the recording has no audio"), "{err}");
        assert_eq!(s.state().index, 0, "the line stays current");
    }
}
