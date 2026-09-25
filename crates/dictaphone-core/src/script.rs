//! Recording scripts — the page's script panel (owner, 2026-09-25: "build the script panel in the
//! webapp"). A script is a prompts file in `bench::parse_prompts`'s format; the page shows it one line
//! at a time, and each recording made while it is open becomes that line's take. The take is saved
//! into the script's corpus folder as `dictaphone bench-record` writes one — `<clip>.wav` (16 kHz
//! mono), `<clip>.txt`, and `<clip>.nn.txt` for a line with a Nynorsk reference — with the same clip
//! names (clip01, clip02, …), so `tools/command_bench.py` and `dictaphone bench` read either
//! recorder's output.
//!
//! **The owner's own wording** (owner, 2026-09-25: "i can rewrite the texts as i read them but for
//! the same command"): a take may carry the words actually said instead of the script's. They are
//! saved as the take's reference, the take's `<clip>.json` records its command, and the rewrite is
//! remembered in the corpus folder's `rewrites.json`, so the following takes of the same phrase (and a
//! reopened script) show the new words. The command of a line is read from its guidance, which the
//! command scripts write as `command: <id> — …` (`none` for a line that must not fire).
//!
//! All of the logic lives here: which files are scripts, where their takes go, which line is next,
//! resuming where a folder left off, the rewrites. The page only renders a [`ScriptState`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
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
    /// The command this line is a take of (`none` = must not fire); `None` for a line that is not
    /// a command (a dictation prompt).
    pub command: Option<String>,
    /// The words to say: the owner's rewrite of this phrase when there is one, else the script's.
    pub text: String,
    /// The script's own words for this line.
    pub original: String,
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

/// One remembered rewrite, as `rewrites.json` stores it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rewrite {
    pub command: Option<String>,
    /// The script's words.
    pub original: String,
    /// The words the owner says instead.
    pub text: String,
}

/// What `<clip>.json` records beside a take.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TakeRecord {
    pub clip: String,
    pub command: Option<String>,
    /// The words said (the take's reference, as in `<clip>.txt`).
    pub text: String,
    /// The script's words for the line.
    pub original: String,
    pub recording_id: Uuid,
}

const REWRITES: &str = "rewrites.json";

/// An open script.
pub struct Script {
    file: ScriptFile,
    lines: Vec<PromptLine>,
    corpus: PathBuf,
    index: usize,
    last: Option<ScriptTake>,
    /// (command, the script's words) → the owner's words.
    rewrites: BTreeMap<(Option<String>, String), String>,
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

/// The command a line is a take of, from its guidance: `command: attack — take 1 of 3` → `attack`,
/// `command: none — must NOT fire` → `none`; `None` for any other guidance.
pub fn command_of(guidance: &str) -> Option<String> {
    let rest = guidance.strip_prefix("command:")?.trim_start();
    let id: String = rest.chars().take_while(|c| !c.is_whitespace() && *c != '—').collect();
    (!id.is_empty()).then_some(id)
}

impl Script {
    /// Open the script called `name` — one of [`list`]'s names, and nothing else, so a name can never
    /// reach outside the scripts folder. The next line is the first one whose take is not in the
    /// corpus folder yet: a session that stopped half-way picks up where it left off, with its
    /// rewrites.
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
        let rewrites = match std::fs::read_to_string(corpus.join(REWRITES)) {
            Ok(json) => serde_json::from_str::<Vec<Rewrite>>(&json)
                .map_err(|e| format!("{} is not readable ({e}); fix or remove it", corpus.join(REWRITES).display()))?
                .into_iter()
                .map(|r| ((r.command, r.original), r.text))
                .collect(),
            Err(_) => BTreeMap::new(),
        };
        tracing::info!(script = %name, corpus = %corpus.display(), index, total = lines.len(), rewrites = rewrites.len(), "script: opened");
        Ok(Script { file, lines, corpus, index, last: None, rewrites })
    }

    fn line_view(&self, l: &PromptLine) -> ScriptLine {
        let command = command_of(&l.guidance);
        let text = self.rewrites.get(&(command.clone(), l.text.clone())).cloned().unwrap_or_else(|| l.text.clone());
        ScriptLine { clip: l.name.clone(), guidance: l.guidance.clone(), command, text, original: l.text.clone() }
    }

    pub fn state(&self) -> ScriptState {
        ScriptState {
            name: self.file.name.clone(),
            language: self.file.language,
            corpus: self.corpus.display().to_string(),
            index: self.index,
            total: self.lines.len(),
            current: self.lines.get(self.index).map(|l| self.line_view(l)),
            saved: self.lines.iter().filter(|l| self.corpus.join(format!("{}.wav", l.name)).exists()).count(),
            last: self.last.clone(),
        }
    }

    /// Save the recording whose canonical audio is `audio` as the current line's take, then move to
    /// the next line. `said` is the wording actually spoken, when the owner changed it (empty or
    /// absent = the line's current words); a changed wording is remembered for this phrase. A take
    /// for a line that has one already replaces it (redo).
    pub fn take(&mut self, audio: &Path, recording_id: Uuid, said: Option<&str>) -> Result<ScriptState, String> {
        let line = self
            .lines
            .get(self.index)
            .cloned()
            .ok_or("every line has been passed: go back a line (B) to redo one, or close the script")?;
        if !audio.exists() {
            return Err(format!("the recording has no audio to save ({})", audio.display()));
        }
        let view = self.line_view(&line);
        let text = said.map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or(view.text);
        std::fs::create_dir_all(&self.corpus).map_err(|e| format!("creating {}: {e}", self.corpus.display()))?;
        let wav = self.corpus.join(format!("{}.wav", line.name));
        std::fs::copy(audio, &wav).map_err(|e| format!("saving {}: {e}", wav.display()))?;
        std::fs::write(self.corpus.join(format!("{}.txt", line.name)), &text)
            .map_err(|e| format!("saving {}.txt: {e}", line.name))?;
        let nn = self.corpus.join(format!("{}.nn.txt", line.name));
        match &line.nynorsk {
            // The Nynorsk reference is of the script's words; a rewritten take has no Nynorsk one.
            Some(nynorsk) if text == line.text => std::fs::write(&nn, nynorsk).map_err(|e| format!("saving {}.nn.txt: {e}", line.name))?,
            _ => {
                let _ = std::fs::remove_file(&nn);
            }
        }
        let record = TakeRecord {
            clip: line.name.clone(),
            command: view.command.clone(),
            text: text.clone(),
            original: line.text.clone(),
            recording_id,
        };
        std::fs::write(
            self.corpus.join(format!("{}.json", line.name)),
            serde_json::to_string_pretty(&record).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("saving {}.json: {e}", line.name))?;
        // Only once the take is on disk: the phrase's wording for the takes that follow.
        let key = (view.command, line.text.clone());
        let before = self.rewrites.clone();
        if text == line.text {
            self.rewrites.remove(&key);
        } else {
            self.rewrites.insert(key, text.clone());
        }
        if self.rewrites != before {
            self.save_rewrites()?;
        }
        tracing::info!(script = %self.file.name, clip = %line.name, %recording_id, rewritten = text != line.text, "script: take saved");
        self.last = Some(ScriptTake { clip: line.name.clone(), text, recording_id });
        self.index += 1;
        Ok(self.state())
    }

    fn save_rewrites(&self) -> Result<(), String> {
        let list: Vec<Rewrite> = self
            .rewrites
            .iter()
            .map(|((command, original), text)| Rewrite { command: command.clone(), original: original.clone(), text: text.clone() })
            .collect();
        let path = self.corpus.join(REWRITES);
        std::fs::write(&path, serde_json::to_string_pretty(&list).map_err(|e| e.to_string())?)
            .map_err(|e| format!("saving {}: {e}", path.display()))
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

    const SCRIPT: &str = "# header\n\n# command: attack — take 1 of 2\ntil angrep\n# command: attack — take 2 of 2\ntil angrep\nSi hei. || Sei hei.\n# command: none — must NOT fire\nikke angrip\n";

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

    fn open(scripts: &Path, bench: &Path) -> Script {
        Script::open(scripts, bench, "commands/record-no.txt").unwrap()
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
    fn the_command_is_read_from_the_guidance() {
        assert_eq!(command_of("command: attack — take 1 of 3").as_deref(), Some("attack"));
        assert_eq!(command_of("command: come-to-me — take 2 of 3").as_deref(), Some("come-to-me"));
        assert_eq!(command_of("command: none — must NOT fire").as_deref(), Some("none"));
        assert_eq!(command_of("Read aloud (in your own dialect)"), None);
        assert_eq!(command_of("command:"), None);
    }

    #[test]
    fn a_take_is_saved_as_the_current_line_and_the_script_moves_on() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        let first = s.state();
        assert_eq!((first.index, first.total, first.saved), (0, 4, 0));
        let line = first.current.unwrap();
        assert_eq!((line.clip.as_str(), line.command.as_deref(), line.text.as_str()), ("clip01", Some("attack"), "til angrep"));

        let id = Uuid::new_v4();
        let after = s.take(&audio(root.path(), b"RIFF-one"), id, None).unwrap();
        let corpus = bench.join("commands-no");
        assert_eq!(std::fs::read(corpus.join("clip01.wav")).unwrap(), b"RIFF-one");
        assert_eq!(std::fs::read_to_string(corpus.join("clip01.txt")).unwrap(), "til angrep");
        let record: TakeRecord = serde_json::from_str(&std::fs::read_to_string(corpus.join("clip01.json")).unwrap()).unwrap();
        assert_eq!(record.command.as_deref(), Some("attack"), "the take records its command");
        assert!(!corpus.join("clip01.nn.txt").exists(), "no Nynorsk reference on this line");
        assert!(!corpus.join(REWRITES).exists(), "nothing was rewritten");
        assert_eq!((after.index, after.saved), (1, 1));
        assert_eq!(after.current.unwrap().clip, "clip02");
        assert_eq!(after.last, Some(ScriptTake { clip: "clip01".into(), text: "til angrep".into(), recording_id: id }));
    }

    #[test]
    fn the_owners_wording_is_saved_and_carries_to_the_next_take_of_the_phrase() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        let after = s.take(&audio(root.path(), b"x"), Uuid::new_v4(), Some("  gå til angrep ")).unwrap();
        let corpus = bench.join("commands-no");
        assert_eq!(std::fs::read_to_string(corpus.join("clip01.txt")).unwrap(), "gå til angrep");
        let record: TakeRecord = serde_json::from_str(&std::fs::read_to_string(corpus.join("clip01.json")).unwrap()).unwrap();
        assert_eq!((record.command.as_deref(), record.original.as_str()), (Some("attack"), "til angrep"));
        let next = after.current.unwrap();
        assert_eq!((next.clip.as_str(), next.text.as_str(), next.original.as_str()), ("clip02", "gå til angrep", "til angrep"));
        let saved: Vec<Rewrite> = serde_json::from_str(&std::fs::read_to_string(corpus.join(REWRITES)).unwrap()).unwrap();
        assert_eq!(saved, vec![Rewrite { command: Some("attack".into()), original: "til angrep".into(), text: "gå til angrep".into() }]);
    }

    #[test]
    fn a_reopened_script_keeps_the_owners_wording() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        s.take(&audio(root.path(), b"x"), Uuid::new_v4(), Some("gå til angrep")).unwrap();
        let reopened = open(&scripts, &bench).state();
        let line = reopened.current.unwrap();
        assert_eq!((line.clip.as_str(), line.text.as_str()), ("clip02", "gå til angrep"));
    }

    #[test]
    fn going_back_to_the_scripts_words_drops_the_rewrite() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        s.take(&audio(root.path(), b"x"), Uuid::new_v4(), Some("gå til angrep")).unwrap();
        s.goto(0);
        let after = s.take(&audio(root.path(), b"y"), Uuid::new_v4(), Some("til angrep")).unwrap();
        assert_eq!(after.current.unwrap().text, "til angrep");
        let saved: Vec<Rewrite> = serde_json::from_str(&std::fs::read_to_string(bench.join("commands-no").join(REWRITES)).unwrap()).unwrap();
        assert!(saved.is_empty(), "{saved:?}");
    }

    #[test]
    fn an_empty_wording_takes_the_lines_own_words() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        s.take(&audio(root.path(), b"x"), Uuid::new_v4(), Some("   ")).unwrap();
        assert_eq!(std::fs::read_to_string(bench.join("commands-no").join("clip01.txt")).unwrap(), "til angrep");
    }

    #[test]
    fn a_line_with_a_nynorsk_reference_saves_both_unless_rewritten() {
        let (root, scripts, bench) = folders();
        let corpus = bench.join("commands-no");
        let mut s = open(&scripts, &bench);
        s.goto(2);
        s.take(&audio(root.path(), b"RIFF"), Uuid::new_v4(), None).unwrap();
        assert_eq!(std::fs::read_to_string(corpus.join("clip03.txt")).unwrap(), "Si hei.");
        assert_eq!(std::fs::read_to_string(corpus.join("clip03.nn.txt")).unwrap(), "Sei hei.");
        s.goto(2);
        s.take(&audio(root.path(), b"RIFF"), Uuid::new_v4(), Some("Hei du.")).unwrap();
        assert!(!corpus.join("clip03.nn.txt").exists(), "the Nynorsk reference was of the old words");
    }

    #[test]
    fn redo_replaces_the_take_and_is_counted_once() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        s.take(&audio(root.path(), b"first"), Uuid::new_v4(), None).unwrap();
        let back = s.goto(0);
        assert_eq!((back.index, back.saved), (0, 1));
        let again = s.take(&audio(root.path(), b"second"), Uuid::new_v4(), None).unwrap();
        assert_eq!(std::fs::read(bench.join("commands-no").join("clip01.wav")).unwrap(), b"second");
        assert_eq!((again.index, again.saved), (1, 1));
    }

    #[test]
    fn a_reopened_script_starts_at_the_first_line_without_a_take() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        s.take(&audio(root.path(), b"a"), Uuid::new_v4(), None).unwrap();
        s.take(&audio(root.path(), b"b"), Uuid::new_v4(), None).unwrap();
        let reopened = open(&scripts, &bench).state();
        assert_eq!((reopened.index, reopened.saved), (2, 2));
        assert_eq!(reopened.current.unwrap().clip, "clip03");
    }

    #[test]
    fn past_the_last_line_there_is_nothing_to_take() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        let end = s.goto(99);
        assert_eq!((end.index, end.total), (4, 4));
        assert!(end.current.is_none());
        let err = s.take(&audio(root.path(), b"x"), Uuid::new_v4(), None).unwrap_err();
        assert!(err.starts_with("every line has been passed"), "{err}");
    }

    #[test]
    fn a_recording_without_audio_is_not_a_take() {
        let (root, scripts, bench) = folders();
        let mut s = open(&scripts, &bench);
        let err = s.take(&root.path().join("gone.wav"), Uuid::new_v4(), None).unwrap_err();
        assert!(err.starts_with("the recording has no audio"), "{err}");
        assert_eq!(s.state().index, 0, "the line stays current");
    }
}
