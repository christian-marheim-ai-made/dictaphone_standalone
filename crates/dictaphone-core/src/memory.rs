//! Personal memory (Arc P) — a personal glossary and learned recognition corrections.
//!
//! Two rules, straight from PLAN §6/§8:
//! * Learning is **suggestion-only**. Nothing is ever auto-applied to a transcript; a learned
//!   correction only *surfaces* on future recordings for you to accept by editing.
//! * Corrections are learned **exclusively from the raw → verbatim diff** (what was misheard), never
//!   from editorial rewrites — so the memory never learns words you didn't say.
//!
//! Persisted to the shared voice-memory file — `data/memory-shared.json` by default, next to the
//! per-mic profile directories (PLAN D25); `DICTAPHONE_MEMORY` overrides the path.

use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// A personal glossary term: a canonical spelling plus optional aliases (things the recognizer might
/// hear instead). Canonicals bias the recognizer's initial prompt; canonicals + aliases drive the
/// glossary review flag.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GlossaryTerm {
    pub canonical: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    pub added_at: DateTime<Utc>,
}

/// A learned recognition correction: "the recognizer wrote X, I corrected it to Y", with how often.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorrectionEvent {
    pub recognized: String,
    pub corrected: String,
    pub count: u32,
    pub created_at: DateTime<Utc>,
    pub last_seen: DateTime<Utc>,
}

/// A suggestion surfaced on a new transcript because its text matches a previously-corrected word.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorrectionSuggestion {
    pub recognized: String,
    pub corrected: String,
    pub count: u32,
}

fn default_markers() -> Vec<String> {
    crate::transcript::structure::DEFAULT_MARKERS.iter().map(|m| m.to_string()).collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MemoryData {
    #[serde(default)]
    glossary: Vec<GlossaryTerm>,
    #[serde(default)]
    corrections: Vec<CorrectionEvent>,
    /// Spoken marker phrases that split a think-aloud dictation into context vs request.
    #[serde(default = "default_markers")]
    markers: Vec<String>,
}

impl Default for MemoryData {
    fn default() -> Self {
        MemoryData { glossary: Vec::new(), corrections: Vec::new(), markers: default_markers() }
    }
}

pub struct MemoryStore {
    path: PathBuf,
    data: Mutex<MemoryData>,
}

impl MemoryStore {
    /// Open (or start empty) the memory at `path` (e.g. `data/memory.json`).
    pub fn open(path: PathBuf) -> Result<Self> {
        let data = match std::fs::read_to_string(&path) {
            Ok(s) => serde_json::from_str(&s).unwrap_or_default(),
            Err(_) => MemoryData::default(),
        };
        Ok(MemoryStore { path, data: Mutex::new(data) })
    }

    fn persist(&self, data: &MemoryData) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = self.path.with_extension(format!("tmp-{}", uuid::Uuid::new_v4()));
        std::fs::write(&tmp, serde_json::to_vec_pretty(data)?)
            .with_context(|| format!("writing {}", tmp.display()))?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(())
    }

    // --- glossary ---

    pub fn list_glossary(&self) -> Vec<GlossaryTerm> {
        self.data.lock().unwrap().glossary.clone()
    }

    /// Add or replace a glossary term (matched case-insensitively on canonical).
    pub fn add_term(&self, canonical: String, aliases: Vec<String>) -> Result<()> {
        let mut d = self.data.lock().unwrap();
        let key = canonical.to_lowercase();
        d.glossary.retain(|t| t.canonical.to_lowercase() != key);
        d.glossary.push(GlossaryTerm { canonical, aliases, added_at: Utc::now() });
        self.persist(&d)
    }

    pub fn remove_term(&self, canonical: &str) -> Result<()> {
        let mut d = self.data.lock().unwrap();
        let key = canonical.to_lowercase();
        d.glossary.retain(|t| t.canonical.to_lowercase() != key);
        self.persist(&d)
    }

    /// Canonical forms only — biases the recognizer's initial prompt.
    pub fn prompt_terms(&self) -> Vec<String> {
        self.data.lock().unwrap().glossary.iter().map(|t| t.canonical.clone()).collect()
    }

    /// Canonicals + aliases — drives the glossary review flag.
    pub fn flag_terms(&self) -> Vec<String> {
        let d = self.data.lock().unwrap();
        let mut out = Vec::new();
        for t in &d.glossary {
            out.push(t.canonical.clone());
            out.extend(t.aliases.iter().cloned());
        }
        out
    }

    // --- markers ---

    pub fn list_markers(&self) -> Vec<String> {
        self.data.lock().unwrap().markers.clone()
    }

    /// Replace the marker-phrase list (empty list disables structuring).
    pub fn set_markers(&self, markers: Vec<String>) -> Result<()> {
        let mut d = self.data.lock().unwrap();
        d.markers = markers
            .into_iter()
            .map(|m| m.trim().to_string())
            .filter(|m| !m.is_empty())
            .collect();
        self.persist(&d)
    }

    // --- corrections ---

    pub fn list_corrections(&self) -> Vec<CorrectionEvent> {
        let mut c = self.data.lock().unwrap().corrections.clone();
        c.sort_by_key(|e| std::cmp::Reverse(e.count));
        c
    }

    pub fn forget_correction(&self, recognized: &str) -> Result<()> {
        let mut d = self.data.lock().unwrap();
        let key = core(recognized);
        d.corrections.retain(|c| core(&c.recognized) != key);
        self.persist(&d)
    }

    /// Learn from a raw → verbatim correction: record each single-word substitution.
    pub fn learn(&self, raw_text: &str, verbatim_text: &str) -> Result<usize> {
        let subs = word_substitutions(raw_text, verbatim_text);
        if subs.is_empty() {
            return Ok(0);
        }
        let now = Utc::now();
        let mut d = self.data.lock().unwrap();
        let mut learned = 0;
        for (recognized, corrected) in subs {
            let key = core(&recognized);
            if key.is_empty() || core(&corrected).is_empty() {
                continue;
            }
            match d.corrections.iter_mut().find(|c| core(&c.recognized) == key && core(&c.corrected) == core(&corrected)) {
                Some(existing) => {
                    existing.count += 1;
                    existing.last_seen = now;
                }
                None => d.corrections.push(CorrectionEvent {
                    recognized,
                    corrected,
                    count: 1,
                    created_at: now,
                    last_seen: now,
                }),
            }
            learned += 1;
        }
        self.persist(&d)?;
        Ok(learned)
    }

    /// Suggest known corrections for words that appear in `raw_text` (suggestion-only; never applied).
    pub fn suggest(&self, raw_text: &str) -> Vec<CorrectionSuggestion> {
        let d = self.data.lock().unwrap();
        if d.corrections.is_empty() {
            return Vec::new();
        }
        let present: std::collections::HashSet<String> =
            raw_text.split_whitespace().map(core).filter(|s| !s.is_empty()).collect();
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        for c in &d.corrections {
            let key = core(&c.recognized);
            if present.contains(&key) && core(&c.corrected) != key && seen.insert(key.clone()) {
                out.push(CorrectionSuggestion {
                    recognized: c.recognized.clone(),
                    corrected: c.corrected.clone(),
                    count: c.count,
                });
            }
        }
        out
    }
}

/// Lowercase + strip surrounding punctuation (matches the flag tokenizer's notion of a word core).
fn core(word: &str) -> String {
    word.trim_matches(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '"' | '\'' | '(' | ')'))
        .to_lowercase()
}

struct Tok {
    orig: String,
    key: String,
}

fn tokenize(s: &str) -> Vec<Tok> {
    s.split_whitespace().map(|w| Tok { orig: w.to_string(), key: core(w) }).collect()
}

#[derive(Debug)]
enum Op {
    Match,
    Del(usize),
    Ins(usize),
}

/// Extract single-word substitutions (recognized, corrected) from a raw → verbatim edit, via an LCS
/// alignment over word cores. Only 1-for-1 replacements are learned — multi-word rewrites are too
/// ambiguous to be a reliable "mishearing" signal.
fn word_substitutions(raw: &str, verbatim: &str) -> Vec<(String, String)> {
    let a = tokenize(raw);
    let b = tokenize(verbatim);
    let n = a.len();
    let m = b.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }

    // LCS length table over keys.
    let mut dp = vec![vec![0u32; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = if a[i].key == b[j].key {
                dp[i + 1][j + 1] + 1
            } else {
                dp[i + 1][j].max(dp[i][j + 1])
            };
        }
    }

    // Forward walk producing an edit script.
    let mut ops = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < n && j < m {
        if a[i].key == b[j].key {
            ops.push(Op::Match);
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            ops.push(Op::Del(i));
            i += 1;
        } else {
            ops.push(Op::Ins(j));
            j += 1;
        }
    }
    while i < n {
        ops.push(Op::Del(i));
        i += 1;
    }
    while j < m {
        ops.push(Op::Ins(j));
        j += 1;
    }

    // A replacement is a run of deletions immediately followed by a run of insertions. Keep only
    // 1-delete + 1-insert (a clean single-word swap).
    let mut subs = Vec::new();
    let mut k = 0;
    while k < ops.len() {
        if let Op::Del(ai) = ops[k] {
            let mut dels = vec![ai];
            k += 1;
            while let Some(Op::Del(x)) = ops.get(k) {
                dels.push(*x);
                k += 1;
            }
            let mut ins = Vec::new();
            while let Some(Op::Ins(y)) = ops.get(k) {
                ins.push(*y);
                k += 1;
            }
            if dels.len() == 1 && ins.len() == 1 {
                let old = a[dels[0]].orig.clone();
                let new = b[ins[0]].orig.clone();
                if core(&old) != core(&new) {
                    subs.push((old, new));
                }
            }
        } else {
            k += 1;
        }
    }
    subs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_word_mishearing_is_extracted() {
        let subs = word_substitutions(
            "we should use tokyo for the async runtime",
            "we should use Tokio for the async runtime",
        );
        assert_eq!(subs, vec![("tokyo".to_string(), "Tokio".to_string())]);
    }

    #[test]
    fn number_correction_is_extracted() {
        let subs = word_substitutions("we need 50 workers", "we need 15 workers");
        assert_eq!(subs, vec![("50".to_string(), "15".to_string())]);
    }

    #[test]
    fn multiword_rewrite_is_not_learned() {
        // An editorial-style restructure should not produce a bogus 1:1 substitution.
        let subs = word_substitutions("use progress although sqlite may be enough", "start with SQLite");
        assert!(subs.is_empty(), "got {subs:?}");
    }

    #[test]
    fn learn_then_suggest_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let mem = MemoryStore::open(dir.path().join("memory.json")).unwrap();
        let n = mem.learn("deploy to tokyo runtime", "deploy to Tokio runtime").unwrap();
        assert_eq!(n, 1);
        // Suggestion fires when the recognized form appears in a new transcript.
        let s = mem.suggest("restart the tokyo server");
        assert_eq!(s.len(), 1);
        assert_eq!(s[0].recognized.to_lowercase(), "tokyo");
        assert_eq!(s[0].corrected, "Tokio");
        // No suggestion when the word isn't present.
        assert!(mem.suggest("restart the server").is_empty());
        // Persisted across reopen.
        let mem2 = MemoryStore::open(dir.path().join("memory.json")).unwrap();
        assert_eq!(mem2.list_corrections().len(), 1);
    }

    #[test]
    fn glossary_add_remove_and_dedupe() {
        let dir = tempfile::tempdir().unwrap();
        let mem = MemoryStore::open(dir.path().join("memory.json")).unwrap();
        mem.add_term("Tokio".into(), vec!["tokyo".into()]).unwrap();
        mem.add_term("tokio".into(), vec!["tokio runtime".into()]).unwrap(); // same canonical (case-insensitive)
        assert_eq!(mem.list_glossary().len(), 1, "canonical dedupe");
        assert!(mem.flag_terms().iter().any(|t| t == "tokio runtime"));
        mem.remove_term("TOKIO").unwrap();
        assert!(mem.list_glossary().is_empty());
    }
}
