//! Per-recording persistence. One directory per recording, plain JSON files (PLAN §8):
//!
//! ```text
//! data/recordings/<id>/{meta.json, audio.wav, raw.json, verbatim.json, editorial.json}
//! ```
//!
//! No database: single user, inspectable on disk, no migrations. An in-memory index of `meta.json`
//! is rebuilt from disk at startup so a restart recovers all state. Writes are atomic (temp + rename)
//! so a crash mid-write can't corrupt a record.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use serde::Serialize;
use uuid::Uuid;

use crate::transcript::model::{
    Alternate, EditorialRevision, RawTranscript, RecordingMeta, VerbatimRevision,
};

pub struct TranscriptStore {
    root: PathBuf,
    index: Mutex<HashMap<Uuid, RecordingMeta>>,
}

impl TranscriptStore {
    /// Open (and create if needed) the store rooted at `recordings_dir`, loading every `meta.json`.
    pub fn open(recordings_dir: PathBuf) -> Result<Self> {
        std::fs::create_dir_all(&recordings_dir)
            .with_context(|| format!("creating {}", recordings_dir.display()))?;
        let mut index = HashMap::new();
        for entry in std::fs::read_dir(&recordings_dir)? {
            // Log-and-continue on a single bad entry rather than aborting startup (which would make
            // every OTHER recording inaccessible) — matching the graceful skip of a bad meta.json.
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    tracing::warn!(error = %e, "skipping unreadable directory entry");
                    continue;
                }
            };
            match entry.file_type() {
                Ok(ft) if ft.is_dir() => {}
                Ok(_) => continue,
                Err(e) => {
                    tracing::warn!(error = %e, "skipping entry with unknown file type");
                    continue;
                }
            }
            let meta_path = entry.path().join("meta.json");
            match std::fs::read_to_string(&meta_path) {
                Ok(s) => match serde_json::from_str::<RecordingMeta>(&s) {
                    Ok(meta) => {
                        index.insert(meta.id, meta);
                    }
                    Err(e) => tracing::warn!(path = %meta_path.display(), error = %e, "skipping unreadable meta.json"),
                },
                Err(_) => continue,
            }
        }
        Ok(TranscriptStore { root: recordings_dir, index: Mutex::new(index) })
    }

    pub fn dir(&self, id: Uuid) -> PathBuf {
        self.root.join(id.to_string())
    }

    pub fn audio_path(&self, id: Uuid) -> PathBuf {
        self.dir(id).join("audio.wav")
    }

    /// Insert or replace a recording's metadata and persist it.
    pub fn save_meta(&self, meta: &RecordingMeta) -> Result<()> {
        let dir = self.dir(meta.id);
        std::fs::create_dir_all(&dir)?;
        write_json_atomic(&dir.join("meta.json"), meta)?;
        self.index.lock().unwrap().insert(meta.id, meta.clone());
        Ok(())
    }

    pub fn get_meta(&self, id: Uuid) -> Option<RecordingMeta> {
        self.index.lock().unwrap().get(&id).cloned()
    }

    /// All recordings, newest first.
    pub fn list(&self) -> Vec<RecordingMeta> {
        let mut all: Vec<RecordingMeta> = self.index.lock().unwrap().values().cloned().collect();
        all.sort_by_key(|m| std::cmp::Reverse(m.created_at));
        all
    }

    pub fn write_raw(&self, id: Uuid, raw: &RawTranscript) -> Result<()> {
        write_json_atomic(&self.dir(id).join("raw.json"), raw)
    }

    pub fn read_raw(&self, id: Uuid) -> Result<Option<RawTranscript>> {
        read_json_opt(&self.dir(id).join("raw.json"))
    }

    pub fn write_verbatim(&self, id: Uuid, rev: &VerbatimRevision) -> Result<()> {
        write_json_atomic(&self.dir(id).join("verbatim.json"), rev)
    }

    pub fn read_verbatim(&self, id: Uuid) -> Result<Option<VerbatimRevision>> {
        read_json_opt(&self.dir(id).join("verbatim.json"))
    }

    pub fn write_editorial(&self, id: Uuid, rev: &EditorialRevision) -> Result<()> {
        write_json_atomic(&self.dir(id).join("editorial.json"), rev)
    }

    pub fn read_editorial(&self, id: Uuid) -> Result<Option<EditorialRevision>> {
        read_json_opt(&self.dir(id).join("editorial.json"))
    }

    /// Save one compare result as `alt/<model_id>.json` (replacing that model's previous one). Never
    /// re-creates a recording that was deleted meanwhile.
    pub fn write_alternate(&self, id: Uuid, alt: &Alternate) -> Result<()> {
        if !self.dir(id).is_dir() {
            anyhow::bail!("recording {id} was deleted; its compare result is dropped");
        }
        let dir = self.dir(id).join("alt");
        std::fs::create_dir_all(&dir)?;
        write_json_atomic(&dir.join(format!("{}.json", crate::config::sanitize_id(&alt.model_id))), alt)
    }

    /// Every saved compare result for a recording, by model id. Unreadable files are skipped (and
    /// logged) so one bad file cannot hide the others.
    pub fn read_alternates(&self, id: Uuid) -> Result<Vec<Alternate>> {
        let dir = self.dir(id).join("alt");
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", dir.display())),
        };
        let mut out: Vec<Alternate> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map(|x| x == "json").unwrap_or(false) {
                match read_json_opt::<Alternate>(&path) {
                    Ok(Some(a)) => out.push(a),
                    Ok(None) => {}
                    Err(e) => tracing::warn!(path = %path.display(), error = %e, "skipping unreadable alternate"),
                }
            }
        }
        out.sort_by(|a, b| a.model_id.cmp(&b.model_id));
        Ok(out)
    }

    /// Move a recording's transcript layers (raw, verbatim, editorial, the run log, alternates) and a
    /// copy of its meta into `history/<UTC>/`, ready for a fresh transcription. Returns that folder.
    pub fn archive_transcript(&self, id: Uuid) -> Result<PathBuf> {
        let dir = self.dir(id);
        let target = dir.join("history").join(chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ").to_string());
        std::fs::create_dir_all(&target)?;
        let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
        for name in ["raw.json", "verbatim.json", "editorial.json", "whisper_run.log", "alt"] {
            let from = dir.join(name);
            if !from.exists() {
                continue;
            }
            let to = target.join(name);
            if let Err(e) = std::fs::rename(&from, &to) {
                // Put back what was already moved: a failed archive leaves the transcript whole,
                // never half in history (review 2026-09-24).
                for (from, to) in moved.iter().rev() {
                    let _ = std::fs::rename(to, from);
                }
                let _ = std::fs::remove_dir_all(&target);
                return Err(e).with_context(|| format!("archiving {}", from.display()));
            }
            moved.push((from, to));
        }
        if dir.join("meta.json").exists() {
            std::fs::copy(dir.join("meta.json"), target.join("meta.json"))?;
        }
        Ok(target)
    }

    /// Delete just the audio (retention: drop the private audio after approval, keep the text).
    pub fn delete_audio(&self, id: Uuid) -> Result<()> {
        let p = self.audio_path(id);
        if p.exists() {
            std::fs::remove_file(p)?;
        }
        Ok(())
    }

    /// Delete an entire recording (audio + all transcripts + metadata).
    pub fn delete_recording(&self, id: Uuid) -> Result<()> {
        let dir = self.dir(id);
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        self.index.lock().unwrap().remove(&id);
        Ok(())
    }
}

fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    // Unique temp name so two overlapping writes to the same target never share (and tear) one
    // temp file — the second rename would otherwise move torn bytes or fail spuriously.
    let tmp = path.with_extension(format!("tmp-{}", Uuid::new_v4()));
    let bytes = serde_json::to_vec_pretty(value)?;
    std::fs::write(&tmp, &bytes)
        .with_context(|| format!("writing {}", tmp.display()))?;
    // std::fs::rename replaces an existing destination on both Windows and Unix.
    std::fs::rename(&tmp, path)
        .with_context(|| format!("renaming into {}", path.display()))?;
    Ok(())
}

fn read_json_opt<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Option<T>> {
    match std::fs::read_to_string(path) {
        Ok(s) => Ok(Some(serde_json::from_str(&s)?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::state::JobState;
    use crate::transcript::model::RecordingMeta;

    fn meta(dev: &str) -> RecordingMeta {
        RecordingMeta::new(Uuid::new_v4(), dev.to_string(), 16_000, 1)
    }

    #[test]
    fn reopen_recovers_saved_records() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("recordings");
        let ids: Vec<Uuid> = {
            let store = TranscriptStore::open(root.clone()).unwrap();
            (0..3)
                .map(|i| {
                    let m = meta(&format!("dev{i}"));
                    store.save_meta(&m).unwrap();
                    m.id
                })
                .collect()
        };
        // Reopen on the same dir — simulates a restart (PLAN D20).
        let store = TranscriptStore::open(root).unwrap();
        assert_eq!(store.list().len(), 3);
        for id in ids {
            assert!(store.get_meta(id).is_some(), "record {id} should be recovered");
        }
    }

    #[test]
    fn corrupt_meta_is_skipped_not_fatal() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("recordings");
        let good_id = {
            let store = TranscriptStore::open(root.clone()).unwrap();
            let m = meta("good");
            store.save_meta(&m).unwrap();
            m.id
        };
        // A sibling directory holding a malformed meta.json.
        let bad = root.join("broken-record");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(bad.join("meta.json"), b"{ this is not valid json").unwrap();

        // open() must NOT error — it loads the good record and skips the bad one.
        let store = TranscriptStore::open(root).unwrap();
        assert_eq!(store.list().len(), 1);
        assert!(store.get_meta(good_id).is_some());
    }

    #[test]
    fn atomic_write_leaves_no_temp_file_and_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("recordings");
        let store = TranscriptStore::open(root.clone()).unwrap();
        let m = meta("dev");
        store.save_meta(&m).unwrap();

        let names: Vec<String> = std::fs::read_dir(store.dir(m.id))
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().to_string())
            .collect();
        assert!(names.iter().any(|n| n == "meta.json"));
        assert!(!names.iter().any(|n| n.contains("tmp")), "leftover temp file: {names:?}");

        let store2 = TranscriptStore::open(root).unwrap();
        let got = store2.get_meta(m.id).unwrap();
        assert_eq!(got.state, JobState::Recorded);
        assert_eq!(got.device_name, "dev");
    }
}
