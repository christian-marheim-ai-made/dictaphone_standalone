//! The integration surface (S4b): the whole dictaphone as one Rust value — for the web app (whose
//! HTTP handlers are thin adapters over it), the push-to-talk client to come, other apps, and later
//! the Rust game. It is blocking and runtime-free (L2): call it from a plain thread, a game loop, or
//! an async runtime's blocking pool. Nothing here knows about HTTP.
//!
//! ```no_run
//! use std::time::Duration;
//! use dictaphone_core::{config::Config, transcript::lang::Lang, Dictaphone};
//!
//! let d = Dictaphone::open(Config::from_env())?;
//! d.start(None, Some(Lang::No))?; // the default microphone, Norwegian written as Bokmål
//! std::thread::sleep(Duration::from_secs(5));
//! let id = d.stop()?;
//! d.wait_ready(id, Duration::from_secs(300))?;
//! let detail = d.detail(id)?;
//! println!("{}", detail.raw_text.unwrap_or_default());
//! for flag in &detail.meta.flags {
//!     println!("{:?}: {}", flag.kind, flag.note);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Context;
use chrono::Utc;
use serde::Serialize;
use uuid::Uuid;

use crate::audio::capture::{list_input_devices, Recorder};
use crate::audio::{decode, wav};
use crate::config::{Config, EngineConfig};
use crate::engine::registry::{Engines, ModelStatus};
use crate::engine::TranscribeOpts;
use crate::handoff;
use crate::jobs::manager::{JobManager, Waited};
use crate::jobs::state::JobState;
use crate::memory::MemoryStore;
use crate::transcript::lang::Lang;
use crate::transcript::model::{
    Alternate, EditorialRevision, EngineInfo, Layer, RecordingMeta, Segment, VerbatimRevision,
};
use crate::transcript::store::TranscriptStore;
use crate::transcript::structure::{structure_text, StructuredText};

/// Why a call could not do what it was asked. A `Conflict` carries a sentence meant for the user.
#[derive(Debug, thiserror::Error)]
pub enum DictaphoneError {
    #[error("not found")]
    NotFound,
    #[error("{0}")]
    Conflict(String),
    #[error(transparent)]
    Internal(#[from] anyhow::Error),
}

pub type Result<T> = std::result::Result<T, DictaphoneError>;

fn conflict(msg: impl Into<String>) -> DictaphoneError {
    DictaphoneError::Conflict(msg.into())
}

/// The tool's state at a glance (the page's status badge and engines panel).
#[derive(Clone, Debug, Serialize)]
pub struct Status {
    pub engine: EngineInfo,
    pub engine_kind: String,
    pub recording: bool,
    /// The language new recordings get when the caller does not choose one.
    pub default_language: Lang,
    /// Every dictation language the tool knows, for a toggle.
    pub languages: Vec<LangInfo>,
    /// Set when the voice-memory file could not be read at startup: where it was set aside.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_warning: Option<String>,
    /// Every configured model: which languages it serves and how it runs.
    pub models: Vec<ModelStatus>,
}

#[derive(Clone, Debug, Serialize)]
pub struct LangInfo {
    pub code: Lang,
    pub label: &'static str,
}

/// A recording that has started.
#[derive(Clone, Debug, Serialize)]
pub struct Started {
    pub id: Uuid,
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub language: Lang,
}

/// The live input level (for a meter).
#[derive(Clone, Debug, Serialize)]
pub struct Level {
    pub recording: bool,
    pub id: Option<Uuid>,
    pub level: f32,
    pub paused: bool,
}

/// An approval: where the text was written, and whether it also reached the clipboard.
#[derive(Clone, Debug, Serialize)]
pub struct Approved {
    pub file: String,
    pub copied: bool,
}

/// Everything about one recording: its state, the three text layers and the compare results.
#[derive(Clone, Debug, Serialize)]
pub struct RecordingDetail {
    pub meta: RecordingMeta,
    pub raw_text: Option<String>,
    pub segments: Vec<Segment>,
    pub verbatim: Option<String>,
    pub editorial: Option<String>,
    /// Read-only transcriptions of the same audio by other models (compare).
    pub alternates: Vec<AlternateView>,
    /// Models still being compared.
    pub compare_pending: Vec<String>,
}

/// One compare result, summarised for display.
#[derive(Clone, Debug, Serialize)]
pub struct AlternateView {
    pub model_id: String,
    pub language: Lang,
    pub text: Option<String>,
    /// Mean token probability over the whole transcript (0–1), when there is one.
    pub avg_prob: Option<f32>,
    pub transcribe_ms: Option<i64>,
    pub error: Option<String>,
    pub created_at: chrono::DateTime<Utc>,
}

impl From<Alternate> for AlternateView {
    fn from(a: Alternate) -> Self {
        let avg_prob = a.transcript.as_ref().and_then(|t| {
            let probs: Vec<f32> = t.segments.iter().flat_map(|s| s.tokens.iter().map(|k| k.prob)).collect();
            (!probs.is_empty()).then(|| probs.iter().sum::<f32>() / probs.len() as f32)
        });
        AlternateView {
            model_id: a.model_id,
            language: a.language,
            text: a.transcript.as_ref().map(|t| t.text()),
            avg_prob,
            transcribe_ms: a.transcribe_ms,
            error: a.error,
            created_at: a.created_at,
        }
    }
}

/// The single capture slot. `Starting` reserves it across the device open, so two concurrent starts
/// cannot both pass the "is anything recording?" check (a TOCTOU that once orphaned a recorder).
enum CaptureSlot {
    Idle,
    Starting,
    Recording(CaptureSession),
}

struct CaptureSession {
    id: Uuid,
    recorder: Recorder,
}

/// The dictaphone. Share it (it is `Send + Sync`); every method blocks until its work is done,
/// except that transcription runs on the job worker — follow it with [`Dictaphone::wait_ready`].
pub struct Dictaphone {
    config: Config,
    store: Arc<TranscriptStore>,
    memory: Arc<MemoryStore>,
    jobs: JobManager,
    capture: Mutex<CaptureSlot>,
    /// Serializes Verbatim saves' memory reconciliation (the page autosaves).
    learn_lock: Mutex<()>,
    /// What a recording in the default language runs with (the status badge).
    engine_info: EngineInfo,
}

impl Dictaphone {
    /// Open the dictaphone the way the app does: the engines from `config`, then the data dir, the
    /// store, the shared voice memory (carrying over a per-profile one), and any job a previous run
    /// left mid-flight. With resident servers configured, idle ones are reaped and — unless
    /// `DICTAPHONE_RESIDENT_WARM=0` — the models serving a language start loading in the background.
    pub fn open(config: Config) -> anyhow::Result<Dictaphone> {
        let engines = Arc::new(crate::build_engines(&config));
        let d = Dictaphone::with_engines(config, engines.clone())?;
        Engines::start_reaper(&engines);
        if let EngineConfig::Whisper(w) = &d.config.engine {
            if w.server_binary.is_some() && w.resident_warm {
                Engines::warm_up_in_background(&engines);
            }
        }
        Ok(d)
    }

    /// [`Dictaphone::open`] with the engines supplied (tests, or a host bringing its own models).
    pub fn with_engines(config: Config, engines: Arc<Engines>) -> anyhow::Result<Dictaphone> {
        std::fs::create_dir_all(&config.data_dir)
            .with_context(|| format!("creating data dir {}", config.data_dir.display()))?;
        let store = Arc::new(TranscriptStore::open(config.recordings_dir())?);
        migrate_per_profile_memory(&config);
        let memory = Arc::new(MemoryStore::open(config.memory_path.clone())?);

        let mut glossary = config.glossary.clone();
        glossary.extend(memory.prompt_terms());
        let default_model = engines.for_language(config.language);
        let mut engine_info = default_model.engine.describe(&TranscribeOpts {
            language: config.language,
            glossary,
            timeout: Duration::from_secs(config.transcribe_timeout_secs),
            work_dir: config.data_dir.clone(),
            language_probe: false,
        });
        engine_info.model_id = Some(default_model.id.clone());

        let jobs = JobManager::new(store.clone(), engines, config.clone(), memory.clone());
        // Resume anything left mid-flight by a previous run.
        jobs.recover_incomplete();
        Ok(Dictaphone {
            config,
            store,
            memory,
            jobs,
            capture: Mutex::new(CaptureSlot::Idle),
            learn_lock: Mutex::new(()),
            engine_info,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The voice memory: glossary, learned corrections, think-aloud markers.
    pub fn memory(&self) -> &MemoryStore {
        &self.memory
    }

    pub fn engines(&self) -> &Arc<Engines> {
        self.jobs.engines()
    }

    /// What a recording in the default language runs with.
    pub fn engine_info(&self) -> &EngineInfo {
        &self.engine_info
    }

    pub fn status(&self) -> Status {
        let recording = !matches!(&*self.capture.lock().unwrap(), CaptureSlot::Idle);
        Status {
            engine: self.engine_info.clone(),
            engine_kind: self.config.engine_kind().to_string(),
            recording,
            default_language: self.config.language,
            languages: Lang::ALL.iter().map(|&l| LangInfo { code: l, label: l.label() }).collect(),
            memory_warning: self.memory.quarantined().map(|q| {
                format!("The voice memory file could not be read; it was set aside as {} and a fresh memory started.", q.display())
            }),
            models: self.jobs.engines().status(),
        }
    }

    // --- capture ---

    /// The input devices, by name (the first is not necessarily the default).
    pub fn devices() -> Vec<String> {
        list_input_devices()
    }

    pub fn level(&self) -> Level {
        match &*self.capture.lock().unwrap() {
            CaptureSlot::Recording(s) => Level {
                recording: true,
                id: Some(s.id),
                level: s.recorder.peak_level(),
                paused: s.recorder.is_paused(),
            },
            _ => Level { recording: false, id: None, level: 0.0, paused: false },
        }
    }

    /// Start recording from `device` (the default input when `None`) in `language` (the configured
    /// default when `None`). Opens the device — blocks briefly.
    pub fn start(&self, device: Option<String>, language: Option<Lang>) -> Result<Started> {
        // Reserve the single slot BEFORE opening the device; any failure rolls it back to Idle. A
        // Recorder created but not stored is dropped here, and its Drop releases the microphone.
        {
            let mut slot = self.capture.lock().unwrap();
            match *slot {
                CaptureSlot::Idle => *slot = CaptureSlot::Starting,
                _ => return Err(conflict("a recording is already in progress")),
            }
        }
        let language = language.unwrap_or(self.config.language);
        let started = (|| -> Result<(Recorder, Uuid)> {
            let recorder = Recorder::start(device, self.config.max_recording_secs)?;
            let info = recorder.info().clone();
            let id = Uuid::new_v4();
            let mut meta = RecordingMeta::new(id, info.device_name.clone(), info.sample_rate, info.channels);
            meta.language = language;
            meta.state = JobState::Recording;
            tracing::info!(%id, device = %info.device_name, %language, "record: started");
            self.store.save_meta(&meta)?;
            Ok((recorder, id))
        })();
        match started {
            Ok((recorder, id)) => {
                let info = recorder.info().clone();
                *self.capture.lock().unwrap() = CaptureSlot::Recording(CaptureSession { id, recorder });
                Ok(Started {
                    id,
                    device_name: info.device_name,
                    sample_rate: info.sample_rate,
                    channels: info.channels,
                    language,
                })
            }
            Err(e) => {
                *self.capture.lock().unwrap() = CaptureSlot::Idle;
                Err(e)
            }
        }
    }

    pub fn pause(&self) -> Result<()> {
        self.set_paused(true)
    }

    pub fn resume(&self) -> Result<()> {
        self.set_paused(false)
    }

    fn set_paused(&self, paused: bool) -> Result<()> {
        match &*self.capture.lock().unwrap() {
            CaptureSlot::Recording(s) => {
                s.recorder.set_paused(paused);
                Ok(())
            }
            _ => Err(conflict("no recording in progress")),
        }
    }

    /// Stop recording, save the audio (16 kHz mono) and queue it for transcription. Blocks while
    /// the audio is written; transcription runs on the job worker ([`Dictaphone::wait_ready`]).
    pub fn stop(&self) -> Result<Uuid> {
        let session = {
            let mut slot = self.capture.lock().unwrap();
            match std::mem::replace(&mut *slot, CaptureSlot::Idle) {
                CaptureSlot::Recording(s) => s,
                CaptureSlot::Starting => {
                    *slot = CaptureSlot::Starting;
                    return Err(conflict("recording is still starting"));
                }
                CaptureSlot::Idle => return Err(conflict("no recording in progress")),
            }
        };
        let id = session.id;
        let captured = session.recorder.stop();
        let samples = wav::to_canonical(&captured.interleaved, captured.info.channels, captured.info.sample_rate);
        wav::write_wav_pcm16(&self.store.audio_path(id), &samples)?;
        if let Some(mut meta) = self.store.get_meta(id) {
            meta.state = JobState::Recorded;
            self.store.save_meta(&meta)?;
        }
        self.jobs.enqueue(id);
        Ok(id)
    }

    /// Throw away the recording in progress, if any.
    pub fn cancel(&self) {
        let session = {
            let mut slot = self.capture.lock().unwrap();
            match std::mem::replace(&mut *slot, CaptureSlot::Idle) {
                CaptureSlot::Recording(s) => Some(s),
                // Leave a still-starting reservation intact; it resolves itself.
                CaptureSlot::Starting => {
                    *slot = CaptureSlot::Starting;
                    None
                }
                CaptureSlot::Idle => None,
            }
        };
        if let Some(session) = session {
            let id = session.id;
            let _ = session.recorder.stop();
            let _ = self.store.delete_recording(id);
        }
    }

    /// Import an audio file's bytes (mp3/m4a/flac/wav/ogg; `ext` is a hint): decoded, normalized to
    /// 16 kHz mono, and queued like a recording.
    pub fn import(&self, bytes: Vec<u8>, ext: Option<&str>, name: Option<&str>, language: Option<Lang>) -> Result<Uuid> {
        if bytes.is_empty() {
            return Err(conflict("empty upload"));
        }
        let (mono, rate) = decode::decode_to_mono_f32(bytes, ext)?;
        let samples16k = wav::resample_to_16k(&mono, rate);
        let id = Uuid::new_v4();
        wav::write_wav_pcm16(&self.store.audio_path(id), &samples16k)?;
        let name = name.unwrap_or("file");
        let mut meta = RecordingMeta::new(id, format!("import: {name}"), rate, 1);
        meta.language = language.unwrap_or(self.config.language);
        meta.state = JobState::Recorded;
        tracing::info!(%id, file = %name, language = %meta.language, "import: queued");
        self.store.save_meta(&meta)?;
        self.jobs.enqueue(id);
        Ok(id)
    }

    // --- recordings ---

    pub fn list(&self) -> Vec<RecordingMeta> {
        self.store.list()
    }

    pub fn detail(&self, id: Uuid) -> Result<RecordingDetail> {
        let meta = self.store.get_meta(id).ok_or(DictaphoneError::NotFound)?;
        let (raw_text, segments) = match self.store.read_raw(id)? {
            Some(r) => (Some(r.text()), r.segments),
            None => (None, Vec::new()),
        };
        let verbatim = self.store.read_verbatim(id)?.map(|v| v.text);
        let editorial = self.store.read_editorial(id)?.map(|e| e.text);
        let alternates = self.store.read_alternates(id)?.into_iter().map(AlternateView::from).collect();
        let compare_pending = self.jobs.comparing(id);
        Ok(RecordingDetail { meta, raw_text, segments, verbatim, editorial, alternates, compare_pending })
    }

    /// Where a recording's canonical audio (16 kHz mono WAV) lives. It may not exist (deleted).
    pub fn audio_path(&self, id: Uuid) -> PathBuf {
        self.store.audio_path(id)
    }

    /// Block until the recording is transcribed (ready for review), approved or failed, and no
    /// comparison is still running for it. `Conflict` on timeout.
    pub fn wait_ready(&self, id: Uuid, timeout: Duration) -> Result<RecordingMeta> {
        match self.jobs.wait_settled(id, timeout) {
            Waited::Settled(meta) => Ok(meta),
            Waited::NotFound => Err(DictaphoneError::NotFound),
            Waited::TimedOut(meta) => Err(conflict(format!(
                "still {:?} after {} s",
                meta.state,
                timeout.as_secs()
            ))),
        }
    }

    /// Save the Verbatim layer and reconcile what it teaches the voice memory (once per recording,
    /// however often it is saved — the raw → verbatim differences).
    pub fn save_verbatim(&self, id: Uuid, text: String) -> Result<()> {
        // One learning step at a time: the page autosaves, and two overlapping saves of the same
        // recording must not both reconcile against the same "previously taught" list.
        let _learning = self.learn_lock.lock().unwrap();
        let mut meta = self.store.get_meta(id).ok_or(DictaphoneError::NotFound)?;
        self.store.write_verbatim(id, &VerbatimRevision { text: text.clone(), updated_at: Utc::now() })?;
        meta.has_verbatim = true;
        if let Ok(Some(raw)) = self.store.read_raw(id) {
            match self.memory.relearn(&raw.text(), &text, meta.language, &meta.learned) {
                Ok(now) => meta.learned = now,
                Err(e) => tracing::warn!(%id, error = %e, "verbatim saved, but the voice memory could not be updated"),
            }
        }
        self.store.save_meta(&meta)?;
        Ok(())
    }

    pub fn save_editorial(&self, id: Uuid, text: String) -> Result<()> {
        let mut meta = self.store.get_meta(id).ok_or(DictaphoneError::NotFound)?;
        self.store.write_editorial(id, &EditorialRevision { text, updated_at: Utc::now() })?;
        meta.has_editorial = true;
        self.store.save_meta(&meta)?;
        Ok(())
    }

    /// Approve `text` (taken from `layer`): written to `approved/` and, when the clipboard is on,
    /// copied to it. This is the only way text leaves the tool. Only a transcribed recording can be
    /// approved (again, once approved) — the page's rule, now the library's too (REGISTER 4).
    pub fn approve(&self, id: Uuid, text: &str, layer: Layer) -> Result<Approved> {
        let mut meta = self.store.get_meta(id).ok_or(DictaphoneError::NotFound)?;
        if !matches!(meta.state, JobState::ReadyForReview | JobState::Approved) {
            return Err(conflict(format!(
                "only a transcribed recording can be approved; this one is {}",
                serde_json::to_value(meta.state).ok().and_then(|v| v.as_str().map(|s| s.replace('_', " "))).unwrap_or_default()
            )));
        }
        let (approval, copied) = handoff::write_and_copy(&self.config, id, text, layer)?;
        meta.approval = Some(approval.clone());
        meta.state = JobState::Approved;
        self.store.save_meta(&meta)?;
        Ok(Approved { file: approval.file, copied })
    }

    /// Transcribe a failed recording again.
    pub fn retry(&self, id: Uuid) -> Result<()> {
        let mut meta = self.store.get_meta(id).ok_or(DictaphoneError::NotFound)?;
        if meta.state != JobState::Failed {
            return Err(conflict("recording is not in a failed state"));
        }
        if !self.store.audio_path(id).exists() {
            return Err(conflict("audio was deleted; cannot retry"));
        }
        meta.failure_reason = None;
        meta.state = JobState::Recorded;
        self.store.save_meta(&meta)?;
        self.jobs.enqueue(id);
        Ok(())
    }

    /// Transcribe a finished recording with other models, as read-only alternates. `models` names
    /// them; `None` means every model except the one that wrote RAW. Returns the models queued.
    pub fn compare(&self, id: Uuid, models: Option<Vec<String>>) -> Result<Vec<String>> {
        self.store.get_meta(id).ok_or(DictaphoneError::NotFound)?;
        self.jobs.compare(id, models).map_err(DictaphoneError::Conflict)
    }

    /// Transcribe a finished recording again in another language (the wrong-language flag's action):
    /// the old transcript moves to its history folder and what it taught the memory is withdrawn.
    pub fn retranscribe(&self, id: Uuid, language: Lang) -> Result<()> {
        self.store.get_meta(id).ok_or(DictaphoneError::NotFound)?;
        self.jobs.retranscribe(id, language).map_err(DictaphoneError::Conflict)
    }

    pub fn delete_audio(&self, id: Uuid) -> Result<()> {
        self.store.get_meta(id).ok_or(DictaphoneError::NotFound)?;
        self.store.delete_audio(id)?;
        Ok(())
    }

    pub fn delete_recording(&self, id: Uuid) -> Result<()> {
        self.store.delete_recording(id)?;
        Ok(())
    }

    // --- models ---

    /// Load a model's resident server now, in the background (watch [`Dictaphone::status`]).
    pub fn load_model(&self, model_id: &str) -> Result<()> {
        if Engines::load_in_background(self.jobs.engines(), model_id) {
            Ok(())
        } else {
            Err(DictaphoneError::NotFound)
        }
    }

    /// Stop a model's resident server (freeing its VRAM on a GPU build). `Ok(false)`: it was not
    /// running.
    pub fn unload_model(&self, model_id: &str, why: &str) -> Result<bool> {
        self.jobs.engines().unload(model_id, why).ok_or(DictaphoneError::NotFound)
    }

    // --- voice memory ---

    /// Add a glossary term (trimmed; empty aliases dropped).
    pub fn add_glossary_term(&self, canonical: &str, aliases: Vec<String>) -> Result<()> {
        if canonical.trim().is_empty() {
            return Err(conflict("glossary term is empty"));
        }
        let aliases = aliases.into_iter().map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect();
        self.memory.add_term(canonical.trim().to_string(), aliases)?;
        Ok(())
    }

    /// Split `text` at the last think-aloud marker (context vs request). Stateless.
    pub fn structure(&self, text: &str) -> Option<StructuredText> {
        structure_text(text, &self.memory.list_markers())
    }
}

/// Earlier builds kept the memory per profile at `<data>/memory.json`. If the shared file does not
/// exist yet but a per-profile one does, carry it over (once).
fn migrate_per_profile_memory(config: &Config) {
    let legacy = config.data_dir.join("memory.json");
    if config.memory_path.exists() || !legacy.exists() {
        return;
    }
    if let Some(parent) = config.memory_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::copy(&legacy, &config.memory_path) {
        Ok(_) => tracing::info!("migrated per-profile memory {} -> shared {}", legacy.display(), config.memory_path.display()),
        Err(e) => tracing::warn!(error = %e, "could not migrate per-profile memory"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::fake::FakeTranscriber;

    fn dictaphone(dir: &std::path::Path) -> Dictaphone {
        let engines = Arc::new(Engines::single("fake", None, Arc::new(FakeTranscriber::default())));
        Dictaphone::with_engines(crate::skeleton::test_config(dir.to_path_buf()), engines).unwrap()
    }

    fn recording_in(d: &Dictaphone, state: JobState) -> Uuid {
        let id = Uuid::new_v4();
        let mut meta = RecordingMeta::new(id, "dev".into(), 16_000, 1);
        meta.state = state;
        d.store.save_meta(&meta).unwrap();
        id
    }

    /// REGISTER 4: an API consumer could approve a recording while it was still being transcribed
    /// (the page hides the button). Only a transcribed recording can be approved — and re-approved.
    #[test]
    fn approve_needs_a_transcribed_recording() {
        let dir = tempfile::tempdir().unwrap();
        let d = dictaphone(dir.path());
        for state in [JobState::Recorded, JobState::Transcribing, JobState::Failed] {
            let id = recording_in(&d, state);
            match d.approve(id, "text", Layer::Verbatim) {
                Err(DictaphoneError::Conflict(m)) => assert!(m.contains("only a transcribed recording"), "{m}"),
                other => panic!("{state:?}: expected a refusal, got {other:?}"),
            }
            assert_eq!(d.store.get_meta(id).unwrap().state, state, "a refused approval changes nothing");
        }
        let id = recording_in(&d, JobState::ReadyForReview);
        assert!(!d.approve(id, "first", Layer::Verbatim).unwrap().copied, "the test config never copies");
        assert_eq!(d.store.get_meta(id).unwrap().state, JobState::Approved);
        d.approve(id, "second", Layer::Editorial).expect("an approved recording can be approved again");
    }
}
