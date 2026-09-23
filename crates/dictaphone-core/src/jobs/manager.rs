//! The job runner (PLAN §7). ONE worker thread takes work from a channel in arrival order, so one
//! recording is processed at a time and a long recognition can't stampede the machine — the single
//! worker IS the one-job-at-a-time guarantee (it replaced a permit-of-one semaphore in S4b, L2). It
//! needs no async runtime: the runner behaves the same under the app's tokio server, a plain
//! `fn main`, or a game loop. The pipeline is:
//!
//! ```text
//! Recorded → Normalizing → Transcribing → PostProcessing → ReadyForReview   (or → Failed)
//! ```
//!
//! Each transition is persisted to `meta.json` immediately, so a crash leaves a recording in a known
//! state that the UI can show (and a `Failed` job can be retried).
//!
//! The model comes from the engine registry by the recording's language (S2). **Compare** jobs
//! transcribe a finished recording's audio with other models into read-only alternates — they queue
//! on the same worker and never touch RAW, the revisions, the flags or the voice memory.

use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use chrono::Utc;
use uuid::Uuid;

use crate::audio::{analysis, wav};
use crate::config::Config;
use crate::engine::registry::Engines;
use crate::engine::TranscribeOpts;
use crate::jobs::state::JobState;
use crate::memory::MemoryStore;
use crate::transcript::flags::compute_flags;
use crate::transcript::lang::Lang;
use crate::transcript::model::{Alternate, FlagKind, LanguageProbe, RawTranscript, RecordingMeta, ReviewFlag};
use crate::transcript::store::TranscriptStore;

/// The job runner's handle. Cheap to clone; the worker thread ends when the last clone is dropped.
#[derive(Clone)]
pub struct JobManager {
    inner: Arc<Inner>,
    tx: Sender<Work>,
}

struct Inner {
    store: Arc<TranscriptStore>,
    engines: Arc<Engines>,
    config: Config,
    memory: Arc<MemoryStore>,
    /// Models still being compared, per recording (shown by the page while it waits).
    comparing: Mutex<HashMap<Uuid, Vec<String>>>,
    /// Notified each time the worker finishes a piece of work, so waiters re-check their recording.
    finished: (Mutex<()>, Condvar),
}

/// One piece of work for the worker, taken in arrival order.
enum Work {
    Transcribe(Uuid),
    Compare { id: Uuid, model_id: String, language: Lang },
}

/// What [`JobManager::wait_settled`] saw.
#[derive(Debug)]
pub enum Waited {
    /// Transcribed, approved or failed — and no comparison still running for it.
    Settled(RecordingMeta),
    /// Still in progress when the time ran out.
    TimedOut(RecordingMeta),
    NotFound,
}

impl JobManager {
    pub fn new(
        store: Arc<TranscriptStore>,
        engines: Arc<Engines>,
        config: Config,
        memory: Arc<MemoryStore>,
    ) -> Self {
        let inner = Arc::new(Inner {
            store,
            engines,
            config,
            memory,
            comparing: Mutex::new(HashMap::new()),
            finished: (Mutex::new(()), Condvar::new()),
        });
        let (tx, rx) = channel::<Work>();
        let worker = inner.clone();
        std::thread::Builder::new()
            .name("dictaphone-jobs".into())
            .spawn(move || {
                // Ends when every JobManager clone — every Sender — is gone.
                for work in rx {
                    // A panicking job must not take the runner down with it: under tokio a panic
                    // ended only its own task. Its recording stays where it was (REGISTER 24).
                    let w = &worker;
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.handle(work))).is_err() {
                        tracing::error!("job worker: a job panicked; the runner carries on with the next one");
                        w.wake_waiters();
                    }
                }
            })
            .expect("spawning the job worker thread");
        JobManager { inner, tx }
    }

    pub fn engines(&self) -> &Arc<Engines> {
        &self.inner.engines
    }

    /// Queue a freshly-recorded recording for processing. Returns immediately; the work runs on the
    /// worker thread and progress is observed by polling the recording's state (or
    /// [`JobManager::wait_settled`]).
    pub fn enqueue(&self, id: Uuid) {
        if self.tx.send(Work::Transcribe(id)).is_err() {
            tracing::error!(%id, "job worker is gone; the recording stays queued until the next start");
        }
    }

    /// On startup, re-queue anything that was mid-flight when the process last stopped, and resolve
    /// any recording that was interrupted mid-capture (which can never be resumed).
    pub fn recover_incomplete(&self) {
        for meta in self.inner.store.list() {
            match meta.state {
                JobState::Recorded
                | JobState::Normalizing
                | JobState::Transcribing
                | JobState::PostProcessing => {
                    tracing::info!(id = %meta.id, state = ?meta.state, "recovering incomplete job");
                    self.enqueue(meta.id);
                }
                JobState::Recording => {
                    // Persisted before any audio.wav existed; the capture was interrupted and there
                    // is nothing to process. Move it to a terminal, visible state instead of leaving
                    // a permanent "Recording" ghost that can neither be recovered nor retried.
                    tracing::warn!(id = %meta.id, "recording interrupted before stop; marking failed");
                    self.inner.mark_failed(meta.id, "recording was interrupted before it was saved");
                }
                _ => {}
            }
        }
    }

    /// Block until the recording is transcribed, approved or failed and no comparison is running
    /// for it — or until `timeout`. For callers that are not a polling page (the facade, tests).
    pub fn wait_settled(&self, id: Uuid, timeout: Duration) -> Waited {
        let deadline = Instant::now() + timeout;
        let (lock, finished) = &self.inner.finished;
        // Holding the lock while checking means the worker's notification cannot slip in between
        // the check and the wait.
        let mut guard = lock.lock().unwrap();
        loop {
            let Some(meta) = self.inner.store.get_meta(id) else { return Waited::NotFound };
            let done = matches!(meta.state, JobState::ReadyForReview | JobState::Approved | JobState::Failed);
            if done && self.comparing(id).is_empty() {
                return Waited::Settled(meta);
            }
            let now = Instant::now();
            if now >= deadline {
                return Waited::TimedOut(meta);
            }
            guard = finished.wait_timeout(guard, deadline - now).unwrap().0;
        }
    }

    // --- re-transcribe in another language (S5) ---

    /// Transcribe a finished recording again in `language` — the wrong-language flag's action. The
    /// old transcript, its revisions and alternates move to `history/<UTC>/`, what its Verbatim text
    /// taught the voice memory is withdrawn, and the pipeline runs again from the top.
    pub fn retranscribe(&self, id: Uuid, language: Lang) -> Result<(), String> {
        let store = &self.inner.store;
        let mut meta = store.get_meta(id).ok_or_else(|| "recording not found".to_string())?;
        if !matches!(meta.state, JobState::ReadyForReview | JobState::Approved | JobState::Failed) {
            return Err("the recording is still being processed".into());
        }
        if !store.audio_path(id).exists() {
            return Err("the audio was deleted; it cannot be transcribed again".into());
        }
        if !self.comparing(id).is_empty() {
            return Err("a comparison is running; try again when it has finished".into());
        }
        if !meta.learned.is_empty() {
            if let Ok(Some(raw)) = store.read_raw(id) {
                let text = raw.text();
                if let Err(e) = self.inner.memory.relearn(&text, &text, meta.language, &meta.learned) {
                    tracing::warn!(%id, error = %e, "retranscribe: could not withdraw what the old transcript taught");
                }
            }
        }
        let archived = store.archive_transcript(id).map_err(|e| format!("could not archive the old transcript: {e}"))?;
        tracing::info!(%id, from = %meta.language, to = %language, archived = %archived.display(), "retranscribe: queued");
        meta.language = language;
        meta.learned.clear();
        meta.has_verbatim = false;
        meta.has_editorial = false;
        meta.flags.clear();
        meta.engine = None;
        meta.transcribe_ms = None;
        meta.failure_reason = None;
        meta.state = JobState::Recorded;
        store.save_meta(&meta).map_err(|e| e.to_string())?;
        self.enqueue(id);
        Ok(())
    }

    // --- compare (read-only alternates) ---

    /// The models still being compared for this recording.
    pub fn comparing(&self, id: Uuid) -> Vec<String> {
        self.inner.comparing.lock().unwrap().get(&id).cloned().unwrap_or_default()
    }

    /// Queue transcriptions of a finished recording by other models. `models` names them; `None`
    /// means every model except the one that produced RAW. Returns the models queued, or a
    /// user-facing reason why nothing can be compared.
    pub fn compare(&self, id: Uuid, models: Option<Vec<String>>) -> Result<Vec<String>, String> {
        let store = &self.inner.store;
        let meta = store.get_meta(id).ok_or_else(|| "recording not found".to_string())?;
        if !matches!(meta.state, JobState::ReadyForReview | JobState::Approved) {
            return Err("the recording is not transcribed yet".into());
        }
        if !store.audio_path(id).exists() {
            return Err("the audio was deleted; there is nothing to compare".into());
        }
        let primary = meta.engine.as_ref().and_then(|e| e.model_id.clone());
        let engines = &self.inner.engines;
        let targets: Vec<String> = match models {
            Some(list) => list.into_iter().filter(|m| engines.get(m).is_some()).collect(),
            None => engines.ids().into_iter().filter(|m| Some(m) != primary.as_ref()).collect(),
        };
        if targets.is_empty() {
            return Err("there is no other model to compare with".into());
        }
        {
            let mut pending = self.inner.comparing.lock().unwrap();
            let entry = pending.entry(id).or_default();
            if !entry.is_empty() {
                return Err("a comparison is already running for this recording".into());
            }
            *entry = targets.clone();
        }
        tracing::info!(%id, language = %meta.language, models = ?targets, "compare: queued");
        for model_id in &targets {
            let work = Work::Compare { id, model_id: model_id.clone(), language: meta.language };
            if self.tx.send(work).is_err() {
                tracing::error!(%id, model = %model_id, "job worker is gone; the comparison was not queued");
            }
        }
        Ok(targets)
    }
}

impl Inner {
    /// Do one piece of work, then wake anyone waiting on a recording.
    fn handle(&self, work: Work) {
        match work {
            Work::Transcribe(id) => {
                if let Err(e) = self.run(id) {
                    tracing::warn!(%id, error = %e, "job failed");
                    self.mark_failed(id, &e.to_string());
                }
            }
            Work::Compare { id, model_id, language } => {
                let alt = self.compare_one(id, &model_id, language);
                if let Err(e) = self.store.write_alternate(id, &alt) {
                    tracing::warn!(%id, model = %model_id, error = %e, "compare: could not save the alternate");
                }
                let mut pending = self.comparing.lock().unwrap();
                if let Some(list) = pending.get_mut(&id) {
                    list.retain(|m| m != &model_id);
                    if list.is_empty() {
                        pending.remove(&id);
                    }
                }
            }
        }
        self.wake_waiters();
    }

    fn wake_waiters(&self) {
        let (lock, finished) = &self.finished;
        let _guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        finished.notify_all();
    }

    fn set_state(&self, id: Uuid, state: JobState) {
        if let Some(mut meta) = self.store.get_meta(id) {
            meta.state = state;
            let _ = self.store.save_meta(&meta);
        }
    }

    fn mark_failed(&self, id: Uuid, reason: &str) {
        if let Some(mut meta) = self.store.get_meta(id) {
            meta.state = JobState::Failed;
            meta.failure_reason = Some(reason.to_string());
            let _ = self.store.save_meta(&meta);
        }
    }

    /// Recognition options for a recording in `language`: the built-in glossary plus the owner's.
    fn opts_for(&self, id: Uuid, language: Lang) -> TranscribeOpts {
        let mut glossary = self.config.glossary.clone();
        glossary.extend(self.memory.prompt_terms());
        TranscribeOpts {
            language,
            glossary,
            timeout: Duration::from_secs(self.config.transcribe_timeout_secs),
            work_dir: self.store.dir(id),
            language_probe: false,
        }
    }

    fn run(&self, id: Uuid) -> anyhow::Result<()> {
        // The recording's own language drives the model, the prompt, the flags and the suggestions
        // (never auto-detected; records from before languages existed are English).
        let language = self.store.get_meta(id).map(|m| m.language).unwrap_or_default();
        let pack = language.pack();
        let model = self.engines.for_language(language);
        let (model_id, transcriber) = (model.id.clone(), model.engine.clone());
        let mut opts = self.opts_for(id, language);
        // Only the judging model's own language table is worth its encoder pass (S5b).
        opts.language_probe = self.engines.for_language(Lang::En).id == model_id;
        tracing::info!(%id, %language, model = %model_id, glossary_terms = opts.glossary.len(), "job: start");

        // --- Normalize: load canonical audio + quality report ---
        self.set_state(id, JobState::Normalizing);
        let audio_path = self.store.audio_path(id);
        let samples = wav::read_wav_16k_mono(&audio_path)?;
        let quality = analysis::analyze(&samples);
        if let Some(mut meta) = self.store.get_meta(id) {
            meta.quality = quality.clone();
            self.store.save_meta(&meta)?;
        }

        // If the audio is essentially silent, don't waste a recognition pass on it (PLAN §5):
        // produce an empty transcript + one explanatory flag and go straight to review.
        if quality.near_silent {
            let mut engine = transcriber.describe(&opts);
            engine.model_id = Some(model_id.clone());
            let raw = RawTranscript { engine: engine.clone(), segments: Vec::new(), created_at: Utc::now(), language_probe: None };
            self.store.write_raw(id, &raw)?;
            if let Some(mut meta) = self.store.get_meta(id) {
                meta.engine = Some(engine);
                meta.flags = vec![ReviewFlag {
                    kind: FlagKind::Silence,
                    segment_index: None,
                    char_start: 0,
                    char_end: 0,
                    snippet: String::new(),
                    note: "recording was near-silent — no speech detected; recognition skipped".to_string(),
                    replacement: None,
                }];
                meta.transcribe_ms = Some(0);
                meta.state = JobState::ReadyForReview;
                meta.failure_reason = None;
                self.store.save_meta(&meta)?;
            }
            tracing::info!(%id, "near-silent recording; skipped recognition");
            return Ok(());
        }

        // --- Transcribe (the worker runs one job at a time) ---
        self.set_state(id, JobState::Transcribing);
        let started = Instant::now();
        let mut raw = transcriber.transcribe(&audio_path, &opts)?;
        let transcribe_ms = started.elapsed().as_millis() as i64;
        raw.engine.model_id = Some(model_id.clone());
        let own = raw.language_probe.take();
        raw.language_probe = self.language_check(id, &model_id, own, &audio_path, &opts);

        // --- Post-process: audio-derived silence signal + review flags ---
        self.set_state(id, JobState::PostProcessing);
        let silence = analysis::SilenceProxy::new(&samples);
        for seg in &mut raw.segments {
            seg.no_speech_prob = silence.no_speech(seg.t0_ms, seg.t1_ms);
        }
        let mut flag_glossary = self.config.glossary.clone();
        flag_glossary.extend(self.memory.flag_terms());
        let mut flags = compute_flags(&raw, pack, &flag_glossary, self.config.low_confidence_threshold);

        // Surface (never auto-apply) corrections you've made before, in this language, that appear
        // in this transcript.
        for s in self.memory.suggest(&raw.text(), language) {
            flags.push(ReviewFlag {
                kind: FlagKind::Correction,
                segment_index: None,
                char_start: 0,
                char_end: 0,
                snippet: s.recognized.clone(),
                note: format!(
                    "you previously corrected '{}' → '{}' ({}×)",
                    s.recognized, s.corrected, s.count
                ),
                replacement: Some(s.corrected.clone()),
            });
        }

        // The resident reported what language it heard: if that is clearly not this recording's, say
        // so first in the queue — the text may be a translation, not a transcript (S5).
        if let Some(f) = crate::transcript::flags::wrong_language_flag(language, raw.language_probe.as_ref()) {
            tracing::warn!(%id, %language, note = %f.note, "job: the audio sounds like another language");
            flags.insert(0, f);
        }

        self.store.write_raw(id, &raw)?;
        if let Some(mut meta) = self.store.get_meta(id) {
            meta.engine = Some(raw.engine.clone());
            meta.flags = flags;
            meta.transcribe_ms = Some(transcribe_ms);
            meta.state = JobState::ReadyForReview;
            meta.failure_reason = None;
            self.store.save_meta(&meta)?;
        }
        tracing::info!(%id, model = %model_id, ms = transcribe_ms, "transcript ready");
        Ok(())
    }

    /// The wrong-language check's evidence (S5b). The model that serves English judges: large-v3
    /// recognises every language, while NB-Whisper answers "Norwegian" even for English speech
    /// (`en` 0.002 on jfk.wav — REGISTER row 20). When the judge transcribed the recording, its own
    /// table (asked for in the same request) is the evidence; otherwise the judge gets a detect-only
    /// request — but only if it is already loaded. `None` means not checked; the reason is logged.
    fn language_check(
        &self,
        id: Uuid,
        model_id: &str,
        own: Option<LanguageProbe>,
        audio: &Path,
        opts: &TranscribeOpts,
    ) -> Option<LanguageProbe> {
        let judge = self.engines.for_language(Lang::En);
        let judge_id = judge.id.clone();
        if judge_id == model_id {
            if own.is_none() {
                tracing::info!(%id, judge = %judge_id, "job: language not checked — the model gave no language table (per-run engine, or the check is off)");
            }
            return own.map(|p| LanguageProbe { model_id: Some(judge_id), ..p });
        }
        match judge.engine.identify_language(audio, opts) {
            Ok(p) => Some(LanguageProbe { model_id: Some(judge_id), ..p }),
            Err(e) => {
                tracing::info!(%id, judge = %judge_id, reason = %e, "job: language not checked");
                None
            }
        }
    }

    fn compare_one(&self, id: Uuid, model_id: &str, language: Lang) -> Alternate {
        let started = Instant::now();
        let result = (|| -> anyhow::Result<RawTranscript> {
            let model = self
                .engines
                .get(model_id)
                .ok_or_else(|| anyhow::anyhow!("unknown model {model_id}"))?;
            // A scratch work dir per model: the CLI writes its JSON and run log there, and RAW's own
            // run log in the recording dir must not be overwritten by a comparison run.
            let work = self.store.dir(id).join("alt").join(format!("work-{model_id}"));
            std::fs::create_dir_all(&work)?;
            let mut opts = self.opts_for(id, language);
            opts.work_dir = work.clone();
            let mut raw = model.engine.transcribe(&self.store.audio_path(id), &opts)?;
            let _ = std::fs::remove_dir_all(&work);
            raw.engine.model_id = Some(model_id.to_string());
            Ok(raw)
        })();
        let ms = started.elapsed().as_millis() as i64;
        match result {
            Ok(raw) => {
                tracing::info!(%id, model = %model_id, ms, "compare: alternate ready");
                Alternate {
                    model_id: model_id.to_string(),
                    language,
                    created_at: Utc::now(),
                    transcribe_ms: Some(ms),
                    transcript: Some(raw),
                    error: None,
                }
            }
            Err(e) => {
                tracing::warn!(%id, model = %model_id, error = %e, "compare: model failed");
                Alternate {
                    model_id: model_id.to_string(),
                    language,
                    created_at: Utc::now(),
                    transcribe_ms: Some(ms),
                    transcript: None,
                    error: Some(e.to_string()),
                }
            }
        }
    }
}
