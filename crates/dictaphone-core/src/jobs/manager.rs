//! The job runner (PLAN §7). ONE worker thread takes work from a queue, so one recording is
//! processed at a time and a long recognition can't stampede the machine — the single worker IS the
//! one-job-at-a-time guarantee (it replaced a permit-of-one semaphore in S4b, L2). Transcriptions
//! always go before comparisons: a dictation waits for the comparison already running, never for
//! the ones queued behind it (as under the old fair semaphore — review 2026-09-24). It needs no
//! async runtime: the runner behaves the same under the app's tokio server, a plain `fn main`, or a
//! game loop. The pipeline is:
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

use std::collections::{HashMap, VecDeque};
use std::path::Path;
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
    /// Dropped with the last handle: closes the queue, and the worker ends after the work in hand.
    _open: Arc<QueueOpen>,
}

/// Closes the queue when the last [`JobManager`] handle goes.
struct QueueOpen(Arc<Inner>);

impl Drop for QueueOpen {
    fn drop(&mut self) {
        self.0.queue.lock().unwrap().closed = true;
        self.0.queue_ready.notify_all();
    }
}

/// The worker's queue: transcriptions (new recordings, retries, re-transcriptions) are taken
/// before comparisons.
#[derive(Default)]
struct Queue {
    transcribe: VecDeque<Uuid>,
    compare: VecDeque<(Uuid, String, Lang)>,
    closed: bool,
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
    queue: Mutex<Queue>,
    queue_ready: Condvar,
}

/// One piece of work for the worker, taken in arrival order.
enum Work {
    Transcribe(Uuid),
    Compare { id: Uuid, model_id: String, language: Lang },
}

/// Why a job request was not carried out.
#[derive(Debug)]
pub enum JobError {
    /// Refused, with a sentence for the user (the recording is busy, its audio was deleted, …).
    Refused(String),
    /// It failed underneath (disk, I/O) — not something the user did.
    Failed(anyhow::Error),
}

impl std::fmt::Display for JobError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JobError::Refused(why) => f.write_str(why),
            JobError::Failed(e) => write!(f, "{e:#}"),
        }
    }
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
            queue: Mutex::new(Queue::default()),
            queue_ready: Condvar::new(),
        });
        let worker = inner.clone();
        std::thread::Builder::new()
            .name("dictaphone-jobs".into())
            .spawn(move || {
                // Ends when every JobManager clone is gone and the queue is empty.
                while let Some(work) = worker.next() {
                    // A panicking job must not take the runner down with it, and ends the way it did
                    // under tokio (where the engine's panic came back as an error): a transcription
                    // is marked Failed with the reason, a comparison is no longer pending.
                    let (id, compared) = match &work {
                        Work::Transcribe(id) => (*id, None),
                        Work::Compare { id, model_id, .. } => (*id, Some(model_id.clone())),
                    };
                    let w = &worker;
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| w.handle(work))).is_err() {
                        tracing::error!(%id, "job worker: a job panicked; the runner carries on with the next one");
                        match compared {
                            None => w.mark_failed(id, "the engine crashed while transcribing (a panic) — press Retry"),
                            Some(model_id) => w.compare_done(id, &model_id),
                        }
                        w.wake_waiters();
                    }
                }
            })
            .expect("spawning the job worker thread");
        JobManager { _open: Arc::new(QueueOpen(inner.clone())), inner }
    }

    pub fn engines(&self) -> &Arc<Engines> {
        &self.inner.engines
    }

    /// Queue a freshly-recorded recording for processing. Returns immediately; the work runs on the
    /// worker thread and progress is observed by polling the recording's state (or
    /// [`JobManager::wait_settled`]).
    pub fn enqueue(&self, id: Uuid) {
        self.inner.queue.lock().unwrap().transcribe.push_back(id);
        self.inner.queue_ready.notify_one();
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
        // `Duration::MAX` means "no limit" — and must not overflow into a panic (review 2026-09-24).
        let deadline = Instant::now().checked_add(timeout);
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
            match deadline {
                Some(deadline) => {
                    let now = Instant::now();
                    if now >= deadline {
                        return Waited::TimedOut(meta);
                    }
                    guard = finished.wait_timeout(guard, deadline - now).unwrap().0;
                }
                None => guard = finished.wait(guard).unwrap(),
            }
        }
    }

    // --- re-transcribe in another language (S5) ---

    /// Transcribe a finished recording again in `language` — the wrong-language flag's action. The
    /// old transcript, its revisions and alternates move to `history/<UTC>/`, what its Verbatim text
    /// taught the voice memory is withdrawn, and the pipeline runs again from the top.
    pub fn retranscribe(&self, id: Uuid, language: Lang) -> Result<(), JobError> {
        let store = &self.inner.store;
        let refuse = |why: &str| JobError::Refused(why.to_string());
        let mut meta = store.get_meta(id).ok_or_else(|| refuse("recording not found"))?;
        if !matches!(meta.state, JobState::ReadyForReview | JobState::Approved | JobState::Failed) {
            return Err(refuse("the recording is still being processed"));
        }
        if !store.audio_path(id).exists() {
            return Err(refuse("the audio was deleted; it cannot be transcribed again"));
        }
        if !self.comparing(id).is_empty() {
            return Err(refuse("a comparison is running; try again when it has finished"));
        }
        // Read the old text first, withdraw what it taught only once the archive succeeded: a failed
        // archive then leaves the transcript and the voice memory exactly as they were (review
        // 2026-09-24 — the memory used to be withdrawn first).
        let old_text = if meta.learned.is_empty() { None } else { store.read_raw(id).ok().flatten().map(|r| r.text()) };
        let archived = store
            .archive_transcript(id)
            .map_err(|e| JobError::Failed(e.context("could not archive the old transcript")))?;
        if let Some(text) = old_text {
            if let Err(e) = self.inner.memory.relearn(&text, &text, meta.language, &meta.learned) {
                tracing::warn!(%id, error = %e, "retranscribe: could not withdraw what the old transcript taught");
            }
        }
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
        store.save_meta(&meta).map_err(JobError::Failed)?;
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
        // A model named twice runs once (a repeat used to clear "pending" while one still ran).
        let mut seen = std::collections::HashSet::new();
        let targets: Vec<String> = targets.into_iter().filter(|m| seen.insert(m.clone())).collect();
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
        {
            let mut q = self.inner.queue.lock().unwrap();
            for model_id in &targets {
                q.compare.push_back((id, model_id.clone(), meta.language));
            }
        }
        self.inner.queue_ready.notify_one();
        Ok(targets)
    }

    /// Forget a deleted recording's pending comparisons: queued ones are dropped, and one that is
    /// running finds the recording gone and writes nothing.
    pub fn forget(&self, id: Uuid) {
        self.inner.queue.lock().unwrap().compare.retain(|(c, _, _)| *c != id);
        self.inner.comparing.lock().unwrap().remove(&id);
        self.inner.wake_waiters();
    }
}

impl Inner {
    /// The next piece of work: transcriptions first. `None` once every handle is gone and the
    /// queue is empty.
    fn next(&self) -> Option<Work> {
        let mut q = self.queue.lock().unwrap();
        loop {
            if let Some(id) = q.transcribe.pop_front() {
                return Some(Work::Transcribe(id));
            }
            if let Some((id, model_id, language)) = q.compare.pop_front() {
                return Some(Work::Compare { id, model_id, language });
            }
            if q.closed {
                return None;
            }
            q = self.queue_ready.wait(q).unwrap();
        }
    }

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
                // Deleted while this waited: nothing to compare, and writing would re-create the
                // recording's folder with its transcript in it (review 2026-09-24).
                if self.store.get_meta(id).is_some() {
                    let alt = self.compare_one(id, &model_id, language);
                    if let Err(e) = self.store.write_alternate(id, &alt) {
                        tracing::warn!(%id, model = %model_id, error = %e, "compare: could not save the alternate");
                    }
                } else {
                    tracing::info!(%id, model = %model_id, "compare: the recording was deleted; skipped");
                }
                self.compare_done(id, &model_id);
            }
        }
        self.wake_waiters();
    }

    /// One queued comparison of `id` by `model_id` is over (done, failed or crashed).
    fn compare_done(&self, id: Uuid, model_id: &str) {
        let mut pending = self.comparing.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(list) = pending.get_mut(&id) {
            if let Some(i) = list.iter().position(|m| m == model_id) {
                list.remove(i);
            }
            if list.is_empty() {
                pending.remove(&id);
            }
        }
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
        let checked = self.language_check(id, &model_id, own, &audio_path, &opts);
        raw.language_probe = checked.as_ref().ok().cloned().flatten();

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

        // The judge reported what language it heard: if that is clearly not this recording's, say
        // so first in the queue — the text may be a translation, not a transcript (S5). If it could
        // not be asked, say THAT: a missing flag must not look like a passed check.
        match &checked {
            Ok(_) => {
                if let Some(f) = crate::transcript::flags::wrong_language_flag(language, raw.language_probe.as_ref()) {
                    tracing::warn!(%id, %language, note = %f.note, "job: the audio sounds like another language");
                    flags.insert(0, f);
                }
            }
            Err(why) => flags.insert(
                0,
                ReviewFlag {
                    kind: FlagKind::LanguageUnchecked,
                    segment_index: None,
                    char_start: 0,
                    char_end: 0,
                    snippet: String::new(),
                    note: format!("the language was not checked: {why} — a wrong EN/NO/NN toggle would not be caught on this recording"),
                    replacement: None,
                },
            ),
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
    ) -> Result<Option<LanguageProbe>, String> {
        let judge = self.engines.for_language(Lang::En);
        let judge_id = judge.id.clone();
        // No check by design: a per-run judge cannot identify a language, or the check is off.
        if !judge.engine.can_identify_language() {
            return Ok(None);
        }
        let stamp = |p: LanguageProbe| Some(LanguageProbe { model_id: Some(judge_id.clone()), ..p });
        if judge_id == model_id {
            return match own {
                Some(p) => Ok(stamp(p)),
                None => Err(format!("{judge_id} gave no language table")),
            };
        }
        match judge.engine.identify_language(audio, opts) {
            Ok(p) => Ok(stamp(p)),
            Err(first) => {
                // Usually the judge was idle-stopped. It is the model serving English (on the fast
                // disk): load it and ask again, rather than leave the recording unchecked (review
                // 2026-09-24 — every NO recording after a break went unchecked, silently).
                tracing::info!(%id, judge = %judge_id, reason = %first, "job: loading the judge to check the language");
                match judge.engine.warm_up().and_then(|_| judge.engine.identify_language(audio, opts)) {
                    Ok(p) => Ok(stamp(p)),
                    Err(e) => {
                        tracing::warn!(%id, judge = %judge_id, reason = %e, "job: language not checked");
                        Err(format!("{judge_id} could not check it ({e})"))
                    }
                }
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
            // run log in the recording dir must not be overwritten by a comparison run. Never
            // created for a recording deleted in the meantime.
            if !self.store.dir(id).is_dir() {
                anyhow::bail!("the recording was deleted");
            }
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
