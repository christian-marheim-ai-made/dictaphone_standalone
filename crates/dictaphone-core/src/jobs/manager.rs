//! The job runner (PLAN §7). One recording is processed at a time (a permit-of-one semaphore), so a
//! long recognition can't stampede the machine. The pipeline is:
//!
//! ```text
//! Recorded → Normalizing → Transcribing → PostProcessing → ReadyForReview   (or → Failed)
//! ```
//!
//! Each transition is persisted to `meta.json` immediately, so a crash leaves a recording in a known
//! state that the UI can show (and a `Failed` job can be retried).

use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::Utc;
use tokio::sync::Semaphore;
use uuid::Uuid;

use crate::audio::{analysis, wav};
use crate::config::Config;
use crate::engine::{TranscribeOpts, Transcriber};
use crate::jobs::state::JobState;
use crate::memory::MemoryStore;
use crate::transcript::flags::compute_flags;
use crate::transcript::model::{FlagKind, RawTranscript, ReviewFlag};
use crate::transcript::store::TranscriptStore;

#[derive(Clone)]
pub struct JobManager {
    store: Arc<TranscriptStore>,
    transcriber: Arc<dyn Transcriber>,
    config: Config,
    memory: Arc<MemoryStore>,
    sem: Arc<Semaphore>,
}

impl JobManager {
    pub fn new(
        store: Arc<TranscriptStore>,
        transcriber: Arc<dyn Transcriber>,
        config: Config,
        memory: Arc<MemoryStore>,
    ) -> Self {
        JobManager { store, transcriber, config, memory, sem: Arc::new(Semaphore::new(1)) }
    }

    /// Queue a freshly-recorded recording for processing. Returns immediately; the work runs on a
    /// background task and progress is observed by polling the recording's state.
    pub fn enqueue(&self, id: Uuid) {
        let this = self.clone();
        tokio::spawn(async move {
            if let Err(e) = this.run(id).await {
                tracing::warn!(%id, error = %e, "job failed");
                this.mark_failed(id, &e.to_string());
            }
        });
    }

    /// On startup, re-queue anything that was mid-flight when the process last stopped, and resolve
    /// any recording that was interrupted mid-capture (which can never be resumed).
    pub fn recover_incomplete(&self) {
        for meta in self.store.list() {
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
                    self.mark_failed(meta.id, "recording was interrupted before it was saved");
                }
                _ => {}
            }
        }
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

    async fn run(&self, id: Uuid) -> anyhow::Result<()> {
        // The recording's own language drives the recognizer, the prompt, the flags and the
        // suggestions (never auto-detected; records from before languages existed are English).
        let language = self.store.get_meta(id).map(|m| m.language).unwrap_or_default();
        let pack = language.pack();

        // Bias the recognizer with the built-in defaults plus the user's personal glossary.
        let mut prompt_glossary = self.config.glossary.clone();
        prompt_glossary.extend(self.memory.prompt_terms());
        let opts = TranscribeOpts {
            language,
            glossary: prompt_glossary,
            timeout: Duration::from_secs(self.config.transcribe_timeout_secs),
            work_dir: self.store.dir(id),
        };
        tracing::info!(%id, %language, glossary_terms = opts.glossary.len(), "job: start");

        // --- Normalize: load canonical audio + quality report ---
        self.set_state(id, JobState::Normalizing);
        let audio_path = self.store.audio_path(id);
        let samples = {
            let p = audio_path.clone();
            tokio::task::spawn_blocking(move || wav::read_wav_16k_mono(&p)).await??
        };
        let quality = analysis::analyze(&samples);
        if let Some(mut meta) = self.store.get_meta(id) {
            meta.quality = quality.clone();
            self.store.save_meta(&meta)?;
        }

        // If the audio is essentially silent, don't waste a recognition pass on it (PLAN §5):
        // produce an empty transcript + one explanatory flag and go straight to review.
        if quality.near_silent {
            let engine = self.transcriber.describe(&opts);
            let raw = RawTranscript { engine: engine.clone(), segments: Vec::new(), created_at: Utc::now() };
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

        // --- Transcribe (serialized; one at a time) ---
        let _permit = self.sem.acquire().await.expect("semaphore closed");
        self.set_state(id, JobState::Transcribing);

        let transcriber = self.transcriber.clone();
        let ap = audio_path.clone();
        let started = Instant::now();
        let mut raw = tokio::task::spawn_blocking(move || transcriber.transcribe(&ap, &opts))
            .await??;
        let transcribe_ms = started.elapsed().as_millis() as i64;
        drop(_permit);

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

        self.store.write_raw(id, &raw)?;
        if let Some(mut meta) = self.store.get_meta(id) {
            meta.engine = Some(raw.engine.clone());
            meta.flags = flags;
            meta.transcribe_ms = Some(transcribe_ms);
            meta.state = JobState::ReadyForReview;
            meta.failure_reason = None;
            self.store.save_meta(&meta)?;
        }
        tracing::info!(%id, ms = transcribe_ms, "transcript ready");
        Ok(())
    }
}
