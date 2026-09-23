//! HTTP surface (PLAN §11). Loopback JSON REST + static UI + WAV playback. The browser only
//! *controls and reviews*; capture and recognition happen in the Rust process. Progress is observed
//! by polling recording state (no websockets — this is a batch dictaphone).

#[cfg(test)]
mod golden;

use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, Path, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post, put},
    Json, Router,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use dictaphone_core::audio::capture::{list_input_devices, Recorder};
use dictaphone_core::audio::wav;
use dictaphone_core::handoff;
use dictaphone_core::jobs::state::JobState;
use dictaphone_core::memory::{CorrectionEvent, GlossaryTerm};
use dictaphone_core::transcript::lang::Lang;
use dictaphone_core::transcript::model::{
    EditorialRevision, EngineInfo, Layer, RecordingMeta, Segment, VerbatimRevision,
};
use crate::Shared;

/// The in-progress recording (at most one at a time).
pub struct CaptureSession {
    pub id: Uuid,
    pub recorder: Recorder,
}

/// The single capture slot. `Starting` reserves the slot across the (awaited) device open, so two
/// concurrent `record/start` requests cannot both pass the "is anything recording?" check — the old
/// `is_some()` test released the lock across the await (a TOCTOU that orphaned a recorder).
pub enum CaptureSlot {
    Idle,
    Starting,
    Recording(CaptureSession),
}

pub fn router(state: Shared, web_dir: std::path::PathBuf) -> Router {
    Router::new()
        .route("/api/status", get(status))
        .route("/api/devices", get(devices))
        .route("/api/level", get(level))
        .route("/api/record/start", post(record_start))
        .route("/api/record/stop", post(record_stop))
        .route("/api/record/cancel", post(record_cancel))
        .route("/api/record/pause", post(record_pause))
        .route("/api/record/resume", post(record_resume))
        .route("/api/recordings", get(list_recordings))
        .route("/api/recordings/:id", get(recording_detail).delete(delete_recording))
        .route("/api/recordings/:id/audio", get(recording_audio).delete(delete_audio))
        .route("/api/recordings/:id/verbatim", put(put_verbatim))
        .route("/api/recordings/:id/editorial", put(put_editorial))
        .route("/api/recordings/:id/approve", post(approve))
        .route("/api/recordings/:id/retry", post(retry))
        .route("/api/recordings/:id/compare", post(compare))
        .route("/api/recordings/:id/retranscribe", post(retranscribe))
        .route("/api/engines/:id/load", post(engine_load))
        .route("/api/engines/:id/unload", post(engine_unload))
        .route("/api/glossary", get(glossary_list).post(glossary_add))
        .route("/api/glossary/remove", post(glossary_remove))
        .route("/api/corrections", get(corrections_list))
        .route("/api/corrections/forget", post(corrections_forget))
        .route("/api/markers", get(markers_list).put(markers_set))
        .route("/api/structure", post(structure_preview))
        // Import allows large audio uploads, so it opts out of the default body limit.
        .route("/api/import", post(import).layer(DefaultBodyLimit::max(1024 * 1024 * 1024)))
        // The page files: always revalidated, so a browser never keeps running an old app.js after
        // an update (without a Cache-Control header Chrome caches them heuristically).
        .fallback_service(
            tower::ServiceBuilder::new()
                .layer(tower_http::set_header::SetResponseHeaderLayer::overriding(
                    header::CACHE_CONTROL,
                    header::HeaderValue::from_static("no-cache"),
                ))
                .service(ServeDir::new(web_dir)),
        )
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

// --------------------------------------------------------------------------------------------
// Error type
// --------------------------------------------------------------------------------------------

pub enum AppError {
    NotFound,
    Conflict(String),
    Internal(anyhow::Error),
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let (status, msg) = match self {
            AppError::NotFound => (StatusCode::NOT_FOUND, "not found".to_string()),
            AppError::Conflict(m) => (StatusCode::CONFLICT, m),
            AppError::Internal(e) => {
                tracing::error!(error = %e, "internal error");
                (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
            }
        };
        (status, Json(ErrResp { error: msg })).into_response()
    }
}

impl<E: Into<anyhow::Error>> From<E> for AppError {
    fn from(e: E) -> Self {
        AppError::Internal(e.into())
    }
}

// --------------------------------------------------------------------------------------------
// DTOs
// --------------------------------------------------------------------------------------------

#[derive(Serialize)]
struct ErrResp {
    error: String,
}

#[derive(Serialize)]
struct StatusResp {
    engine: EngineInfo,
    engine_kind: String,
    recording: bool,
    /// The language new recordings get when the client does not choose one.
    default_language: Lang,
    /// Every dictation language the tool knows, for the client's toggle.
    languages: Vec<LangInfo>,
    /// Set when the voice-memory file could not be read at startup: where it was set aside.
    #[serde(skip_serializing_if = "Option::is_none")]
    memory_warning: Option<String>,
    /// Every configured model: which languages it serves and how it runs.
    models: Vec<dictaphone_core::engine::registry::ModelStatus>,
}

#[derive(Serialize)]
struct LangInfo {
    code: Lang,
    label: &'static str,
}

#[derive(Deserialize, Default)]
struct StartReq {
    #[serde(default)]
    device_name: Option<String>,
    /// Dictation language for this recording; the configured default when absent.
    #[serde(default)]
    language: Option<Lang>,
}

#[derive(Serialize)]
struct StartResp {
    id: Uuid,
    device_name: String,
    sample_rate: u32,
    channels: u16,
    language: Lang,
}

#[derive(Serialize)]
struct IdResp {
    id: Uuid,
}

#[derive(Serialize)]
struct LevelResp {
    recording: bool,
    id: Option<Uuid>,
    level: f32,
    paused: bool,
}

#[derive(Deserialize)]
struct TextReq {
    text: String,
}

#[derive(Deserialize)]
struct ApproveReq {
    text: String,
    source_layer: Layer,
}

#[derive(Serialize)]
struct ApproveResp {
    file: String,
    copied: bool,
}

#[derive(Serialize)]
struct RecordingDetail {
    meta: RecordingMeta,
    raw_text: Option<String>,
    segments: Vec<Segment>,
    verbatim: Option<String>,
    editorial: Option<String>,
    /// Read-only transcriptions of the same audio by other models (compare).
    alternates: Vec<AlternateView>,
    /// Models still being compared.
    compare_pending: Vec<String>,
}

#[derive(Serialize)]
struct AlternateView {
    model_id: String,
    language: Lang,
    text: Option<String>,
    /// Mean token probability over the whole transcript (0–1), when there is one.
    avg_prob: Option<f32>,
    transcribe_ms: Option<i64>,
    error: Option<String>,
    created_at: chrono::DateTime<Utc>,
}

impl From<dictaphone_core::transcript::model::Alternate> for AlternateView {
    fn from(a: dictaphone_core::transcript::model::Alternate) -> Self {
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

#[derive(Deserialize, Default)]
struct CompareReq {
    /// Model ids to compare with; every other model when absent.
    #[serde(default)]
    models: Option<Vec<String>>,
}

#[derive(Serialize)]
struct CompareResp {
    queued: Vec<String>,
}

#[derive(Serialize)]
struct OkResp {
    ok: bool,
}

// --------------------------------------------------------------------------------------------
// Handlers
// --------------------------------------------------------------------------------------------

async fn status(State(st): State<Shared>) -> Json<StatusResp> {
    let recording = !matches!(&*st.capture.lock().unwrap(), CaptureSlot::Idle);
    Json(StatusResp {
        engine: st.engine_info.clone(),
        engine_kind: st.config.engine_kind().to_string(),
        recording,
        default_language: st.config.language,
        languages: Lang::ALL.iter().map(|&l| LangInfo { code: l, label: l.label() }).collect(),
        memory_warning: st.memory.quarantined().map(|q| {
            format!("The voice memory file could not be read; it was set aside as {} and a fresh memory started.", q.display())
        }),
        models: st.jobs.engines().status(),
    })
}

async fn devices() -> Json<Vec<String>> {
    Json(list_input_devices())
}

async fn level(State(st): State<Shared>) -> Json<LevelResp> {
    let guard = st.capture.lock().unwrap();
    match &*guard {
        CaptureSlot::Recording(s) => Json(LevelResp {
            recording: true,
            id: Some(s.id),
            level: s.recorder.peak_level(),
            paused: s.recorder.is_paused(),
        }),
        _ => Json(LevelResp { recording: false, id: None, level: 0.0, paused: false }),
    }
}

async fn record_pause(State(st): State<Shared>) -> Result<Json<OkResp>, AppError> {
    set_paused(&st, true)
}

async fn record_resume(State(st): State<Shared>) -> Result<Json<OkResp>, AppError> {
    set_paused(&st, false)
}

fn set_paused(st: &Shared, paused: bool) -> Result<Json<OkResp>, AppError> {
    match &*st.capture.lock().unwrap() {
        CaptureSlot::Recording(s) => {
            s.recorder.set_paused(paused);
            Ok(Json(OkResp { ok: true }))
        }
        _ => Err(AppError::Conflict("no recording in progress".into())),
    }
}

async fn record_start(
    State(st): State<Shared>,
    Json(req): Json<StartReq>,
) -> Result<Json<StartResp>, AppError> {
    // Atomically reserve the single slot BEFORE opening the device. Any later failure rolls the
    // reservation back to Idle; a Recorder created but not stored is dropped here and its Drop stops
    // the capture thread + releases the mic.
    {
        let mut slot = st.capture.lock().unwrap();
        match *slot {
            CaptureSlot::Idle => *slot = CaptureSlot::Starting,
            _ => return Err(AppError::Conflict("a recording is already in progress".into())),
        }
    }

    let max = st.config.max_recording_secs;
    let language = req.language.unwrap_or(st.config.language);
    let started = async {
        let recorder =
            tokio::task::spawn_blocking(move || Recorder::start(req.device_name, max)).await??;
        let info = recorder.info().clone();
        let id = Uuid::new_v4();
        let mut meta =
            RecordingMeta::new(id, info.device_name.clone(), info.sample_rate, info.channels);
        meta.language = language;
        meta.state = JobState::Recording;
        tracing::info!(%id, device = %info.device_name, %language, "record: started");
        st.store.save_meta(&meta)?;
        Ok::<_, AppError>((recorder, id, info))
    }
    .await;

    match started {
        Ok((recorder, id, info)) => {
            *st.capture.lock().unwrap() = CaptureSlot::Recording(CaptureSession { id, recorder });
            Ok(Json(StartResp {
                id,
                device_name: info.device_name,
                sample_rate: info.sample_rate,
                channels: info.channels,
                language,
            }))
        }
        Err(e) => {
            *st.capture.lock().unwrap() = CaptureSlot::Idle;
            Err(e)
        }
    }
}

async fn record_stop(State(st): State<Shared>) -> Result<Json<IdResp>, AppError> {
    let session = {
        let mut slot = st.capture.lock().unwrap();
        match std::mem::replace(&mut *slot, CaptureSlot::Idle) {
            CaptureSlot::Recording(s) => s,
            CaptureSlot::Starting => {
                *slot = CaptureSlot::Starting;
                return Err(AppError::Conflict("recording is still starting".into()));
            }
            CaptureSlot::Idle => {
                return Err(AppError::Conflict("no recording in progress".into()))
            }
        }
    };
    let id = session.id;

    let captured = tokio::task::spawn_blocking(move || session.recorder.stop()).await?;

    // Normalize to canonical 16 kHz mono and write the WAV (off the async runtime).
    let path = st.store.audio_path(id);
    tokio::task::spawn_blocking(move || {
        let samples = wav::to_canonical(
            &captured.interleaved,
            captured.info.channels,
            captured.info.sample_rate,
        );
        wav::write_wav_pcm16(&path, &samples)
    })
    .await??;

    if let Some(mut meta) = st.store.get_meta(id) {
        meta.state = JobState::Recorded;
        st.store.save_meta(&meta)?;
    }
    st.jobs.enqueue(id);

    Ok(Json(IdResp { id }))
}

async fn record_cancel(State(st): State<Shared>) -> Result<Json<OkResp>, AppError> {
    let session = {
        let mut slot = st.capture.lock().unwrap();
        match std::mem::replace(&mut *slot, CaptureSlot::Idle) {
            CaptureSlot::Recording(s) => Some(s),
            // Leave a still-starting reservation intact; it will resolve itself.
            CaptureSlot::Starting => {
                *slot = CaptureSlot::Starting;
                None
            }
            CaptureSlot::Idle => None,
        }
    };
    if let Some(session) = session {
        let id = session.id;
        let _ = tokio::task::spawn_blocking(move || {
            let _ = session.recorder.stop();
        })
        .await;
        let _ = st.store.delete_recording(id);
    }
    Ok(Json(OkResp { ok: true }))
}

async fn list_recordings(State(st): State<Shared>) -> Json<Vec<RecordingMeta>> {
    Json(st.store.list())
}

#[derive(Deserialize)]
struct ImportQuery {
    #[serde(default)]
    ext: Option<String>,
    #[serde(default)]
    name: Option<String>,
    /// Dictation language of the file; the configured default when absent.
    #[serde(default)]
    language: Option<Lang>,
}

/// Import an existing audio file (mp3/m4a/flac/wav/ogg): decode + normalize to canonical 16 kHz mono
/// and run it through the same job pipeline as a recording.
async fn import(
    State(st): State<Shared>,
    Query(q): Query<ImportQuery>,
    body: Bytes,
) -> Result<Json<IdResp>, AppError> {
    if body.is_empty() {
        return Err(AppError::Conflict("empty upload".into()));
    }
    let bytes = body.to_vec();
    let ext = q.ext.clone();
    let (samples16k, rate) = tokio::task::spawn_blocking(move || -> anyhow::Result<(Vec<f32>, u32)> {
        let (mono, rate) = dictaphone_core::audio::decode::decode_to_mono_f32(bytes, ext.as_deref())?;
        let s16 = dictaphone_core::audio::wav::resample_to_16k(&mono, rate);
        Ok((s16, rate))
    })
    .await??;

    let id = Uuid::new_v4();
    let path = st.store.audio_path(id);
    tokio::task::spawn_blocking(move || dictaphone_core::audio::wav::write_wav_pcm16(&path, &samples16k))
        .await??;

    let name = q.name.unwrap_or_else(|| "file".to_string());
    let mut meta = RecordingMeta::new(id, format!("import: {name}"), rate, 1);
    meta.language = q.language.unwrap_or(st.config.language);
    meta.state = JobState::Recorded;
    tracing::info!(%id, file = %name, language = %meta.language, "import: queued");
    st.store.save_meta(&meta)?;
    st.jobs.enqueue(id);
    Ok(Json(IdResp { id }))
}

async fn recording_detail(
    State(st): State<Shared>,
    Path(id): Path<Uuid>,
) -> Result<Json<RecordingDetail>, AppError> {
    let meta = st.store.get_meta(id).ok_or(AppError::NotFound)?;
    let raw = st.store.read_raw(id)?;
    let (raw_text, segments) = match raw {
        Some(r) => (Some(r.text()), r.segments),
        None => (None, Vec::new()),
    };
    let verbatim = st.store.read_verbatim(id)?.map(|v| v.text);
    let editorial = st.store.read_editorial(id)?.map(|e| e.text);
    let alternates = st.store.read_alternates(id)?.into_iter().map(AlternateView::from).collect();
    let compare_pending = st.jobs.comparing(id);
    Ok(Json(RecordingDetail { meta, raw_text, segments, verbatim, editorial, alternates, compare_pending }))
}

async fn recording_audio(
    State(st): State<Shared>,
    Path(id): Path<Uuid>,
) -> Result<Response, AppError> {
    let path = st.store.audio_path(id);
    let bytes = tokio::fs::read(&path).await.map_err(|_| AppError::NotFound)?;
    Ok(([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response())
}

async fn put_verbatim(
    State(st): State<Shared>,
    Path(id): Path<Uuid>,
    Json(req): Json<TextReq>,
) -> Result<Json<OkResp>, AppError> {
    // One learning step at a time: the page autosaves, and two overlapping saves of the same
    // recording must not both reconcile against the same "previously taught" list.
    let _learning = st.learn_lock.lock().unwrap();
    let mut meta = st.store.get_meta(id).ok_or(AppError::NotFound)?;
    st.store.write_verbatim(id, &VerbatimRevision { text: req.text.clone(), updated_at: Utc::now() })?;
    meta.has_verbatim = true;
    // Learn recognition corrections from the raw → verbatim diff (suggestion-only; never editorial),
    // reconciled per recording so autosaves and half-typed words never inflate or pollute the memory.
    if let Ok(Some(raw)) = st.store.read_raw(id) {
        match st.memory.relearn(&raw.text(), &req.text, meta.language, &meta.learned) {
            Ok(now) => meta.learned = now,
            Err(e) => tracing::warn!(%id, error = %e, "verbatim saved, but the voice memory could not be updated"),
        }
    }
    st.store.save_meta(&meta)?;
    Ok(Json(OkResp { ok: true }))
}

async fn put_editorial(
    State(st): State<Shared>,
    Path(id): Path<Uuid>,
    Json(req): Json<TextReq>,
) -> Result<Json<OkResp>, AppError> {
    let mut meta = st.store.get_meta(id).ok_or(AppError::NotFound)?;
    st.store.write_editorial(id, &EditorialRevision { text: req.text, updated_at: Utc::now() })?;
    meta.has_editorial = true;
    st.store.save_meta(&meta)?;
    Ok(Json(OkResp { ok: true }))
}

async fn approve(
    State(st): State<Shared>,
    Path(id): Path<Uuid>,
    Json(req): Json<ApproveReq>,
) -> Result<Json<ApproveResp>, AppError> {
    let mut meta = st.store.get_meta(id).ok_or(AppError::NotFound)?;
    let (approval, copied) = handoff::write_and_copy(&st.config, id, &req.text, req.source_layer)?;
    meta.approval = Some(approval.clone());
    meta.state = JobState::Approved;
    st.store.save_meta(&meta)?;
    Ok(Json(ApproveResp { file: approval.file, copied }))
}

/// Transcribe a finished recording with other models, as read-only alternates (S2 compare).
async fn compare(
    State(st): State<Shared>,
    Path(id): Path<Uuid>,
    body: Option<Json<CompareReq>>,
) -> Result<Json<CompareResp>, AppError> {
    st.store.get_meta(id).ok_or(AppError::NotFound)?;
    let models = body.and_then(|Json(b)| b.models);
    let queued = st.jobs.compare(id, models).map_err(AppError::Conflict)?;
    Ok(Json(CompareResp { queued }))
}

#[derive(Deserialize)]
struct RetranscribeReq {
    language: Lang,
}

/// Transcribe a finished recording again in another language (the wrong-language flag's action):
/// the old transcript moves to history and what it taught the voice memory is withdrawn (S5).
async fn retranscribe(
    State(st): State<Shared>,
    Path(id): Path<Uuid>,
    Json(req): Json<RetranscribeReq>,
) -> Result<Json<OkResp>, AppError> {
    st.store.get_meta(id).ok_or(AppError::NotFound)?;
    st.jobs.retranscribe(id, req.language).map_err(AppError::Conflict)?;
    Ok(Json(OkResp { ok: true }))
}

/// Load a model's resident server now (in the background; poll /api/status for its phase).
async fn engine_load(State(st): State<Shared>, Path(id): Path<String>) -> Result<Json<OkResp>, AppError> {
    if !dictaphone_core::Engines::load_in_background(st.jobs.engines(), &id) {
        return Err(AppError::NotFound);
    }
    Ok(Json(OkResp { ok: true }))
}

/// Stop a model's resident server and free what it holds (VRAM on a GPU build).
async fn engine_unload(State(st): State<Shared>, Path(id): Path<String>) -> Result<Json<OkResp>, AppError> {
    match st.jobs.engines().unload(&id, "unloaded from the page") {
        None => Err(AppError::NotFound),
        Some(was_running) => Ok(Json(OkResp { ok: was_running })),
    }
}

async fn retry(State(st): State<Shared>, Path(id): Path<Uuid>) -> Result<Json<OkResp>, AppError> {
    let mut meta = st.store.get_meta(id).ok_or(AppError::NotFound)?;
    if meta.state != JobState::Failed {
        return Err(AppError::Conflict("recording is not in a failed state".into()));
    }
    if !st.store.audio_path(id).exists() {
        return Err(AppError::Conflict("audio was deleted; cannot retry".into()));
    }
    meta.failure_reason = None;
    meta.state = JobState::Recorded;
    st.store.save_meta(&meta)?;
    st.jobs.enqueue(id);
    Ok(Json(OkResp { ok: true }))
}

async fn delete_audio(State(st): State<Shared>, Path(id): Path<Uuid>) -> Result<Json<OkResp>, AppError> {
    st.store.get_meta(id).ok_or(AppError::NotFound)?;
    st.store.delete_audio(id)?;
    Ok(Json(OkResp { ok: true }))
}

async fn delete_recording(
    State(st): State<Shared>,
    Path(id): Path<Uuid>,
) -> Result<Json<OkResp>, AppError> {
    st.store.delete_recording(id)?;
    Ok(Json(OkResp { ok: true }))
}

// --- personal memory: glossary + learned corrections ---

#[derive(Deserialize)]
struct GlossaryReq {
    canonical: String,
    #[serde(default)]
    aliases: Vec<String>,
}

#[derive(Deserialize)]
struct RemoveTermReq {
    canonical: String,
}

#[derive(Deserialize)]
struct ForgetReq {
    recognized: String,
    /// Forget only the row learned in this language; every language when absent.
    #[serde(default)]
    language: Option<Lang>,
}

async fn glossary_list(State(st): State<Shared>) -> Json<Vec<GlossaryTerm>> {
    Json(st.memory.list_glossary())
}

async fn glossary_add(
    State(st): State<Shared>,
    Json(req): Json<GlossaryReq>,
) -> Result<Json<OkResp>, AppError> {
    if req.canonical.trim().is_empty() {
        return Err(AppError::Conflict("glossary term is empty".into()));
    }
    let aliases = req.aliases.into_iter().map(|a| a.trim().to_string()).filter(|a| !a.is_empty()).collect();
    st.memory.add_term(req.canonical.trim().to_string(), aliases)?;
    Ok(Json(OkResp { ok: true }))
}

async fn glossary_remove(
    State(st): State<Shared>,
    Json(req): Json<RemoveTermReq>,
) -> Result<Json<OkResp>, AppError> {
    st.memory.remove_term(&req.canonical)?;
    Ok(Json(OkResp { ok: true }))
}

async fn corrections_list(State(st): State<Shared>) -> Json<Vec<CorrectionEvent>> {
    Json(st.memory.list_corrections())
}

async fn corrections_forget(
    State(st): State<Shared>,
    Json(req): Json<ForgetReq>,
) -> Result<Json<OkResp>, AppError> {
    st.memory.forget_correction(&req.recognized, req.language)?;
    Ok(Json(OkResp { ok: true }))
}

// --- think-aloud markers + structuring ---

#[derive(Deserialize)]
struct MarkersReq {
    markers: Vec<String>,
}

async fn markers_list(State(st): State<Shared>) -> Json<Vec<String>> {
    Json(st.memory.list_markers())
}

async fn markers_set(
    State(st): State<Shared>,
    Json(req): Json<MarkersReq>,
) -> Result<Json<OkResp>, AppError> {
    st.memory.set_markers(req.markers)?;
    Ok(Json(OkResp { ok: true }))
}

#[derive(Serialize)]
struct StructureResp {
    found: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    structured: Option<dictaphone_core::transcript::structure::StructuredText>,
}

/// Stateless preview: split the given text at the last configured marker (context vs request).
/// The client decides what to do with the draft — nothing is stored here.
async fn structure_preview(
    State(st): State<Shared>,
    Json(req): Json<TextReq>,
) -> Json<StructureResp> {
    let markers = st.memory.list_markers();
    match dictaphone_core::transcript::structure::structure_text(&req.text, &markers) {
        Some(s) => Json(StructureResp { found: true, structured: Some(s) }),
        None => Json(StructureResp { found: false, structured: None }),
    }
}
