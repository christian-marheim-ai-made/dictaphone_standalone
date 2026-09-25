//! HTTP surface (PLAN §11): thin adapters over [`Dictaphone`], the library facade (S4b). Loopback
//! JSON REST + static UI + WAV playback. The browser only *controls and reviews*; capture and
//! recognition happen in the Rust process. Progress is observed by polling recording state (no
//! websockets — this is a batch dictaphone). Blocking facade calls (device open/close, audio
//! decode, the clipboard) run on tokio's blocking pool.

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
use serde::{Deserialize, Serialize};
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use dictaphone_core::facade::{Approved, Level, RecordingDetail, Started, Status};
use dictaphone_core::memory::{CorrectionEvent, GlossaryTerm};
use dictaphone_core::script::{ScriptFile, ScriptState};
use dictaphone_core::transcript::lang::Lang;
use dictaphone_core::transcript::model::{Layer, RecordingMeta};
use dictaphone_core::{Dictaphone, DictaphoneError};

use crate::Shared;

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
        .route("/api/script", get(script_state))
        .route("/api/script/files", get(script_files))
        .route("/api/script/open", post(script_open))
        .route("/api/script/take", post(script_take))
        .route("/api/script/goto", post(script_goto))
        .route("/api/script/close", post(script_close))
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
// Errors: the facade's, as HTTP statuses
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

impl From<DictaphoneError> for AppError {
    fn from(e: DictaphoneError) -> Self {
        match e {
            DictaphoneError::NotFound => AppError::NotFound,
            DictaphoneError::Conflict(m) => AppError::Conflict(m),
            DictaphoneError::Internal(e) => AppError::Internal(e),
        }
    }
}

impl From<anyhow::Error> for AppError {
    fn from(e: anyhow::Error) -> Self {
        AppError::Internal(e)
    }
}

/// Run a blocking facade call on tokio's blocking pool.
async fn blocking<T: Send + 'static>(
    st: &Shared,
    f: impl FnOnce(&Dictaphone) -> Result<T, DictaphoneError> + Send + 'static,
) -> Result<T, AppError> {
    let st = st.clone();
    match tokio::task::spawn_blocking(move || f(&st)).await {
        Ok(result) => result.map_err(AppError::from),
        Err(e) => Err(AppError::Internal(e.into())),
    }
}

// --------------------------------------------------------------------------------------------
// Request / response shapes that exist only on the wire
// --------------------------------------------------------------------------------------------

#[derive(Serialize)]
struct ErrResp {
    error: String,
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
struct IdResp {
    id: Uuid,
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

#[derive(Deserialize)]
struct RetranscribeReq {
    language: Lang,
}

#[derive(Serialize)]
struct OkResp {
    ok: bool,
}

/// The open recording script, or `null` when none is open.
#[derive(Serialize)]
struct ScriptResp {
    script: Option<ScriptState>,
}

#[derive(Deserialize)]
struct ScriptOpenReq {
    name: String,
}

#[derive(Deserialize)]
struct ScriptTakeReq {
    recording_id: Uuid,
    /// The words actually said, when the owner changed the line's wording.
    #[serde(default)]
    text: Option<String>,
}

#[derive(Deserialize)]
struct ScriptGotoReq {
    index: usize,
}

fn ok() -> Result<Json<OkResp>, AppError> {
    Ok(Json(OkResp { ok: true }))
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

#[derive(Deserialize)]
struct MarkersReq {
    markers: Vec<String>,
}

#[derive(Serialize)]
struct StructureResp {
    found: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    structured: Option<dictaphone_core::transcript::structure::StructuredText>,
}

// --------------------------------------------------------------------------------------------
// Handlers — one facade call each
// --------------------------------------------------------------------------------------------

async fn status(State(st): State<Shared>) -> Json<Status> {
    Json(st.status())
}

async fn devices() -> Json<Vec<String>> {
    Json(Dictaphone::devices())
}

async fn level(State(st): State<Shared>) -> Json<Level> {
    Json(st.level())
}

async fn record_pause(State(st): State<Shared>) -> Result<Json<OkResp>, AppError> {
    st.pause()?;
    ok()
}

async fn record_resume(State(st): State<Shared>) -> Result<Json<OkResp>, AppError> {
    st.resume()?;
    ok()
}

async fn record_start(State(st): State<Shared>, Json(req): Json<StartReq>) -> Result<Json<Started>, AppError> {
    Ok(Json(blocking(&st, move |d| d.start(req.device_name, req.language)).await?))
}

async fn record_stop(State(st): State<Shared>) -> Result<Json<IdResp>, AppError> {
    let id = blocking(&st, |d| d.stop()).await?;
    Ok(Json(IdResp { id }))
}

async fn record_cancel(State(st): State<Shared>) -> Result<Json<OkResp>, AppError> {
    blocking(&st, |d| {
        d.cancel();
        Ok(())
    })
    .await?;
    ok()
}

async fn list_recordings(State(st): State<Shared>) -> Json<Vec<RecordingMeta>> {
    Json(st.list())
}

/// Import an existing audio file (mp3/m4a/flac/wav/ogg): decode + normalize to canonical 16 kHz mono
/// and run it through the same job pipeline as a recording.
async fn import(State(st): State<Shared>, Query(q): Query<ImportQuery>, body: Bytes) -> Result<Json<IdResp>, AppError> {
    let id = blocking(&st, move |d| d.import(body.to_vec(), q.ext.as_deref(), q.name.as_deref(), q.language)).await?;
    Ok(Json(IdResp { id }))
}

async fn recording_detail(State(st): State<Shared>, Path(id): Path<Uuid>) -> Result<Json<RecordingDetail>, AppError> {
    Ok(Json(st.detail(id)?))
}

async fn recording_audio(State(st): State<Shared>, Path(id): Path<Uuid>) -> Result<Response, AppError> {
    let bytes = tokio::fs::read(st.audio_path(id)).await.map_err(|_| AppError::NotFound)?;
    Ok(([(header::CONTENT_TYPE, "audio/wav")], bytes).into_response())
}

async fn put_verbatim(State(st): State<Shared>, Path(id): Path<Uuid>, Json(req): Json<TextReq>) -> Result<Json<OkResp>, AppError> {
    st.save_verbatim(id, req.text)?;
    ok()
}

async fn put_editorial(State(st): State<Shared>, Path(id): Path<Uuid>, Json(req): Json<TextReq>) -> Result<Json<OkResp>, AppError> {
    st.save_editorial(id, req.text)?;
    ok()
}

async fn approve(State(st): State<Shared>, Path(id): Path<Uuid>, Json(req): Json<ApproveReq>) -> Result<Json<Approved>, AppError> {
    Ok(Json(blocking(&st, move |d| d.approve(id, &req.text, req.source_layer)).await?))
}

/// Transcribe a finished recording with other models, as read-only alternates (S2 compare).
async fn compare(State(st): State<Shared>, Path(id): Path<Uuid>, body: Option<Json<CompareReq>>) -> Result<Json<CompareResp>, AppError> {
    let queued = st.compare(id, body.and_then(|Json(b)| b.models))?;
    Ok(Json(CompareResp { queued }))
}

/// Transcribe a finished recording again in another language (the wrong-language flag's action).
async fn retranscribe(State(st): State<Shared>, Path(id): Path<Uuid>, Json(req): Json<RetranscribeReq>) -> Result<Json<OkResp>, AppError> {
    st.retranscribe(id, req.language)?;
    ok()
}

/// Load a model's resident server now (in the background; poll /api/status for its phase).
async fn engine_load(State(st): State<Shared>, Path(id): Path<String>) -> Result<Json<OkResp>, AppError> {
    st.load_model(&id)?;
    ok()
}

/// Stop a model's resident server and free what it holds (VRAM on a GPU build).
async fn engine_unload(State(st): State<Shared>, Path(id): Path<String>) -> Result<Json<OkResp>, AppError> {
    let was_running = st.unload_model(&id, "unloaded from the page")?;
    Ok(Json(OkResp { ok: was_running }))
}

async fn retry(State(st): State<Shared>, Path(id): Path<Uuid>) -> Result<Json<OkResp>, AppError> {
    st.retry(id)?;
    ok()
}

async fn delete_audio(State(st): State<Shared>, Path(id): Path<Uuid>) -> Result<Json<OkResp>, AppError> {
    st.delete_audio(id)?;
    ok()
}

async fn delete_recording(State(st): State<Shared>, Path(id): Path<Uuid>) -> Result<Json<OkResp>, AppError> {
    st.delete_recording(id)?;
    ok()
}

// --- personal memory: glossary + learned corrections ---

async fn glossary_list(State(st): State<Shared>) -> Json<Vec<GlossaryTerm>> {
    Json(st.memory().list_glossary())
}

async fn glossary_add(State(st): State<Shared>, Json(req): Json<GlossaryReq>) -> Result<Json<OkResp>, AppError> {
    st.add_glossary_term(&req.canonical, req.aliases)?;
    ok()
}

async fn glossary_remove(State(st): State<Shared>, Json(req): Json<RemoveTermReq>) -> Result<Json<OkResp>, AppError> {
    st.memory().remove_term(&req.canonical)?;
    ok()
}

async fn corrections_list(State(st): State<Shared>) -> Json<Vec<CorrectionEvent>> {
    Json(st.memory().list_corrections())
}

async fn corrections_forget(State(st): State<Shared>, Json(req): Json<ForgetReq>) -> Result<Json<OkResp>, AppError> {
    st.memory().forget_correction(&req.recognized, req.language)?;
    ok()
}

// --- recording scripts (the page's script panel) ---

async fn script_files(State(st): State<Shared>) -> Json<Vec<ScriptFile>> {
    Json(st.script_files())
}

async fn script_state(State(st): State<Shared>) -> Json<ScriptResp> {
    Json(ScriptResp { script: st.script_state() })
}

async fn script_open(State(st): State<Shared>, Json(req): Json<ScriptOpenReq>) -> Result<Json<ScriptResp>, AppError> {
    let script = blocking(&st, move |d| d.open_script(&req.name)).await?;
    Ok(Json(ScriptResp { script: Some(script) }))
}

/// Save a recording as the open script's current line's take (the page sends the id `stop` gave it).
async fn script_take(State(st): State<Shared>, Json(req): Json<ScriptTakeReq>) -> Result<Json<ScriptResp>, AppError> {
    let script = blocking(&st, move |d| d.script_take(req.recording_id, req.text.as_deref())).await?;
    Ok(Json(ScriptResp { script: Some(script) }))
}

async fn script_goto(State(st): State<Shared>, Json(req): Json<ScriptGotoReq>) -> Result<Json<ScriptResp>, AppError> {
    Ok(Json(ScriptResp { script: Some(st.script_goto(req.index)?) }))
}

async fn script_close(State(st): State<Shared>) -> Result<Json<OkResp>, AppError> {
    st.close_script();
    ok()
}

// --- think-aloud markers + structuring ---

async fn markers_list(State(st): State<Shared>) -> Json<Vec<String>> {
    Json(st.memory().list_markers())
}

async fn markers_set(State(st): State<Shared>, Json(req): Json<MarkersReq>) -> Result<Json<OkResp>, AppError> {
    st.memory().set_markers(req.markers)?;
    ok()
}

/// Stateless preview: split the given text at the last configured marker (context vs request).
/// The client decides what to do with the draft — nothing is stored here.
async fn structure_preview(State(st): State<Shared>, Json(req): Json<TextReq>) -> Json<StructureResp> {
    match st.structure(&req.text) {
        Some(s) => Json(StructureResp { found: true, structured: Some(s) }),
        None => Json(StructureResp { found: false, structured: None }),
    }
}
