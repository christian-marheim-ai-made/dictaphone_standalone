//! The HTTP contract, pinned — the oracle for S4b (the facade move). One scripted session against
//! the real router on fake models: status, a Norwegian import, the review round trip, memory,
//! compare, re-transcribe, approve, the engines panel, deletes and the refusals. Every response's
//! status and JSON body go into one transcript that must equal `golden_api.txt` byte for byte.
//! Run-to-run noise — ids, times, temp paths, durations — is replaced by placeholders first, so any
//! other change to what the page receives fails this test: a field's name or value, a status code, a
//! refusal's sentence. Key order is deliberately not pinned (the bodies are re-serialized with
//! sorted keys) — JSON objects are unordered and the page reads them by key.
//!
//! Refresh it only on purpose: `DICTAPHONE_GOLDEN_UPDATE=1 cargo test -p dictaphone golden`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Method, Request};
use axum::Router;
use serde_json::{json, Value};
use tower::ServiceExt;

use dictaphone_core::config::{Config, EngineConfig};
use dictaphone_core::engine::fake::FakeTranscriber;
use dictaphone_core::engine::registry::{Engines, RegisteredModel};
use dictaphone_core::transcript::lang::Lang;

const JFK: &[u8] = include_bytes!("../../fixtures/bench/jfk.wav");

fn config(dir: &Path) -> Config {
    Config {
        data_dir: dir.join("default"),
        memory_path: dir.join("memory-shared.json"),
        bind_addr: "127.0.0.1:0".into(),
        max_recording_secs: 3600,
        transcribe_timeout_secs: 60,
        low_confidence_threshold: 0.55,
        glossary: vec!["Tokio".into()],
        language: Lang::En,
        engine: EngineConfig::Fake,
        clipboard: false,
        scripts_dir: Some(dir.join("scripts")),
        bench_dir: Some(dir.join("bench")),
    }
}

/// The real model set, as fakes: large-v3 serves English and judges the language (it hears
/// English), nb-large serves NO/NN (it hears Norwegian whatever is spoken, like NB-Whisper).
fn engines() -> Arc<Engines> {
    let m = |id: &str, f: FakeTranscriber| RegisteredModel { id: id.into(), path: None, engine: Arc::new(f) };
    Arc::new(Engines::with_models(
        vec![m("large-v3", FakeTranscriber::hearing("large-v3", "en")), m("nb-large", FakeTranscriber::hearing("nb-large", "no"))],
        &std::collections::BTreeMap::from([(Lang::No, "nb-large".to_string()), (Lang::Nn, "nb-large".to_string())]),
    ))
}

/// Build the app the way `main` does, on the fake models and a temp dir. This is the only function
/// the facade move changed: it used to assemble the app state by hand (e64d31d).
fn app(dir: &Path) -> Router {
    let dictaphone = dictaphone_core::Dictaphone::with_engines(config(dir), engines()).unwrap();
    super::router(Arc::new(dictaphone), PathBuf::from("web"))
}

/// Replaces run-to-run noise with stable placeholders; ids keep their identity (`<id1>`, `<id2>`).
struct Normalizer {
    data: Vec<String>,
    ids: HashMap<String, usize>,
}

impl Normalizer {
    fn new(dir: &Path) -> Self {
        let d = dir.display().to_string();
        Normalizer { data: vec![d.clone(), d.replace('\\', "/"), d.replace('\\', "\\\\")], ids: HashMap::new() }
    }

    fn id(&mut self, s: &str) -> String {
        let n = self.ids.len() + 1;
        format!("<id{}>", self.ids.entry(s.to_string()).or_insert(n))
    }

    fn text(&mut self, s: &str) -> String {
        if uuid::Uuid::parse_str(s).is_ok() {
            return self.id(s);
        }
        if chrono::DateTime::parse_from_rfc3339(s).is_ok() {
            return "<time>".into();
        }
        if self.data.iter().any(|d| s.contains(d.as_str())) {
            return "<path>".into();
        }
        s.to_string()
    }

    fn value(&mut self, v: &Value) -> Value {
        match v {
            Value::String(s) => Value::String(self.text(s)),
            Value::Array(a) => Value::Array(a.iter().map(|x| self.value(x)).collect()),
            Value::Object(o) => Value::Object(
                o.iter()
                    .map(|(k, x)| {
                        let noisy = matches!(k.as_str(), "transcribe_ms" | "load_ms" | "idle_secs");
                        (k.clone(), if noisy && x.is_number() { json!("<ms>") } else { self.value(x) })
                    })
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    fn uri(&mut self, uri: &str) -> String {
        uri.split('/').map(|part| if uuid::Uuid::parse_str(part).is_ok() { self.id(part) } else { part.to_string() }).collect::<Vec<_>>().join("/")
    }
}

struct Session {
    app: Router,
    norm: Normalizer,
    out: String,
}

impl Session {
    /// One request; its normalized status + body go into the transcript. Returns the raw JSON.
    async fn call(&mut self, method: Method, uri: &str, body: Option<Value>) -> Value {
        let req = Request::builder().method(method.clone()).uri(uri);
        let req = match &body {
            Some(b) => req.header("content-type", "application/json").body(Body::from(b.to_string())).unwrap(),
            None => req.body(Body::empty()).unwrap(),
        };
        self.send(method, uri, req, body.is_some()).await
    }

    async fn send(&mut self, method: Method, uri: &str, req: Request<Body>, _json_body: bool) -> Value {
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status().as_u16();
        let ctype = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
        let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024 * 1024).await.unwrap();
        let line = format!("{method} {}", self.norm.uri(uri));
        let (shown, raw) = if ctype.starts_with("application/json") {
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            (serde_json::to_string_pretty(&self.norm.value(&v)).unwrap(), v)
        } else {
            (format!("<{} bytes of {ctype}>", bytes.len()), Value::Null)
        };
        self.out.push_str(&format!("{line} -> {status}\n{shown}\n\n"));
        raw
    }

    /// Poll a recording (unrecorded) until `done` holds for its detail, then record one final GET.
    async fn wait(&mut self, id: &str, what: &str, done: impl Fn(&Value) -> bool) -> Value {
        let uri = format!("/api/recordings/{id}");
        let started = Instant::now();
        loop {
            let req = Request::builder().uri(&uri).body(Body::empty()).unwrap();
            let resp = self.app.clone().oneshot(req).await.unwrap();
            let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024 * 1024).await.unwrap();
            let v: Value = serde_json::from_slice(&bytes).unwrap();
            if done(&v) {
                break;
            }
            assert!(started.elapsed() < Duration::from_secs(30), "timed out waiting for {what}: {v}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        self.out.push_str(&format!("# {what}\n"));
        self.call(Method::GET, &uri, None).await
    }
}

fn state_is(v: &Value, s: &str) -> bool {
    v["meta"]["state"] == s
}

#[tokio::test]
async fn the_http_contract_is_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let commands = dir.path().join("scripts").join("commands");
    std::fs::create_dir_all(&commands).unwrap();
    std::fs::write(commands.join("record-no.txt"), "# command: attack — take 1 of 2\nangrip\n# command: none — must NOT fire\nikke angrip\n").unwrap();
    let mut s = Session { app: app(dir.path()), norm: Normalizer::new(dir.path()), out: String::new() };

    s.call(Method::GET, "/api/status", None).await;
    s.call(Method::GET, "/api/level", None).await;
    s.call(Method::POST, "/api/record/stop", None).await;
    s.call(Method::POST, "/api/record/pause", None).await;
    s.call(Method::POST, "/api/record/cancel", None).await;
    s.call(Method::GET, "/api/recordings", None).await;

    // A Norwegian import of English speech: nb-large writes it, large-v3 judges the language.
    let uri = "/api/import?ext=wav&name=jfk.wav&language=no";
    let req = Request::builder().method(Method::POST).uri(uri).body(Body::from(JFK.to_vec())).unwrap();
    let id = s.send(Method::POST, uri, req, false).await["id"].as_str().unwrap().to_string();
    let detail = s.wait(&id, "transcribed", |v| state_is(v, "ready_for_review")).await;
    s.call(Method::GET, "/api/recordings", None).await;
    let audio = format!("/api/recordings/{id}/audio");
    s.call(Method::GET, &audio, None).await;
    // Unknown to the store; first used here, so it keeps its placeholder number below.
    let unknown = uuid::Uuid::new_v4();

    // The script panel: the list, its refusals, a take of the import, back a line, close.
    s.call(Method::GET, "/api/script/files", None).await;
    s.call(Method::GET, "/api/script", None).await;
    s.call(Method::POST, "/api/script/take", Some(json!({ "recording_id": id }))).await;
    s.call(Method::POST, "/api/script/open", Some(json!({ "name": "../commands/record-no.txt" }))).await;
    s.call(Method::POST, "/api/script/open", Some(json!({ "name": "commands/record-no.txt" }))).await;
    s.call(Method::POST, "/api/script/take", Some(json!({ "recording_id": unknown }))).await;
    // Said in the owner's own words: the take keeps its command, and going back shows the new words.
    s.call(Method::POST, "/api/script/take", Some(json!({ "recording_id": id, "text": "gå til angrep" }))).await;
    s.call(Method::POST, "/api/script/goto", Some(json!({ "index": 0 }))).await;
    s.call(Method::POST, "/api/script/close", None).await;
    s.call(Method::GET, "/api/script", None).await;

    // The review round trip: a Verbatim fix teaches the memory; an editorial draft.
    let raw_text = detail["raw_text"].as_str().unwrap().to_string();
    let verbatim = raw_text.replace("arbeidere", "servere");
    s.call(Method::PUT, &format!("/api/recordings/{id}/verbatim"), Some(json!({ "text": verbatim }))).await;
    s.call(Method::GET, "/api/corrections", None).await;
    s.call(Method::PUT, &format!("/api/recordings/{id}/editorial"), Some(json!({ "text": "Kort versjon." }))).await;

    // Memory: glossary, markers, structuring.
    s.call(Method::POST, "/api/glossary", Some(json!({ "canonical": "Tokio", "aliases": ["tokyo", " "] }))).await;
    s.call(Method::POST, "/api/glossary", Some(json!({ "canonical": "  " }))).await;
    s.call(Method::GET, "/api/glossary", None).await;
    s.call(Method::POST, "/api/glossary/remove", Some(json!({ "canonical": "Tokio" }))).await;
    s.call(Method::GET, "/api/markers", None).await;
    s.call(Method::PUT, "/api/markers", Some(json!({ "markers": ["so what I want you to do", "så det jeg vil"] }))).await;
    s.call(Method::GET, "/api/markers", None).await;
    s.call(Method::POST, "/api/structure", Some(json!({ "text": "Litt kontekst her. Så det jeg vil er at du tester dette." }))).await;
    s.call(Method::POST, "/api/structure", Some(json!({ "text": "No marker at all." }))).await;

    // Compare with the other model; read-only.
    s.call(Method::POST, &format!("/api/recordings/{id}/compare"), Some(json!({}))).await;
    s.wait(&id, "compared", |v| state_is(v, "ready_for_review") && v["compare_pending"].as_array().is_some_and(|a| a.is_empty()) && !v["alternates"].as_array().unwrap().is_empty()).await;

    // The wrong-language flag's action: re-transcribe as English.
    s.call(Method::POST, &format!("/api/recordings/{id}/retry"), None).await;
    s.call(Method::POST, &format!("/api/recordings/{id}/retranscribe"), Some(json!({ "language": "en" }))).await;
    s.wait(&id, "re-transcribed", |v| state_is(v, "ready_for_review") && v["meta"]["language"] == "en").await;
    s.call(Method::GET, "/api/corrections", None).await;

    // Approve (clipboard off in tests), then the engines panel.
    s.call(Method::POST, &format!("/api/recordings/{id}/approve"), Some(json!({ "text": "Final text.", "source_layer": "verbatim" }))).await;
    s.call(Method::GET, &format!("/api/recordings/{id}"), None).await;
    s.call(Method::POST, "/api/engines/nb-large/unload", None).await;
    s.call(Method::POST, "/api/engines/nope/unload", None).await;
    s.call(Method::POST, "/api/engines/nope/load", None).await;

    // Refusals and deletes.
    s.call(Method::GET, &format!("/api/recordings/{unknown}"), None).await;
    s.call(Method::POST, &format!("/api/recordings/{unknown}/compare"), Some(json!({}))).await;
    s.call(Method::DELETE, &audio, None).await;
    s.call(Method::GET, &audio, None).await;
    s.call(Method::POST, &format!("/api/recordings/{id}/compare"), Some(json!({}))).await;
    s.call(Method::POST, &format!("/api/recordings/{id}/retranscribe"), Some(json!({ "language": "no" }))).await;
    s.call(Method::DELETE, &format!("/api/recordings/{id}"), None).await;
    s.call(Method::GET, "/api/recordings", None).await;

    let golden = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/api/golden_api.txt");
    if std::env::var_os("DICTAPHONE_GOLDEN_UPDATE").is_some() {
        std::fs::write(&golden, &s.out).unwrap();
    }
    let want = std::fs::read_to_string(&golden).expect("golden_api.txt missing: record it with DICTAPHONE_GOLDEN_UPDATE=1");
    if want.replace("\r\n", "\n") != s.out {
        let got = golden.with_extension("got.txt");
        std::fs::write(&got, &s.out).unwrap();
        panic!("the HTTP contract changed — diff {} against {}", golden.display(), got.display());
    }
}
