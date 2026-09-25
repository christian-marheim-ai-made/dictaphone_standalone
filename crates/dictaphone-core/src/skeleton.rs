//! Walking-skeleton integration test (PLAN §12, Slice 0): drive the entire pipeline end-to-end with
//! the fake engine and no microphone — create a recording from a fixture WAV, run the job, reach
//! `ReadyForReview`, correct the verbatim layer, and approve (which writes the handoff file). Proves
//! the store, job state machine, flagging, and handoff all fit together before any model exists.

#![cfg(test)]

use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use uuid::Uuid;

use crate::audio::wav;
use crate::config::{Config, EngineConfig};
use crate::engine::fake::FakeTranscriber;
use crate::engine::Transcriber;
use crate::jobs::manager::JobManager;
use crate::jobs::state::JobState;
use crate::transcript::model::{Layer, RecordingMeta, VerbatimRevision};
use crate::transcript::store::TranscriptStore;

/// The registry the pipeline tests run on: one fake model serving every language.
fn fake_engines() -> Arc<crate::engine::registry::Engines> {
    Arc::new(crate::engine::registry::Engines::single("fake", None, Arc::new(FakeTranscriber::default())))
}

/// A deterministic config for tests: the fake engine, and the clipboard OFF — the suite must never
/// overwrite the owner's clipboard (it did until 2026-09-24, REGISTER row 18).
pub(crate) fn test_config(data_dir: std::path::PathBuf) -> Config {
    Config {
        clipboard: false,
        scripts_dir: None,
        bench_dir: None,
        memory_path: data_dir.join("memory.json"),
        data_dir,
        bind_addr: "127.0.0.1:0".into(),
        max_recording_secs: 3600,
        transcribe_timeout_secs: 60,
        low_confidence_threshold: 0.55,
        glossary: vec!["Tokio".into()],
        language: crate::transcript::lang::Lang::En,
        engine: EngineConfig::Fake,
    }
}

fn wait_for(store: &TranscriptStore, id: Uuid, want: JobState, timeout_ms: u64) -> bool {
    let mut waited = 0;
    while waited < timeout_ms {
        if let Some(m) = store.get_meta(id) {
            if m.state == want {
                return true;
            }
            if m.state == JobState::Failed {
                return false;
            }
        }
        std::thread::sleep(Duration::from_millis(50));
        waited += 50;
    }
    false
}

#[test]
fn fake_pipeline_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let transcriber = fake_engines();
    let memory =
        Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), transcriber, config.clone(), memory);

    // Stand in for capture: a recording with a fixture WAV on disk.
    let id = Uuid::new_v4();
    let mut meta = RecordingMeta::new(id, "test-device".into(), 16_000, 1);
    meta.state = JobState::Recorded;
    store.save_meta(&meta).unwrap();
    let samples = vec![0.05f32; 16_000 * 11]; // ~11 s of quiet-but-present audio
    wav::write_wav_pcm16(&store.audio_path(id), &samples).unwrap();

    // Run the job and wait for the transcript.
    jobs.enqueue(id);
    assert!(
        wait_for(&store, id, JobState::ReadyForReview, 15_000),
        "pipeline did not reach ReadyForReview"
    );

    let m = store.get_meta(id).unwrap();
    assert!(m.engine.is_some(), "engine metadata should be stamped on the recording");
    assert!(!m.flags.is_empty(), "fake transcript should produce review flags");
    assert!(m.transcribe_ms.is_some());
    let raw = store.read_raw(id).unwrap().expect("raw transcript persisted");
    assert!(!raw.text().is_empty(), "raw text should be non-empty");

    // Correct the verbatim layer, then approve → handoff file is written verbatim.
    let corrected = "We should possibly use Tokio for the async runtime.";
    store
        .write_verbatim(id, &VerbatimRevision { text: corrected.into(), updated_at: Utc::now() })
        .unwrap();
    let (approval, _copied) =
        crate::handoff::write_and_copy(&config, id, corrected, Layer::Verbatim).unwrap();

    assert!(std::path::Path::new(&approval.file).exists(), "approved file should exist");
    assert_eq!(std::fs::read_to_string(&approval.file).unwrap(), corrected);
    assert_eq!(approval.source_layer, Layer::Verbatim);
}

#[test]
fn missing_audio_fails_then_retry_recovers() {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let transcriber = fake_engines();
    let memory =
        Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), transcriber, config.clone(), memory);

    // A recording with NO audio.wav on disk -> the normalize step fails.
    let id = Uuid::new_v4();
    let mut meta = RecordingMeta::new(id, "dev".into(), 16_000, 1);
    meta.state = JobState::Recorded;
    store.save_meta(&meta).unwrap();

    jobs.enqueue(id);
    assert!(wait_for(&store, id, JobState::Failed, 10_000), "should fail without audio");
    assert!(store.get_meta(id).unwrap().failure_reason.is_some(), "a reason should be recorded");

    // Provide audio and retry (Failed -> Recorded -> pipeline).
    let samples = vec![0.05f32; 16_000 * 3];
    wav::write_wav_pcm16(&store.audio_path(id), &samples).unwrap();
    let mut m = store.get_meta(id).unwrap();
    m.state = JobState::Recorded;
    m.failure_reason = None;
    store.save_meta(&m).unwrap();

    jobs.enqueue(id);
    assert!(
        wait_for(&store, id, JobState::ReadyForReview, 15_000),
        "retry should reach ReadyForReview"
    );
    assert!(store.get_meta(id).unwrap().failure_reason.is_none(), "reason cleared on success");
}

// --- Real-recording fixture: the owner's actual 71 s think-aloud dictation about trades ---
// (bad laptop mic, stutters, fillers, and the spoken marker). The WAV is embedded as raw binary so
// these tests pin the pipeline against real-world input, not synthetic tones.

const TRADES_WAV: &[u8] = include_bytes!("../../../fixtures/trades_think_aloud.wav");
const TRADES_TRANSCRIPT: &str = include_str!("../../../fixtures/trades_think_aloud.txt");

#[test]
fn trades_fixture_audio_analyzes_as_real_speech() {
    let dir = tempfile::tempdir().unwrap();
    let wav_path = dir.path().join("trades.wav");
    std::fs::write(&wav_path, TRADES_WAV).unwrap();

    let samples = wav::read_wav_16k_mono(&wav_path).expect("fixture WAV must parse");
    let q = crate::audio::analysis::analyze(&samples);

    // 70.91 s of real speech on the laptop mic: right duration, clearly not silence, no clipping.
    // Measured reality: speech_ratio ≈ 0.17 — a quiet mic + natural thinking-pauses keep most
    // 20 ms frames under the 0.015 floor. The near-silent gate (S1b) asks instead whether the loudest
    // 5 % of frames reach 0.004 RMS; this recording's are at 0.023, ~6× above it.
    assert!((q.duration_ms - 70_910).abs() <= 100, "duration_ms={}", q.duration_ms);
    assert!(!q.near_silent, "real dictation must not read as silence (rms={})", q.rms);
    assert!(q.speech_ratio > 0.1, "speech_ratio={}", q.speech_ratio);
    assert!(!q.clipped, "clipping_ratio={}", q.clipping_ratio);
}

#[test]
fn trades_fixture_transcript_splits_at_the_spoken_marker() {
    use crate::transcript::structure::structure_text;
    let markers: Vec<String> = crate::transcript::lang::all_default_markers();

    let s = structure_text(TRADES_TRANSCRIPT.trim(), &markers)
        .expect("the dictation contains the spoken marker");
    assert_eq!(s.marker, "so what i want you to do");
    assert!(s.context.starts_with("yeah so these numbers"), "context: {}", &s.context[..40.min(s.context.len())]);
    assert!(!s.context.contains("set up those levels"), "instruction must not leak into context");
    assert!(s.request.starts_with("so what i want you to do"), "request start");
    assert!(s.request.contains("intellectually honest"));
    assert!(s.request.ends_with("actual trade"));
    assert!(s.draft.contains("# Context"), "draft carries both sections");
    assert!(s.draft.contains("# Request (authoritative)"));
}

/// Full real-engine run on the embedded recording: whisper.cpp large-v3 on GPU transcribes the raw
/// bytes, and the fresh transcript must still split at the spoken marker. Needs the model on disk,
/// so it is `#[ignore]`d for the hermetic suite — run explicitly:
/// `cargo test trades_fixture_real_engine -- --ignored` with DICTAPHONE_WHISPER_BIN/MODEL set.
#[test]
#[ignore]
fn trades_fixture_real_engine_end_to_end() {
    use crate::config::WhisperCliConfig;
    use crate::engine::whisper_cli::WhisperCliTranscriber;
    use crate::engine::TranscribeOpts;
    use crate::transcript::structure::structure_text;

    let (bin, model) = match (
        std::env::var_os("DICTAPHONE_WHISPER_BIN"),
        std::env::var_os("DICTAPHONE_WHISPER_MODEL"),
    ) {
        (Some(b), Some(m)) => (std::path::PathBuf::from(b), std::path::PathBuf::from(m)),
        _ => {
            eprintln!("skipping: DICTAPHONE_WHISPER_BIN / DICTAPHONE_WHISPER_MODEL not set");
            return;
        }
    };
    if !bin.exists() || !model.exists() {
        eprintln!("skipping: engine binary or model missing on disk");
        return;
    }

    let dir = tempfile::tempdir().unwrap();
    let wav_path = dir.path().join("trades.wav");
    std::fs::write(&wav_path, TRADES_WAV).unwrap();

    let vad = std::env::var_os("DICTAPHONE_VAD_MODEL")
        .map(std::path::PathBuf::from)
        .filter(|p| p.exists());
    let t = WhisperCliTranscriber::new(WhisperCliConfig { binary: bin, model, vad_model: vad, threads: 8 });
    let opts = TranscribeOpts {
        language: crate::transcript::lang::Lang::En,
        glossary: vec![],
        timeout: Duration::from_secs(300),
        work_dir: dir.path().to_path_buf(),
        language_probe: false,
    };
    let raw = t.transcribe(&wav_path, &opts).expect("real transcription succeeds");

    assert!(!raw.segments.is_empty(), "real speech must produce segments");
    assert!(raw.segments.iter().any(|s| s.avg_prob > 0.5), "confidence populated");

    let hyp = raw.text();
    let markers: Vec<String> = crate::transcript::lang::all_default_markers();
    let s = structure_text(&hyp, &markers)
        .unwrap_or_else(|| panic!("marker must be recognized in fresh transcript: {hyp}"));
    let req = s.request.to_lowercase();
    assert!(req.contains("levels"), "request keeps the instruction: {req}");
    assert!(req.contains("honest"), "request keeps the gatekeeper ask: {req}");
}

#[test]
fn learned_correction_surfaces_as_a_suggestion_with_replacement() {
    use crate::transcript::model::FlagKind;

    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory =
        Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    // Teach it "workers" -> "servers"; the fake transcript contains "workers".
    memory.learn("we need more workers", "we need more servers", crate::transcript::lang::Lang::En).unwrap();
    let transcriber = fake_engines();
    let jobs = JobManager::new(store.clone(), transcriber, config.clone(), memory);

    let id = Uuid::new_v4();
    let mut meta = RecordingMeta::new(id, "dev".into(), 16_000, 1);
    meta.state = JobState::Recorded;
    store.save_meta(&meta).unwrap();
    wav::write_wav_pcm16(&store.audio_path(id), &vec![0.05f32; 16_000 * 11]).unwrap();

    jobs.enqueue(id);
    assert!(wait_for(&store, id, JobState::ReadyForReview, 15_000));

    let m = store.get_meta(id).unwrap();
    let corr = m
        .flags
        .iter()
        .find(|f| f.kind == FlagKind::Correction)
        .expect("a correction suggestion should be surfaced");
    assert_eq!(corr.replacement.as_deref(), Some("servers"), "carries the corrected form to apply");
}

#[test]
fn near_silent_recording_skips_recognition() {
    use crate::transcript::model::FlagKind;

    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let transcriber = fake_engines();
    let memory =
        Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), transcriber, config.clone(), memory);

    let id = Uuid::new_v4();
    let mut meta = RecordingMeta::new(id, "dev".into(), 16_000, 1);
    meta.state = JobState::Recorded;
    store.save_meta(&meta).unwrap();
    // Pure silence — the fake engine WOULD emit segments, so an empty transcript proves the gate ran.
    wav::write_wav_pcm16(&store.audio_path(id), &vec![0.0f32; 16_000 * 3]).unwrap();

    jobs.enqueue(id);
    assert!(wait_for(&store, id, JobState::ReadyForReview, 10_000));

    let raw = store.read_raw(id).unwrap().unwrap();
    assert!(raw.segments.is_empty(), "near-silent audio should skip recognition");
    let m = store.get_meta(id).unwrap();
    assert!(m.quality.near_silent);
    assert!(m.flags.iter().any(|f| matches!(f.kind, FlagKind::Silence)));
}

// --- S1: the recording's language drives recognizer, prompt, flags and hallucination checks ---

/// Run the fake pipeline on ~11 s of audio whose last 2.4 s are silent (so the stock hallucination
/// the fake engine "hears" there sits over quiet audio), in `language`.
fn run_fake_in(language: crate::transcript::lang::Lang) -> (RecordingMeta, crate::transcript::model::RawTranscript) {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory =
        Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), fake_engines(), config.clone(), memory);

    let id = Uuid::new_v4();
    let mut meta = RecordingMeta::new(id, "dev".into(), 16_000, 1);
    meta.language = language;
    meta.state = JobState::Recorded;
    store.save_meta(&meta).unwrap();
    let mut samples = vec![0.05f32; 16_000 * 11];
    for s in samples.iter_mut().skip(16_000 * 86 / 10) {
        *s = 0.0;
    }
    wav::write_wav_pcm16(&store.audio_path(id), &samples).unwrap();

    jobs.enqueue(id);
    assert!(wait_for(&store, id, JobState::ReadyForReview, 15_000), "pipeline in {language}");
    (store.get_meta(id).unwrap(), store.read_raw(id).unwrap().unwrap())
}

#[test]
fn a_norwegian_recording_is_transcribed_and_flagged_in_norwegian() {
    use crate::transcript::lang::Lang;
    use crate::transcript::model::FlagKind;

    let (m, raw) = run_fake_in(Lang::No);
    assert_eq!(m.language, Lang::No);
    let engine = m.engine.expect("engine stamped");
    assert_eq!(engine.language, "no", "the recognizer was asked for Norwegian");
    assert!(raw.text().contains("ikke sikker"), "{}", raw.text());

    let has = |k: FlagKind, s: &str| m.flags.iter().any(|f| f.kind == k && f.snippet == s);
    assert!(has(FlagKind::Negation, "ikke"), "{:?}", m.flags);
    assert!(has(FlagKind::Number, "15"), "{:?}", m.flags);
    assert!(has(FlagKind::Date, "mars."), "{:?}", m.flags);
    let silence = m
        .flags
        .iter()
        .find(|f| f.kind == FlagKind::Silence && f.snippet == "Teksting av Nicolai Winther")
        .expect("the Norwegian stock hallucination over the silent tail is flagged");
    assert!(silence.note.contains("stock hallucination phrase"), "{}", silence.note);
}

#[test]
fn a_nynorsk_recording_flags_ikkje() {
    use crate::transcript::lang::Lang;
    use crate::transcript::model::FlagKind;

    let (m, _) = run_fake_in(Lang::Nn);
    assert_eq!(m.engine.unwrap().language, "nn");
    assert!(m.flags.iter().any(|f| f.kind == FlagKind::Negation && f.snippet == "ikkje"), "{:?}", m.flags);
}

#[test]
fn a_recording_written_before_languages_existed_loads_as_english() {
    use crate::transcript::lang::Lang;
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("recordings");
    let id = Uuid::new_v4();
    std::fs::create_dir_all(root.join(id.to_string())).unwrap();
    // A meta.json exactly as the 2026-07-19 build wrote it (no "language" field).
    let legacy = format!(
        r#"{{"id":"{id}","created_at":"2026-07-19T13:30:24.234112Z","device_name":"Microphone (Realtek(R) Audio)",
            "source_sample_rate":48000,"source_channels":2,"state":"ready_for_review",
            "quality":{{"duration_ms":6840,"rms":0.0086,"peak":0.092,"clipping_ratio":0.0,"speech_ratio":0.08,
                       "near_silent":false,"clipped":false}},
            "engine":null,"flags":[],"has_verbatim":false,"has_editorial":false,"approval":null,
            "failure_reason":null,"transcribe_ms":null}}"#
    );
    std::fs::write(root.join(id.to_string()).join("meta.json"), legacy).unwrap();
    let store = TranscriptStore::open(root).unwrap();
    assert_eq!(store.get_meta(id).expect("legacy record loads").language, Lang::En);
}

// --- S1b: silence judged against the recording's own speech level (SI-9, REGISTER 7) ---

/// The nine segments large-v3 found in the embedded 71 s laptop dictation (t0_ms, t1_ms) — every
/// one is real speech. Taken from that recording's raw.json on 2026-09-23.
const TRADES_SPEECH_SEGMENTS: [(i64, i64); 9] = [
    (1440, 10240), (10240, 19500), (19500, 25310), (25310, 34810), (34810, 41500),
    (41500, 54780), (54780, 62570), (62570, 69790), (69790, 70530),
];

#[test]
fn real_speech_on_a_quiet_laptop_mic_is_not_judged_silent() {
    let dir = tempfile::tempdir().unwrap();
    let wav_path = dir.path().join("trades.wav");
    std::fs::write(&wav_path, TRADES_WAV).unwrap();
    let samples = wav::read_wav_16k_mono(&wav_path).unwrap();

    let judged: Vec<f32> = TRADES_SPEECH_SEGMENTS
        .iter()
        .map(|&(t0, t1)| crate::audio::analysis::segment_no_speech_proxy(&samples, t0, t1))
        .collect();
    // Below 0.40 neither Silence rule can fire (plain ≥ 0.60, stock phrase ≥ 0.40).
    assert!(judged.iter().all(|&p| p < 0.40), "real speech judged as silence: {judged:?}");
}

/// Room noise at the level measured between words on the laptop (≈0.0012 RMS), deterministic.
fn room_noise(n: usize) -> Vec<f32> {
    let mut x = 12_345u32;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * 0.0021
        })
        .collect()
}

/// `speech_secs` of the owner's real laptop speech (from 1.44 s into the embedded dictation),
/// then room noise up to `total_secs`.
fn sparse_take(speech_secs: f32, total_secs: f32) -> Vec<f32> {
    let dir = tempfile::tempdir().unwrap();
    let wav_path = dir.path().join("trades.wav");
    std::fs::write(&wav_path, TRADES_WAV).unwrap();
    let s = wav::read_wav_16k_mono(&wav_path).unwrap();
    let a = (1.44 * 16_000.0) as usize;
    let mut take = s[a..a + (speech_secs * 16_000.0) as usize].to_vec();
    take.extend(room_noise((total_secs * 16_000.0) as usize - take.len()));
    take
}

/// Review 2026-09-24: a short sentence in a long take was "near-silent — recognition skipped" and
/// could never be transcribed (4 s of speech in 60 s, 20 s in 300 s). Counting audible frames
/// calls it speech — and a take with nothing audible in it is still near-silent.
#[test]
fn a_short_sentence_in_a_long_quiet_take_is_transcribed() {
    for (speech, total) in [(2.5, 60.0), (4.0, 60.0), (20.0, 300.0)] {
        let q = crate::audio::analysis::analyze(&sparse_take(speech, total));
        assert!(!q.near_silent, "{speech} s of speech in {total} s was judged near-silent");
    }
    assert!(crate::audio::analysis::analyze(&room_noise(60 * 16_000)).near_silent);
}

/// Review 2026-09-24: with speech in under ~15 % of a take, the take's p90 was room noise, so a
/// pause was judged against noise and scored as speech — a hallucination over it could never be
/// flagged. Now the pauses read as silence and the speech still reads as speech.
#[test]
fn in_a_sparse_take_the_pauses_read_as_silence_and_the_speech_as_speech() {
    for (speech, total) in [(6.0, 60.0), (9.0, 60.0)] {
        let p = crate::audio::analysis::SilenceProxy::new(&sparse_take(speech, total));
        let pause = p.no_speech(30_000, 34_000);
        assert!(pause >= 0.60, "{speech} s in {total} s: a 4 s pause scored {pause}");
        let talk = p.no_speech(0, (speech * 1000.0) as i64);
        assert!(talk < 0.40, "{speech} s in {total} s: the speech itself scored {talk}");
    }
}

// --- S2: a model per language, and read-only compare ---

fn three_fake_models() -> Arc<crate::engine::registry::Engines> {
    use crate::engine::registry::{Engines, RegisteredModel};
    use crate::transcript::lang::Lang;
    let m = |id: &str| RegisteredModel { id: id.into(), path: None, engine: Arc::new(FakeTranscriber::named(id)) };
    Arc::new(Engines::with_models(
        vec![m("fake-en"), m("fake-no"), m("fake-medium")],
        &std::collections::BTreeMap::from([(Lang::No, "fake-no".to_string()), (Lang::Nn, "fake-no".to_string())]),
    ))
}

fn ready_recording(
    store: &Arc<TranscriptStore>,
    jobs: &JobManager,
    language: crate::transcript::lang::Lang,
) -> Uuid {
    let id = Uuid::new_v4();
    let mut meta = RecordingMeta::new(id, "dev".into(), 16_000, 1);
    meta.language = language;
    meta.state = JobState::Recorded;
    store.save_meta(&meta).unwrap();
    wav::write_wav_pcm16(&store.audio_path(id), &vec![0.05f32; 16_000 * 11]).unwrap();
    jobs.enqueue(id);
    assert!(wait_for(store, id, JobState::ReadyForReview, 15_000));
    id
}

#[test]
fn each_language_is_transcribed_by_its_own_model() {
    use crate::transcript::lang::Lang;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), three_fake_models(), config.clone(), memory);

    for (lang, want) in [(Lang::En, "fake-en"), (Lang::No, "fake-no"), (Lang::Nn, "fake-no")] {
        let id = ready_recording(&store, &jobs, lang);
        let engine = store.get_meta(id).unwrap().engine.unwrap();
        assert_eq!(engine.model_id.as_deref(), Some(want), "{lang}");
        assert_eq!(engine.model, want, "{lang}: the model that ran is the one recorded");
        assert_eq!(store.read_raw(id).unwrap().unwrap().engine.model_id.as_deref(), Some(want));
    }
}

fn wait_compare(jobs: &JobManager, id: Uuid) {
    for _ in 0..300 {
        if jobs.comparing(id).is_empty() {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("compare did not finish");
}

/// ISOLATION ROW (S2): comparing writes alternates and NOTHING else — RAW, the Verbatim revision,
/// the flags, the learned pairs and the voice memory file are byte-for-byte what they were.
#[test]
fn compare_adds_alternates_and_touches_nothing_else() {
    use crate::transcript::lang::Lang;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory_path = config.data_dir.join("memory.json");
    let memory = Arc::new(crate::memory::MemoryStore::open(memory_path.clone()).unwrap());
    let jobs = JobManager::new(store.clone(), three_fake_models(), config.clone(), memory.clone());

    let id = ready_recording(&store, &jobs, Lang::No);
    let raw = store.read_raw(id).unwrap().unwrap();
    let verbatim = raw.text().replace("arbeidere", "servere");
    store.write_verbatim(id, &VerbatimRevision { text: verbatim.clone(), updated_at: Utc::now() }).unwrap();
    let mut meta = store.get_meta(id).unwrap();
    meta.learned = memory.relearn(&raw.text(), &verbatim, Lang::No, &[]).unwrap();
    store.save_meta(&meta).unwrap();

    let snap = |name: &str| std::fs::read(store.dir(id).join(name)).unwrap();
    let (raw_before, verbatim_before, meta_before) = (snap("raw.json"), snap("verbatim.json"), snap("meta.json"));
    let memory_before = std::fs::read(&memory_path).unwrap();

    let queued = jobs.compare(id, None).expect("two other models to compare with");
    assert_eq!(queued, vec!["fake-en".to_string(), "fake-medium".to_string()], "every model but RAW's own");
    wait_compare(&jobs, id);

    let alts = store.read_alternates(id).unwrap();
    assert_eq!(alts.iter().map(|a| a.model_id.as_str()).collect::<Vec<_>>(), vec!["fake-en", "fake-medium"]);
    for a in &alts {
        let t = a.transcript.as_ref().expect("alternate transcript");
        assert_eq!(t.engine.model, a.model_id, "each alternate comes from its own model");
        assert_eq!(a.language, Lang::No, "in the recording's language");
        assert!(a.error.is_none());
    }
    assert_eq!(snap("raw.json"), raw_before, "RAW untouched");
    assert_eq!(snap("verbatim.json"), verbatim_before, "Verbatim untouched");
    assert_eq!(snap("meta.json"), meta_before, "meta (flags, learned, state) untouched");
    assert_eq!(std::fs::read(&memory_path).unwrap(), memory_before, "voice memory untouched");
    assert!(!store.dir(id).join("alt").join("work-fake-en").exists(), "comparison scratch space is cleaned up");
}

#[test]
fn compare_refuses_what_it_cannot_do() {
    use crate::transcript::lang::Lang;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());

    // One model only: nothing to compare with.
    let single = JobManager::new(store.clone(), fake_engines(), config.clone(), memory.clone());
    let id = ready_recording(&store, &single, Lang::En);
    assert!(single.compare(id, None).unwrap_err().contains("no other model"));

    // Not transcribed yet.
    let jobs = JobManager::new(store.clone(), three_fake_models(), config.clone(), memory);
    let mut m = store.get_meta(id).unwrap();
    m.state = JobState::Transcribing;
    store.save_meta(&m).unwrap();
    assert!(jobs.compare(id, None).unwrap_err().contains("not transcribed"));

    // Audio deleted.
    m.state = JobState::ReadyForReview;
    store.save_meta(&m).unwrap();
    store.delete_audio(id).unwrap();
    assert!(jobs.compare(id, None).unwrap_err().contains("audio was deleted"));
}

// --- S5: the wrong-language flag and re-transcribe ---

fn engines_hearing(code: &str) -> Arc<crate::engine::registry::Engines> {
    Arc::new(crate::engine::registry::Engines::single("fake", None, Arc::new(FakeTranscriber::hearing("fake", code))))
}

#[test]
fn a_norwegian_recording_that_sounds_english_is_flagged_then_retranscribed() {
    use crate::transcript::lang::Lang;
    use crate::transcript::model::FlagKind;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), engines_hearing("en"), config.clone(), memory.clone());

    // The toggle was on NO, the speaker spoke English: flagged, first in the queue.
    let id = ready_recording(&store, &jobs, Lang::No);
    let m = store.get_meta(id).unwrap();
    let first = &m.flags[0];
    assert_eq!(first.kind, FlagKind::WrongLanguage, "{:?}", m.flags);
    assert_eq!(first.replacement.as_deref(), Some("en"));

    // The owner had already fixed a word in Verbatim — that taught the memory something.
    let raw = store.read_raw(id).unwrap().unwrap();
    let verbatim = raw.text().replace("arbeidere", "servere");
    let mut meta = store.get_meta(id).unwrap();
    meta.learned = memory.relearn(&raw.text(), &verbatim, Lang::No, &[]).unwrap();
    store.write_verbatim(id, &VerbatimRevision { text: verbatim, updated_at: Utc::now() }).unwrap();
    meta.has_verbatim = true;
    store.save_meta(&meta).unwrap();
    assert_eq!(memory.list_corrections().len(), 1);

    jobs.retranscribe(id, Lang::En).expect("retranscribe");
    assert!(wait_for(&store, id, JobState::ReadyForReview, 15_000));

    let m = store.get_meta(id).unwrap();
    assert_eq!(m.language, Lang::En);
    assert!(!m.flags.iter().any(|f| f.kind == FlagKind::WrongLanguage), "English heard, English written");
    assert!(m.learned.is_empty() && !m.has_verbatim);
    assert!(store.read_verbatim(id).unwrap().is_none(), "the old Verbatim is not carried into the new transcript");
    assert!(store.read_raw(id).unwrap().unwrap().text().starts_with("We should possibly use Tokio"));
    assert!(memory.list_corrections().is_empty(), "what the old transcript taught was withdrawn");
    // The old transcript is kept, not lost.
    let history: Vec<_> = std::fs::read_dir(store.dir(id).join("history")).unwrap().flatten().collect();
    assert_eq!(history.len(), 1);
    let old = std::fs::read_to_string(history[0].path().join("raw.json")).unwrap();
    assert!(old.contains("arbeidere"), "the archived raw is the Norwegian one");
    assert!(history[0].path().join("verbatim.json").exists() && history[0].path().join("meta.json").exists());
}

#[test]
fn retranscribe_refuses_what_it_cannot_do() {
    use crate::transcript::lang::Lang;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), fake_engines(), config.clone(), memory);
    let id = ready_recording(&store, &jobs, Lang::En);
    let mut m = store.get_meta(id).unwrap();
    m.state = JobState::Transcribing;
    store.save_meta(&m).unwrap();
    assert!(jobs.retranscribe(id, Lang::No).unwrap_err().to_string().contains("still being processed"));
    m.state = JobState::ReadyForReview;
    store.save_meta(&m).unwrap();
    store.delete_audio(id).unwrap();
    assert!(jobs.retranscribe(id, Lang::No).unwrap_err().to_string().contains("audio was deleted"));
    assert!(!store.dir(id).join("history").exists(), "a refused retranscribe archives nothing");
}

// --- S5b: the language is judged by the model that serves English ---

/// Two fakes shaped like the live finding (REGISTER row 20): `large-v3` serves English and judges
/// the language; `nb-large` serves NO/NN and — like NB-Whisper — hears Norwegian whatever is spoken.
fn judge_and_nb(judge: FakeTranscriber) -> (Arc<crate::engine::registry::Engines>, FakeTranscriber, FakeTranscriber) {
    use crate::engine::registry::{Engines, RegisteredModel};
    use crate::transcript::lang::Lang;
    let nb = FakeTranscriber::hearing("nb-large", "no");
    let m = |id: &str, f: &FakeTranscriber| RegisteredModel { id: id.into(), path: None, engine: Arc::new(f.clone()) };
    let engines = Engines::with_models(
        vec![m("large-v3", &judge), m("nb-large", &nb)],
        &std::collections::BTreeMap::from([(Lang::No, "nb-large".to_string()), (Lang::Nn, "nb-large".to_string())]),
    );
    (Arc::new(engines), judge, nb)
}

/// The live defect, reproduced: English spoken with NO selected. NB-Whisper's own ear says
/// Norwegian (it cannot recognise English), so the flag must come from the model serving English —
/// and NB is never asked for its (useless, encoder-pass-costing) language table.
#[test]
fn english_under_the_no_toggle_is_caught_by_the_model_serving_english() {
    use crate::transcript::lang::Lang;
    use crate::transcript::model::FlagKind;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let (engines, judge, nb) = judge_and_nb(FakeTranscriber::hearing("large-v3", "en"));
    let jobs = JobManager::new(store.clone(), engines, config.clone(), memory);

    let id = ready_recording(&store, &jobs, Lang::No);
    let m = store.get_meta(id).unwrap();
    assert_eq!(m.engine.as_ref().unwrap().model_id.as_deref(), Some("nb-large"), "NB transcribed it");
    let first = &m.flags[0];
    assert_eq!(first.kind, FlagKind::WrongLanguage, "{:?}", m.flags);
    assert_eq!(first.replacement.as_deref(), Some("en"));
    assert!(first.note.contains("heard by large-v3"), "{}", first.note);
    let probe = store.read_raw(id).unwrap().unwrap().language_probe.expect("the judge's evidence is kept in RAW");
    assert_eq!((probe.detected.as_str(), probe.model_id.as_deref()), ("en", Some("large-v3")));
    assert_eq!(nb.calls(), vec!["transcribe no table=false"], "NB is never asked for its language table");
    assert_eq!(judge.calls(), vec!["identify"], "the judge only identifies — it does not transcribe");
}

/// English recordings are judged by their own transcriber, in the same request: one table, no
/// second request — and Norwegian spoken Norwegian raises nothing.
#[test]
fn the_judge_uses_its_own_table_and_norwegian_speech_is_not_flagged() {
    use crate::transcript::lang::Lang;
    use crate::transcript::model::FlagKind;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let (engines, judge, nb) = judge_and_nb(FakeTranscriber::hearing("large-v3", "no"));
    let jobs = JobManager::new(store.clone(), engines, config.clone(), memory);

    let no = ready_recording(&store, &jobs, Lang::No);
    assert!(!store.get_meta(no).unwrap().flags.iter().any(|f| f.kind == FlagKind::WrongLanguage));
    let en = ready_recording(&store, &jobs, Lang::En);
    let m = store.get_meta(en).unwrap();
    assert_eq!(m.flags[0].kind, FlagKind::WrongLanguage, "Norwegian heard on an English recording: {:?}", m.flags);
    assert_eq!(judge.calls(), vec!["identify", "transcribe en table=true"]);
    assert_eq!(nb.calls(), vec!["transcribe no table=false"]);
}

/// A judge that cannot identify languages at all (a per-run engine, or the check switched off) is
/// not asked, and nothing is claimed about the language — by design (README: the check needs
/// resident servers).
#[test]
fn a_judge_that_cannot_identify_languages_is_not_asked() {
    use crate::transcript::lang::Lang;
    use crate::transcript::model::FlagKind;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let (engines, judge, _nb) = judge_and_nb(FakeTranscriber::named("large-v3"));
    let jobs = JobManager::new(store.clone(), engines, config.clone(), memory);

    let id = ready_recording(&store, &jobs, Lang::No);
    let flags = store.get_meta(id).unwrap().flags;
    assert!(!flags.iter().any(|f| matches!(f.kind, FlagKind::WrongLanguage | FlagKind::LanguageUnchecked)), "{flags:?}");
    assert!(store.read_raw(id).unwrap().unwrap().language_probe.is_none());
    assert!(judge.calls().is_empty(), "a judge that cannot identify is not asked");
}

/// A judge that can check but cannot right now (not loaded, and loading it fails — no room on the
/// GPU): the recording SAYS it was not checked. An empty flag list must not look like a passed
/// check (review 2026-09-24: after a break every NO recording went unchecked, silently).
#[test]
fn a_judge_that_cannot_check_now_says_so_on_the_recording() {
    use crate::transcript::lang::Lang;
    use crate::transcript::model::FlagKind;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let why = "no room on the GPU: 3000 MB free, needs about 4100 MB plus the 2048 MB reserve";
    let (engines, judge, _nb) = judge_and_nb(FakeTranscriber::refusing_to_identify("large-v3", why));
    let jobs = JobManager::new(store.clone(), engines, config.clone(), memory);

    let id = ready_recording(&store, &jobs, Lang::No);
    let m = store.get_meta(id).unwrap();
    assert_eq!(m.state, JobState::ReadyForReview, "the job still completes");
    let first = &m.flags[0];
    assert_eq!(first.kind, FlagKind::LanguageUnchecked, "{:?}", m.flags);
    assert!(first.note.contains("large-v3 could not check it") && first.note.contains("no room on the GPU"), "{}", first.note);
    assert!(store.read_raw(id).unwrap().unwrap().language_probe.is_none());
    assert_eq!(judge.calls(), vec!["identify", "identify"], "asked, loaded, asked again");
}

// --- L2: the runtime-free job runner ---

/// A transcriber that takes a while and records how many transcriptions ran at once.
struct Overlap {
    active: std::sync::atomic::AtomicUsize,
    most: std::sync::atomic::AtomicUsize,
}

impl crate::engine::Transcriber for Overlap {
    fn describe(&self, opts: &crate::engine::TranscribeOpts) -> crate::transcript::model::EngineInfo {
        FakeTranscriber::named("overlap").describe(opts)
    }

    fn transcribe(&self, wav: &std::path::Path, opts: &crate::engine::TranscribeOpts) -> anyhow::Result<crate::transcript::model::RawTranscript> {
        use std::sync::atomic::Ordering::SeqCst;
        let now = self.active.fetch_add(1, SeqCst) + 1;
        self.most.fetch_max(now, SeqCst);
        std::thread::sleep(Duration::from_millis(60));
        self.active.fetch_sub(1, SeqCst);
        FakeTranscriber::named("overlap").transcribe(wav, opts)
    }
}

fn queued_recording(store: &TranscriptStore, jobs: &JobManager) -> Uuid {
    let id = Uuid::new_v4();
    let mut meta = RecordingMeta::new(id, "dev".into(), 16_000, 1);
    meta.state = JobState::Recorded;
    store.save_meta(&meta).unwrap();
    wav::write_wav_pcm16(&store.audio_path(id), &vec![0.05f32; 16_000 * 2]).unwrap();
    jobs.enqueue(id);
    id
}

/// The single worker IS the one-job-at-a-time guarantee: three recordings queued at once are
/// transcribed one after another, never two at the same time.
#[test]
fn jobs_run_one_at_a_time_on_the_worker() {
    use crate::jobs::manager::Waited;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let overlap = Arc::new(Overlap { active: Default::default(), most: Default::default() });
    let engines = Arc::new(crate::engine::registry::Engines::single("overlap", None, overlap.clone()));
    let jobs = JobManager::new(store.clone(), engines, config, memory);

    let ids: Vec<Uuid> = (0..3).map(|_| queued_recording(&store, &jobs)).collect();
    for id in ids {
        assert!(matches!(jobs.wait_settled(id, Duration::from_secs(15)), Waited::Settled(m) if m.state == JobState::ReadyForReview));
    }
    assert_eq!(overlap.most.load(std::sync::atomic::Ordering::SeqCst), 1, "two transcriptions overlapped");
}

/// `wait_settled` answers for a caller with no page to poll: settled, timed out (the recording
/// never reached the worker), or not found.
#[test]
fn wait_settled_reports_settled_timed_out_and_not_found() {
    use crate::jobs::manager::Waited;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), fake_engines(), config, memory);

    // Woken by the worker when the job ends — not by the timeout running out.
    let done = queued_recording(&store, &jobs);
    let started = std::time::Instant::now();
    assert!(matches!(jobs.wait_settled(done, Duration::from_secs(15)), Waited::Settled(_)));
    assert!(started.elapsed() < Duration::from_secs(5), "waited {:?}: the worker did not wake the waiter", started.elapsed());

    let never = Uuid::new_v4();
    let mut meta = RecordingMeta::new(never, "dev".into(), 16_000, 1);
    meta.state = JobState::Recorded;
    store.save_meta(&meta).unwrap();
    let started = std::time::Instant::now();
    assert!(matches!(jobs.wait_settled(never, Duration::from_millis(200)), Waited::TimedOut(m) if m.state == JobState::Recorded));
    assert!(started.elapsed() >= Duration::from_millis(200));

    assert!(matches!(jobs.wait_settled(Uuid::new_v4(), Duration::from_secs(1)), Waited::NotFound));
}

/// A host that drops the dictaphone (a game leaving a level) gets its engines back: the worker ends
/// when the last handle is gone and releases the registry — which is what stops resident servers.
#[test]
fn dropping_the_manager_ends_the_worker_and_releases_the_engines() {
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let engines = fake_engines();
    let weak = Arc::downgrade(&engines);
    let jobs = JobManager::new(store.clone(), engines, config, memory);
    let id = queued_recording(&store, &jobs);
    assert!(matches!(jobs.wait_settled(id, Duration::from_secs(15)), crate::jobs::manager::Waited::Settled(_)));
    assert!(weak.upgrade().is_some(), "the running manager holds the engines");

    drop(jobs);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while weak.upgrade().is_some() && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(weak.upgrade().is_none(), "the worker kept the engines alive after the last handle was dropped");
}

/// A transcriber that panics on its first call only.
struct PanicsOnce(std::sync::atomic::AtomicBool);

impl crate::engine::Transcriber for PanicsOnce {
    fn describe(&self, opts: &crate::engine::TranscribeOpts) -> crate::transcript::model::EngineInfo {
        FakeTranscriber::named("panics-once").describe(opts)
    }

    fn transcribe(&self, wav: &std::path::Path, opts: &crate::engine::TranscribeOpts) -> anyhow::Result<crate::transcript::model::RawTranscript> {
        if !self.0.swap(true, std::sync::atomic::Ordering::SeqCst) {
            panic!("a bug in an engine (test)");
        }
        FakeTranscriber::named("panics-once").transcribe(wav, opts)
    }
}

/// One panicking job does not stop the runner: the next recording is still transcribed (under
/// tokio a panic ended only its own task; the single worker must not do worse).
#[test]
fn a_panicking_job_does_not_stop_the_runner() {
    use crate::jobs::manager::Waited;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let engine = Arc::new(PanicsOnce(std::sync::atomic::AtomicBool::new(false)));
    let jobs = JobManager::new(store.clone(), Arc::new(crate::engine::registry::Engines::single("p", None, engine)), config, memory);

    let first = queued_recording(&store, &jobs);
    let second = queued_recording(&store, &jobs);
    assert!(matches!(jobs.wait_settled(second, Duration::from_secs(15)), Waited::Settled(m) if m.state == JobState::ReadyForReview));
    // …and the panicked one ends as it did under tokio: Failed, saying why (REGISTER 24).
    let m = store.get_meta(first).unwrap();
    assert_eq!(m.state, JobState::Failed);
    assert!(m.failure_reason.as_deref().unwrap_or("").contains("the engine crashed"), "{:?}", m.failure_reason);
}

/// A transcriber that notes its label in a shared log and takes `ms` — shows the worker's order.
pub(crate) struct Ordered {
    pub label: String,
    pub log: Arc<std::sync::Mutex<Vec<String>>>,
    pub ms: u64,
}

impl crate::engine::Transcriber for Ordered {
    fn describe(&self, opts: &crate::engine::TranscribeOpts) -> crate::transcript::model::EngineInfo {
        FakeTranscriber::named(&self.label).describe(opts)
    }

    fn transcribe(&self, wav: &std::path::Path, opts: &crate::engine::TranscribeOpts) -> anyhow::Result<crate::transcript::model::RawTranscript> {
        self.log.lock().unwrap().push(self.label.clone());
        std::thread::sleep(Duration::from_millis(self.ms));
        FakeTranscriber::named(&self.label).transcribe(wav, opts)
    }
}

/// Models a (serves every language), b and c (compare only), all noting into one log.
pub(crate) fn ordered_models(ms: u64) -> (Arc<crate::engine::registry::Engines>, Arc<std::sync::Mutex<Vec<String>>>) {
    use crate::engine::registry::{Engines, RegisteredModel};
    let log: Arc<std::sync::Mutex<Vec<String>>> = Arc::default();
    let m = |id: &str| RegisteredModel {
        id: id.into(),
        path: None,
        engine: Arc::new(Ordered { label: id.into(), log: log.clone(), ms }),
    };
    (Arc::new(Engines::with_models(vec![m("a"), m("b"), m("c")], &std::collections::BTreeMap::new())), log)
}

/// A dictation waits for the comparison already running, never for the ones queued behind it — the
/// old fair semaphore's behaviour, lost in L2 (review 2026-09-24: about 7 minutes instead of 31 s
/// with the real compare numbers).
#[test]
fn a_dictation_goes_before_queued_comparisons() {
    use crate::jobs::manager::Waited;
    use crate::transcript::lang::Lang;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let (engines, log) = ordered_models(250);
    let jobs = JobManager::new(store.clone(), engines, config, memory);

    let x = ready_recording(&store, &jobs, Lang::En);
    assert_eq!(jobs.compare(x, None).unwrap(), vec!["b", "c"]);
    std::thread::sleep(Duration::from_millis(80)); // b is running, c is queued
    let y = queued_recording(&store, &jobs);
    assert!(matches!(jobs.wait_settled(y, Duration::from_secs(15)), Waited::Settled(_)));
    assert!(matches!(jobs.wait_settled(x, Duration::from_secs(15)), Waited::Settled(_)));
    assert_eq!(*log.lock().unwrap(), vec!["a", "b", "a", "c"], "the dictation waited behind a queued comparison");
}

/// A model named twice in a compare request runs once — a repeat used to clear "pending" while the
/// second run still went, letting a re-transcribe in between (review 2026-09-24).
#[test]
fn a_model_named_twice_is_compared_once() {
    use crate::jobs::manager::Waited;
    use crate::transcript::lang::Lang;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let (engines, log) = ordered_models(10);
    let jobs = JobManager::new(store.clone(), engines, config, memory);
    let x = ready_recording(&store, &jobs, Lang::En);
    assert_eq!(jobs.compare(x, Some(vec!["b".into(), "b".into()])).unwrap(), vec!["b"]);
    assert!(matches!(jobs.wait_settled(x, Duration::from_secs(15)), Waited::Settled(_)));
    assert_eq!(*log.lock().unwrap(), vec!["a", "b"]);
}

/// "Wait with no limit" is `Duration::MAX` — and must not overflow into a panic (review
/// 2026-09-24: `Instant + Duration::MAX` panicked in the caller's thread).
#[test]
fn waiting_without_a_limit_does_not_panic() {
    use crate::jobs::manager::Waited;
    let dir = tempfile::tempdir().unwrap();
    let config = test_config(dir.path().to_path_buf());
    let store = Arc::new(TranscriptStore::open(config.recordings_dir()).unwrap());
    let memory = Arc::new(crate::memory::MemoryStore::open(config.data_dir.join("memory.json")).unwrap());
    let jobs = JobManager::new(store.clone(), fake_engines(), config, memory);
    let id = queued_recording(&store, &jobs);
    assert!(matches!(jobs.wait_settled(id, Duration::MAX), Waited::Settled(_)));
}
