# Dictaphone — decision-complete implementation plan

A local, hardened **speech-to-text dictaphone**. No listener, no conversation, no streaming.
You record a thought; the machine transcribes it accurately; you fix what was misheard; the clean
text lands on your clipboard and in a file. That's the whole product.

This document is both the plan and the running **decisions log** (§14). It supersedes the large
"voice-advisor" plan that seeded it — see §2 for what was kept and what was deliberately cut.

---

## 1. The reframe (why this is small)

The seed plan described an *asynchronous dictation editor* and then wrapped it in the machinery of a
hosted multi-user product: browser capture with resumable chunked uploads, an 11-arc / 6-agent build,
a hardened Linux server, an automatic AI-advisor integration, and a personalization/fine-tuning
subsystem. The owner's correction is the load-bearing fact:

> "speech to text without a listener, it is simply a dictaphone, but it should have hardening
> against unclear voice, pauses in talking, etc."

So the *shape* is: **record → batch-transcribe → review/correct → hand off clean text.** Batch, not
streaming. The engineering effort goes into **transcription quality and hardening**, not into
distributed-systems plumbing that a single-user local tool never needs.

## 2. Confirmed scope (owner answers) + what that deletes

Three questions were answered before building:

| Decision | Choice | Consequence |
|---|---|---|
| Host / scope | **Local personal tool** (this Windows PC, single user) | Deletes the entire security/auth/TLS/deployment arc. Audio never leaves the machine. |
| Text handoff | **Manual: clipboard + saved file** | Deletes the advisor-API arc and all secret handling. Nothing leaves automatically. |
| Engine + stack | **Rust + whisper.cpp** | Rust owns capture, jobs, review, handoff. whisper.cpp does recognition, driven as a subprocess. |

**Deleted or deferred from the seed plan (with the reason):**

- **Browser capture + IndexedDB + resumable chunk upload + checksums** — deleted. Rust captures the
  mic locally and writes straight to a WAV file on disk. There is no network to be resilient against;
  "durable upload" collapses into "write a file."
- **Server hardening / auth / TLS / systemd sandbox / quotas / CSRF / CSP** — deleted. Localhost,
  single user. (The HTTP server binds to `127.0.0.1` only.)
- **Automatic advisor submission + API keys + outbound network from a worker** — deleted. Handoff is
  clipboard + file.
- **SQLite** — replaced by per-recording JSON files on disk (simpler, inspectable, no migrations, no
  native DB build). Revisited only if the recording list ever gets large.
- **Personalization / correction-memory / fine-tuning (seed Arc 8)** — deferred behind a clean seam
  (§6 keeps the raw-vs-corrected separation that makes it *possible* later, but nothing learns yet).
  *Amended 2026-07-19 (recorded 2026-09-23, §18): suggestion-only correction memory + glossary landed
  as Arc P (§16); neural fine-tuning is still deferred behind the §6 seam.*
- **Editorial-cleanup LLM rewrite (seed Arc 6 tail)** — deferred. v1 stops at verbatim correction +
  optional manual editorial edit; no model rewrites the text.

**Kept from the seed plan (the genuinely good bones):**

- Batch (not streaming) recognition.
- The **three text layers** — raw ASR / verbatim-corrected / editorial — with the **raw layer
  immutable** (§6). This is the single most important seam and it exists from the first file.
- A versioned **`Transcriber` interface** so the engine can be swapped (§10).
- Explicit **human approval** before any text is handed off.
- Anti-hallucination / silence hardening as a first-class concern (§5).

## 3. Non-goals (v1)

No streaming/partial words. No multi-user. No network exposure. No cloud. No diarization. No
automatic sending anywhere. No neural fine-tuning. No mobile. *Importing arbitrary audio files* was a
v1 non-goal (capture only, to avoid exposing a general media decoder) — **amended by Arc I (§16)**:
import is decoded in-process by the pure-Rust `symphonia` crate, still no ffmpeg and still loopback-only.

## 4. Architecture

```text
┌ Windows PC (localhost only) ────────────────────────────────────────────┐
│                                                                          │
│  Web UI (served at 127.0.0.1:<port>)          Rust app (single binary)   │
│  ── record / pause / stop ──────────────►  cpal capture ─► WAV at Stop   │
│  ── recording list ◄── poll job status ──  job runner (state machine)    │
│  ── review editor (flagged spans) ───────  audio analysis (silence/clip) │
│  ── approve / approve+copy ──────────────  Transcriber trait             │
│        │                                     ├─ FakeTranscriber (tests)  │
│        │                                     └─ WhisperCliTranscriber ───┼─► whisper-cli.exe
│        ▼                                   transcript store (JSON files) │      (subprocess,
│  clipboard  +  approved/*.txt file  ◄────  handoff (arboard + file)      │       whisper.cpp,
│                                                                          │       GPU/CPU)
└──────────────────────────────────────────────────────────────────────────┘
```

- **One Rust binary** (axum + tokio) serves the static web UI, the JSON REST API, and the recorded
  WAV files (for review playback). Binds `127.0.0.1` only.
- **Capture is Rust, not browser.** `cpal` records the selected input device into an in-memory f32
  buffer (bounded by `DICTAPHONE_MAX_RECORDING_SECS`; at the 3600 s default on a 48 kHz stereo device
  that is ≈1.4 GB worst case) and writes the canonical 16 kHz mono WAV at Stop — the file is not
  streamed to disk during capture. This is why the whole browser-upload arc vanishes. The browser only
  *controls* and *reviews*. Imported files (Arc I) join the same pipeline as a written WAV.
- **Recognition is an isolated subprocess.** The Rust app shells out to `whisper-cli.exe` (whisper.cpp)
  per job with hardened flags and JSON output, then parses segments/tokens/confidence. This gives the
  seed plan's process-isolation benefit (Risk 2/4) for free and sidesteps a CUDA/Vulkan source build.
  An in-process `whisper-rs` backend is a documented future swap behind the same trait.

## 5. The hardening design (the core the owner asked for)

Each dictation failure mode → the concrete mitigation → where it lives. Whisper's own model card warns
it can emit text that was never spoken and can loop/repeat, especially over silence — so hardening is
not optional polish, it is the product.

| Failure mode | Mitigation | Where |
|---|---|---|
| **Silence / long pauses → hallucinated text** ("thank you", trailing phrases) | Run whisper.cpp's built-in **Silero VAD** (`--vad`, `--vad-model`) so non-speech is never fed to the decoder. Plus: flag any segment whose `no_speech_prob` is high AND `avg_logprob` is low, and blank/mark it in review. | `engine/whisper_cli.rs`, `transcript/flags.rs` |
| **Repetition loops** (same phrase over and over) | Disable condition-on-previous-text (`--no-context`) so a bad window can't poison the next; keep the entropy/compression-ratio threshold at its guarding default; detect n-gram repetition in post and flag. | `engine/whisper_cli.rs`, `transcript/flags.rs` |
| **Unclear / mumbled speech** | Per-token probability from the JSON → per-segment confidence. Spans below a threshold are **highlighted for review** (not deleted). Use a large model. | `transcript/flags.rs`, UI |
| **Long pauses *between* thoughts** | VAD segments speech into utterances; timestamps preserved so review can jump to the audio for any segment. | engine + UI |
| **Self-corrections / false starts** ("use Postgres — no, SQLite") | Kept verbatim in the raw + verbatim layers; removed only by an explicit **editorial** edit the user makes. The tool never silently "cleans" them. | §6 |
| **High-stakes small errors** (numbers, dates, negations, proper names) | Targeted review markers: regex-flag digits/dates, negation words (not/no/never/n't), and glossary terms, so the eye is pulled to exactly the words where a mishearing changes meaning. | `transcript/flags.rs` |
| **All-silence / clipped / too-quiet recording** | Rust computes an RMS + peak/clipping + speech-ratio quality report at normalize time; a near-silent or heavily-clipped recording is surfaced *before* wasting a transcription pass. | `audio/analysis.rs` |
| **Unbounded / runaway recognition** | Hard caps: max recording duration, subprocess **timeout** + kill, one job at a time. | `jobs/manager.rs` |

Recognition-quality knobs passed to whisper.cpp (exact flag spellings confirmed by the engine-facts
research before wiring — see §13): force English; large model; beam search; temperature fallback;
suppress-non-speech-tokens; initial-prompt glossary (Rust/tooling/Nordic terms); `--no-context`; VAD.

## 6. Data model — the three text layers (immutable raw)

The one seam that must be right from file #1. Mixing recognition-corrections with rewriting would
poison any future learning, so the layers are distinct entities, not one editable blob:

```text
RawTranscript        exactly what whisper.cpp returned. IMMUTABLE. segments[], tokens[], confidence,
                     no_speech_prob, timings, engine metadata (model, checksum, flags, version).
        │
        ▼  (user fixes what was MISHEARD)
VerbatimRevision     what you actually said, recognition errors corrected. Diffed against raw.
        │            → this pair (raw → verbatim) is the ONLY thing a future ASR-memory may learn from.
        ▼  (user rewrites what they MEANT to send)
EditorialRevision    reworded / trimmed / reorganized for the recipient. NEVER treated as evidence
                     the recognizer misheard. Excluded from any future learning set.
```

`approve` snapshots the exact text being handed off (editorial if present, else verbatim, else raw)
and records which layer it came from.

## 7. Job state machine

```text
RECORDING → RECORDED → NORMALIZING → TRANSCRIBING → POST_PROCESSING → READY_FOR_REVIEW → APPROVED
```
Exceptional: `FAILED` (reason kept, retryable), `DISCARDED`. The web UI polls
`GET /api/recordings/{id}`; no websockets. Transitions are persisted to the recording's `meta.json`
so a restart recovers state.

## 8. Storage layout (per-recording directory, JSON on disk)

```text
data/
  recordings/
    <recording-id>/
      meta.json        # id, created_at, device, state, quality report, engine metadata, timings
      audio.wav        # 16 kHz mono PCM16 (canonical); the only audio kept pre-approval
      raw.json         # RawTranscript (immutable once written)
      verbatim.json    # VerbatimRevision (optional; created on first correction)
      editorial.json   # EditorialRevision (optional)
  approved/
    <timestamp>-<id>.txt   # the exact approved text, also copied to clipboard
```
Retention: audio is kept until approval + a short grace window, then deletable (a "delete audio"
action; auto-purge is a later option). Text history is kept until the user deletes it.

## 9. Module map (single binary crate)

*Since 2026-09-23 (PLAN-NORWEGIAN-INTEGRATION L1/S4a) this is a Cargo workspace: `main.rs` and `api/`
stay in the root `dictaphone` app crate; every other module below moved unchanged into
`crates/dictaphone-core/src/` (a library with no web-server dependency).*

```text
src/                 (as of 2026-09-23; reconciled against the tree in §18)
  main.rs            composition root: config → store → engine → jobs → axum on 127.0.0.1; also the
                     headless subcommands `transcribe <wav>`, `bench <dir>`, `bench-record <dir>`
  config.rs          env-driven config: data/memory paths, bind, caps, language, engine selection
  audio/
    capture.rs       cpal input-device capture → shared in-memory buffer (+ pause, peak meter) → stop
    wav.rs           WAV write/read (hound); hand-rolled Lanczos-3 resample → 16 kHz mono (D18)
    decode.rs        Arc I: symphonia decode of mp3/m4a/flac/wav/ogg uploads → mono f32
    analysis.rs      RMS / peak / clipping / speech-ratio quality report; per-segment silence proxy
  engine/
    mod.rs           Transcriber trait + TranscribeOpts
    fake.rs          FakeTranscriber (deterministic; lets the whole app build+test w/o a model)
    whisper_cli.rs   WhisperCliTranscriber: build flags, spawn, timeout, parse JSON → RawTranscript
  transcript/
    model.rs         three-layer types, EngineInfo, QualityReport, ReviewFlag, RecordingMeta
    flags.rs         confidence spans + number/date/negation/glossary/repetition/silence markers
    structure.rs     D24 think-aloud marker split (context vs request)
    store.rs         per-recording JSON load/save (atomic writes); rebuild index on startup
  jobs/
    state.rs         JobState enum + legal transitions
    manager.rs       one-at-a-time runner: normalize → (near-silent gate) → transcribe → post-process
  api/
    mod.rs           REST handlers: record/import, list, detail, revisions, approve, retry, delete,
                     glossary, corrections, markers, structure preview
  memory.rs          Arc P: shared voice memory (glossary, learned corrections, markers) at
                     data/memory-shared.json (D25)
  handoff.rs         arboard clipboard + write approved/*.txt
  bench.rs           Arc B: WER + class error rates over a wav/txt corpus; guided corpus recorder
  skeleton.rs        cfg(test) integration tests incl. the embedded 71 s real-voice fixture
web/
  index.html, app.js, style.css   record controls, memory panel, list, review editor, approve
```

## 10. Engine integration (the `Transcriber` seam)

```rust
trait Transcriber {
    fn describe(&self) -> EngineInfo;                 // name, model, checksum, flags, version
    fn transcribe(&self, wav: &Path, opts: &TranscribeOpts) -> Result<RawTranscript>;
}
```
- **FakeTranscriber** — returns a fixed, structured transcript (with deliberately low-confidence and
  number/negation spans) so the entire pipeline, UI, flagging, and handoff are buildable and testable
  with **no model download**. This is the walking skeleton.
- **WhisperCliTranscriber** — composes the hardened flag set, spawns `whisper-cli.exe` with a timeout,
  reads full-JSON output, maps segments/tokens/no_speech/probabilities into `RawTranscript`, and
  stamps `EngineInfo` (model name + file checksum + flags + binary version) onto every transcript.
- Future: **WhisperRsTranscriber** (in-process) behind the same trait — a performance optimization,
  not a v1 requirement.

## 11. UI flows (localhost web page)

1. **Record**: pick input device → Record → (pause/resume) → Stop. A live level meter + clipping light.
2. **List**: recordings with state + quality badges; poll for `READY_FOR_REVIEW`.
3. **Review**: raw text with **low-confidence spans highlighted** and a **review queue** of
   flagged numbers/dates/negations/names; click a segment to play its audio slice. Edit inline
   (this creates the verbatim layer). Optional "editorial" toggle for a separate reworded draft.
4. **Approve**: shows exactly what will be handed off and from which layer → **Approve & Copy**
   writes the file and puts the text on the clipboard.

## 12. Testing strategy

- **Unit**: WAV round-trip; resampler length/sanity; RMS/clipping on synthetic tones + silence;
  flagging (numbers/negations/low-confidence) on crafted transcripts; state-machine legal/illegal
  transitions; whisper-JSON parser against captured fixture JSON; handoff writes file + snapshot.
- **Walking-skeleton integration** (FakeTranscriber): create recording → run job → READY_FOR_REVIEW →
  edit → approve → file written + clipboard called. No model, no mic.
- **Real-engine smoke** (after model download): transcribe a short fixture WAV, assert non-empty
  segments + populated confidence + engine metadata. A **silence** fixture asserts VAD/no-speech
  handling produces (near-)empty output rather than a hallucinated phrase.

**Verified 2026-07-19 (large-v3 on RTX 3080, via `dictaphone transcribe`):**
- `jfk.wav` → *"And so, my fellow Americans, ask not what your country can do for you. Ask what you
  can do for your country."* — verbatim; per-segment confidence 94% / 100%; the negation **"not"**
  correctly flagged for review.
- `silence.wav` **with VAD** → empty transcript (no hallucination); quality report = near-silent.
- `silence.wav` **without VAD** → whisper hallucinates *"Thank you."*, and the defense-in-depth
  audio-energy proxy (no_speech=1.00) flags it as a stock hallucination phrase. Both hardening layers
  confirmed working.
- Runtime: server boots on 127.0.0.1, serves the UI (HTTP 200), enumerates the real mic, returns 404
  on unknown ids. All 15 unit/integration tests green.

## 13. Downloads required (owner-gated)

The app **builds and passes its tests with zero downloads** via FakeTranscriber. Turning on real
recognition needs three files fetched from the internet — an explicit, approval-gated step. Exact
names/sizes verified against whisper.cpp **v1.9.1** (2026-06-19):

| What | Recommended file | Size | Source |
|---|---|---|---|
| **Engine binary** (GPU) | `whisper-cublas-12.4.0-bin-x64.zip` → `whisper-cli.exe` (+ bundled CUDA DLLs) | ~646 MB zip | GitHub `ggml-org/whisper.cpp` Releases v1.9.1 |
| **Engine binary** (CPU alt) | `whisper-bin-x64.zip` | ~7.6 MB | same |
| **Model** (default) | `ggml-large-v3-turbo.bin` | ~1.62 GB | HF `ggerganov/whisper.cpp` |
| **Model** (max accuracy) | `ggml-large-v3.bin` | ~3.1 GB | same |
| **Model** (small) | `ggml-large-v3-turbo-q5_0.bin` | ~574 MB | same |
| **VAD** | `ggml-silero-v5.1.2.bin` | ~885 kB | HF `ggml-org/whisper-vad` |

The **cuBLAS zip bundles the CUDA runtime DLLs**, so the GPU (RTX 3080 on the laptop this was built
on; RTX 3090 on the current machine) is used with only the installed NVIDIA driver — **no CUDA
Toolkit needed** and **no source build**. GPU is on by default in whisper-cli. Recommended set at
the time: the cuBLAS binary + `ggml-large-v3-turbo.bin` + the Silero VAD model. Once fetched, point
the app at them via `DICTAPHONE_WHISPER_BIN`, `DICTAPHONE_WHISPER_MODEL`, and `DICTAPHONE_VAD_MODEL`
(the engine auto-switches from fake to real).

*What was actually installed (recorded 2026-09-23, §18): the cuBLAS 1.9.1 bundle, **`ggml-large-v3.bin`
(max accuracy, 3.1 GB)** and the Silero VAD model. Turbo was never downloaded; `run.ps1` points at
large-v3. See the D7 amendment.*

## 14. Decisions log

_(Numbered so they can be cited. D1–D3 are the owner's answers; the rest are mine, per "you'll know
best — list them after.")_

1. **D1 — Local, single-user, localhost-only.** No auth/TLS/deployment. (owner)
2. **D2 — Manual handoff:** clipboard + `approved/*.txt`. No auto-send, no API keys. (owner)
3. **D3 — Rust + whisper.cpp** for the stack. (owner)
4. **New standalone project** at `C:\Code\dictaphone`, unrelated to and outside SlaySlayer3.
5. **Capture in Rust (cpal) to a WAV file**, not in the browser — deletes the entire upload/IndexedDB/
   chunk arc. Browser is a control+review surface only.
6. **whisper.cpp driven as a subprocess** (`whisper-cli.exe` + JSON), not linked in-process, for
   isolation and to avoid a CUDA/Vulkan source build now; `whisper-rs` kept as a future swap.
7. **Default model large-v3-turbo**, large-v3 offered as a max-accuracy option. (Accuracy matters, but
   turbo's English accuracy is close and it's far faster; the 3080 makes large-v3 viable if wanted.)
   *Amended 2026-09-23 (§18): in practice **large-v3 is the installed default** — `run.ps1` and
   `models/` carry only `ggml-large-v3.bin`; the owner was happy with its accuracy and turbo was never
   fetched. Turbo remains the documented speed option, to be measured rather than assumed.*
8. **Three text layers with immutable raw** kept from the seed plan; learning/memory deferred behind it.
9. **JSON files on disk** instead of SQLite (single user, inspectable, no migrations).
10. **VAD via whisper.cpp's built-in Silero** rather than a separate Rust VAD dependency.
11. **No editorial LLM rewrite** in v1; editorial layer is manual-only.
12. **Hard caps**: max recording duration + subprocess timeout + one job at a time.
13. **Crates**: axum/tokio, cpal, hound, arboard, serde/serde_json, uuid, chrono, anyhow/thiserror, tracing, wait-timeout.
14. **No git commits** unless asked (repo may be `git init`'d locally; nothing pushed).
    *Amended 2026-09-23: at the owner's request the repo was `git init`'d and the migrated tree
    committed as-is (`29e7946`). Still no remote; `models/`, `bin/`, `data/`, `benchmark/` are ignored.*
15. **`no_speech_prob` derived from audio energy, not the model.** Stock `whisper-cli -ojf` JSON omits
    per-segment `no_speech_prob`/`avg_logprob` (verified v1.9.1); it gives per-token `p`. So segment
    confidence = mean token `p`, and the silence/hallucination signal = ground-truth RMS in the
    segment's time window + a known-hallucination-phrase check. (A future in-process `whisper-rs`
    backend would expose the model's own `no_speech_prob`.)
16. **Anti-repetition-loop lever is `-mc 0`** (`--max-context 0`); there is no `--no-context` CLI flag.
17. **whisper-cli JSON is read from a file** (`-of <base>` → `<base>.json`), not stdout; console output
    is redirected to a run log to avoid pipe-buffer deadlock while enforcing the kill-timeout.
18. **Resampling is a hand-rolled Lanczos-3 kernel** (dropped the `rubato` dep) — the sinc window is the
    anti-aliasing low-pass; unit-tested for length + sine preservation.
19. **Language is forced** (`-l en`, configurable via `DICTAPHONE_LANG`) so a quiet clip can't flip
    languages or trigger autodetect hallucinations.
    *Amendment proposed 2026-09-23 (`docs/PLAN-NORWEGIAN-INTEGRATION.md` §4.1): the language becomes
    a per-recording choice (en / no / nn) with a per-profile default; recognition is still never
    auto-detected — detection only feeds a "wrong language?" review flag.*
20. **Storage is lib-free JSON with atomic temp+rename writes**; the in-memory index is rebuilt from
    `meta.json` on startup, so a restart recovers state and re-queues incomplete jobs.
21. **Optimistic-concurrency / multi-tab conflict handling deferred** (single user, typically one tab);
    autosave last-writer-wins for now (seam noted for later `ETag`).

## 15. Adversarial review & hardening pass (2026-07-19)

A 9-dimension multi-agent review (correctness, concurrency, the whisper adapter vs verified v1.9.1
facts, DSP, flags, HTTP/security, web UI, design-vs-requirements, test gaps) produced 21 candidate
findings; each was independently verified against the real code (18 confirmed, 3 plausible, 0
rejected). All confirmed defects and the cheap plausible ones were fixed:

- **Mic-leak on drop** (HIGH): `Recorder` now has a `Drop` that stops the capture thread + releases
  the mic on *any* drop path (previously an error early-return left the mic hot forever).
- **record_start TOCTOU** (HIGH): the capture slot is now a 3-state `CaptureSlot` (Idle/Starting/
  Recording) reserved atomically before the device opens, so two concurrent starts can't orphan a
  recorder. The old check released the lock across the await.
- **Uncorrected-handoff bug** (HIGH): the editor now tracks per-layer *dirty* flags; approving after
  correcting only the Verbatim layer no longer fabricates a stale Editorial revision that could hand
  off the uncorrected text on a later approve.
- **UTF-8 panic** (MED): `read_tail` advances to a char boundary — a non-ASCII whisper log on the
  failure path no longer panics the worker.
- **Resampler precision** (MED): position/index/weight math moved to f64, so the Lanczos kernel no
  longer decays toward a boxcar past ~5.8 min at 48 kHz.
- **Highlight rendering** (MED): segment highlighting is now token-based (marks every occurrence, no
  nested `<mark>`, immune to `$`/regex metacharacters).
- **Startup robustness**: `open()` logs-and-continues on a single bad directory entry instead of
  aborting; a persisted `Recording` ghost (crash mid-capture) is resolved to `Failed` on recovery;
  atomic writes use unique temp names.
- **Peak meter race** (LOW): `fetch_max` instead of a lossy load-then-store.
- **Near-silent gate**: the runner now skips the recognition pass on near-silent audio (empty
  transcript + a Silence flag), delivering PLAN §5's "surfaced before wasting a pass" promise.
- **Tests**: added coverage for the whisper-JSON parser (real fixture), store recovery + corrupt-meta
  skip + atomic-write, the job FAILED→retry path, the near-silent gate, resampler anti-aliasing +
  upsampling, and flag char-offset alignment. Suite: **26 tests green; clippy clean.**

Deliberately not changed: the whole-record read-modify-write on `RecordingMeta` (the clobbered fields
`has_verbatim`/`has_editorial` are informational only — the detail view reads the revision files
directly — so the race is cosmetic; verifier concurred).

## 16. Next arcs (2026-07-19) — all pure & local

Owner picked all four deferred arcs and chose to keep the tool fully offline (no LLM, no network, no
keys). Built in sequence, each landing green:

- **Arc P — Personal memory** (`src/memory.rs`): an editable glossary (canonical + aliases; biases
  the recognizer's initial prompt and the glossary flag) and **suggestion-only** correction learning.
  When you fix a mishearing in the Verbatim layer, a word-level LCS diff of raw→verbatim extracts the
  single-word substitution and remembers it; on future recordings that word surfaces as a
  `Correction` review suggestion. Learned **only** from raw→verbatim (never editorial), never
  auto-applied. API: glossary CRUD + list/forget corrections. UI: a memory panel.
- **Arc I — Audio import** (`src/audio/decode.rs`): decode MP3 / M4A(AAC) / FLAC / WAV / OGG
  **in-process with `symphonia`** (no ffmpeg, no external binary) → 16 kHz mono → the same job
  pipeline. `POST /api/import` (raised body limit) + an Import button.
- **Arc B — Accuracy benchmark** (`src/bench.rs`): `dictaphone bench <dir>` over a `<name>.wav` +
  `<name>.txt` corpus, reporting **WER plus** number / negation / glossary error rates and a
  hallucination-on-silence check. Verified on the JFK+silence sample: WER 0.0%, 0 hallucinations.
- **Arc U — UX polish**: pause/resume recording (cpal stream pause; a pause drops out of the
  recording), a waveform, keyboard shortcuts (R/P/Esc/1-2-3/Ctrl+Enter), editor find-and-replace,
  and a grouped review queue.

Suite after the arcs: **35 tests green; clippy clean.** All four verified end-to-end against the real
engine (import → verbatim transcription; bench → 0.0% WER; glossary round-trip; pause routes).

## 17. Think-aloud structuring + shared voice memory (2026-07-19)

Owner asked for (a) speaking the thought process aloud with a spoken keyword marking the actual
request, and (b) clarified whether learning transfers across mics. Two features, both still pure
& local:

- **D24 — Marker-based structuring** (`src/transcript/structure.rs`): configurable spoken marker
  phrases (default incl. **"so what I want you to do"**) split a dictation into
  `Context (loose, non-binding)` vs `Request (authoritative)`. Deterministic — no model selects the
  "important part"; the split is where you said the marker. Matching is over punctuation/case-
  normalized word sequences; the **last** marker wins (people restate); the marker sentence is kept
  in the request (reads naturally). Exposed as an **explicit "✂ Structure from marker" button** in
  the Editorial tab (fills the box with the formatted draft for review — nothing is reformatted
  invisibly at handoff, preserving "you see exactly what leaves"). Markers are editable in the
  memory panel (`GET/PUT /api/markers`); `POST /api/structure` is the stateless split.
- **D25 — Shared voice memory**: glossary + corrections + markers are *text-level* — your
  vocabulary, not the microphone (mishearings like `tokyo→Tokio` are language-model biases that
  occur on any mic; and suggestions are never auto-applied, so a stale one is free). Memory now
  lives at `data/memory-shared.json`, **shared across all mic profiles** on the machine;
  recordings/audio stay strictly per-profile. Override with `DICTAPHONE_MEMORY`; a legacy
  per-profile `memory.json` is migrated (copied) on first launch. Cross-*machine* sharing = sync
  that one file.

Suite: **41 tests green; clippy clean.** Live-verified: markers round-trip persists to the shared
file; `/api/structure` splits a sample at the owner's keyword.

## 18. Reconciliation after the machine migration (2026-09-23)

The code was last edited on 2026-07-19 about an hour *after* this document and the README were last
stamped, then zipped into DVC, moved to a new desktop (RTX 3090, 24 GB; the laptop had an RTX 3080
Laptop GPU) and unpacked at `C:\Code\dictaphone` on 2026-09-23. Before touching anything the tree was
re-verified on the new machine, then the docs were reconciled against the code. Nothing in the code's
behaviour was changed by this pass.

**Re-verified on the RTX 3090 (2026-09-23):** `cargo test` = **43 passed + 1 ignored** (the two
`trades_fixture_*` tests in `skeleton.rs` post-date §17's count of 41); `cargo clippy --all-targets`
clean; `cargo test trades_fixture_real_engine -- --ignored` passes (~7 s); `whisper-cli --version`
reports **1.9.1**, the version the adapter pins; `jfk.wav` → verbatim, 94 % / 100 %, "not" flagged;
`silence.wav` → empty transcript; the server boots with the real engine, serves the UI and lists the
new machine's inputs ("Headset Microphone (Arctis Pro Wireless Chat)", SteelSeries Sonar). The three
laptop recordings in `data/laptop-realtek` load; none was ever approved, so the clipboard handoff has
so far only been exercised by the skeleton test.

**Measured on the RTX 3090** (`whisper-cli`, large-v3, VAD, 15 threads): model **load ≈ 2.7–2.8 s**
per invocation; jfk (11 s audio) total 3.46 s, i.e. ≈0.5 s of actual recognition; the 71 s fixture
total 5.96 s, i.e. ≈3.2 s of recognition (real-time factor ≈ 0.045). The per-run model load is the
dominant cost for short dictations — relevant to any "replace typing" integration (see the
follow-on plan, §19).

**Doc corrections applied in this pass (what changed / what survives):**

| # | Where | Was | Now |
|---|---|---|---|
| 1 | §3 | import listed as a non-goal | marked amended by Arc I; the *no ffmpeg / loopback-only* intent survives |
| 2 | §2 | correction memory "deferred" | marked landed as Arc P; *fine-tuning* stays deferred |
| 3 | §9 | module map named `rubato`, omitted 5 modules | map rewritten from the tree |
| 4 | D7, §13 | default model turbo | recorded that large-v3 is what is installed and run |
| 5 | §12/§15/§16/§17 | test counts 15/26/35/41 | kept as dated history; current count recorded above |
| 6 | README | `data/recordings`, `data/approved`; no `DICTAPHONE_MEMORY` | per-profile layout + shared memory file + env row |
| 7 | `src/memory.rs` header | "persisted to `data/memory.json`" | shared `memory-shared.json` (doc comment only) |
| 8 | §4 | "cpal capture → WAV on disk" | buffered in RAM, written at Stop (with the worst-case size) |
| 9 | `WhisperCliTranscriber::describe()` | — | **known code drift, NOT fixed here**: hard-codes `-l en`, a 4-flag subset and the version string `v1.9.1-cli`, so the status badge and near-silent transcripts carry a different `EngineInfo` than real transcripts, and `DICTAPHONE_LANG` is ignored there. Belongs to the language slice of §19. |
| 10 | §12, §13, `run.ps1` | RTX 3080 / `laptop-realtek` / Realtek mic | laptop artefacts noted; a new profile per current mic |
| 11 | README | — | documented that the 71 s fixture is the owner's own voice, committed and embedded on purpose |
| 12 | D14 | "no git" | repo initialised at owner's request; `.gitignore` gained `/benchmark` |

## 19. Follow-on program (2026-09-23): Norwegian + personalisation + integration-ready

The owner's next brief — Norwegian dictation that survives dialect, English and Norwegian in one
tool with the personalisation carried over, a surface other apps (later the Rust game) can call,
and a measured model choice — is planned in **`docs/PLAN-NORWEGIAN-INTEGRATION.md`** (PROPOSAL;
SI-1…SI-8 await rulings). When ratified it amends **D6** (the recognizer becomes a long-lived
resident subprocess, still isolated), **D7** (one model per language; NB-Whisper is the Norwegian
candidate) and **D19** (language per recording). The Norwegian bench prompt set it needs ships as
`fixtures/bench-prompts-no.txt`.
