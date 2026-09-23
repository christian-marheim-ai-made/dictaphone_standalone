# Dictaphone

A local, hardened **speech-to-text dictaphone** — no listener, no conversation, no streaming. You
record a thought; the machine transcribes it accurately (Whisper large-v3 on your GPU); you fix
what was misheard; the clean text lands on your clipboard and in a file.

Everything runs on **this machine only** (loopback, single user, no auth). Audio never leaves the PC.

Full design + decisions log: [`docs/PLAN.md`](docs/PLAN.md).

## Quick start

```powershell
.\run.ps1                 # mic profile "default"  -> data\default
.\run.ps1 arctis          # any name = one profile per microphone -> data\arctis
```

Then open **http://127.0.0.1:7867**. Pick your mic, hit **Record**, speak, hit **Stop**. When the
transcript is ready, review it (low-confidence spans and numbers/dates/negations/names are flagged),
correct any mishearings, and click **Approve & Copy** — the clean text is on your clipboard and saved
under `data/<profile>/approved/`. Each profile keeps its own recordings; the voice memory is shared
(see below).

## Features

- **Record** live, or **Import** an existing audio file (MP3 / M4A / FLAC / WAV / OGG — decoded
  in-process, no ffmpeg).
- **English and Norwegian.** An **EN / NO / NN** toggle (key `L`) sets each recording's language:
  NO writes Bokmål, NN writes Nynorsk — from the same (dialect) speech. The recognizer is always
  forced to that language (never auto-detected), gets a prompt in that language, and the review
  flags use that language's negations (`ikke`/`ikkje`), numbers (`femten`/`femti`), dates
  (`i morgon`, `04.03.2026`) and known silence hallucinations ("Teksting av Nicolai Winther").
  Learned corrections are kept per language; the glossary is shared.
- **Pause/resume** while recording (a pause simply drops out — no silence recorded).
- **Personal memory**: an editable **glossary** (biases recognition) and **learned corrections** —
  when you fix a mishearing in the Verbatim layer, the tool remembers and *suggests* that correction
  on future recordings (suggestion-only; learned only from raw→verbatim). Each suggestion has an
  **Apply** button that inserts the fix into the Verbatim text in one click.
- **Review** with a grouped queue (silence, low-confidence, numbers, dates, negations, glossary,
  suggestions), segment playback, and a waveform.
- **Keyboard shortcuts**: `R` record/stop · `P` pause · `L` cycle language · `Esc` cancel/close ·
  `1/2/3` switch tabs · `Ctrl+Enter` approve. Plus find-and-replace in the editor.
- **Think-aloud mode**: ramble your thought process, then say a marker phrase — by default
  **"so what I want you to do…"** — and the **✂ Structure from marker** button (Editorial tab)
  splits the transcript into `Context (loose, non-binding)` vs `Request (authoritative)`. The
  receiving AI treats only the request as the ask. Deterministic (the split is where you spoke the
  marker); marker phrases are editable in the memory panel; the last marker wins if you restate.
- **Voice memory is shared across mic profiles** (`data\memory-shared.json`): glossary, learned
  corrections, and markers are your *vocabulary*, not the microphone's — so training on the laptop
  mic carries to a better mic. Recordings stay strictly per-profile. To share across machines, sync
  that one file (or set `DICTAPHONE_MEMORY`).

## One-shot / headless

Transcribe any WAV, or run the accuracy benchmark, from the terminal:

```powershell
$env:DICTAPHONE_WHISPER_BIN='...\bin\whisper-cublas\Release\whisper-cli.exe'
$env:DICTAPHONE_WHISPER_MODEL='...\models\ggml-large-v3.bin'
$env:DICTAPHONE_VAD_MODEL='...\models\ggml-silero-v5.1.2.bin'
dictaphone transcribe path\to\audio.wav     # transcript + per-segment confidence + flags
dictaphone transcribe clip.wav --lang no    # …in Norwegian (Bokmål); nn = Nynorsk
dictaphone bench-record benchmark\mine      # guided: records a corpus of your voice (Enter=start/stop)
dictaphone bench benchmark\mine             # WER + number/negation/glossary error rates + silence check
```

**Record your own benchmark**: `dictaphone bench-record <dir>` walks you through a built-in prompt
set (ordinary speech, Rust/tooling terms, Nordic names, numbers, dates, negations, quiet/fast/slow
speech, a self-correction, and a silence clip) — press Enter to start, read the line aloud, Enter to
stop. It writes `<name>.wav` + `<name>.txt` per clip. Pass a text file (one sentence per line) to use
your own prompts. Then tune any `.txt` to your actual verbatim and run `dictaphone bench <dir>`.

**Benchmark corpus**: a folder of `<name>.wav` clips each with a `<name>.txt` reference transcript
(an empty `.txt` marks a silence clip whose output should be empty). Record a set of your own voice
— technical terms, Nordic names, numbers, quiet/fast speech, self-corrections — drop them in, and
`dictaphone bench <dir>` measures accuracy so model/glossary changes are proven, not guessed. A
2-clip sample (JFK + silence) ships in `fixtures/bench/`.

## What makes it a *hardened* dictaphone

The engineering is in transcription quality, not plumbing. Against the real failure modes of dictation
(verified working — see the smoke tests in `docs/PLAN.md` §12):

- **Silence / long pauses → no phantom text.** Silero VAD (`--vad`) strips non-speech before it ever
  reaches the decoder, so a pause doesn't become "thank you". Belt-and-suspenders: even with VAD off,
  a segment whose *audio* is silent + matches a stock hallucination phrase is flagged.
- **Repetition loops broken** via `-mc 0` (no prior-context carryover) + an n-gram repetition flag.
- **Unclear speech surfaced, not hidden.** Per-token probabilities → low-confidence spans highlighted.
- **High-stakes errors caught.** Numbers, dates, **negations** (a dropped "not" reverses meaning),
  and domain names get explicit review markers.
- **Nothing is silently rewritten.** The raw transcript is immutable; your *verbatim correction* and
  any *editorial rewrite* are separate layers, and nothing is ever sent anywhere automatically.

## Configuration (environment variables)

| Var | Default | Meaning |
|---|---|---|
| `DICTAPHONE_WHISPER_BIN` | *(unset → fake engine)* | Path to `whisper-cli.exe` |
| `DICTAPHONE_WHISPER_MODEL` | *(unset → fake engine)* | Path to the GGML model |
| `DICTAPHONE_VAD_MODEL` | *(unset → VAD off)* | Path to the Silero VAD GGML model |
| `DICTAPHONE_DATA` | `data` | Where recordings/transcripts/approved text live (`run.ps1` sets `data\<profile>`) |
| `DICTAPHONE_MEMORY` | `<data>\..\memory-shared.json` | The shared voice memory (glossary, corrections, markers) |
| `DICTAPHONE_WEB` | `web` | Static UI directory |
| `DICTAPHONE_BIND` | `127.0.0.1:7867` | Loopback bind address |
| `DICTAPHONE_LANG` | `en` | Default language for new recordings: `en`, `no` (Bokmål) or `nn` (Nynorsk); also `--lang` on the command line |
| `DICTAPHONE_CLIPBOARD` | `1` | Copy approved text to the clipboard (`0` = the approved file only) |
| `DICTAPHONE_LOW_CONF` | `0.55` | Below this avg token-prob, a segment is flagged |
| `DICTAPHONE_MAX_RECORDING_SECS` | `3600` | Hard cap on a recording |
| `DICTAPHONE_TRANSCRIBE_TIMEOUT_SECS` | `1800` | Kill the recognizer after this |

If the whisper binary/model aren't set, the app runs on a built-in **fake engine** — recording,
review, and handoff all work with placeholder text in the chosen language (useful for UI work).
`.\tools\preview-fake.ps1` runs the page that way on port 7877 with throw-away data under `%TEMP%`
(import a fixture instead of recording). `.\tools\make-cpu-engine.ps1` derives a CPU-only engine
(`bin\whisper-cpu`) that never touches the GPU.

## Data layout (all local, git-ignored)

```
data/
  memory-shared.json                   # voice memory, shared by every profile (glossary, corrections, markers)
  <profile>/                           # one directory per microphone profile (run.ps1 <profile>)
    recordings/<id>/{meta.json, audio.wav, raw.json, verbatim.json, editorial.json, whisper_run.log}
    approved/<timestamp>-<id>.txt      # exactly what you approved
models/   bin/                         # engine + models (git-ignored; carried by the DVC zip)
benchmark/                             # your own-voice bench corpora (git-ignored, private like data/)
```

## Development

```powershell
$env:CARGO_TARGET_DIR='C:\claude-target\dictaphone'
cargo test          # unit + walking-skeleton integration (runs on the fake engine, no model needed)
cargo build
# real-engine end-to-end on the 71 s fixture (needs the three DICTAPHONE_WHISPER_* vars above):
cargo test trades_fixture_real_engine -- --ignored
```

Status 2026-09-23 (RTX 3090 machine, whisper.cpp 1.9.1): `cargo test` = 43 passed + 1 ignored,
`cargo clippy --all-targets` clean, the ignored real-engine test passes.

Layout — a Cargo workspace with two crates:

- `crates/dictaphone-core` — the embeddable library, with no web-server dependency: `audio` (cpal
  capture, WAV/Lanczos resample, `symphonia` import decode, quality), `engine` (the `Transcriber`
  seam + fake + whisper.cpp adapter), `transcript` (three-layer model, flagging, JSON store, marker
  structuring), `jobs` (state machine + runner), `memory.rs` (glossary / learned corrections /
  markers), `bench.rs` (WER benchmark + corpus recorder), `skeleton.rs` (integration tests).
- the `dictaphone` app at the root — `src/main.rs` (composition root + headless subcommands),
  `src/api` (loopback REST), and `web/` (UI, doubles as the manual test page).

The engine is behind a trait, so an in-process `whisper-rs` backend can replace the subprocess later
without touching anything else. Noticed-in-passing defects live in [`docs/REGISTER.md`](docs/REGISTER.md).

Fixtures: `fixtures/trades_think_aloud.wav` (+ `.txt`) is the owner's own 71 s think-aloud dictation
on the laptop mic, committed on purpose and embedded in the test binary via `include_bytes!` so the
suite pins the pipeline against real speech. Keep that in mind before this repo ever gets a public
remote.
