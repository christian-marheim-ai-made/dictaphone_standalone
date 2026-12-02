# Dictaphone



A local, hardened **speech-to-text dictaphone** for English and Norwegian — no listener, no
conversation, no streaming. You record a thought; the machine transcribes it accurately; you fix
what was misheard; the clean text lands on your clipboard and in a file. What you fix, it learns.

- **English** is transcribed by OpenAI Whisper **large-v3**.
- **Norwegian** is transcribed by the National Library's **NB-Whisper large**, written as **Bokmål
  (NO)** or **Nynorsk (NN)** from the same spoken dialect. You pick the language per recording.

Everything runs on **this machine only** (loopback, single user, no auth). Audio never leaves the PC.

Design and decisions: [`docs/PLAN.md`](docs/PLAN.md). The Norwegian + integration program:
[`docs/PLAN-NORWEGIAN-INTEGRATION.md`](docs/PLAN-NORWEGIAN-INTEGRATION.md). Every model and engine,
with source, hash and measurements: [`docs/MODELS.md`](docs/MODELS.md).

# Installation
To finish installation you need to download the following files due to licensing:
- /models/ggml-large-v3.bin
- /models/ggml-silero-v5.1.2.bin
- /bin/whisper-cpu/*
- /bin/whisper-cublas/*

## Quick start

```powershell
.\run.ps1                 # mic profile "default"  -> data\default
.\run.ps1 arctis          # any name = one profile per microphone -> data\arctis
.\run.ps1 arctis -Cpu     # the CPU-only engine: never touches the GPU (slow: ~30 s per short clip)
.\run.ps1 arctis -PerRun  # no resident servers: one whisper-cli process per transcription
```

Then open **http://127.0.0.1:7867**. Pick your mic and the language (**EN / NO / NN**, key `L`), hit
**Record**, speak, hit **Stop**. When the transcript is ready, review it (low-confidence spans and
numbers/dates/negations/names are flagged), correct any mishearings, and click **Approve & Copy** —
the clean text is on your clipboard and saved under `data/<profile>/approved/`. Each profile keeps
its own recordings; the voice memory is shared (see below).

## Features

- **Record** live, or **Import** an existing audio file (MP3 / M4A / FLAC / WAV / OGG — decoded
  in-process, no ffmpeg).
- **English and Norwegian.** The **EN / NO / NN** toggle sets each recording's language: NO writes
  Bokmål, NN writes Nynorsk — from the same (dialect) speech. The recognizer is always forced to that
  language (never auto-detected), gets a prompt in that language, and the review flags use that
  language's negations (`ikke`/`ikkje`/`itj`), numbers (`femten`/`femti`), dates (`i morgon`,
  `04.03.2026`) and known silence hallucinations ("Teksting av Nicolai Winther"). Each language is
  served by its own model; learned corrections are kept per language; the glossary is shared.
- **Resident models.** With `whisper-server` configured (the default in `run.ps1`), each model that
  serves a language stays loaded, so a short dictation comes back in under a second on the GPU
  instead of reloading ~3 GB every time. They load in the background when the app starts. On the GPU
  a model only loads if the card has room for it **plus a 2 GB reserve** for everything else — if it
  has not, the recording says so and waits for **Retry**; two models starting at the same moment
  cannot both squeeze past that check. The models stay loaded as long as the app runs: stop the app
  (or press Unload in the Engines panel) and they come off the card (the owner's ruling of
  2026-09-25; `DICTAPHONE_RESIDENT_IDLE_MINS` can still set an idle unload, which never fires in the
  middle of a request). The model servers are bound to the app: if the app dies, even killed, they
  die with it. The **Engines** panel shows which model serves which language, whether it is loaded
  (with its pid while it loads), and unloads one — or cancels a load in progress — on request.
- **Compare models.** The **Models** tab (key `4`) runs the same recording through the other models
  and shows each transcript as a word diff against Raw, with its time and confidence. It is
  read-only: nothing it produces touches your transcript or the voice memory. **Use in Verbatim**
  copies one in, after a confirmation, because saving it teaches the memory.
- **Wrong-language check.** The model that serves English (large-v3) also judges which language
  each recording is spoken in — NB-Whisper cannot tell English from Norwegian, so it is never asked.
  A Norwegian recording that sounds English (or the reverse) gets a flag at the top of the review
  queue — NB-Whisper would otherwise hand you a fluent translation. **Re-transcribe as EN** moves the
  old transcript and your edits to the recording's `history/` folder, withdraws what they taught the
  memory, and transcribes it again in the language it sounded like. The check needs resident
  servers. If the English model was unloaded while idle, it is loaded again for the check; when
  even that is impossible (no room on the GPU), the recording says **language not checked** rather
  than looking checked.
- **Pause/resume** while recording (a pause simply drops out — no silence recorded).
- **Personal memory**: an editable **glossary** (biases recognition) and **learned corrections** —
  when you fix a mishearing in the Verbatim layer, the tool remembers and *suggests* that correction
  on future recordings in the same language (suggestion-only; learned only from Raw → Verbatim, once
  per recording however often it autosaves). Each suggestion has an **Apply** button. A memory file
  that cannot be read is set aside as `…corrupt-<time>` and the page warns you — it is never
  silently emptied.
- **Review** with a grouped queue (language, silence, low-confidence, numbers, dates, negations,
  glossary, suggestions), segment playback, and a waveform.
- **Keyboard shortcuts**: `R` record/stop · `P` pause · `L` cycle language · `Esc` cancel/close ·
  `1/2/3/4` switch tabs · `Ctrl+Enter` approve. Plus find-and-replace in the editor tabs.
- **Think-aloud mode**: ramble your thought process, then say a marker phrase — by default
  **"so what I want you to do…"** (Norwegian **"så det jeg vil at du skal gjøre…"**, Nynorsk
  **"så det eg vil at du skal gjere…"**) — and **✂ Structure from marker** (Editorial tab) splits the
  transcript into `Context (loose, non-binding)` vs `Request (authoritative)`. Deterministic (the
  split is where you spoke the marker); marker phrases are editable in the memory panel; the last
  marker wins if you restate.
- **Voice memory is shared across mic profiles** (`data\memory-shared.json`): glossary, learned
  corrections, and markers are your *vocabulary*, not the microphone's — so training on the laptop
  mic carries to a better mic. Recordings stay strictly per-profile. To share across machines, sync
  that one file (or set `DICTAPHONE_MEMORY`).

## One-shot / headless

Transcribe any WAV, or run the accuracy benchmark, from the terminal (set the engine variables as
`run.ps1` does, or point `DICTAPHONE_WHISPER_BIN` at the CPU engine `bin\whisper-cpu\whisper-cli.exe`):

```powershell
dictaphone transcribe path\to\audio.wav     # transcript + per-segment confidence + flags
dictaphone transcribe clip.wav --lang no    # …in Norwegian (Bokmål); nn = Nynorsk
dictaphone bench-record benchmark\mine      # guided: records a corpus of your voice (Enter=start/stop)
dictaphone bench benchmark\mine             # WER + number/negation/glossary error rates + silence check
```

**Benchmark corpus**: a folder of `<name>.wav` clips each with a `<name>.txt` reference transcript
(an empty `.txt` marks a silence clip whose output should be empty). `dictaphone bench <dir>`
measures accuracy so model/glossary changes are proven, not guessed: word error rate, numbers,
dropped negations (any form: `ikke`, `ikkje`, `itj` all count), glossary terms, and phantom text on
silence. A 2-clip sample (JFK + silence) ships in `fixtures/bench/`.

**The Norwegian bake-off** — record your own Bergensk once, then compare models on it:

```powershell
dictaphone bench-record benchmark\no fixtures\bench-prompts-no.txt   # ~20 prompts, ~20 minutes
dictaphone bench benchmark\no --lang no --model nb-large --model nb-medium --model large-v3
dictaphone bench benchmark\no --lang nn --model nb-large              # scored against the .nn.txt references
```

`bench-record` writes each clip's `.wav` plus a Bokmål `.txt` and, where the prompt gives one, a
Nynorsk `.nn.txt` reference (edit them to what you actually said). `--model` takes a configured
model id or a GGML file; several `--model`s give one results table.

## From your own Rust program

The whole tool is one value, `dictaphone_core::Dictaphone`: record or import, wait, read the
transcript and its flags, correct, approve, compare, manage models. It blocks and needs no async
runtime, so it fits a plain program, a game loop, or an async app's blocking pool. The web app's
HTTP handlers are thin adapters over it.

```rust
let d = Dictaphone::open(Config::from_env())?;
d.start(None, Some(Lang::No))?;                 // the default microphone, written as Bokmål
std::thread::sleep(Duration::from_secs(5));
let id = d.stop()?;
d.wait_ready(id, Duration::from_secs(300))?;
println!("{}", d.detail(id)?.raw_text.unwrap_or_default());
```

`crates/dictaphone-core/examples/dictate.rs` is a complete program. With no engine configured it
runs on the fake engine and keeps its data in a temp folder:

```powershell
cargo run -p dictaphone-core --example dictate -- --file fixtures/bench/jfk.wav --lang no
cargo run -p dictaphone-core --example dictate -- --seconds 5     # records the default microphone
```

## Voice commands for the game (experiment, 2026-09-25)

Which small model recognises the game's commands well enough, fast enough, in how little memory? It
is measured on your own recordings: one model per player's language, tiny to small, free or guided
to the command list, on the processor or the graphics card. See docs/MODELS.md, "The command ladder",
and the plan's slice S11.

**Record in the page:** open the **Recording script** panel and pick a script. Each line shows the
phrase to say and its instruction. Every recording is saved as that line's take in the script's
benchmark folder, with the same files `bench-record` writes, and the page moves to the next line.
- **Keys:** R records and stops, B redoes the previous line, S skips one.
- **After each take** the page shows what the model heard.
- **Opening a script** sets the page's language to match it.
- **You can stop half-way:** reopening a script starts at the first line without a take.
- **Every phrase is said three times.**
- **Say it your way:** the phrase is an editable box. Change the words before you record, press Enter
  to keep them, or Esc to undo. The take is saved with your words, and still counts as the same command
  (`<clip>.json`). Your wording carries to that phrase's remaining takes, and to a reopened script
  (`rewrites.json`).
- **After the session,** `python tools\command_bench.py sync --corpus benchmark\commands-no --lang no`
  writes your wording into `commands.toml` (review it with `git diff`).
- **A separate profile** keeps the takes out of your normal recordings: `.\run.ps1 commands`.

```powershell
# 1. The commands: edit fixtures\commands\commands.toml, then regenerate the recording scripts
python tools\command_bench.py prompts
# 2. Record them: in the page's script panel (below), or here (105 short clips per language)
dictaphone bench-record benchmark\commands-no fixtures\commands\record-no.txt
dictaphone bench-record benchmark\commands-en fixtures\commands\record-en.txt
# 3. Measure (the processor; --device gpu --gpu-go only with the owner's go for the card)
python tools\command_bench.py run --corpus benchmark\commands-no --lang no --models E:\dictaphone\models\nb-whisper-tiny.bin,E:\dictaphone\models\nb-whisper-base.bin,E:\dictaphone\models\nb-whisper-small.bin
```

## What makes it a *hardened* dictaphone

The engineering is in transcription quality, not plumbing. Against the real failure modes of
dictation:

- **Silence / long pauses → no phantom text.** Silero VAD (`--vad`) strips non-speech before it ever
  reaches the decoder, so a pause doesn't become "thank you" / "Teksting av …". Belt-and-suspenders:
  a segment whose audio is quiet *relative to your own speech in that recording* and matches a stock
  hallucination phrase is flagged — calibrated per recording, so a quiet laptop mic is not mistaken
  for silence.
- **Repetition loops broken** via `-mc 0` (no prior-context carryover) + an n-gram repetition flag.
- **Unclear speech surfaced, not hidden.** Per-token probabilities → low-confidence spans highlighted.
- **High-stakes errors caught.** Numbers, dates, **negations** (a dropped "not"/"ikke" reverses
  meaning), and domain names get explicit review markers.
- **A wrong language is caught**, not transcribed into a confident translation.
- **Nothing is silently rewritten.** The raw transcript is immutable; your *verbatim correction* and
  any *editorial rewrite* are separate layers, and nothing is ever sent anywhere automatically.

## Configuration (environment variables)

`run.ps1` sets the engine and model variables; everything else has a working default.

| Var | Default | Meaning |
|---|---|---|
| `DICTAPHONE_WHISPER_BIN` | *(unset → fake engine)* | `whisper-cli.exe` (also the fallback when a resident cannot start) |
| `DICTAPHONE_WHISPER_SERVER_BIN` | *(unset → one process per run)* | `whisper-server.exe`: keep models resident |
| `DICTAPHONE_WHISPER_MODEL` | *(unset → fake engine)* | The default GGML model (large-v3) |
| `DICTAPHONE_MODELS` | *(none)* | More models: `id=path;id=path` (e.g. `nb-large=D:\…\nb-whisper-large.bin`) |
| `DICTAPHONE_MODEL_EN` / `_NO` / `_NN` | the default model | Which model id serves each language |
| `DICTAPHONE_VAD_MODEL` | *(unset → VAD off)* | Path to the Silero VAD GGML model |
| `DICTAPHONE_THREADS` | all cores but one | Recognition threads |
| `DICTAPHONE_VRAM_RESERVE_MB` | `2048` | GPU memory a resident must leave free for everything else |
| `DICTAPHONE_RESIDENT_IDLE_MINS` | `0` | Unload a resident after this many idle minutes (`0` = never: the models live as long as the app) |
| `DICTAPHONE_RESIDENT_LOAD_TIMEOUT_SECS` | `1800` | Give up on a model that has not loaded after this |
| `DICTAPHONE_RESIDENT_WARM` | `1` | Load the models that serve a language at start (`0` = on first use) |
| `DICTAPHONE_LANGUAGE_CHECK` | `1` | Let the model serving English judge each recording's language — the wrong-language check |
| `DICTAPHONE_CLIPBOARD` | `1` | Copy approved text to the clipboard (`0` = the approved file only) |
| `DICTAPHONE_SCRIPTS` | *(unset; `run.ps1`: `fixtures`)* | The recording scripts the page's script panel offers (`record-*.txt`, `bench-prompts-*.txt`) |
| `DICTAPHONE_BENCH` | *(unset; `run.ps1`: `benchmark`)* | Where a script's takes are saved, one folder per script |
| `DICTAPHONE_DATA` | `data` | Where recordings/transcripts/approved text live (`run.ps1` sets `data\<profile>`) |
| `DICTAPHONE_MEMORY` | `<data>\..\memory-shared.json` | The shared voice memory (glossary, corrections, markers) |
| `DICTAPHONE_WEB` | `web` | Static UI directory |
| `DICTAPHONE_BIND` | `127.0.0.1:7867` | Loopback bind address |
| `DICTAPHONE_LANG` | `en` | Default language for new recordings: `en`, `no` (Bokmål) or `nn` (Nynorsk); also `--lang` |
| `DICTAPHONE_LOW_CONF` | `0.55` | Below this avg token-prob, a segment is flagged |
| `DICTAPHONE_MAX_RECORDING_SECS` | `3600` | Hard cap on a recording |
| `DICTAPHONE_TRANSCRIBE_TIMEOUT_SECS` | `1800` | Kill the recognizer after this |

A model file that is missing is skipped with a warning, and its languages fall back to the default
model. If the whisper binary/model aren't set at all, the app runs on a built-in **fake engine** —
recording, review, and handoff all work with placeholder text in the chosen language (useful for UI
work).

## Data layout (all local, git-ignored)

```
data/
  memory-shared.json                   # voice memory, shared by every profile (glossary, corrections, markers)
  <profile>/                           # one directory per microphone profile (run.ps1 <profile>)
    recordings/<id>/
      meta.json  audio.wav             # the recording (language, state, engine, what it taught the memory)
      raw.json  verbatim.json  editorial.json  whisper_run.log
      alt/<model>.json                 # compare results (read-only)
      history/<UTC time>/              # a transcript replaced by "re-transcribe", with your edits
    approved/<timestamp>-<id>.txt      # exactly what you approved
    engines/<model>.log                # each resident model server's own log
models/   bin/                         # engine + models (git-ignored; carried by the DVC zip)
E:\dictaphone\models\                  # the NB-Whisper models, on the E: SSD (see docs/MODELS.md)
benchmark/                             # your own-voice bench corpora (git-ignored, private like data/)
```

## Development

```powershell
$env:CARGO_TARGET_DIR='C:\claude-target\dictaphone'
cargo test          # unit + integration; runs on the fake engines, no model or GPU needed
cargo clippy --workspace --all-targets
cargo build
# real-engine end-to-end on the 71 s fixture (needs DICTAPHONE_WHISPER_BIN/_MODEL/_VAD_MODEL):
cargo test -p dictaphone-core trades_fixture_real_engine -- --ignored
```

Status 2026-09-25 (RTX 3090 machine, whisper.cpp 1.9.1; the suite runs on the CPU-only engine or on
fakes, never the GPU; the card itself was measured once, with the owner's go — docs/MODELS.md
"Measured on the GPU"): `cargo test --workspace` = 134 unit rows + 1 ignored (the real-engine
fixture), 17 resident-engine rows against `fake-whisper-server`, 1 HTTP contract test and 1 doc
example; `cargo clippy --workspace --all-targets` clean.

Layout — a Cargo workspace with two crates:

- `crates/dictaphone-core` — the embeddable library, with no web-server dependency and no async
  runtime: `facade.rs` (the `Dictaphone` type — the surface for other apps and the game), `audio` (cpal
  capture, WAV/Lanczos resample, `symphonia` import decode, relative silence measure), `engine` (the
  `Transcriber` seam: fake, whisper-cli per run, resident whisper-server with the GPU-room guard, the
  per-language model registry), `transcript` (three-layer model, language packs, flagging, JSON
  store, marker structuring), `jobs` (state machine + a one-worker runner, compare, re-transcribe), `memory.rs`
  (glossary / learned corrections / markers), `bench.rs` (WER benchmark + corpus recorder),
  `skeleton.rs` (integration tests). `tests/resident.rs` drives the resident engine against
  `fake-whisper-server`, a stand-in built from `src/bin/`, so crashes, slow loads, a full GPU and a
  killed app are all tested without a model.
- the `dictaphone` app at the root — `src/main.rs` (composition root + headless subcommands),
  `src/api` (loopback REST: thin adapters over the facade; `golden.rs` pins every response the page
  receives against `golden_api.txt`), and `web/` (UI, doubles as the manual test page).

Tools: `tools\preview-fake.ps1` runs the page on the fake engines on port 7877 with throw-away data
under `%TEMP%` (`-Models` adds three fake models, so the Engines panel and Compare have something to
show). `tools\make-cpu-engine.ps1` derives the CPU-only engine (`bin\whisper-cpu`) from the GPU
bundle. Noticed-in-passing defects live in [`docs/REGISTER.md`](docs/REGISTER.md).

Fixtures: `fixtures/trades_think_aloud.wav` (+ `.txt`) is the owner's own 71 s think-aloud dictation
on the laptop mic, committed on purpose and embedded in the test binary via `include_bytes!` so the
suite pins the pipeline against real speech. Keep that in mind before this repo ever gets a public
remote.
