# Dictaphone — program plan: Norwegian + personalisation + integration-ready

PROVENANCE: AGENT-DERIVED over the owner's brief of 2026-09-23 · STATUS: **PROPOSAL** (awaiting the
SI rulings in §7; everything else is the agent's deep-tech default) · amends `PLAN.md` D6, D7, D19
when ratified · companion to `PLAN.md` §18 (the measured state this plan starts from).

---

## 0. The owner's brief (2026-09-23, verbatim)

> My idea is to figure out what we need to do for it to support norwegian voice correctly which
> should be particularily difficult because of dialect but i believe there is already a personal
> voice adjuster in there that should help with this.
> My vision for this is that i can bring it into my apps and use it to replace lots of typing with
> microphone recording because voice to text is robust enough. I also consider including it in my
> game written in Rust but that is a step further down the path. So the goal is, clean it up, keep
> it fully working, proveable like it is now with a test page, but also make it ready to be
> integrated with english+norweigan working as well as the personalisation adjustments. I have not
> looked into other models for this because i was so happy with the final result but i know there
> is a cost tradeoff here so you are the authoritive expert and may suggest other models we should
> experiement with.

Read as four requirements: **(R1)** Norwegian dictation that survives dialect; **(R2)** English and
Norwegian in the same tool, with the personalisation carrying over; **(R3)** a surface other apps
(and later the Rust game) can call, with the web page kept as the manual test page and the suite
kept green; **(R4)** a model choice made on measured cost/accuracy, not on habit.

## 1. Honest inventory — what the tool does today against those requirements

| Area | Today | Gap for the brief |
|---|---|---|
| Language | ONE forced language per process (`DICTAPHONE_LANG`, default `en`, `src/config.rs:86`); `describe()` hard-codes `-l en` (`src/engine/whisper_cli.rs:90`) | No per-recording choice; no Norwegian anywhere in the text pipeline |
| "Personal voice adjuster" | Text-level memory only: glossary → initial prompt + review flag; learned **single-word** corrections → suggestions (never auto-applied); marker phrases. `src/memory.rs` | It is **not** acoustic adaptation. It corrects recurring *mishearings of words*; it cannot make a model understand a dialect it was not trained on. The lever for dialect is the model (§2); the memory then mops up what is left |
| Hardening word lists | English-only: negations (`src/transcript/flags.rs:10`), months/weekdays (`:15`, `:21`), number words (`:26`), hallucination phrases (`:36`), bench negations duplicated at `src/bench.rs:19`, default markers (`src/transcript/structure.rs:12`), glossary prompt sentence in English (`src/engine/whisper_cli.rs:127`) | A Norwegian run today gets *no* negation/number/date flags, an English prompt that pulls the decoder toward English, and English-only silence-hallucination detection |
| Engine cost | `whisper-cli` reloads the 3.1 GB model **every run**: load ≈ 2.7–2.8 s, recognition ≈ 0.5 s for 11 s of speech (measured 2026-09-23, RTX 3090) | For "replace typing" a 3.5 s round trip per short utterance is the wrong shape; a resident model is 0.74 s (§3) |
| Integration surface | Loopback HTTP API + web UI; capture and jobs live inside the one binary crate; no library target | Any Rust consumer would have to copy code; non-Rust consumers can already use HTTP |
| Provability | 43 tests + 1 ignored real-engine test; `dictaphone bench` with WER + number/negation/glossary error rates; the web UI as the manual test page | No Norwegian corpus, no way to compare two models in one command |

## 2. Model landscape for Norwegian (facts verified 2026-09-23 unless tagged RECALL)

| Candidate | Norwegian quality | English | Size / format | Runs in the shipped whisper.cpp 1.9.1? | Verdict |
|---|---|---|---|---|---|
| **OpenAI whisper large-v3** (installed) | Fleurs Bokmål WER **10.4 %**, NST **6.8 %**, Nynorsk **30.0 %** (NB AI-Lab's paper, below) | the owner's proven baseline | 3.1 GB GGML | yes (running today) | keep as the English reference |
| **NB-Whisper large** (NbAiLab, National Library of Norway) | Fleurs Bokmål **6.6 %**, NST **2.2 %**, Nynorsk **12.6 %**; trained on 66 000 h of Norwegian speech from NRK, Stortinget and the Library — i.e. broadcast, parliament and dialect speakers | fine-tuned *from* `openai/whisper-large-v3`; English after fine-tuning is **unmeasured** for our use → S0 measures it | 3.1 GB `ggml-model.bin` + `ggml-model-q5_0.bin` published by the authors; Apache-2.0 | yes — drop-in via `DICTAPHONE_WHISPER_MODEL` (Whisper architecture, no conversion) | **primary Norwegian candidate** |
| NB-Whisper medium | Fleurs Bokmål 7.2 % (vs OpenAI medium 15.5 %) | as above | ≈1.5 GB | yes | the latency/VRAM fallback |
| NB-Whisper "lower-cased, more literal" variant | keeps hesitations and literal wording | — | same | yes | only if the RAW layer should be literal (SI-6) |
| whisper large-v3-turbo | ≈ large-v2 quality overall, larger degradation on some languages; **no Norwegian figure found** | good | 1.6 GB | yes | English speed option only; measure before trusting it for Norwegian |
| NVIDIA parakeet-tdt-0.6b-v3 / canary-1b-v2 | **no Norwegian** (25 EU languages: da, sv, fi … but not no/nn) | strong, very fast | — | parakeet binary ships in our bundle | **out** for Norwegian; optional English-speed experiment |
| Cloud ASR (Azure, Google, ElevenLabs) | strong Norwegian | — | — | — | **out**: audio would leave the machine (PLAN D1/D2) |
| RECALL, not verified today: NbAiLab wav2vec2 Norwegian models (older, CTC, no punctuation); SeamlessM4T v2 (has nob/nno, heavy, not whisper.cpp) | — | — | — | no | not candidates |

Sources: NB AI-Lab, *Whispering in Norwegian: Navigating Orthographic and Dialectic Challenges*
(Interspeech 2024, arXiv 2402.01917); the `NbAiLab/nb-whisper-large` model card (base model,
GGML files, language codes `no` / `nn`, license); `nvidia/parakeet-tdt-0.6b-v3` and
`nvidia/canary-1b-v2` model cards (language lists); the `openai/whisper-large-v3-turbo` card.

**Recommendation (R4).** Run the bake-off in S0 on the owner's *own* Norwegian and English clips,
then default to: **NB-Whisper large for Norwegian**, **OpenAI large-v3 for English** unless
NB-Whisper's English on the owner's corpus is within 1 WER point of it (then one model serves both
and the VRAM question in SI-4 disappears), **NB-Whisper medium** if the large model's latency or
VRAM turns out to matter for the "replace typing" use. Nynorsk output (`-l nn`) is a switch, not a
separate model.

A note on dialect, in behaviour terms: NB-Whisper was trained to write **Bokmål (or Nynorsk) from
dialect speech**, which is exactly what dictating into apps needs (the reader wants standard written
Norwegian, not a phonetic rendering of Trøndersk). Word-level personalisation then handles the
recurring proper nouns and tech terms the model still gets wrong. Neural fine-tuning on the owner's
voice stays deferred (PLAN §2 seam) with a trigger in §8.

## 3. Measured premise (2026-09-23, RTX 3090, large-v3 + Silero VAD, 15 threads)

| Path | jfk.wav (11 s) | trades fixture (71 s) | Notes |
|---|---|---|---|
| `whisper-cli` per run (today's adapter) | **3.46 s** total, of which model load 2.83 s | **5.96 s** total, load 2.75 s | recognition itself ≈ 0.5 s / ≈ 3.2 s (RTF ≈ 0.045) |
| `whisper-server` resident, warm request | **0.74 s** | **3.75 s** | first request 0.82 s; model stays on the GPU |

`whisper-server.exe` ships in `bin/whisper-cublas/Release/` (same 1.9.1 build) and accepts the same
hardening flags (`-mc`, `-sns`, `-nth`, `--vad -vm`, `--prompt`, `-l`, `-bs/-bo`, threads). Its
`response_format=verbose_json` returns, per segment, `avg_logprob` **and the model's own
`no_speech_prob`** (which `whisper-cli -ojf` omits — PLAN D15 worked around that with an audio-energy
proxy), a `words[]` array with per-word `probability` and timing, plus `detected_language` with
probabilities. It also has a `/load` endpoint to switch the model at runtime. Consequences: the
resident path is **4.7× faster on short utterances** and gives three hardening upgrades for free
(model no-speech signal, word-level confidence, a "wrong language?" signal).

## 4. Design

### 4.1 Language per recording (amends D19; the forced-language *intent* survives)

- `language` becomes a **per-recording** field: `POST /api/record/start` and `/api/import` accept
  `{ language: "en" | "no" | "nn" }`; default = the profile's last choice, initially
  `DICTAPHONE_LANG`. Stored on `RecordingMeta` (already carried by `EngineInfo.language`).
- Never auto-detect for recognition (D19's reason stands: a quiet clip must not flip language). The
  server's `detected_language_probability` is used only to raise a **WrongLanguage review flag**
  ("this sounds like Norwegian but was transcribed as English") — flag, don't switch.
- UI: an EN / NO toggle next to the device dropdown, hotkey `L`, shown on every recording card.
- **LanguagePack** (`src/transcript/lang.rs`): `{ code, negations, number_words, months, weekdays,
  hallucination_phrases, default_markers, prompt_template }` for `en` and `no`. `flags.rs`,
  `structure.rs`, `bench.rs`, `whisper_cli.rs` take the pack instead of their private English
  constants (this also removes the duplicated negation list in `bench.rs`). The Norwegian pack, first
  cut (to be tuned on the owner's corpus; dialect forms included on purpose — over-flagging is fine):
  - negations: `ikke ikkje itj aldri ingen ingenting intet inga verken uten nei` (`ei` is left out:
    it is also the feminine article and would flag every other sentence — SI-2)
  - number words: `null ett to tre fire fem seks sju syv åtte ni ti elleve tolv tretten fjorten femten
    seksten sytten atten nitten tjue tyve tretti tredve førti femti seksti sytti åtti nitti hundre
    tusen million milliard` (`en` left out: it is the article; digits still flag)
  - months/weekdays: `januar … desember`, `mandag … søndag`
  - hallucination phrases (whisper's known Norwegian subtitle-credit hallucinations): `Teksting av
    Nicolai Winther`, `Tekstet av Nicolai Winther`, `Takk for at du så på`, `Takk for at dere så på`,
    `Takk`, `Ha det` — matched only over quiet audio, as today
  - default markers: `så det jeg vil at du skal gjøre`, `det jeg egentlig vil`, `poenget er`,
    `det jeg vil ha er`
  - prompt template: `Dette er en tydelig tegnsatt diktering på norsk bokmål med riktig bruk av store
    bokstaver. Ordliste: {glossary}.` (an English prompt with `-l no` pulls the decoder toward
    English and drops Norwegian punctuation style)
- Model per language: `DICTAPHONE_MODEL_EN`, `DICTAPHONE_MODEL_NO` (both fall back to
  `DICTAPHONE_WHISPER_MODEL`). Fixes PLAN §18 row 9 (`describe()` reports the real language + flags).

### 4.2 Resident engine (amends D6: still an isolated subprocess, now long-lived)

- `WhisperServerTranscriber` implements the existing `Transcriber` trait: spawns
  `whisper-server.exe` on a loopback port per configured model, health-checks it, restarts it if it
  dies, kills it on exit; `transcribe()` = multipart POST `/inference` with `verbose_json`,
  `language`, `prompt`, maps `words[]` → `Token{text, prob}` and `segments[]` → `Segment` (filling
  `no_speech_prob` from the model, keeping the energy proxy as belt-and-braces).
- `WhisperCliTranscriber` stays: the fallback when the server is not configured, and the engine for
  `bench` (one-shot, reproducible flags).
- VRAM: two resident large models ≈ 2 × ~3.5 GB on a 24 GB card is feasible, but the machine rule is
  *one model on the GPU at a time* → SI-4 decides between (a) two servers, (b) one server + `/load`
  swap on toggle (≈2.8 s per switch), (c) one bilingual model. Default until measured: (b).

### 4.3 Personalisation for dialect — what moves the needle, in order

1. **The model** (§2). Nothing text-level substitutes for it.
2. **Glossary in a Norwegian prompt** (4.1). Terms stay shared across languages (D25's argument
   holds: `Tokio`, `Bevy`, names — it is the same vocabulary in both languages).
3. **Learned corrections** already work on Norwegian text (`core()` lower-cases æøå correctly, the
   tokenizers are Unicode-aware); each `CorrectionEvent` gains a `language` tag so a Norwegian
   mishearing never surfaces on an English transcript (seam, §8).
4. **The owner's own Norwegian corpus** via `dictaphone bench-record <dir> fixtures/bench-prompts-no.txt`
   — simultaneously the dialect **test set** (S0) and, through the raw → verbatim pairs the tool
   already keeps (PLAN §6), the future **fine-tune set**. Fine-tuning itself (LoRA on NB-Whisper)
   stays deferred; trigger in §8.

### 4.4 Integration-ready (R3)

- **Crate split**: `dictaphone-core` (lib: `config`, `audio`, `engine`, `transcript`, `jobs`,
  `memory`, `handoff`) + `dictaphone` (bin: axum API, web UI, the `transcribe`/`bench` subcommands).
  Rust apps and the game link the lib; everything else keeps using the loopback HTTP API; the web UI
  remains the manual test page. This is the owner's thin-view rule applied before consumers multiply.
- **Facade** (`dictaphone_core::Dictaphone`): `new(Config)`, `devices()`, `start(device, language)`,
  `pause/resume`, `stop() -> RecordingId`, `import(bytes, ext, language)`, `wait_ready(id, timeout)`,
  `detail(id)`, `save_verbatim(id, text)`, `approve(id, text, layer)`, `memory()`. The HTTP handlers
  become one-line adapters over it (which is also the cleanest fix for the API module's size).
- **Example consumer**: `examples/dictate.rs` — record 5 s from the default mic, wait, print the
  transcript and flags. Runs in CI on the fake engine.
- **"Replace typing anywhere"** (push-to-talk hotkey → transcribe → paste into the focused window) is
  a *separate thin client* over the facade or HTTP, after the split (SI-5). Bevy game integration is
  the same facade; note that Bevy already links `cpal` via rodio, and an input stream on its own host
  instance coexists with that (the engine is a subprocess either way).

## 5. Slices — frontier tight, far loose; one claim and one proof each

| # | Slice | Claim | Proof | Depends on |
|---|---|---|---|---|
| S0 | **Bake-off harness** | `bench` can compare models × languages in one command on the owner's own clips | `dictaphone bench <dir> --model <ggml> --lang no` (or env) + `bench-matrix.ps1` producing one table: WER, number/negation/glossary error rates, hallucination-on-silence, seconds per clip, per model; the Norwegian corpus recorded from `fixtures/bench-prompts-no.txt` (this commit); English corpus = `fixtures/bench` + the 71 s fixture | SI-1, SI-3 (downloads) |
| S1 | **Language packs + per-recording language** | A Norwegian recording gets Norwegian flags, markers and prompt; `describe()` tells the truth | unit rows: `ikke`/`femten`/`mars` flag; `så det jeg vil at du skal gjøre` splits; `Teksting av Nicolai Winther` over quiet audio flags Silence; fake-engine pipeline with `language: "no"` stamps `no`; `DICTAPHONE_LANG=no` shows in `/api/status` | — |
| S2 | **Model per language + UI toggle** | Toggling EN/NO changes which model transcribes; the choice is on every recording card | integration row on the fake engine (two fake engines, one per language); a real-engine ignored row with both models | S1, S0 verdict |
| S3 | **Resident engine** | Short utterances come back in under 1 s warm, with the model's no-speech signal and word confidences | parser row against a captured `verbose_json` fixture (capture it from the shipped server); latency measured and written into §3; crash → restart row; VRAM measured | S1 |
| S4 | **Crate split + facade + example** | Any Rust program can dictate with ~20 lines; the web page and suite are unchanged | suite still 43 + new rows; `cargo run --example dictate` on the fake engine; HTTP handlers reduced to adapters | S1 (so the facade is bilingual from day one) |
| S5 | WrongLanguage flag | forgetting the toggle is caught, not silently mis-transcribed | fixture row: English audio transcribed as `no` raises the flag | S3 |
| S6 (loose) | Hotkey push-to-talk client | dictate into any window | manual + a paste-target test | S4; SI-5 |
| S7 (loose) | Fine-tune seam | a LoRA run over the accumulated raw→verbatim pairs | trigger-gated, §8 | corpus size |
| S8 (loose) | Nynorsk output, game integration | — | — | owner demand |

Order: **S0 → S1 → S3 → S2 → S4 → S5**; S0 can start the moment SI-3 (downloads) is ruled and the
owner has 20 minutes for the corpus. S1 needs nothing and is buildable now.

## 6. Serious-issues register (route: owner unless stated; defaults apply if unruled)

| SI | Issue + evidence | Recommended resolution / default | Blocks |
|---|---|---|---|
| SI-1 | Written target form: Bokmål or Nynorsk? NB-Whisper does both (`no` / `nn`), the reference transcripts and the pack must pick one | **Default Bokmål** (`no`); Nynorsk as a later toggle | S0 corpus references, S1 pack |
| SI-2 | Dialect region matters for the pack (Trøndersk `itj`, western `ikkje`, `ei` as negation) and for what the bench should stress | Owner names the region in one word; default = include all common negation forms except `ei` | S1 tuning |
| SI-3 | Downloads are owner-gated (PLAN §13): NB-Whisper large `ggml-model.bin` (~3.1 GB) and `ggml-model-q5_0.bin` (~1 GB), NB-Whisper medium (~1.5 GB); optional large-v3-turbo (1.6 GB). C: has 27 GB free; `models/` is git-ignored and DVC-carried | Owner says which; default = NB-Whisper large + medium (≈4.6 GB) | S0 |
| SI-4 | GPU residency vs the "one model on the GPU" machine rule: two servers (~7 GB) / one server + `/load` swap (~2.8 s per toggle) / one bilingual model | Default = one server + swap until S0 shows NB-Whisper's English is close enough for one model | S2, S3 |
| SI-5 | First integration mode: HTTP API (exists) / Rust lib facade / global hotkey + paste | Default = lib facade (S4) with HTTP kept; hotkey client after | S4, S6 |
| SI-6 | Which NB-Whisper variant feeds the immutable RAW layer: standard (clean, punctuated) or the literal lower-cased one (keeps fillers) | Default = standard; the tool's Verbatim layer is for *mishearings*, not for reinstating fillers | S0 |
| SI-7 | Privacy of the Norwegian own-voice corpus: `benchmark/` is git-ignored; the English 71 s fixture *is* committed | Default = corpus stays out of git; if a Norwegian fixture is ever committed it is the owner's explicit call, like the English one | S0 |
| SI-8 | Engine version pinning: the adapter hard-codes `v1.9.1-cli`; the resident server adds a second binary to pin | Agent: stamp the version from `--version` output at startup (S3) | — |

## 7. Seams (named so later work attaches instead of redesigning)

- **`Transcriber` trait** (`src/engine/mod.rs`) — the resident server attaches here (S3); a future
  in-process `whisper-rs` still fits (PLAN D6).
- **`LanguagePack`** — every language-specific list lives here; adding `nn` or `sv` is one file.
- **raw → verbatim pairs** (PLAN §6) — the fine-tune dataset; nothing else may be learned from.
- **`/load` on whisper-server** — the runtime model switch the EN/NO toggle uses if SI-4 = swap.
- **`CorrectionEvent.language`** — language-scoped memory attaches here without a migration
  (serde default = `"en"` for existing rows).
- **Facade** — the hotkey client, the apps and the game all attach here; the HTTP layer is one
  consumer among them.

## 8. Deferred with triggers

- **Fine-tuning NB-Whisper on the owner's voice** — trigger: after S0–S3, the owner's-corpus WER is
  still above the target the owner sets (suggested: ≤ 5 % on read Bokmål, ≤ 10 % on free dictation)
  *and* ≥ 2 h of raw→verbatim pairs exist.
- **Nynorsk output** — trigger: owner asks; it is `-l nn` plus a pack.
- **Streaming/partial results** — still a non-goal (PLAN §3); the resident engine's 0.7 s warm turn-
  around is the batch answer to "it feels slow".
- **Game integration** — trigger: the game has a use for voice; attaches to the facade.

## 9. Provenance of the claims in this plan

VERIFIED today: the timings in §3 (measured on this machine); the shipped server's flags and JSON
shape (probed); NB-Whisper's base model, GGML files, license and language codes (model card); the
WER table (NB AI-Lab paper via search); parakeet/canary language lists (model cards); whisper.cpp
1.9.1 (`--version`). RECALL (unverified, flagged in place): the wav2vec2 and SeamlessM4T remarks; the
exact spelling set of Norwegian hallucination phrases beyond the Nicolai Winther credit; VRAM per
resident model (~3.5 GB, to be measured in S3).
