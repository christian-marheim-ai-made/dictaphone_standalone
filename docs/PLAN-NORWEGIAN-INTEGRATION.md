# Dictaphone — program plan: Norwegian + personalisation + integration-ready

PROVENANCE: AGENT-DERIVED over the owner's brief of 2026-09-23 · STATUS: **RULED 2026-09-23**
(SI-1…SI-5 by the owner, verbatim in §10; SI-6…SI-8 on their defaults; everything else is the
agent's deep-tech call, ledgered in §11) · **answers of 2026-09-25 in §10a** (models moved to E:,
SI-4 confirmed under the card-rental rule, the literal model downloaded, the infrastructure spec
[SPEC-CARD-RENTAL.md](SPEC-CARD-RENTAL.md)) · amends `PLAN.md` D6, D7, D19 · companion to `PLAN.md`
§18 (the measured state this plan starts from).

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
| S5 | WrongLanguage flag | forgetting the toggle is caught, not silently mis-transcribed | fixture row: English audio transcribed as `no` raises the flag — *amended by S5b (§12): the model serving English judges; NB-Whisper cannot recognise English* | S3 |
| S6 (loose) | Hotkey push-to-talk client | dictate into any window | manual + a paste-target test | S4; SI-5 |
| S7 (loose) | Fine-tune seam | a LoRA run over the accumulated raw→verbatim pairs | trigger-gated, §8 | corpus size |
| S8 (loose) | Nynorsk output, game integration | — | — | owner demand |
| S9 | **Rent the card** ([SPEC-CARD-RENTAL.md](SPEC-CARD-RENTAL.md)) | Nothing of the dictaphone touches the GPU without a turn from llm-bootstrap's coordinator (or, with none configured, the machine lock); a hung dictaphone's models are all ended on proof | the spec's §6 rows against the real `coordinator.py --hardware none` (which ends nothing) and `fake-whisper-server`; ending on proof by the coordinator's own `end_on_proof` on a stand-in the row started (or the spec's I-6b mode); mutants: a restart after a reclaim, a spawn before the grant, a beat that outlives a stalled reaper | the coordinator's multi-process turn (spec I-1); the owner's answer to spec §5 |
| S11 | **Voice commands — the model ladder** (owner, 2026-09-25) | The smallest model per language that meets the owner's bar, measured on his own recordings: how often a wrong command fires, how often a right one is refused, the response time and the memory | `tools/command_bench.py` over `benchmark/commands-{no,en}`: tiny, base and small, free and guided, on the processor and the graphics card | The owner's review of `commands.toml`, then his recordings. The graphics-card part needs his go. Voice obeys the command-wheel constraints C1–C3: a faster way to give an order, never a faster way to obey one |
| S12 (loose) | **Commands learn from use** (the owner's idea) | Every command confirmed in play is a labelled example (this audio meant "attack"). That gives per-player thresholds, the player's own wording, and later a fine-tuned small model | — | S11. The player's consent, or the learning stays on the player's machine: voice is personal data under GDPR. Trigger: enough confirmed examples per command |
| S10 (loose) | Command step — text → executable commands (owner, 2026-09-25) | an approved transcript becomes commands a host app can run: a command grammar first, a small LLM on the GPU inside the same rental only for what the grammar cannot place (SPEC-CARD-RENTAL §5.1) | — (to design: the command list, the grammar, the model) | S9; the owner's command list; the owner's go for a small instruct model (none on disk) |

Order: **S0 → S1 → S3 → S2 → S4 → S5**; S0 can start the moment SI-3 (downloads) is ruled and the
owner has 20 minutes for the corpus. S1 needs nothing and is buildable now.
*Amended 2026-09-23 by L1 (§11): S4a (pure workspace move) → S1 → S1b → S0 → S3 → S2 + compare → S5
→ S4b (facade).*

## 6. Serious-issues register (route: owner unless stated; defaults apply if unruled)

| SI | Issue + evidence | Recommended resolution / default | Blocks | Status 2026-09-23 |
|---|---|---|---|---|
| SI-1 | Written target form: Bokmål or Nynorsk? NB-Whisper does both (`no` / `nn`), the reference transcripts and the pack must pick one | **Default Bokmål** (`no`); Nynorsk as a later toggle | S0 corpus references, S1 pack | **RULED — both** (§10): Bokmål is the written default, Nynorsk is a first-class toggle now, not deferred |
| SI-2 | Dialect region matters for the pack (Trøndersk `itj`, western `ikkje`, `ei` as negation) and for what the bench should stress | Owner names the region in one word; default = include all common negation forms except `ei` | S1 tuning | **RULED — Bergensk** (§10) |
| SI-3 | Downloads are owner-gated (PLAN §13): NB-Whisper large `ggml-model.bin` (~3.1 GB) and `ggml-model-q5_0.bin` (~1 GB), NB-Whisper medium (~1.5 GB); optional large-v3-turbo (1.6 GB). C: has 27 GB free; `models/` is git-ignored and DVC-carried | Owner says which; default = NB-Whisper large + medium (≈4.6 GB) | S0 | **RULED — approved, to D:** → `D:\dictaphone\models` (§10) · **moved to E: 2026-09-25** (§10a) |
| SI-4 | GPU residency vs the "one model on the GPU" machine rule: two servers (~7 GB) / one server + `/load` swap (~2.8 s per toggle) / one bilingual model | Default = one server + swap until S0 shows NB-Whisper's English is close enough for one model | S2, S3 | **RULED — two or more residents, for comparison, if the card has room** (§10); conflicts with the standing one-model rule → scoped + guarded, see §10 · **confirmed 2026-09-25**, and re-framed by the card-rental rule (§10a) |
| SI-5 | First integration mode: HTTP API (exists) / Rust lib facade / global hotkey + paste | Default = lib facade (S4) with HTTP kept; hotkey client after | S4, S6 | **RULED — approved** (lib facade first) |
| SI-6 | Which NB-Whisper variant feeds the immutable RAW layer: standard (clean, punctuated) or the literal lower-cased one (keeps fillers) | Default = standard; the tool's Verbatim layer is for *mishearings*, not for reinstating fillers | S0 | **REOPENED by evidence (§11)**: the standard model paraphrased English speech; if it also condenses Norwegian, the RAW layer stops being "what was heard". Measured on the owner's corpus in S0; the verbatim variant is a candidate download (owner's go) · **2026-09-25: download approved** — `nb-large-verbatim` is on E: and in Compare; the corpus decides (§10a) |
| SI-7 | Privacy of the Norwegian own-voice corpus: `benchmark/` is git-ignored; the English 71 s fixture *is* committed | Default = corpus stays out of git; if a Norwegian fixture is ever committed it is the owner's explicit call, like the English one | S0 | DEFAULT applied (out of git) |
| SI-8 | Engine version pinning: the adapter hard-codes `v1.9.1-cli`; the resident server adds a second binary to pin | Agent: stamp the version from `--version` output at startup (S3) | — | agent-owned, done in S3 |
| SI-9 | *(new, launch audit §11)* The silence proxy flags real speech: on the laptop mic **14 of 15** real-speech segments across the three recordings carry "possible non-speech", because it compares against a fixed RMS of 0.03 the quiet mic never reached | Calibrate relative to the recording's own speech level; pin it with the committed 71 s fixture (red before, green after) | trust in the review queue | **closed in S1b** — measured: real-speech segments reach 0.65–1.56× the recording's speech level (p90 of 20 ms frame RMS), the gaps between them 0.01–0.15×; a linear ramp from 0.10× (silence) to 0.50× (speech). The fixture's nine speech windows went from 0.43–0.79 to below 0.40; the near-silent gate now asks whether the loudest 5 % of frames reach 0.004 (speech recordings 0.013–0.023, room noise 0.0009–0.0016) |
| SI-10 | *(new, launch audit §11)* The bench counts "fifteen" vs "15" as a word error and never scores number words as numbers, so a model that writes digits looks worse than one that spells out | Normalize number words (en + no + nn) and hyphenated compounds on both sides before scoring | a fair S0 | agent-owned: fix in S0 |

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
- **Nynorsk output** — trigger: owner asks; it is `-l nn` plus a pack. *Fired 2026-09-23 (SI-1
  "Both") — now part of S1.*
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

## 10. Rulings (owner, 2026-09-23, verbatim) and what each changes

| SI | Owner's words | What changes | What survives |
|---|---|---|---|
| SI-1 | "Both, i write bokmål but speak more like nynorsk" | `nn` becomes a first-class output language beside `no` — the toggle is **EN / NO / NN**; the Norwegian word lists carry Nynorsk and western spoken spellings as well (`ikkje`, `inga`, `utan`, `korkje`, `måndag`, `tysdag`, `laurdag`, `sundag` …), because NN mode writes them and dialect forms can leak into Bokmål output; the bench scores ONE recording session against TWO reference sets (`<clip>.txt` Bokmål, `<clip>.nn.txt` Nynorsk); §8's "Nynorsk output — trigger: owner asks" has fired | Bokmål (`no`) stays the Norwegian default — it is what gets written |
| SI-2 | "Bergensk" | The dialect under test is the Bergen city dialect. Traits that matter (RECALL — the owner's own recordings are the test): negation `ikkje`, `eg` for jeg, `ka`/`kem`/`kor` for hva/hvem/hvor, only two grammatical genders (`boken`, not `boka`), uvular r. So `ikkje` is a first-class negation, the default markers include what NB-Whisper writes for a Bergensk speaker in BOTH output modes, and the prompt set gains a Bergen place-name line | Trøndersk `itj` stays in the list — over-flagging is fine |
| SI-3 | "Approved, download to D" | Models live in `D:\dictaphone\models` (the project's own, previously empty, D: folder), renamed `nb-whisper-large.bin` / `nb-whisper-medium.bin` so the engine's model name is unambiguous (both repos call the file `ggml-model.bin`), each with a `.provenance.json` sidecar in the `D:\CodingModels` format, pinned to repo revisions `8c6249fd…` (large) and `0ed074d5…` (medium), sha256-verified against the upstream LFS oid | `models/ggml-large-v3.bin` stays where it is on C: (moving it would free 3.1 GB there; not asked) |
| SI-4 | "Two or more residents so we can compare them as well, assuming we have room on gpu" | S3 keeps several models resident (one `whisper-server` per model), and **compare** is added: re-transcribe a recording with the other models and show the texts side by side — read-only alternates that never replace RAW and never feed learning | see the conflict note below |
| SI-5 | "Approoved" | Rust library facade first (S4); the HTTP API stays; the hotkey client comes after | — |

**Conflict surfaced — SI-4 against two standing machine rules.** The card is governed by "only ONE
model on the GPU at a time, always, never more" (owner, 2026-09-19) and "from now on you need to ask
for the gpu, i will be using it" (owner, 2026-09-23). SI-4 is newer and specific, so for the
dictaphone's own whisper residents it wins — inside guards that make "assuming we have room on gpu"
mechanical instead of hopeful:

1. **VRAM guard.** Residents start in priority order only while free VRAM minus the model's
   estimate stays above a reserve (default 2048 MB, `DICTAPHONE_VRAM_RESERVE_MB`). What does not
   fit stays cold (CLI on demand) and the status says so. An unreadable card counts as no room.
2. **Idle unload.** A resident that has not transcribed for `DICTAPHONE_RESIDENT_IDLE_MINS`
   (default 20) is stopped and reloads on next use (≈3 s), so an idle dictaphone does not squat VRAM.
   *Amended 2026-09-25 (§10a): the default is now 0 = never — the owner stops the app to free the
   card ("Manually controlled").*
3. **Visible footprint.** `/api/status` lists every resident with model, pid, port, state and
   estimated MB; the page shows them and can unload one.
4. **Dies with the app.** Residents run inside a Windows Job Object with kill-on-close, so a crashed
   dictaphone cannot orphan 3 GB processes on the card.
5. **Ask-first still binds the agent.** Nothing of the agent's runs on the card without the owner's
   go; the CPU-only engine (`tools/make-cpu-engine.ps1`) is how verification stays off it.

The owner confirms this scoping with one yes/no in the 2026-09-23 report.

### 10a. Answers of 2026-09-25 (verbatim) and what each changes

| Question (2026-09-24 report) | Owner's words | What changes |
|---|---|---|
| GPU: may I have the card for about 10 minutes? | "Not yet, in the turn after when it releases" | Nothing touched the card on 2026-09-25 either. VRAM at READY per resident and two together, warm latency, and the load time from E: against C: wait for the owner's go |
| Record the Bergensk prompts? | "Yes i will do this in our first test" | Recorded together at the first test (`dictaphone bench-record benchmark\no fixtures\bench-prompts-no.txt`); nothing before |
| Move the two NB models, 4.6 GB, from D: to the E: SSD? | "Yes" | Done 2026-09-25: each copy sha256-verified on E:, the D: originals to the Recycle Bin; `run.ps1` points at `E:\dictaphone\models`; REGISTER 16 closed, with a finding — D:'s sequential speed (54–62 MB/s during the copy) was not what made the loads take up to 14.4 minutes |
| May the dictaphone keep two models on the card at once (SI-4)? | "Yes, what would the total VRAM cost be for this? We'd quicky load an additional translation model as well to translate our text into executable commands" | SI-4 confirmed. New: a **command model** (text → executable commands) inside the same rental — slice S10. The VRAM answer is [SPEC-CARD-RENTAL.md](SPEC-CARD-RENTAL.md) §2: 7 892 MiB (≈ 7.7 GiB) with both languages ready, ≈ 13.5–13.9 GiB with a 7–8B command model, room ≈ 21.2 GiB (estimates, measured at the next GPU go) |
| Download the literal NB-Whisper variant, about 3.1 GB (SI-6)? | "Sounds like yes, go." | `nb-whisper-large-verbatim.bin` (pinned `9e28cb1f…`, sha256 = upstream) on E:, configured as a compare model; it writes lower-case without punctuation (MODELS.md) |
| Push-to-talk while another app rents the card: on the CPU meanwhile? | "All our needs here will really only be live usage. Delay is not really acceptable or useful. I see some nuances here, we could to voice to text on GPU then norwegian text to english command text on CPU. I don't know what would work most sense if you are going to run tests, would the CPU perfectly substitute the GPU and have the same behaviour if we were to run some longer tests while not being at the computer and the GPU was busy with a different batch task? I could see that being useful but bringing our build from 5 min to 50 min just to save 5 min of GPU time generally doesnt make sense when we are working on the app itself." | **No CPU fallback for live dictation.** When the card is rented elsewhere, push-to-talk says so at once and keeps the audio for Retry, and a failed resident no longer falls back to a slow transcript (SPEC-CARD-RENTAL §5.1, D-7/D-8/D-11; REGISTER 28). The command step: a grammar first, then an LLM on the GPU, the CPU only if VRAM runs short (§5.1). The testing question was **measured** (§5.4, MODELS.md): the suite never needs the card; the CPU engine matched the GPU on clean speech but not on hesitant speech (a filler), at 16–34× the time |
| How long does the dictaphone keep the card? | "Manually controlled, if im done with the dictaphone i stop it and then we stop the model with it." | `DICTAPHONE_RESIDENT_IDLE_MINS` now defaults to 0 = never: the models load at start and stay until the app stops (SPEC-CARD-RENTAL §5.2) |
| — (status, and the use case that motivates the rental) | "Generally, we can consider the dictaphone proof-of-concept at this point. Lets say we add it to our trading app later, then the trading app is responsible for bringing up the dictaphone so i can give my analysis, then it unloads it, loads deep thinking, gives me an answer and then automatically and immediately unloads deep thinker, loads up the dictaphone again so it is ready for me to give my answer. In this example we can really clearly see why the GPU needs to be locked to a app, it would criticallly fail on the app if any app is allowed to interfere with it's GPU usage." | The dictaphone is a **proof of concept**. For the embedded case the renter is the host app: the library needs a "run under the host's rental" mode, and a turn must survive a model swap with nothing on the card (SPEC-CARD-RENTAL §5.3, I-1a). Design only until the trading-app integration starts |
| Voice commands in the game: who owns "text → command"? | "i want to take on my product owner hat for a bit. My customer wants to have it in the Rust game, then my question is, where should the responsiblity around translating voice to text to command lay? It is not really a game part, it is a language part but that last bit where the text result gets connected to a command, what happens if the result is unclear? I think that is my question, if we interpret something in the sense of "is this attack or pull back" or "Is this not a command i know? then i ignore it", then suddenly it becomes your area of expertise" | Recommended split, not yet ruled. **The language side** (this repo) says what was said, what it probably means, and how sure it is. It never executes. **The game** checks whether the order is possible now and what it refers to, and acts, asks or ignores. The order enters through the same door as a key press. **The owner** rules on what to do when the game is unsure. Open: ask back, or stay silent? |
| — | "What about language specific models? Generally all our customers/players will only speak their native language because it is mest comfortable to them" | One model per player's language, chosen in the settings, with no language judge. National ladders exist: NB-Whisper and KB-Whisper, tiny to large. For commands, recognition guided to the command list (already in our engine). See MODELS.md, "The command ladder" |
| — | "This was part of my idea, it wouldn't be too hard to have commands if they were agreed upon in advance and as they were being used, you can train on the data because you will have many variants of the same shout, making it even more precise. Go for plan and download" | Done 2026-09-25: the ladder was downloaded (6 models, 1.43 GB, verified). `fixtures/commands/commands.toml` is a draft for the owner's review: 15 commands from the warband canon and the command wheel, plus 10 must-not-fire lines. The recording scripts `fixtures/commands/record-{no,en}.txt` are generated, and `tools/command_bench.py` is written. Slices S11 and S12 |
| Recording the commands: in the web app? | "are the things that i need to say shown in the webapp?" … "build the script panel in the webapp" | Built 2026-09-25, `crates/dictaphone-core/src/script.rs` + the page's **Recording script** panel. The page shows each line; every recording is saved as that line's take in the benchmark folder (the same files as `bench-record`), with what the model heard shown after each take. R, B and S keys; it resumes where a folder left off. Logic in the core, the page only renders (thin-view rule). 8 rows plus 5 mutants, all red; the HTTP contract pins the new routes and no earlier line changed |
| The session rules | "we want it to be that i say it 3 times and i can rewrite the texts as i read them but for the same command, some of the examples you gave were weak so ill fix those during the test" | Every phrase is recorded three times (105 lines per language). The phrase is an editable box. A take saves the words actually said, and records its command in `<clip>.json`. The wording carries to the phrase's next takes and to a reopened script (`rewrites.json`). The bench scores by the recorded command, and its matcher and guided grammar learn the owner's wording. `command_bench.py sync` writes the wording into `commands.toml` |
| The first live Bergensk test, in the web app | "stop the dictaphone, perfect result" | The owner dictated in Bergensk in the running app on the GPU: one recording in **NN** mode, transcribed by nb-large, and judged a **perfect result** (n = 1, the owner's own judgement; the text is his and is not copied here). The bench corpus and the standard-vs-literal bake-off (SI-6) stay open, with less urgency |
| GPU, later the same day | "see if the GPU is empty now, then you can run your model tests if you want to" | Checked first: no model on the card, only the desktop (4 334 MiB). Measured under llm-bootstrap's machine lock (MODELS.md, "Measured on the GPU"): both residents together **8 467 MiB** after serving; warm 0.65 s English, 0.84 s Norwegian, 0.20 s for the language check; the guard's estimate recalibrated to `w + w/4 + 600`; the app's GPU path and the spec's proof carrier proven on the real card; the card left at its baseline |
| — | "In addition, i want you to write up the specs that you need for the infrastructure. It currently noted that the multi-model at once is not supported today so it is the next feature being implemented" | [SPEC-CARD-RENTAL.md](SPEC-CARD-RENTAL.md): what the dictaphone needs from llm-bootstrap's coordinator (a turn that names several processes; the proof kept a substring of the command line; the machine lock written into the contract) and what it does on its side — slice S9 |
| GPU timing of the ladder on the first takes? | "go ahead with the gpu timing" | Measured 2026-09-25 under the machine lock (MODELS.md, "Measured on the owner's first takes"): nb-whisper-small answers in **84 ms** median (121 ms p90) on the card against 2.9 s on the processor, +1 080 MiB, still the only size with no wrong command (11/0/4 at 0.6). Speed no longer rules small out. Not measured: whether the burst stutters a game sharing the card |
| — (Jev and Laya) | "Slight digression as well, the models Jev and Laya, how would they fit into my voice to commands problem with relation to context. Laya i could tune for my game so it didnt mix up "back/attack" which can almost sound the same, etc. Lets say i have 5% health, we dont attack, if we are winning, we dont shout retreat" | Both are decision models (text or JSON in, a typed choice with probabilities out); they never hear audio, so they belong in S10's **decide step**, on the game side, after the speech model. Proposed, **not ruled**: context tips an unclear call through a capped multiplier, never overrules a clearly heard one, and never guesses between opposites (`commands.toml` `opposite`). Found: the English draft puts one sound in three commands ("attack", "back", "move back", "pull back"); it is reworded before the English recording |
| May I download Laya, about 650 MB? | "Download" | Done 2026-09-25: the multilingual checkpoint and its runtime code, pinned and hash-verified (MODELS.md, "Laya"). The code was read before anything runs. Not run: its Python runtime needs an install go |
| — (the top-3 idea) | "So if we say to Whisper, give us top 3 results, we can give that to Laya and rate those as well, if they all correlate, we have a good odds and will interpret the command? is this how it works or are there better pattern?" … "remember in my idea, if the first result is the only correct one, and two and three are just there because we forced them there, that gives us a werid looking signal that is actually perfect choice but saying highly likely wrong" | The decide step reads **numbers, never agreement**: how far the best guess is ahead of the runner-up, and how the best fits the sound against whatever Whisper writes freely ("anything else"). Forced alternatives mislead both ways: a clear first guess looks disputed when the others are fillers (the owner's point), and a wrong one looks sure when it only had to beat other forced options (guided mode, 2026-09-25: "Helbred meg." at a mean token p of 0.77–0.89 on a "til angrep" take — the list's only phrase starting "he"; small wrote "Helt til angrep." freely). Measured the same day: "2 of 3 model sizes agree" at 0.5 gave exactly what small alone gives at 0.6 (11/0/4). Proposed pattern for S10: score every command phrase against the sound, the free transcript as "none", then the capped context multiplier |
| May I install the Python environment Laya needs (about 165 MB, processor only)? | "Yes" | Done 2026-09-25: `E:\dictaphone\venv-laya` (Python 3.12.2; torch 2.14.0+cpu, transformers 5.17.0 and their dependencies from PyPI; 813 MB on disk). The system Python is untouched. The first test is in MODELS.md, "Laya" |
| May the game state ever overrule a clearly heard command? (recommended: no) | "If the units are panicking and in disarray i guess that would be such a case but that is probably at a different level than what you where thinking about" | Read as two levels, kept apart. **The voice level** passes a clearly heard order on as heard: the game state never changes what was heard, and the decide step's context multiplier stays capped. **The obedience level** is the game's morale and rout layer (SS3 ADR-102, `crates/ai/src/morale.rs`): it decides whether panicking units carry the order out. That is canon C1 (a faster way to give an order, never a faster way to obey one) and C2 (the player sees "received" at once), so the player can tell a misheard order from a disobeyed one |
| What should retreat be called? It needs a phrase that's clearly heard and doesn't mean "back" when cut short. | "Lets say that retreat is wrong, it is supposed to be pull back orderly, not flee. Then we translate it to norwegian "trekk" which is not similar to anything. Fram/angrip - Attack · Opp/up · Ned/down · Venstre/left · Høyre/Right · Høyre side/right flank(so from the warband's orientation) · Venstre side/left flank · Samlet/Close formation · Spredd/Loose formation · Lets use the norwegian commands and translations/game commands above. I think we will also add one twist: Attack left flank / defend left flank and same for right flank as well · This way we get to test actual order, a quite different sound in the words and we then can reuse orders, like in real life." | Done 2026-09-25: `commands.toml` is the owner's list — 14 commands (attack, pull-back, up, down, left, right, the two flanks, close and loose formation, and attack/defend × left/right flank) plus 8 must-not-fire lines (drafts he rewrites as he records); the scripts are 69 lines (no) and 66 (en). The first takes moved to `benchmark/commands-no-v1`, scored against the first list (`4ae06b2`). A text check (no model): no two phrases are close in spelling; the composed orders each hang on one word; losing the start or the end of an order leaves another command ("angrip høyre side" → "høyre side" or "angrip"); and 3 of the 8 must-not-fire drafts fire even heard perfectly, because the matcher finds a one-word command inside ordinary talk |
| Was recording in Nynorsk (NN) on purpose? | "Yes my dialect is most similar to nynorsk so i assumed that would improve the result. We can run a check and compare some other time but not now, it would be interesting to know, might be no result unless i speak less clear." | NN stays the recording language. The NO-against-NN comparison is deferred (not now). The bench keeps writing Bokmål; NN writes "høgre", "samla", "spreidd", which the list will need when the comparison runs |
| — (a training scenario; checking words in advance) | "Thats perfect, we now have our little training scenario for me to train my first model as a true expert on the game(game owner and product owner role) as well as native norwegian so i know what is appropriate/realistic norwegian and not" … "Is there a way for us to see if a word is too similar in advance? Using the model? If we will have many languages this would be a very helpful feature. Can the model also explain the answer? If something is unclear it can ask the user if they meant that word/meaning" | Proposed, not built: a **command-list check** per language in three layers — spelling (instant; run ad hoc on 2026-09-25), sound (Whisper on the recordings, or on a synthetic voice before anyone records; this PC has no Norwegian voice) and meaning (Laya found "Tilbake." = back). The explanation is the numbers (each command's probability), turned into the player's question when a call is unclear; every answered question is a labelled example. The owner trains Laya as the expert: his recordings and labels, his game situations, a held-out take per phrase for the before/after, Laya's fine-tuning recipe (to fetch and read first) on the card (his go) |
| (reported) "trekk tilbake" came out as "Tilbake." five times | "This is fine, the actual message is received and can be translated into a command." | A clipped order that keeps its meaning counts as received. Mapping it to its command is the decide step's job (what the trained model learns), not a reason to change the words |
| (proposed) the list will need the Nynorsk spellings "høgre", "samla", "spreidd" | "Lets merge nynorsk and bokmål words into one, my dialect is a mix of both and i never say things like "høgre", "samla" and "spreidd" but i do say "eg" and "kor e de?"" | One Norwegian list in the owner's own mix; no Bokmål/Nynorsk split and no Nynorsk-only spellings. The must-not-fire lines say "eg", and "kor e de?" is one of them |
| — | "Show me the list we have now, i only want to work with the commands i wrote, none of the other, but keep them as a list of counter checks, like words that sounds similar but they are never the words used. Like "høyre", right, and "høyere" higher up in the air, not even a concept in our game." | The commands are only his 14. A new `[counterchecks]` table holds words that are never orders: his "høyere", four sound-alike drafts (trykk, sprett, oppe, nede) and the 28 retired words of the first draft. A line that must not fire is said once, a command three times: 87 lines (no), 79 (en). Heard perfectly, today's matcher fires on 14 of the 33 counter-checks ("høyere" → right 0.91, "trykk" → pull-back 0.80) and on 3 of the 9 talk lines: the fuzzy match that catches mishearings also takes sound-alikes. The commands profile now runs without the English check (it flagged 8 of 15 command takes) |
| — (after session 2) | "so currently clarity issues in recordings are managed by the dictaphone. But the game already has a lot of information. If i say "trekk" 5 times in a row while my army is dying, the game kinda knows what i want to do" | The decide step lives in the game and weighs two things the speech side cannot see: **repetition** (the player's own evidence) and the **game state** (the game's guess, capped, never overruling a clear order). The speech side reports every attempt as it happens (text, each command's probability, the time). Measured on session 2 (no VAD, a command fires when two of three attempts agree): small 40 of 45 single attempts → 15 of 15 phrases right, none wrong; but tiny and base repeat their systematic mishearings ("høyre side" → right, three of three), so repetition confirms a wrong command as surely as a right one — systematic errors are fixed at the source (the word, the model, the matcher, training). Canon C2/C3 already expect repeats: the player repeats until "received" shows, and a repeat never stacks. New measure: attempts until the right order fires |

**The card-rental rule (owner, 2026-09-25, given in the llm-bootstrap session), verbatim:** "No, the
card is 'rented' exclusively, only one app may use it at a time for our scope now. I can imagine
later a mix but that will be a separate mode for it to run in, normal mode is all or nothing is
allocated to an app for simplicity and stability." It re-frames SI-4: the dictaphone's residents are
allowed because they live inside the dictaphone's own rental, not because the card has room beside
another application. Until S9, the guard checks only free VRAM, so with another application's
*small* model on the card the dictaphone loads beside it. The ask-first rule keeps the agent off the
card, but not the owner: `run.ps1` defaults to the cuBLAS engine with residents, so the owner meets
this gap whenever another application's small model is on the card.

## 11. Launch audit (2026-09-23, before any slice) and agent ledger

Every assertion the slices lean on, re-measured on the tree and the shipped binaries first:

| Plan assertion | Measured | Outcome |
|---|---|---|
| Suite baseline 43 + 1 ignored | `cargo test` → 43 passed, 1 ignored | holds |
| whisper-server accepts the hardening flags | v1.9.1 source (`examples/server/server.cpp` at tag `v1.9.1`): EVERY hardening parameter is also a per-request form field (`language`, `prompt`, `beam_size`, `best_of`, `entropy_thold`, `logprob_thold`, `no_speech_thold`, `temperature`, `temperature_inc`, `max_context`, `suppress_nst`, `vad` …), and each request starts from the server defaults (`params = default_params`) | holds, and better: one hardening list can drive both CLI arguments and request fields |
| Readiness via `GET /health` | exists; 200 `{"status":"ok"}` when ready, 503 while loading; the port is bound only after the model loads | holds |
| verbose_json word probabilities | `words[]` entries are TOKENS (merged only across a split UTF-8 sequence) and `probability` = token `p`, the same calibration as the CLI's token `p`; `no_speech_prob` is the model's own; `avg_logprob` per segment | holds — confidence stays comparable across both paths |
| *(not in the plan)* segmentation | the server forces `max_len = 60` characters when `max_len` is 0; the CLI does not | stale-but-survives: requests send `split_on_word=true` and keep the 60-character segments (finer playback and confidence) |
| *(not in the plan)* language probabilities | computed only when `no_language_probabilities` is false, for one extra encoder pass | S5 asks for them; nothing else does |
| *(not in the plan)* server defaults differ from the CLI | server: `beam_size -1` (greedy), `best_of 2`, `suppress_nst false`, `max_context -1` with `no_context true` | every request sends the CLI's values explicitly |
| NB-Whisper large is large-v3-based | card text "Trained from model: openai/whisper-large-v3", card metadata `openai/whisper-large`; the GGML file is exactly as large as `ggml-large-v3.bin` (3 095 033 483 bytes), which fits the large-v3 shape (128 mel bins, 51 866-token vocab) | holds on size; `n_mels` confirmed at first load |
| NB models run in whisper.cpp 1.9.1 | both load and transcribe on the CPU-only engine (`bin\whisper-cpu`, 6 threads, jfk.wav): medium 11 s wall, large 20–22 s. GGML headers: NB large = vocab 51 866, 128 mel bins, 32/32 layers (the large-v3 shape, confirming "trained from large-v3"); NB medium = vocab 51 865, 80 mel bins, 24/24 layers | holds |
| *(not in the plan)* NB-Whisper writes what was said | on jfk.wav (English) large-v3 is verbatim ("my fellow Americans, ask not what your country…"); NB medium wrote "fellow Americans. Don't ask what your country…", NB large "my dear Americans, do not ask what your country…". With `-l no` both NB models turned the English into fluent Norwegian ("Og så, mine kjære amerikanere, spør ikke hva landet deres…") | FALSE for English: NB-Whisper paraphrases (subtitle-trained). Consequences: English stays on large-v3 (the "one bilingual model" option of SI-4 is off); **SI-6 reopened** — how much the standard NB model condenses *Norwegian* is exactly what the owner's corpus measures, and `NbAiLab/nb-whisper-large-verbatim` is the comparison candidate (not downloaded, needs the owner's go); **S5 is load-bearing** — a wrong toggle gives a fluent, plausible, wrong transcript, not garbage |
| *(S0, first run of the harness)* the three models on the fixtures, CPU-only engine, 6 threads | **English** (`--lang en`, jfk + silence): large-v3 WER 0.0 %, NB large 13.6 %, NB medium 13.6 % (both paraphrase: "my dear Americans, do not ask…" / "fellow Americans. Don't ask…"); no dropped negation once rephrasings count as negations; silence clip empty for all three. **Norwegian mode on English audio** (`--lang no`): large-v3 still wrote the English verbatim; both NB models translated it into fluent Norwegian (WER 90.9 % against the English reference); silence clip empty for all three (VAD on) | the harness works end to end; the Norwegian verdict needs the owner's own corpus (`fixtures/bench-prompts-no.txt`) |
| *(S0)* model load time from D: | cold first runs 197 s (NB large) and 349 s (NB medium) vs 20 s for large-v3 from the C: NVMe; warm (RAM-cached) 25 s / 12 s — see REGISTER row 16 | argues for residents (load once) or moving the NB files to an SSD — owner's call |
| Silence proxy is fit for purpose | 14 of 15 real-speech segments flagged as non-speech on the laptop mic | FALSE → SI-9 |
| Bench scores fairly across models | number words never count as numbers; "fifteen" vs "15" is a WER error | FALSE → SI-10 |

Agent decisions (deep-tech, ledgered, reversible):

- **L1 — slice order.** S4 splits in two. **S4a** is a pure move into a Cargo workspace — a
  `crates/dictaphone-core` library with no web-server dependency (a compile-enforced boundary, in
  the spirit of the owner's thin-View ruling) plus the app crate — done **first**, so every new slice
  lands in the right crate. **S4b** (facade + example) comes **last**, once the API is bilingual and
  resident-aware. Order: S4a → S1 → S1b (SI-9) → S0 → S3 → S2 + compare → S5 → S4b.
- **L2 — runtime-free core.** The job runner becomes one worker thread fed by a channel (the single
  worker IS the one-job-at-a-time guarantee), so the core needs no tokio runtime and embeds in a
  game loop, a sync CLI or an async app without the nested-runtime panic class. The HTTP app stays
  async and calls the core from blocking tasks.
- **L3 — one hardening list.** A single `DecodeParams` renders both the CLI arguments and the
  server's form fields, and is exactly what `EngineInfo.flags` records — which also closes PLAN §18
  row 9 (`describe()` can no longer drift from the real run).
- **L4 — CPU-only engine.** `tools/make-cpu-engine.ps1` derives `bin\whisper-cpu` (no CUDA backend)
  from the cuBLAS bundle; measured: only `loaded CPU backend … ggml-cpu-cascadelake.dll`, no CUDA
  initialisation. `run.ps1 -Cpu` selects it when the card is busy. *(Amended 2026-09-24: a
  `DICTAPHONE_DEVICE=cpu` variable was named here but never built — `-Cpu` points both binaries at
  `bin\whisper-cpu`, which is all the switch needs.)*
- **L5 — model identity.** `EngineInfo` gains `model_id`; the model fingerprint reads `sha256` from
  the `.provenance.json` sidecar when present (else `size:`).
- **L6 — Bergen line.** `fixtures/bench-prompts-no.txt` gains dual references (`Bokmål || Nynorsk`),
  a `<silence>` clip (the Nicolai Winther hallucination is exactly a silence failure) and one Bergen
  place-name line.

## 12. Build log — what landed, and what proved it

Commits are on `main` (`git log`); the suite counts are re-run at each commit, never carried over.

| Slice | Commit | What landed |
|---|---|---|
| S4a | `c85f6c9` | the workspace split: `crates/dictaphone-core` (no web-server dependency) + the app crate |
| S1 | `e6169bd` | per-recording language EN / NO / NN and one `LanguagePack` per language |
| S1b | `234dd9b` | silence judged against the recording's own speech level (SI-9, REGISTER 7) |
| P1 | `23cd8a5` | the memory learns once per recording and is never silently emptied (REGISTER 1, 2) |
| S0 + S2 | `8264b1d` | the fair bake-off bench; a model per language; read-only compare |
| — | `66ac404` | the suite never writes the owner's clipboard (REGISTER 18) |
| S3 + S5 | `4187e74` | resident servers; the wrong-language check, judged by the model serving English (S5b) |
| S4b oracle | `e64d31d` | the HTTP contract pinned: one scripted session, every response, byte-compared |
| S4b L2 | `8a2e051` | a runtime-free job runner: one worker thread, no tokio in the core |
| — | `5dd4fea` | `run.ps1` and the preview launch the app again (a second binary since S3; REGISTER 25) |
| S4b | `1109b25` | the `Dictaphone` facade; HTTP handlers become adapters; `examples/dictate.rs` |
| S4b | after `1109b25` | approve only a transcribed recording (REGISTER 4) |

### S3 live verification (2026-09-24, CPU-only engine, through the running app, throw-away data)

The unit and fake-server rows prove the state machine; this run proves it against the real
`whisper-server` 1.9.1 and the real model files (`scratchpad` script, CPU engine, 6 threads):

- **Loads.** large-v3 from the C: NVMe: READY in 3 787 ms. nb-large cold from D: **864 582 ms
  (14.4 min)** — about 5.9 MB/s, then about 1 MB/s for the last 300 MB while RAM was short
  (REGISTER 16, 22). nb-medium, started on demand by compare: 393 348 ms from D:.
- **Routing.** A NO import of jfk.wav was served by nb-large (32 255 ms of server time for 11 s of
  audio, including the language-probability pass). Compare ran large-v3 (31 407 ms — it wrote the
  English verbatim though asked for Norwegian, as in S0) and nb-medium (18 118 ms once loaded).
- **Unload** from the API stopped nb-medium; its status said why.
- **Dies with the app.** The app was killed with TerminateProcess (no shutdown code ran): both
  remaining `whisper-server` children died with it. The job object works on the real server, not
  only on the fake.
- **Found by the run, not by the rows:** REGISTER 19 (every resident transcript stamped
  `unknown-server` — fixed with this slice), 20 (NB-Whisper's own language identification cannot
  recognise English — S5b), 21 (`transcribe_ms` includes the load wait), 22 (RAM pressure pages a
  CPU resident out), 23 (no progress shown while a model loads).
- **Owed, needs the owner's GPU go:** warm latency on the RTX 3090 through the app, VRAM used per
  model against the guard's estimate (weights × 1.1 + 700 MB), two residents side by side.

### S5 — AMENDED 2026-09-24 (S5b): the premise is overtaken, the rule survives

S5 said: *"the resident reports what it heard"*, and flagged a recording when that language was not
the recording's. **Measured:** it holds for large-v3 and is false for NB-Whisper. On jfk.wav
(English speech), large-v3 answers `en` 0.980. NB-Whisper large answers `no` 0.919, `nn` 0.079 and
`en` **0.002**. It was fine-tuned on Norwegian only and cannot recognise English. So the case S5
exists for, English spoken under the NO toggle, was never flagged: NB wrote a fluent translation and
its own ear agreed.

**The rule survives:** forgetting the toggle is caught. **What changed:** the model that serves
English judges the language of every recording.

- **An English recording** is judged by its own transcriber, which asks for the language table in
  the same request.
- **A Norwegian recording** gets a detect-only request to that model (`detect_language=true`). The
  request is sent only if the model is already loaded; a check never loads a model.
- **NB models are never asked for the table.**

The evidence is kept in RAW with the judge's id, and the flag's note names it.

**What each choice costs,** measured on the CPU engine (large-v3, jfk.wav, 6 threads). One encoder
pass costs about 13 s:

| Request | Time |
|---|---|
| Transcription without the language table | 15.6 s |
| Transcription with the language table | 28.7 s |
| Detect-only, with the table | 26.3 s |
| Detect-only, without the table | 12.9 s |

The table is a second encoder pass. Without it, only the top language comes back, with no
probability.

The check keeps the table: the flag's rule adds up the Scandinavian family's probabilities, and the
top language alone would flag an uncertain mixed recording. The pass that NB no longer runs pays
for about half the check. On the GPU an encoder pass takes a fraction of a second; measuring it
needs the owner's go.

### Adversarial review (2026-09-24, after S4b)

Eight agents, read-only on the repo and off the GPU: four reviewers (resident engine; job runner,
facade and HTTP; language semantics; tests, docs and the page), each followed by a skeptic told to
refute every finding. Most findings were reproduced live, on scratch copies with fake servers.

| Dimension | Confirmed | Plausible | Refuted |
|---|---|---|---|
| Resident engine | 6 | 1 | 0 |
| Runner, facade, HTTP | 7 | 3 | 0 |
| Language semantics | 6 | 2 | 0 |
| Tests, docs, page | 9 | 0 | 0 |

What was wrong, and what changed (every fix has a row, and every row a mutant that fails it):

- **The page** lost unsaved edits while a comparison ran (it redrew the review every 1.5 s),
  ignored the server's default language, averaged confidence two different ways, and saved a
  pending edit into whichever recording was open when the timer fired. Now only the Models tab
  refreshes during a comparison, unsaved editor text and the chosen "Send from" survive a redraw,
  pending edits are saved to their own recording before switching or re-transcribing.
- **Resident servers**: the idle reaper killed servers in the middle of long requests; two starts
  at once both passed the GPU guard; a model could not be unloaded while it loaded; a dead server
  showed as ready; the per-run CLI was not bound to the app's lifetime; nvidia-smi had no timeout.
  Now requests hold a lease, starts reserve their estimate in a shared budget, the load has a pid
  and can be cancelled (a request waiting on it fails with the reason instead of restarting it),
  the status notices a death, and the CLI dies with the app.
- **The language check** went silent once the English model was idle-stopped. Now the judge is
  loaded for the check when needed, and a check that still cannot run puts **language not
  checked** on the recording. The whole probability table is kept, so a language family adds up.
- **The runner and facade**: an autosave racing a re-transcribe could undo it, carry the old
  Verbatim into the new transcript or orphan a learned correction; a comparison of a deleted
  recording re-created its folder; a dictation waited behind every queued comparison (an L2
  regression); a repeated model id, `Duration::MAX` and a cancel during start misbehaved; a failed
  archive withdrew the memory first and answered 409. Now one edit lock serialises every change to a
  finished recording, edits need a transcribed recording, deletes drop queued comparisons,
  transcriptions go before comparisons, and a failed archive puts everything back and answers 500.
- **Silence (S1b)**: a short sentence in a long take was "near-silent" and never transcribed, and in
  sparse takes the pauses scored as speech. Now near-silence counts audible frames, and the speech
  level of a sparse take is taken over the frames above its noise floor; dense takes keep the S1b
  calibration exactly.
- **Language and memory**: compound numbers (tjuefem, twenty-five) were never flagged; corrections
  learned next to punctuation could not be applied; the bench scored "én" against "en" and the range
  "mellom fem og tjue" wrongly.
- **Tests**: two rows could not fail (the failed-start retry, the Engines panel's JSON); both were
  rewritten and now fail their mutants.

Registered, not fixed: REGISTER 23 (load progress in MB), 26 (a take lost when its WAV cannot be
written), 27 (clock times in the bench).

### GPU measurement (2026-09-25, the owner's go)

The first measurement on the card since the ask-first rule; MODELS.md "Measured on the GPU" has the
table. What it changed:

- **The estimate.** `w + w/10 + 700` was 290 MiB short of a large model's working footprint. It is now
  `w + w/4 + 600`, pinned by `the_estimate_covers_the_footprints_measured_on_the_card`, and three
  formula mutants turn that row red. The two resident rows that quoted the old constant for an empty
  fake model now say ≈600.
- **The READY line** undercounts a working model by 350–550 MiB (REGISTER 29).
- **The spec's premises**, proven on the real card: whisper-server takes `--request-path /load-<id>`,
  and llm-bootstrap's own `end_on_proof` ends it on that proof and leaves it alone on a wrong one.
- **The app's own GPU path works:** guard, spawn, job object, READY and served.
