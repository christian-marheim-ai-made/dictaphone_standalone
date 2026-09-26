# Models and engines

Everything the dictaphone runs, where it lives, where it came from, and what was measured about it.
None of these files are in git (`models/`, `bin/`, `E:\dictaphone\models` are outside it); the
laptop-era set travels in the DVC archive `L:\DVC\dictaphone.zip`. Each model downloaded since
2026-09-23 has a co-located `<file>.provenance.json` sidecar (source, revision, sha256, licence,
authorization; a moved model's sidecar also records the move) — the engine reads its verified sha256
and stamps it on every transcript.

## Models

| id | file | where | size | sha256 | source | licence | serves |
|---|---|---|---|---|---|---|---|
| `large-v3` | `ggml-large-v3.bin` | `models\` (C: NVMe SSD) | 3 095 033 483 B | — (no sidecar; `size:` fingerprint) | `ggerganov/whisper.cpp` on Hugging Face | MIT (OpenAI Whisper weights) | **EN** |
| `nb-large` | `nb-whisper-large.bin` (renamed from `ggml-model.bin`) | `E:\dictaphone\models\` (SSD; moved off the D: HDD 2026-09-25) | 3 095 033 483 B | `0f2f66f2…4ba33e76` | `NbAiLab/nb-whisper-large` @ `8c6249fdeeb4dcd05e5735a4c39640607eb6e4ac` | Apache-2.0 | **NO**, **NN** |
| `nb-medium` | `nb-whisper-medium.bin` (renamed from `ggml-model.bin`) | `E:\dictaphone\models\` (SSD; moved off the D: HDD 2026-09-25) | 1 533 763 076 B | `f7314140…4f48a73d` | `NbAiLab/nb-whisper-medium` @ `0ed074d5985bd56ca4140159a9dbffbc3fb5117e` | Apache-2.0 | compare only |
| `nb-large-verbatim` | `nb-whisper-large-verbatim.bin` (renamed from `ggml-model.bin`) | `E:\dictaphone\models\` (SSD; downloaded 2026-09-25) | 3 095 033 483 B | `0227866e…ab4ffc7d` | `NbAiLab/nb-whisper-large-verbatim` @ `9e28cb1f991aa065040a25017c37ba25be47746a` | Apache-2.0 | compare only (SI-6) |
| VAD | `ggml-silero-v5.1.2.bin` | `models\` | ~885 kB | — | `ggml-org/whisper-vad` | MIT | all runs |

Which model serves which language is configuration (`DICTAPHONE_MODEL_EN/_NO/_NN`, set by
`run.ps1`), not code; `nb-medium` and `nb-large-verbatim` are resident only when compared (Compare
runs every model except the one that wrote the transcript).

### Measured (2026-09-23/24, this machine)

- **Architecture** (GGML headers): `nb-large` has exactly the large-v3 shape — vocab 51 866, 128 mel
  bins, 32/32 layers — confirming "trained from openai/whisper-large-v3". `nb-medium` is the
  whisper-medium shape (vocab 51 865, 80 mel bins, 24/24 layers). Both load and run in whisper.cpp
  1.9.1 unchanged.
- **English behaviour** (jfk.wav): large-v3 is verbatim; both NB models **paraphrase** ("my dear
  Americans, do not ask…", "fellow Americans. Don't ask…") → WER 13.6 %. NB-Whisper is trained on
  broadcast subtitles; that is why English stays on large-v3. How much it condenses **Norwegian** is
  what the owner's own corpus has to show (`fixtures/bench-prompts-no.txt`).
- **Wrong toggle**: told to write Norwegian, English speech comes back from the NB models as fluent
  Norwegian (a translation, not a transcript); large-v3 keeps writing English. The model serving
  English reports which language it heard, and that drives the wrong-language flag — the NB models
  cannot tell (below).
- **Silence** (silence.wav with VAD): empty for all three models in both languages — no "Teksting av
  Nicolai Winther".
- **Load time** (resident, CPU engine, through the app, 2026-09-24): large-v3 from the C: NVMe —
  **3 787 ms**. `nb-large` cold from the D: HDD — **864 582 ms (14.4 min)**: read at ~5.9 MB/s, then
  ~1 MB/s for the last 300 MB while RAM was short; `nb-medium` — 393 348 ms. (D: was 192 % busy,
  queue 4; nb-whisper-large.bin is in 917 fragments, nb-whisper-medium.bin in 77.) Once in the
  Windows file cache (32 GB RAM) the same models load in seconds. → Moved to the E: SSD on
  2026-09-25 (the owner's "Yes"; below).
- **Language identification** (jfk.wav, English speech): large-v3 answers `en` 0.980. NB-Whisper
  large answers `no` 0.919, `nn` 0.079, `en` **0.002** — fine-tuned on Norwegian only, it cannot
  recognise English. So the wrong-language check asks the model serving English (S5b), never an NB
  model (REGISTER row 20).
- **What a request costs on the CPU engine** (large-v3, jfk.wav, 6 threads): one encoder pass is
  about 13 s. Transcription 15.6 s without the language-probability table, 28.7 s with it (the table
  is a second encoder pass); a detect-only request 26.3 s with the table, 12.9 s without (then only
  the top language comes back, no probabilities). nb-large: 32.3 s with the table; nb-medium: 18.1 s.
- **Warm recognition on the GPU** (whisper-server, jfk.wav, 11 s of speech): 0.74 s on the RTX 3090
  (measured 2026-09-23, before the ask-first GPU rule); 0.65 s on 2026-09-25 with the app's own decode
  fields and the language table — the GPU section below.

### Measured (2026-09-25): the move to E:, and the literal model

- **The move.** Each model was copied to `E:\dictaphone\models`, flushed, re-read, and its sha256
  compared with the D: sidecar's verified hash (both PASS); only then did the D: originals go to the
  Recycle Bin (recoverable, not deleted). The copy read the same files off D: at **61.8 MB/s**
  (nb-large, 917 fragments) and **54.0 MB/s** (nb-medium) — 10–20× the rates the loads saw (2.8–5.9
  MB/s). So D:'s sequential speed was not what made those loads take up to 14.4 minutes; what did stays
  unestablished (REGISTER 16).
- **Disk reads past the cache** (llm-bootstrap's `runner/diskread.py`: `FILE_FLAG_NO_BUFFERING`, 256
  MiB from a third of the way in): E: nb-large **331.5 MB/s**, nb-medium 347.9 MB/s,
  nb-large-verbatim 198.8 MB/s (read minutes after it was written); C: large-v3 2 111 MB/s. A cold
  nb-large from E: is about 9 s of disk at its measured rate (≈ 16 s at the just-written verbatim
  file's).
- **nb-large-verbatim** (CPU-only engine — its log says "no GPU found" — jfk.wav, `-l no`, 6
  threads): loads in whisper.cpp 1.9.1 unchanged, with the large-v3 shape (32 text layers, 128 mel
  bins, F16, 3 094.36 MB); **load 17 329 ms** from E: (its first read after the download), total
  34.5 s. It writes **lower-case without punctuation** ("og så mine kjære amerikanere spør ikke hva
  ditt land kan gjøre for deg spør hva du kan gjøre for ditt land") and, like the other NB models,
  turns English speech into Norwegian when told NO. How literal it is on *Norwegian* speech is what
  the owner's corpus measures (SI-6).

### Measured on the GPU (2026-09-25; RTX 3090, whisper.cpp 1.9.1 cuBLAS, flash attention on)

The owner's go: *"see if the GPU is empty now, then you can run your model tests if you want to"*.
The card held no model — only the desktop, at 4 334 MiB and 38 % busy (video playing). The run held
llm-bootstrap's machine lock throughout and left the card at its baseline. Each whisper-server was
started as the app starts it, and every request carried the app's own decode fields (beam 5, best-of
5, VAD). Script and raw numbers: the session scratchpad (`gpu_measure.py`, `gpu_run/results.json`).

| model | from | load | VRAM at READY | VRAM after serving | whisper.cpp's own buffers |
|---|---|---|---|---|---|
| large-v3 | C: NVMe | 4.3 s | 3 692 MiB | **4 234 MiB** | weights 3 094 MB; KV 84 + 252 + 8 MB; compute 202 MB |
| nb-large | E: SSD | 12.1 s | 3 691 | **4 233** | the same shape |
| nb-large-verbatim | E: SSD | 21.1 s | 3 691 | **4 240** | the same shape |
| nb-medium | E: SSD | 5.8 s | 2 054 | **2 400** | weights 1 533 MB; KV 50 + 151 + 6 MB; compute 181 MB |
| **large-v3 + nb-large together** | | | | **8 467 MiB (8.3 GiB)** | |

- **The first request adds 350–550 MiB** per model, the same after an 11 s clip as after a 71 s one. So
  the READY line, which measures before any request, undercounts a working model (REGISTER 29). Each
  process also carries ≈ 220–230 MiB of CUDA context on top of whisper.cpp's own buffers.
- **The guard's estimate is calibrated on these numbers:** `w + w/4 + 600` MiB, which gives 4 288 for a
  large model and 2 427 for medium. The first estimate, `w + w/10 + 700`, was 290 MiB short for a
  large model. A row pins the measured figures, and three mutants of the formula turn it red.
- **Latency, warm, for 11 s of speech (jfk.wav):**
  - large-v3, English with its language table: **0.65 s** (the first request after a load: 1.09 s);
  - a detect-only language check: **0.20 s**;
  - nb-large, Norwegian: **0.84 s** (first: 1.06 s);
  - nb-medium: 0.57 s;
  - a 71 s clip on large-v3: 3.3 s.

  nb-large-verbatim took 2.4 s, but that was English speech forced to Norwegian (the wrong-language
  case), so it is not its real speed.
- **Load times** depend on what the file cache held: large-v3 4.3 s from C:, nb-large 12.1 s and the
  verbatim model 21.1 s from E:. Either large model loaded again a minute or so later in 4.5 s.
- **Through the app** (`dictaphone transcribe`, the GPU engine with residents):
  - large-v3 was READY in 4 538 ms, logged `vram_used_mb=3705`, and served in 785 ms;
  - nb-large was READY in 4 519 ms, logged 3 682, and served in 1 230 ms (its first request, with the
    app's prompt).

  So the guard, the spawn, the job object and the READY line all work on the real card.
- **The proof carrier works on the real server.** Started with `--request-path /load-<id>`,
  whisper-server answered `/load-<id>/health` with 200 and a bare `/health` with 404. llm-bootstrap's
  own `end_on_proof` left it alone on a wrong proof, and ended it on the right one in 476 ms, with the
  card back at its baseline (SPEC-CARD-RENTAL I-2, row 8b).
- **The desktop's share varies.** Today it was 4 334 MiB (Chrome, two VLC players, Discord, Spotify,
  Steam and more), against ≈ 650–820 MiB measured earlier in the week. That is why the guard reads free
  VRAM rather than trusting a budget.
- **The CPU engine against the GPU**, with the same server version, arguments and decode fields (the
  CPU half ran afterwards, off the card; `cpu_compare.py`, `cpu_run/`):

  | clip | GPU (warm) | CPU | ratio | same text? |
  |---|---|---|---|---|
  | jfk.wav, English, large-v3 | 0.65 s | 22.0 s | 34× | **yes** |
  | jfk.wav, Norwegian, nb-large | 0.84 s | 14.9 s | 18× | **yes** |
  | the 71 s think-aloud clip, English, large-v3 | 3.3 s | 53.0 s | 16× | **no** |

  The language probabilities matched to three decimals, and so did clean speech. Hesitant speech did
  not: in the think-aloud clip the CPU wrote a filler the GPU left out ("…and not **uh** try to be
  greedy").

  The two engines' arithmetic is not bit-identical, so near-ties resolve differently, and fillers are
  such ties. So a CPU run stands in for a GPU run on "does it work", not on exact output. The texts
  were compared over the first 160 characters, all that `results.json` kept of the GPU side.

## The command ladder (downloaded 2026-09-25)

For voice commands in the game: one small model per player's language, measured by
`tools/command_bench.py` against `fixtures/commands/commands.toml`. The owner said *"Go for plan and
download"*. Every file is in `E:\dictaphone\models\`, pinned to the revision below, sha256-verified
against the upstream LFS hash, and has a provenance sidecar. The licences were read from each repo's
model card.

| file | size | sha256 | source | licence |
|---|---|---|---|---|
| `nb-whisper-tiny.bin` | 77 691 730 B | `2f9dd799…ecda535f` | `NbAiLab/nb-whisper-tiny` @ `8b38492d0e41` | Apache-2.0 |
| `nb-whisper-base.bin` | 147 951 482 B | `05fc04a7…ca5c4b97` | `NbAiLab/nb-whisper-base` @ `2ab372b6baa1` | Apache-2.0 |
| `nb-whisper-small.bin` | 487 601 984 B | `a0fc1555…39db48ab` | `NbAiLab/nb-whisper-small` @ `e9bb5cb83cb7` | Apache-2.0 |
| `ggml-tiny.en.bin` | 77 704 715 B | `921e4cf8…89920b1f` | `ggerganov/whisper.cpp` @ `5359861c739e` | MIT |
| `ggml-base.en.bin` | 147 964 211 B | `a03779c8…36c6d002` | `ggerganov/whisper.cpp` @ `5359861c739e` | MIT |
| `ggml-small.en.bin` | 487 614 201 B | `c6138d6d…f9c41e5d` | `ggerganov/whisper.cpp` @ `5359861c739e` | MIT |

Two more Norwegian sizes exist upstream: medium and large, both already here.

- **Also found:** NbAiLab has Sámi models (Lule and Northern Sámi).
- **Sweden:** the Swedish National Library publishes the same ladder (KB-Whisper, tiny to large).
- **Guided mode is already in our engine:** the whisper.cpp bundle has `whisper-command.exe`
  (`--commands`) and `--grammar` (GBNF) in `whisper-cli`. Its Parakeet engine is there too
  (`parakeet-cli.exe`).

### Measured on the owner's first takes (2026-09-25)

Fifteen takes recorded in the web page's script panel: "angrip", "til angrep", "trekk tilbake",
"retrett" and "hold stillingen", three each (attack, retreat, hold); no must-not-fire lines yet.
`command_bench.py run --lang no --modes free`, 4 threads, the model resident (`whisper-server`, the
app's decoding values: beam 5, VAD). "Right / wrong / nothing" at confidence 0.6. The card run
(RTX 3090, cuBLAS) had the owner's go; an SS3 test build was compiling on the processor during it.

| model | processor median | card median · p90 | card VRAM (after serving) | right / wrong / nothing (processor · card) |
|---|---|---|---|---|
| nb-whisper-tiny | 424 ms | 54 · 90 ms | +504 MiB | 8/1/6 · 7/1/7 |
| nb-whisper-base | 881 ms | 65 · 82 ms | +614 MiB | 9/2/4 · 9/2/4 |
| nb-whisper-small | 2 913 ms | 84 · 121 ms | +1 080 MiB | 11/0/4 · 11/0/4 |

- **Guided (grammar-forced) mode loses:** 5, 6 and 6 right with 7, 7 and 6 wrong, the wrong picks at
  a mean token p of 0.75–0.93, as sure as the right ones, so no threshold separates them. It also made
  the one mix-up the command list forbids: "trekk tilbake" became "Til angrep." four times (p
  0.86–0.90). Free mode's only attack/retreat mix-up scored 0.444 and would never fire.
- **"retrett" is not heard:** no model wrote it on any of the nine free-mode tries, and nb-large in
  the live app heard nothing on all three. Every wrong fire at 0.6 came from a "retrett" take; on the
  other twelve takes no model fired a wrong command, and small got 11 of 12.
- **Card ≠ processor again:** 5 of 45 takes came back with different words on the card; at 0.6 only
  tiny changed (one right became nothing).
- The takes and results files are in `benchmark/commands-no-v1` (archived when the owner replaced the
  list; scored against the first list, commit `4ae06b2`): `command-bench-no-{cpu-20260925-193823 (free),
  cpu-20260925-194059 (guided), gpu-20260925-203322}.json` (git-ignored, with the takes).

### Measured on the owner's second session (2026-09-26): his own 14 commands

87 takes in `benchmark/commands-no`: his 15 phrases three times each (45), 9 talk lines and 33 counter-checks
once each. Processor, 4 threads, free mode, the model resident, "right / wrong / nothing" at 0.6; three SS3
builds were compiling during both runs. `command-bench-no-cpu-20260926-103605.json` (voice detection as the app
runs it) and `command-bench-no-cpu-novad-20260926-105020.json` (`--vad off`).

| model | commands, VAD as the app | commands, no VAD | talk lines fired (of 9) | counter-checks fired (of 33) |
|---|---|---|---|---|
| nb-whisper-tiny | 32 / 10 / 3 | 34 / 10 / 1 | 2 · 2 | 8 · 10 |
| nb-whisper-base | 35 / 5 / 5 | 31 / 12 / 2 | 2 · 3 | 8 · 14 |
| nb-whisper-small | 36 / 2 / 7 | **40 / 3 / 2** | 3 · 3 | 6 · 11 |

- **The voice detector cut the short words.** With it, small heard "fram", "trekk", "opp", "ned" and "kart" as
  "Hvem?", "Hva er det?", "Hipp, hipp!", "!" or nothing; nb-large in the live app heard nothing on all three
  "trekk" and all three "opp". Without it, every size got angrip, fram, trekk, opp, ned, venstre and høyre right
  on every take (63 of 63). Minimum speech 50 ms instead of 250 changed nothing; padding 300 ms instead of 30
  brought the words back (9 of 10 on the failing takes): the detector trims the word's own edges. The recorder
  is not it: every take has 300–1 590 ms of silence before the word (median 580 ms).
- **What is left is mostly the matcher, not the hearing.** "side" heard as "sier" ("Høyre sier det." → right);
  compounds ("Angrip høyreside." → attack); the noun for the verb ("Angrep venstre side." → left flank); a
  counter-check heard correctly and then matched to a command ("Trykk." → pull back 0.80, "Høyre..." for
  "høyere", "Still opp på linje." → up); and a one-word command inside a talk line ("den står på høyre side").
  Hearing better made the counter-checks fire MORE (small 6 → 11): the matcher is the bottleneck now.
- The ends are tight on a few takes (0–40 ms of silence after "samlet", "gå fram", "hold stillingen").

### Laya, the decision model (downloaded 2026-09-25)

For the command DECIDE step (text + game state -> command, act or ask), not for speech: Laya reads text
or JSON and answers typed questions with probabilities; it never hears audio. The owner said
*"Download"*, then *"Yes"* to its runtime: `E:\dictaphone\venv-laya` (Python 3.12.2, torch 2.14.0+cpu, transformers 5.17.0, 813 MB; the system Python untouched).

| file | bytes | sha256 / git blob | source | licence |
|---|---|---|---|---|
| `laya/multilingual/model.safetensors` | 643 835 514 | `9d628fd9…5aa8f204` | `convaiinnovations/laya` @ `55cf4c4ebb4e` | Apache-2.0 |
| `laya/multilingual/tokenizer/tokenizer.json` | 34 363 188 | `609d8f4c…0aab5b6f` | same | Apache-2.0 |

- All eleven files (the checkpoint, its configs, the runtime code `rl_agent_api.py` / `rl_common.py`,
  the card and its eval) are in `E:\dictaphone\models\laya\`, each verified against the upstream LFS
  sha256 or git blob id; the record is `E:\dictaphone\models\laya.provenance.json`.
- **The runtime code was read before anything runs** (557 lines): it builds the encoder from the local
  `encoder/config.json` and loads the weights from the local safetensors ("offline: architecture only");
  no network calls, no pickle, no `exec`. It needs torch, transformers (ModernBERT support), numpy,
  safetensors and tokenizers. The encoder is `jhu-clsp/mmBERT-base` (multilingual ModernBERT).
- **Besides the answer it returns an `act_probability`** from a separate head trained with a cost for
  acting wrongly (`cost_wrong_act` 3.0) against escalating (`escalate` 0.5): the act-or-ask question.
- Its own card: 322M parameters, ~33 ms per question on a T4; untuned models are over-confident;
  yes/no questions "can follow option labels instead of the state"; weak on 50+ options.

**First look (2026-09-25, zero-shot, processor, 4 threads)** — `laya-first-look-20260925-214416.json` in
`benchmark/commands-no-v1`, against the first command list; the script is `tools/laya_first_look.py`. One choice question: the 15 commands (their Norwegian phrases as the
option text) plus "none"; the state is what Whisper wrote. A command fires at p ≥ 0.6, as for the matcher.

- **Typed phrases:** 17 of the list's own 30 phrases right, 5 wrong, 8 nothing ("trekk tilbake" → hold, 0.38;
  five wrong ones went to come-to-me or hold at 0.64–0.94). Must-not-fire lines: 3 of 5 held back; "hva skjer nå" →
  come-to-me 0.87 and "jeg må ta en pause" → cancel 0.98 fired.
- **What Whisper wrote for the 15 takes** (90 transcripts, both devices, free mode): the matcher 55 right / 6 wrong /
  29 nothing; Laya 34 / 11 / 45. Different failures: Laya reads meaning, the matcher reads letters. Laya held back
  all six of the matcher's wrong fires ("Fortsatt.", "Katt.", "Ja, trakk.") and called nonsense "none" ("Penger.",
  "Unnskyld."), but missed sound-alike spellings the matcher catches ("Langrep." for "til angrep" → none 0.96) and
  guessed meaning into noise ("Lang kjøp." → loot 1.00).
- **"Tilbake." → back, 0.98 (five times):** a real overlap in the command list, not only Laya's mistake. "Tilbake"
  means back; the retreat phrase "trekk tilbake" and the back command ("bakover") share the meaning, and the matcher
  said retreat only because the letters match.
- **Context:** a clear "Angrip!" stayed attack (0.98–0.99) at 5 % health and losing and at full health and winning.
  A clear "Trekk tilbake." was hold (0.29) with no state and retreat (0.76–0.79) with either state: any state text
  changed the answer on a clear phrase.
  The murky "Det er et langt grøt." went to attack (0.56) at 5 % health and to retreat (0.41) when winning — the
  opposite of a sensible prior, possibly following words in the state ("fleeing"). Untrained, the state moves
  the answer but not sensibly.
- **`act_probability` was 1.00 on every non-empty text:** the act-or-ask head says nothing untrained.
- **Speed:** cold load 26.2 s; 187 ms per question median (211 p90). The card was not used.

## Engines

| engine | where | what |
|---|---|---|
| whisper.cpp **1.9.1** cuBLAS bundle | `bin\whisper-cublas\Release\` | `whisper-cli.exe` (one process per run) and `whisper-server.exe` (resident). Uses the GPU with only the NVIDIA driver installed (bundles the CUDA runtime). From `ggml-org/whisper.cpp` releases, `whisper-cublas-12.4.0-bin-x64.zip` (PLAN §13). `whisper-server` has no `--version` ("error: unknown argument"), so a resident's transcripts carry the bundle version read from the `whisper-cli` beside it. |
| CPU-only engine | `bin\whisper-cpu\` | Derived from the bundle by `tools\make-cpu-engine.ps1`: the same binaries without `ggml-cuda.dll` and the CUDA runtime, so it **cannot touch the GPU** (verified: only `loaded CPU backend` in its log). `run.ps1 -Cpu`, the benchmark and every agent verification use it. |

## Getting them on a new machine

1. `dvc pull` the archive (models + bundle), or fetch the bundle and `ggml-large-v3.bin` per PLAN §13.
2. The NB models: `https://huggingface.co/<repo>/resolve/<revision>/ggml-model.bin` for the three
   repos and revisions above, renamed as listed, checked against the sha256 above (the sidecars
   record how).
3. `.\tools\make-cpu-engine.ps1` for the CPU-only engine.

## Candidates not downloaded

- `ggml-model-q5_0.bin` in each NB repo (≈ 1.08 GB listed for large) — would take a large resident
  from ≈ 3.9 GB of VRAM to ≈ 1.8 GB; accuracy on the owner's corpus unmeasured.
- `NbAiLab/nb-whisper-large-distil-turbo-beta` (2025-09) — a faster distilled model; safetensors
  only, so it needs a GGML conversion first.
- `ggml-large-v3-turbo.bin` — faster English; not measured for Norwegian.
