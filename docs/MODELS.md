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
  (measured 2026-09-23, before the ask-first GPU rule). Not re-measured through the app since.
- **VRAM per resident:** not measured yet. The guard's estimate is weights × 1.1 + 700 MiB — 3 946 MiB
  for each large model, 2 308 MiB for nb-medium; the READY line logs the real figure. Owed at the next
  GPU go; the totals, and how the card is rented, are in [SPEC-CARD-RENTAL.md](SPEC-CARD-RENTAL.md) §2.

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
