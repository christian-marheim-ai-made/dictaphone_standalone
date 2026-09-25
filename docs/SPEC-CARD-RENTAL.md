# Spec — the dictaphone as a card renter: what it needs from the llm-bootstrap coordinator

**Status:** proposal, 2026-09-25. Written for the owner and for whoever builds the coordinator's next
feature, a turn that names several processes. It was read against `C:\Code\llm-bootstrap` at
`d36dea2` (GUIDE rules 6–11 and its test rules; the coordinator's routes, shapes and `ids.py`;
`coordinator.py`, `machine.py`, `holder.py`; `runner/cardlock.py`, `runner/diskread.py`,
`runner/llamacpp.py`) and against this repo at the commit that adds this file (its parent is
`bbc63b4`). It was checked by an independent read-only verifier; 18 findings, all folded in.
The whisper figures in §1–§2 were measured on the card on 2026-09-25, under llm-bootstrap's machine
lock (MODELS.md, "Measured on the GPU"). The command model's figures are still estimates, and say
so.

**Units:** VRAM in MiB, as `nvidia-smi` and the dictaphone's guard count it (the card is 24 576 MiB
= 24 GiB). File sizes are in bytes, and disk rates in decimal MB/s.

## In short

1. **The feature being built is the one the dictaphone needs:** a turn that names *several*
   processes, each ended on its own proof when the turn lapses (I-1). Almost everything else
   already exists: turns, heartbeats, ports, the dashboard's waiting table and the machine lock.
2. **Keep the proof a plain substring of the command line** (I-2). `whisper-server` has no `--alias`
   and exits on any argument it does not know, so the dictaphone carries its load id as
   `--request-path /load-…`.
3. **Four smaller asks.** One bound for the whole reclaim, not one per process, and not all of it
   under the coordinator's lock (I-1h). A restart keeps the list *and* the lifetime the holder asked
   for (I-1i). The machine lock's protocol goes into the contract, including which temp folder
   (I-5). A contract version (I-6).

## 0. Why — the owner's words

- **2026-09-25, the rental rule** (given in the llm-bootstrap session; GUIDE rule 6): *"No, the card
  is 'rented' exclusively, only one app may use it at a time for our scope now. I can imagine later a
  mix but that will be a separate mode for it to run in, normal mode is all or nothing is allocated to
  an app for simplicity and stability."*
- **2026-09-25, to the dictaphone** (may it keep two models on the card at once?): *"Yes, what would
  the total VRAM cost be for this? We'd quicky load an additional translation model as well to
  translate our text into executable commands"*. Then: *"write up the specs that you need for the
  infrastructure. It currently noted that the multi-model at once is not supported today so it is
  the next feature being implemented"*.
- **2026-09-23, SI-4:** *"Two or more residents so we can compare them as well, assuming we have room
  on gpu"*.
- The GUIDE's own "Not here yet" names this case: *"a dictation app with two or three whisper-servers
  - needs its turn to name them all, or a dead holder's other models stay on the card."*

**What this changes for the dictaphone.** Today its GPU guard (`GpuBudget` in
[resident.rs](../crates/dictaphone-core/src/engine/resident.rs)) asks only one thing: is there free
VRAM? It knows nothing about turns.

- With a coding model on the card, it gets "no room". That is the right answer for the wrong reason.
- With another application's *small* model on the card, it would load **beside** it, and the rental
  rule forbids that. The owner's own `run.ps1` (the cuBLAS engine with residents, the default) can do
  this today. Only the agent is kept off the card, by the ask-first rule.

Under the rule, all of the dictaphone's models (the two residents, the compare models and the command
model) live inside **one rental**. Nothing of it touches the card without one.

## 1. What the dictaphone puts on the card

| process | binary + model | on the card when | off the card when | MiB (measured after serving) |
|---|---|---|---|---|
| EN resident, and the **language judge** | `whisper-server` + `ggml-large-v3.bin` | at app start (`DICTAPHONE_RESIDENT_WARM=1`, the default); otherwise the first English dictation **or the first Norwegian one**, because large-v3 checks every Norwegian recording's language (`DICTAPHONE_LANGUAGE_CHECK=0` turns that off) | idle 20 min (`DICTAPHONE_RESIDENT_IDLE_MINS`), the owner's unload, app exit | 4 234 |
| NO/NN resident | `whisper-server` + `nb-whisper-large.bin` | at app start (default); otherwise the first Norwegian dictation | same | 4 233 |
| compare models | `whisper-server` + `nb-whisper-medium.bin` **and** `whisper-server` + `nb-whisper-large-verbatim.bin` | the owner presses Compare. The page sends `{}`, which means every model except the one that wrote the transcript | same (so each stays 20 min after a Compare) | 2 400 + 4 240 |
| command model *(new, owner 09-25)* | `llama-server` + a small instruct GGUF | a transcript is sent to be turned into commands | idle timeout, app exit | ≈ 3 600–6 300 (an estimate, §2.1) |

- `whisper-server` holds exactly one model, so N models means N processes and N CUDA contexts.
  That makes **up to five processes** in one rental, and the turn has to name them all.
- A session that dictates only Norwegian still holds **both** large models: nb-large to transcribe,
  large-v3 to judge the language.

**Not on this list, on purpose:** the per-run `whisper-cli`. Today it is the fallback when a
resident *fails* (it crashed, or its load timed out). On the GPU build it loads the model onto the
card with no check at all; `run.ps1 -PerRun` takes the same path for every recording (REGISTER 28).
Under the rental both run on the CPU engine (D-11), so every process the dictaphone puts on the card
is a resident that is budgeted and named.

## 2. VRAM — the answer to "what would the total cost be?"

### 2.1 Per process — measured on the card, estimated where not

The whisper figures were measured on the RTX 3090 on 2026-09-25 (whisper.cpp 1.9.1 cuBLAS, flash
attention on), each once the model had served requests. MODELS.md "Measured on the GPU" has the load
times, the latencies and whisper.cpp's own buffer breakdown.

A model's first request adds 350–550 MiB to what it holds at READY (REGISTER 29), so the
after-serving figure is the one to budget with. The guard's estimate is calibrated on it:
`w + w/4 + 600` MiB, with w = ⌊bytes / 1 048 576⌋ (`vram_estimate_for`).

| model | file | measured (MiB) | the guard's estimate | status |
|---|---|---|---|---|
| large-v3 (EN, and the language judge) | 3 095 033 483 B | **4 234** | 4 288 | on disk, C: |
| nb-large (NO/NN) | 3 095 033 483 B | **4 233** | 4 288 | on disk, E: |
| nb-large-verbatim (compare) | 3 095 033 483 B | **4 240** | 4 288 | on disk, E: (downloaded 2026-09-25) |
| nb-medium (compare) | 1 533 763 076 B | **2 400** | 2 427 | on disk, E: |
| nb-large **q5_0** (lever) | ≈ 1.08 GB listed | — | ≈ 1 890 | not downloaded; accuracy unmeasured |
| large-v3-**turbo** (lever, EN) | ≈ 1.6 GB (RECALL) | — | ≈ 2 540 | not downloaded; its multilingual encoder should still judge the language (unmeasured) |
| command model, 3–4B instruct Q4_K_M | ≈ 2.5 GB | — | ≈ 3 600–4 000 | RECALL arithmetic, see below |
| command model, 7–8B instruct Q4_K_M | ≈ 5.0 GB | — | ≈ 5 900–6 300 | RECALL arithmetic, see below |

**How the command-model figure is made.** It is the weights, plus the KV cache at a 4 096-token
context in f16 (2 × 36 layers × 8 KV heads × 128 × 2 B × 4 096 = 576 MiB, for a Qwen3-class model),
plus 300–500 MiB of compute buffers, plus a CUDA context. The context measured ≈ 220–230 MiB per
whisper-server on this card.

The whisper formula is **not** a llama estimate: a llama model's KV cache grows with its context.
So the budget needs a per-kind estimate (D-2).

No small instruct model is on this machine. `D:\CodingModels` holds only coding models of 10.4–18.6
GB (9.7–17.3 GiB; listed 2026-09-25). A command model means a download, and that is the owner's
call.

### 2.2 Totals

| what is loaded | MiB | ≈ GiB |
|---|---|---|
| **Dictation ready in both languages** (large-v3 + nb-large, after serving) | **8 467, measured** | **8.3** |
| … + a 3–4B command model | 12 070–12 470 | 11.8–12.2 |
| … + a 7–8B command model | **14 370–14 770** | **14.0–14.4** |
| … + both compare models, after a Compare (7–8B command model) | 21 010–21 410 | 20.5–20.9 |
| q5_0 NB + turbo EN + a 7–8B command model (estimates; only if the owner's corpus says accuracy holds) | 10 330–10 730 | 10.1–10.5 |

**Room on the card** is 24 576 MiB, minus the desktop, minus the dictaphone's 2 048 MiB reserve. The
desktop's share moves:

| when | desktop | room |
|---|---|---|
| a quiet desktop, earlier in the week | ≈ 650–820 MiB | ≈ 21.2–21.4 GiB |
| 2026-09-25 (Chrome, two VLC players, Discord, Spotify and Steam open) | **4 334 MiB** | ≈ 17.8 GiB |

Both languages plus a 7–8B command model fit either way. The compare models on top fit only on a
quiet desktop. That the desktop alone can take 4 GiB is why the guard reads free VRAM instead of
trusting a fixed budget (rule 7, the card's truth).

The budget has **no priority order**: it refuses whichever start finds too little free memory
(`GpuBudget::reserve`). Compare models stay for the idle timeout, so right after a Compare it is the
*command model* that gets turned away. D-13 proposes unloading compare models when their comparison
ends.

The reserve stays inside a rental. It is the share of the card's users that nothing coordinates:
the desktop, a browser, and **the game** once dictation runs in-game. The game's own footprint is
unmeasured.

**Beside a coding model: never.** The coding models on this card measured ≈ 19 169 MiB (27B, ctx
32 768) and ≈ 21 086 MiB (32B, ctx 16 384) on 2026-09-19. Even with a quiet desktop that leaves
about 2.5–4.5 GiB, which is not enough for one large whisper resident plus the reserve
(4 234 + 2 048 = 6 282 MiB). So the all-or-nothing rental is also what the arithmetic says: while a
coding model rents the card, the dictaphone dictates without it (§5).

### 2.3 Measured 2026-09-25

The owner's go came the same day; MODELS.md "Measured on the GPU" has the full record. In short:

- **Load:** 4.3 s for large-v3 from C:, 12.1 s for nb-large from E:, and 4.5 s for either when
  loaded again.
- **Warm latency** for 11 s of speech: 0.65 s in English (with the language table), 0.84 s in
  Norwegian, 0.20 s for the language check.
- **Both residents together:** 8 467 MiB.
- **After every stop** the card came back to its baseline.

Disk reads, past the cache (llm-bootstrap's `runner/diskread.py`, a non-default call: 256 MiB
stretches, a 10 s limit):

| file | disk | MB/s |
|---|---|---|
| nb-large | E: | 331.5 |
| nb-medium | E: | 347.9 |
| nb-large-verbatim, read minutes after it was written | E: | 198.8 |
| large-v3 | C: | 2 111 |

So a cold nb-large costs about 9 s of disk (≈ 16 s at the verbatim file's rate). Its recorded load
from D: took **864 582 ms (14.4 min)**, and nb-medium's took 393 348 ms (REGISTER 16).

## 3. What the infrastructure needs to provide

Each item says what is needed, why (the dictaphone's behaviour), and which rows prove it, in the
GUIDE's style: provoke every answer, then break it on purpose. The contract's exact shape is the
coordinator owner's call; the shapes below are suggestions, and every "decide" is theirs to write
down.

### I-1 — A turn names several processes *(the feature being built)*

- **a. The list.** A heartbeat may carry the holder's *whole current list*, for example
  `processes: [{pid, proof, label}]`. It *replaces* the previous list.
  - A beat with **neither** `process` nor `processes` keeps what is named, as a beat without
    `process` does today. That is why llama.cpp runners need no change.
  - `processes: []` is how a holder says "nothing on the card".
  - The single `process` stays accepted as a list of one.
  - Both fields in one body is a 400, with a named reason.

  Why a whole list and not add/remove verbs: a lost "add" would leave a process unnamed. The next
  whole list heals both cases.
- **b. Ordering.** The coordinator is a `ThreadingHTTPServer`, so two beats from one holder can
  arrive out of order, and an older list could un-name a live process. The dictaphone sends every
  beat from **one** thread (D-3), which is enough for it. A per-turn beat sequence number, where the
  coordinator ignores a lower one, would protect every holder. Decide.
- **c. Identity and change.** Decide these:
  - an entry is identified by pid + proof;
  - the order of the list is ignored;
  - duplicate pids or proofs are a 400;
  - a label has a maximum length (say 64);
  - whether a change to a label alone writes an event.
- **d. What the answers carry.** Every answer that carries a `turn` (`/turn/request`, the
  heartbeat, `held_by`, `/state`) carries the list. Contract objects are closed: an answer with a key
  the contract does not declare is refused, and the existing client treats it as silence. So a
  contract copy pinned outside the repo breaks on the first `processes` answer. That makes the
  contract version in I-6 *required*.
- **e. Refusal reasons.** "Both fields" and "over the bound" each need a reason in the 400 enum
  (rule 2), for example `process_and_processes` and `too_many_processes`. The shape language has no
  array bound and no "not both", so both are checks in code.
- **f. The record.** A named event kind (for example `turn_processes`), written only when the list
  *changes*. It carries the whole list, plus what was added and what was removed; the whole list is
  what lets a restart rebuild it. An unchanged list writes nothing, as today.
- **g. Dropped but alive.** The coordinator trusts the holder's list: a process the holder drops is
  no longer the coordinator's to end. The holder's side of that bargain (D-3): a process leaves the
  list only once it has exited.
- **h. The reclaim: one bound for all of them.** When the turn lapses, every named process is ended
  on its own proof, exactly as one is today (`machine.py` `end_on_proof`). The record names each
  outcome in **fields**, not only in the sentence: ended, already gone, or left alone because the
  pid now belongs to something else.

  Today's single-process path is `reclaim` inside `_reap`, under the coordinator's lock. It costs a
  PowerShell command-line read (30 s timeout), then `TerminateProcess`, then a wait of up to
  `END_WAIT_S` = 15 s. Only then is the turn cleared. The card is handed out in three cases:

  - once the process has gone;
  - when the 15 s run out ("had not gone 15s later");
  - at once, if the process was left alone or could not be read.

  Five processes done one after another could hold **every** route for minutes. Other actors' port
  heartbeats would queue behind it, and a later `_reap` could then reclaim ports whose holders are
  alive. So:

  - read the named command lines in one query;
  - end every proven process first;
  - wait for all of them **together** within **one** `END_WAIT_S`;
  - hand the card out once all have gone, or once that one bound has run out;
  - record a process still alive at the bound, and hand the card out anyway, as today;
  - decide whether that wait may hold the lock.
- **i. A restart keeps the list, and the lifetime asked for.** A single named process already
  survives a restart, rebuilt from `turn_process` / `state_rebuilt`. The list must do the same.

  Today's gap: `turn_granted` records no `ttl_s`, and `_rebuild` gives the turn and every port the
  coordinator's own `--ttl`. Suppose a holder asked for more than 3 × `--ttl` and beats at a third
  of what it asked. After a restart its turn lapses, and the reclaim ends its servers. So grants
  should record `ttl_s` (turns and ports), and `_rebuild` should restore it. The dictaphone itself
  never sends `ttl_s` (D-1).
- **j. A bound.** At most, say, 8 processes per turn, with a 400 above it. The dictaphone needs up to
  5.
- **k. The dashboard** lists every process with its pid, proof and label ("whisper nb-large",
  "llama commands").

*Why the dictaphone needs it.* Its residents run in a Windows job object with kill-on-close, so a
dictaphone that **dies** takes them down itself. A dictaphone **hung as a whole** stops heartbeating
and its turn lapses. Today the coordinator can then end at most one of up to five servers, and the
rest stay on the card for the next renter to collide with. That is the GUIDE's own sentence. (A hang
confined to the dictaphone's engine is the dictaphone's to bound; see D-3.)

*Rows*

- A beat naming 3 processes writes one event.
- The same 3 again write nothing.
- A beat with no list keeps them.
- 2 of the 3 write one event naming the removed one.
- `process` and `processes` together → 400 with its reason.
- 9 processes → 400 with its reason.
- A duplicate pid → 400.
- A lapsed turn with 3 named processes: one has exited, one is alive with the proof, one is a reused
  pid without the proof. The outcome is one ended, one "already gone", one "left alone", each in a
  field, and no new turn before the live one has gone.
- A process that will not die → recorded as not gone, and the card is handed out after **one** bound.
- A restart in between keeps all 3, and the lifetime asked for.

*Mutants*

- End only the first process.
- Wait per process instead of once.
- Grant before all have gone or the bound has run out.
- Write an event on an unchanged list.
- Drop the list on restart.
- Rebuild with `--ttl` instead of the asked lifetime.

### I-2 — The proof stays a substring of the command line

Today's check is `proof not in line` (`machine.py` `_end_windows`; `_end_posix` is the same).
**Keep it a substring. Do not narrow it to "the value of `--alias`".**

`whisper-server` 1.9.1 has no `--alias`. It also stops on any argument it does not know: it prints
`error: unknown argument: …` and the usage, and **exits with status 0**, so a misspelt flag looks
like a clean exit.

The dictaphone therefore carries its load id as **`--request-path /load-k3x9m2p7`**. That is a real
argument: it moves every route under the prefix, so `/load-k3x9m2p7/health` and
`/load-k3x9m2p7/inference` work and `/health` does not. The command line then contains
`load-k3x9m2p7`, and the proof matches.

**Proven on the real server on 2026-09-25.** whisper-server 1.9.1 was started with
`--request-path /load-<id>`. It answered `/load-<id>/health` with 200 and a bare `/health` with
404. `machine.py`'s own `end_on_proof` left it alone on a wrong proof, and ended it on the right one
in 476 ms, with the card back at its baseline.

*Wording to change:* GUIDE rule 9, the coordinator's README and `machine.py`'s docstring each name
`--alias` as *the* carrier of the proof. Make them say "a string on the command line — llama-server
carries it as `--alias`, whisper-server as `--request-path /load-…`".

*Optional hardening, recommended:* require the proof to be a minted `load-` id. A free string such as
`server` is a substring of many unrelated command lines, so a reused pid could match it by accident.
A minted id cannot, and both carriers still pass. It needs a new id kind in `ids.py` and `ids.js`
(the `actor` kind also accepts `srv-`, `cli-` and `crd-`), or a check in code with its own reason.

### I-3 — A named process may still be loading *(written in code, not yet in the GUIDE)*

The dictaphone names a process **as soon as it is spawned**, not when it is ready. A model being
loaded already occupies the card, and cold loads have taken minutes (REGISTER 16). The llama.cpp
runner already works this way (`runner/llamacpp.py`), and the coordinator's README says so. Only the
GUIDE lacks the sentence, so a later "fix" could make processes named only once ready.

### I-4 — Ports: nothing new

"One port per actor per purpose" already covers several model servers under one actor. The
dictaphone asks for these purposes and heartbeats each one:

- `whisper-server large-v3`
- `whisper-server nb-large`
- `whisper-server nb-medium`
- `whisper-server nb-large-verbatim`
- `llama-server commands`

That is up to 6 small calls per interval, including the turn's. A registry port also closes a gap
the dictaphone has today. It picks a free port from the OS and lets it go, and `whisper-server` binds
it only after its model has loaded, which on a cold load was minutes later. The dictaphone's own page
stays on the fixed `127.0.0.1:7867`, outside the registry's range: it is the owner's bookmark and the
hotkey client's address.

*Noted, not asked:* "ports held under a turn" would cut the calls to one; the dictaphone does not
need it.

### I-5 — The machine lock's protocol, written into the contract

With no coordinator, rule 6 is kept by `llm-bootstrap-card.lock` (`runner/cardlock.py`). It is
Python code only, and a renter written in Rust must take **the same lock on the same file**. So the
contract should pin these, per rule 3 ("the contract comes first"):

- **The folder.** It is Python's `tempfile.gettempdir()`, which reads `TMPDIR`, then `TEMP`, then
  `TMP`. Win32 `GetTempPath`, which Rust's `std::env::temp_dir` uses, reads `TMP` first (RECALL for
  both orders). With `TMP ≠ TEMP`, or `TMPDIR` set, the two sides would lock different files, and
  both would believe they hold the card. Pin one rule; the dictaphone's row proves it with
  `TMP ≠ TEMP`.
- **The lock.** On Windows: the file opened for append (`a+b`) and never truncated, `seek(0)`, then
  `msvcrt.locking(…, LK_NBLCK, 1)`, a byte-range lock on byte 0, length 1. Win32 `LockFileEx` on the
  same byte should interoperate (RECALL). The dictaphone's row proves it against `cardlock.py`
  itself. On POSIX it is a whole-file `flock`, with no byte range.
- **The holder note.** `llm-bootstrap-card.lock.holder.json`, with fields `pid, holder, model, for,
  since` at `d36dea2`. It is written to `<note>.<pid>.tmp` and then replaced, and it is deleted
  before the unlock. The llm-bootstrap working tree is adding a `kind` label; pin whatever lands.

Rows must never touch the machine's own lock (GUIDE test rules). So the Rust side takes a lock-path
parameter, as `MachineCard(path=…)` does.

### I-6 — `--hardware none` stays; a contract version becomes required

- The dictaphone's integration rows run the **real** `coordinator.py --hardware none`, not a
  hand-written fake. It is stdlib Python and touches no card. The contract's route files, with their
  examples, are the golden source its client is tested against.
- **A contract version** (a number or a commit in `/state`) is *required* once answers grow a field
  (I-1d), so a consumer outside the repo can say which contract it was tested against.
- **I-6b, optional.** `--hardware none` ends nothing: its reclaim says "the card is not touched". So
  no row can see the real coordinator end a stand-in on proof. Either the row calls `machine.py`'s
  own `end_on_proof(pid, "load-<id>")` on a stand-in it started itself (what the coordinator's own
  suite does), or the coordinator gains a hardware mode that ends on proof without querying the card.
  The first needs nothing from you.

### ~~I-7~~ — withdrawn: "who is waiting" already exists

The coordinator's dashboard has a **waiting** table. A refused asker stays in it until it has gone a
lifetime without asking again. Nothing to ask.

## 4. What the dictaphone does on its side (so the coordinator knows what to expect)

| # | Behaviour |
|---|---|
| D-1 | **A Rust holder client** of the contract. Routes: `/turn/request`, `/turn/heartbeat`, `/turn/release`, `/port/request`, `/port/heartbeat`, `/port/release`, and `GET /state`, whose `ttl_s` and `started_at` show a coordinator restart. It uses the blocking `ureq` the core already has. The actor is `srv-…`, minted per launch in the contract's grammar; the holder is `dictaphone`; `model` is a stable summary (`dictaphone`), with the models named per process. It **never sends `ttl_s`** (I-1i). |
| D-2 | **No GPU start without a live rental.** `GpuBudget` becomes the one place every GPU start passes through once D-11 lands (today a failed resident's fallback and `-PerRun` bypass it, REGISTER 28), and it requires a held turn or the machine lock. The order is: rent → free-VRAM check (the card's truth, rule 7) → spawn → name → wait for READY. Each process kind brings its own estimate: whisper `w + w/10 + 700`; llama weights + KV at its context + compute + context. |
| D-3 | **One heartbeat thread, and every beat goes through it.** After each spawn and each exit it is poked to beat now, like `coordination.py`'s `beat_now`, so the list is never out of order and never more than one beat stale. The named-process list lives **outside** the engines' state locks, because a stop holds a resident's lock across its kill and wait. A process leaves the list only once it has exited (I-1g). **The beat is tied to liveness:** it goes out only while the reaper, which runs idle unloads and releases on its own thread, has completed a pass recently. The reaper never waits on a load (loads do not hold the lock), so only a real hang stalls it. Then the beats stop, the turn lapses, and the coordinator ends everything on proof. |
| D-4 | **Proofs.** Each whisper-server is started with `--request-path /load-<id>`, and the adapter calls `/load-<id>/health` and `/load-<id>/inference`, so a stranger on a reissued port answers 404, not a transcript. The llama-server gets `--alias load-<id>` plus a fresh `--api-key` per load, and its `/v1/models` must name the load before the first request (as llm-bootstrap's `runner/llamacpp.py` does). |
| D-5 | **Loss (409 `reclaimed`).** Stop every resident (the coordinator may have ended them already), cancel loads, and fail in-flight work with a sentence. **Never restart a resident until a new turn is granted.** Today a resident that died is restarted on the next request (`ensure_ready`), and after a reclaim that would put a model back on a card the dictaphone no longer holds. |
| D-6 | **Release** when the last process has come off (idle unload, the owner's unload, app exit), once the processes have exited within a bound. Today's stop (`child.kill(); child.wait()`) waits without a bound, under the resident's state lock, and gets one. If the bound runs out: **keep the turn and keep naming the process**, because a release would leave it on the card unnamed. The llama-server joins the job object like the whisper servers, so the kernel covers death for all of them and the coordinator covers a hang (I-1h). |
| D-7 | **Card held by another app:** see §5. The owner's answer decides. |
| D-8 | **Coordinator configured but unreachable when asking:** no GPU (fail closed). Dictation runs on the CPU, and the page says why. **Unreachable while holding:** keep the turn and keep working (rule 8). |
| D-9 | **No coordinator configured:** the machine lock (I-5), taken before the free-VRAM check and held until the last model comes off, at a path the rows can override. "On one machine, every server names the coordinator, or none does." |
| D-10 | **Ports** from the registry, one per model server, heartbeated, and given back when the server stops. |
| D-11 | **The GPU is reached only through a resident.** A failed resident falls back to the CPU engine, and `run.ps1 -PerRun` uses the CPU engine (REGISTER 28). Any exit before READY is a failed start, whatever its status (whisper-server exits 0 on a bad argument). |
| D-12 | **Visible.** The Engines panel shows the rental: "card: ours, turn t-0042-k3x9, since 10:41 — 2 models", "card: rented by writer-app for demo-7b — dictating on the CPU", "coordinator unreachable since 10:44 — keeping our turn". The log gets one line per rental edge: asked, granted, refused (held by X), named, reclaimed, released. |
| D-13 | **Compare models unload when their comparison ends**, instead of staying the 20 idle minutes. After a Compare, 6 254 MiB of compare models would otherwise push out the command model (§2.2). The price: the next Compare reloads them. Measured from E: 5.8 s for nb-medium and 21.1 s for the verbatim model, with whatever the file cache held. |

**The command model** runs inside the same rental: a `llama-server` started by the dictaphone and
named on its turn like a whisper-server.

*Considered and not recommended:* having the llm-bootstrap server run it for the dictaphone. That
makes two actors on one card, which rule 6 forbids in normal mode, unless the server ran it under
the dictaphone's turn, and nothing in the contract does that. The choice stays open if the owner
wants every LLM to go through the llm-bootstrap server.

## 5. What the owner will see, and two decisions

**Use case:** the owner is coding with a local model that rents the card (about 19–21 GiB) and
presses push-to-talk to dictate a note.

- **Today:** the dictaphone does not know about rentals. It reads free VRAM (about 2.5–4.5 GiB), and
  nb-large does not fit with the reserve. The recording fails with *"no room on the GPU … close something that
  uses the GPU and press Retry, or run on the CPU"*. If a *smaller* model held the card, the
  dictaphone would load beside it, against the rental rule.
- **Proposal A, dictate on the CPU meanwhile:** the recording is transcribed at once on the CPU-only
  engine. Times for 11 s of speech (MODELS.md; the language check stays on, as by default):
  - **English ≈ 29 s** (large-v3 with its language table);
  - **Norwegian ≈ 45 s**: nb-large ≈ 19 s (derived from 32.3 s minus one ≈ 13 s encoder pass), then
    large-v3's check ≈ 26 s. Skipping the check on the CPU would give ≈ 19 s, but then a wrong toggle
    is not caught.

  The page says *"the card is rented by <app> for <model> — transcribed on the CPU"*. Nothing waits
  and nothing is lost. The GPU is used again for the next dictation once the card is free. For
  comparison, on the GPU the same dictation comes back in about 0.65 s in English, or about 1.05 s
  in Norwegian (0.84 s plus the 0.20 s check), measured 2026-09-25.
- **Proposal B, wait for the card:** the recording stays queued until the card is free. That may be
  minutes or hours, so a note dictated for right now arrives late.

**Recommended: A.** **Question: while another app rents the card, should push-to-talk transcribe on
the CPU meanwhile — yes or no?**

**A second decision, now with numbers.** While the dictaphone holds the card, **no other app can get
it**, even if the dictaphone uses 8 of 24 GiB. Two settings decide how long it holds:

- **Residents load when the app starts** (`DICTAPHONE_RESIDENT_WARM=1`, the default). Under the
  rule, that means the dictaphone rents the card the moment it launches.
- **A resident stays 20 min after its last use.** That figure was chosen before the rental rule, to
  avoid squatting VRAM. It now means "how long the dictaphone keeps the card after you stop
  talking".

**Measured 2026-09-25:** a large model reloads in 4.3–12.1 s, or 4.5 s while its file is still in
the RAM cache. The first dictation after a reload then takes about 1.1 s instead of 0.65 s. So the
trade is:

- **a short hold** (say 5 min) frees the card for other apps soon after you stop talking, and the
  next dictation after a pause waits 5–12 s for the model;
- **a long hold** (today's 20 min) keeps every dictation instant, and blocks other apps for 20 min
  after the last one.

**Recommended:** 5 min, and no load at app start (load at the first push-to-talk).

## 6. Acceptance — how both sides prove it

*Coordinator:* the I-1 rows and mutants above, in its own suites, which the coordinator's owner
writes.

*Dictaphone.* Nothing here touches the GPU:

- It runs the real `coordinator.py --hardware none`, with `python -B` so no `__pycache__` lands in
  the llm-bootstrap checkout.
- It uses a temporary `--data` folder, and an explicit `--port` and `--ports` from a range of its
  own, below 32 768 and outside llm-bootstrap's suites (29000–30999, 32000–32767) and the
  coordinator's default registry (31000–31999). For example 28000–28999, bind-checked.
- It uses the `fake-whisper-server` stand-in, which first learns `--request-path` and learns to
  refuse unknown arguments the way the real server does (`error: unknown argument: …`, exit 0).
- Rows skip with a sentence when Python or the llm-bootstrap checkout is missing.

The rows:

1. No resident spawns before the turn is granted, and a refused turn spawns nothing.
2. Every spawn is named within one beat, and every exit removes it, in order, from the one beat
   thread.
3. A reclaim is followed by no restart until a new turn is granted. *Mutant:* restart on the next
   request, as today.
4. The turn is released after the last idle unload and not before. A process that does not exit
   within the bound keeps the turn.
5. An unreachable coordinator while asking means the CPU; while holding, the turn is kept.
6. When another holder has the card, the dictation happens on the CPU (per the answer to §5), and
   the page names the holder.
7. The machine lock, at a **private** path: `cardlock.py` holding it blocks the dictaphone's GPU
   start, and the dictaphone holding it makes `cardlock.py` wait. With `TMP ≠ TEMP`, both sides find
   the same file.
8. The whisper proof, in two rows:
   - (a) the route prefix: `/load-<id>/health` answers and `/health` does not;
   - (b) ending on proof: `machine.py`'s `end_on_proof(pid, "load-<id>")`, called on a stand-in the
     row started, ends it, and leaves a stand-in without the proof alone (or I-6b's mode, if built).
     Done by hand on 2026-09-25 against a real whisper-server (I-2); the row makes it repeatable
     without the card.
9. A stalled reaper stops the beats (D-3); a live reaper with a long load keeps them.

## 7. Not asked

- **A mixed mode** (sharing the card by memory). Rule 6 keeps it out of normal mode.
- **Queueing, priority or preemption.** The dictaphone handles a refusal itself (§5).
- **A whisper backend inside the llm-bootstrap server.** The dictaphone's resident engine is built
  and reviewed (leases, budget, cancel, job object). The server's runner holds one model at a time.
  And whisper.cpp would be a subprocess there too.

## Appendix — sources

- **llm-bootstrap `d36dea2`** (its working tree has uncommitted label changes in `cardlock.py`,
  `manager.py` and `coordination.py`; none touch what is cited here):
  - `GUIDE.md`: rules 6–11, "The card, the ports and the coordinator", the test rules (never touch
    the machine's lock; suites' port ranges), "Not here yet".
  - `llm-bootstrap-contract/routes/coordinator/*.json`, `shapes/{turn,process}.json`.
  - `ids.py`: actor `(?:srv|cli|crd|load)-` + 8 letters; turn `t-` + four or more digits + `-` + 4
    letters.
  - `llm-bootstrap-coordinator/`: `coordinator.py` (`_rebuild`, `_reap`, `heartbeat`, the waiting
    table), `machine.py` (`NoHardware`, `end_on_proof`, `END_WAIT_S`, `command_line`), `holder.py`
    (beats at a third of the lifetime).
  - `llm-bootstrap-server/`: `coordination.py` (`beat_now`), `runner/{cardlock,diskread,llamacpp}.py`.
- **whisper.cpp 1.9.1** `examples/server/server.cpp`: the argument parser (unknown argument → the
  usage, exit 0); `--request-path` prefixes `/`, the inference path, `/load` and `/health`; the
  `--public` folder is mounted unprefixed; `--tmp-dir` is read only with `--convert`; it binds its
  port only after the model has loaded.
- **This repo:**
  - [resident.rs](../crates/dictaphone-core/src/engine/resident.rs): `start`, `ensure_ready`, `stop`,
    `GpuBudget`, `vram_estimate_mb`.
  - [registry.rs](../crates/dictaphone-core/src/engine/registry.rs): the per-run fallback.
  - [manager.rs](../crates/dictaphone-core/src/jobs/manager.rs): the language check, compare with no
    list.
  - [config.rs](../crates/dictaphone-core/src/config.rs): reserve 2 048 MiB, idle 20 min, load
    timeout 1 800 s, warm at start.
  - [MODELS.md](MODELS.md): sizes, sha256, CPU timings.
  - [REGISTER.md](REGISTER.md): rows 16 and 28.
