# Register — defects and smells noticed in passing

A row is evidence, not a promise. Slices add a row for anything they notice *outside* their claim
(one line: where, what, when) and do not fix it inside the slice; a later slice claims it or it
stays here. Rows keep their number; a closing slice adds its commit.

| # | Where | What | Found | Disposition |
|---|---|---|---|---|
| 1 | `src/api/mod.rs` `put_verbatim` → `memory.learn` | Learning runs on **every autosave** (700 ms debounce), so each save re-counts every substitution still present (the "N×" count measures saves, not corrections) and a half-typed word ("Tok" while typing "Tokio") can be learned as a correction | 2026-09-23, reading for S1 | **closed in P1** — `MemoryStore::relearn` reconciles per recording (the recording stores what it taught); verified live: five autosaves typing "servers" left exactly `workers → servers ×1` |
| 2 | `crates/dictaphone-core/src/memory.rs` `MemoryStore::open` | A memory file that fails to parse is silently replaced by an empty default, and the next write **overwrites** the owner's glossary/corrections — silent data loss | 2026-09-23, reading for S1 | **closed in P1** — an unparseable file is renamed `<name>.corrupt-<UTC>` untouched, logged, and reported in `/api/status` + on the page; any other read error now refuses to start instead of silently defaulting |
| 3 | `crates/dictaphone-core/src/transcript/flags.rs` `detect_repetition` | `_full` parameter is unused | 2026-09-23, S4a | cosmetic, leave |
| 4 | `src/api/mod.rs` `approve` | No state check: a recording can be approved while still transcribing (the UI hides the button; an API consumer would not) | 2026-09-23, S4a | facade slice S4b decides (approve only from ReadyForReview/Approved) |
| 5 | `src/api/mod.rs` `delete_recording` | Deleting the recording that is being captured leaves the capture running against a deleted id; Stop then fails to find its meta | 2026-09-23, S4a | open |
| 6 | `crates/dictaphone-core/src/engine/whisper_cli.rs` `describe()` | Hard-codes `-l en`, a 4-flag subset and `v1.9.1-cli` (PLAN §18 row 9) | 2026-09-23 | **closed in S1** — `engine/params.rs` renders both the command line and `EngineInfo.flags`; the version is probed from `--version` |
| 7 | `crates/dictaphone-core/src/audio/analysis.rs` `segment_no_speech_proxy` | Absolute RMS reference 0.03 → 14 of 15 real-speech segments flagged as non-speech on the laptop mic (SI-9) | 2026-09-23, launch audit | **closed in S1b** — judged relative to the recording's own speech level; the sibling near-silent gate (fixed 0.015 floor, a real recording passed by only 1.4×) re-based on the loudest 5 % of frames in the same slice |
| 8 | `crates/dictaphone-core/src/bench.rs` | Number words never scored as numbers; "fifteen" vs "15" counts as a WER error; hyphenated compounds split differently per model (SI-10) | 2026-09-23, launch audit | slice S0 |
| 9 | `crates/dictaphone-core/src/bench.rs` `NEGATIONS` | Duplicates the list in `flags.rs` | 2026-09-23 | **closed in S1** — both read the language pack |
| 10 | `web/app.js` `renderSegmentHTML` | Highlights by the first word of a multi-word snippet, so a repetition flag "the ×4" marks every "the" in the segment | 2026-09-23 | cosmetic, open |
| 11 | `crates/dictaphone-core/src/jobs/manager.rs` `run` | A failure between `write_raw` and `save_meta` leaves the state at PostProcessing; recovery re-runs the whole pipeline (correct, just wasteful) | 2026-09-23 | leave |
| 12 | `crates/dictaphone-core/src/handoff.rs` | Approved file names use UTC time while the page shows local time | 2026-09-23 | cosmetic, open |
| 13 | `crates/dictaphone-core/src/audio/capture.rs` | The whole take is buffered in RAM until Stop (≈1.4 GB worst case at the 3600 s cap on a 48 kHz stereo device); a crash mid-take loses it | 2026-09-23 (PLAN §18 row 8) | open |
| 14 | `.claude/launch.json` resolution (tooling, not code) | The Claude preview tool reads `.claude/launch.json` from the session's ORIGINAL folder (`C:\Code\Claude`), not this repo; a name it cannot find starts that file's first config instead (it started another lane's `css-probe` static server on :8777 for about a minute before it was stopped) | 2026-09-23, S1 UI check | use `tools/preview-fake.ps1` + a URL tab instead |
| 15 | cargo rebuild after restoring a file (tooling) | Restoring a backup with `cp`/`mv` keeps its OLD mtime, so cargo treats the build as fresh and keeps running the mutated binary — a restored mutant looks like a still-failing test | 2026-09-23, S1 mutation check | `touch` the file after any restore |
