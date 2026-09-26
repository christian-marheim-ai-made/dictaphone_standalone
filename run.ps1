# Start the dictaphone with the real whisper.cpp engines and the local web UI.
#
# Usage:
#   .\run.ps1                    # default profile   -> data\default
#   .\run.ps1 arctis             # one profile per microphone -> data\arctis (recordings isolated)
#   .\run.ps1 arctis -Cpu        # the CPU-only engine (bin\whisper-cpu): never touches the GPU
#   .\run.ps1 arctis -PerRun     # no resident servers: one whisper-cli process per transcription
#
# Models (docs\MODELS.md): large-v3 transcribes English (EN); NB-Whisper large transcribes Norwegian,
# written as Bokmål (NO) or Nynorsk (NN); NB-Whisper medium and the literal (verbatim) NB-Whisper
# large are there to compare against — Compare runs every model except the one that wrote the
# transcript. Pick the language per recording with the EN / NO / NN toggle (key L).
#
# Resident servers keep a model loaded so a dictation comes back in about a second instead of
# reloading a 3 GB model each time. On the GPU a resident only starts if the card has room (it keeps
# a 2 GB reserve free for everything else). The models stay loaded until you stop the app (Ctrl+C
# here) — that is what frees the card. The page's "Engines" panel shows them and can unload one. The NB models live on the E: SSD (moved off the D:
# hard disk on 2026-09-25, where a cold load took up to 14 minutes); afterwards Windows keeps them cached.
#
# Each PROFILE keeps its OWN recordings + approved text, while the VOICE MEMORY (glossary, learned
# corrections, think-aloud markers) is SHARED at data\memory-shared.json — it is your vocabulary,
# not the microphone's. Pick the actual input device in the page's dropdown.
# Open http://127.0.0.1:7867 ; press Ctrl+C here to stop. Run one profile at a time.

param(
    [string]$Profile = 'default',
    [switch]$Cpu,
    [switch]$PerRun
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# Build artifacts go to the scratch target dir (keeps the repo tidy).
$env:CARGO_TARGET_DIR = 'C:\claude-target\dictaphone'

# Per-mic data profile — recordings / approved text are isolated per profile.
$env:DICTAPHONE_DATA = Join-Path $root ('data\' + $Profile)
New-Item -ItemType Directory -Force -Path $env:DICTAPHONE_DATA | Out-Null

# Engine: the cuBLAS bundle (GPU), or the CPU-only copy derived from it.
if ($Cpu) {
    $engine = Join-Path $root 'bin\whisper-cpu'
    if (-not (Test-Path (Join-Path $engine 'whisper-cli.exe'))) { & (Join-Path $root 'tools\make-cpu-engine.ps1') }
} else {
    $engine = Join-Path $root 'bin\whisper-cublas\Release'
}
$env:DICTAPHONE_WHISPER_BIN = Join-Path $engine 'whisper-cli.exe'
if ($PerRun) {
    Remove-Item Env:DICTAPHONE_WHISPER_SERVER_BIN -ErrorAction SilentlyContinue
} else {
    $env:DICTAPHONE_WHISPER_SERVER_BIN = Join-Path $engine 'whisper-server.exe'
}

# Models. A file that is missing is skipped with a warning (then large-v3 serves every language).
$nb = 'E:\dictaphone\models'
$env:DICTAPHONE_WHISPER_MODEL = Join-Path $root 'models\ggml-large-v3.bin'
$env:DICTAPHONE_MODELS = "nb-large=$nb\nb-whisper-large.bin;nb-medium=$nb\nb-whisper-medium.bin;nb-large-verbatim=$nb\nb-whisper-large-verbatim.bin"
$env:DICTAPHONE_MODEL_EN = 'large-v3'
$env:DICTAPHONE_MODEL_NO = 'nb-large'
$env:DICTAPHONE_MODEL_NN = 'nb-large'
$env:DICTAPHONE_VAD_MODEL = Join-Path $root 'models\ggml-silero-v5.1.2.bin'
$env:DICTAPHONE_WEB = Join-Path $root 'web'
# The page's script panel: the recording scripts in fixtures\, their takes saved under benchmark\
# (git-ignored), one folder per script — the same files `dictaphone bench-record` writes.
$env:DICTAPHONE_SCRIPTS = Join-Path $root 'fixtures'
$env:DICTAPHONE_BENCH = Join-Path $root 'benchmark'
# Voice commands are one or two words: the "sounds like English" check cannot judge them (it flagged
# 8 of the first 15 command takes), so the commands profile runs without it.
if ($Profile -eq 'commands') { $env:DICTAPHONE_LANGUAGE_CHECK = '0' }

Write-Host ''
Write-Host ('  Dictaphone [{0}] -> http://127.0.0.1:7867   (Ctrl+C to stop)' -f $Profile) -ForegroundColor Cyan
Write-Host ('  data:    {0}' -f $env:DICTAPHONE_DATA) -ForegroundColor DarkGray
Write-Host ('  engine:  {0}{1}' -f $engine, $(if ($PerRun) { '  (per-run, no residents)' } else { '  (resident servers)' })) -ForegroundColor DarkGray
Write-Host '  models:  EN large-v3 · NO/NN nb-large · compare nb-medium, nb-large-verbatim' -ForegroundColor DarkGray
Write-Host '  Tip: choose your input device and EN / NO / NN in the page before recording.'
Write-Host ''

# Runs the (re)built debug binary. Add --release for an optimized build.
cargo run --quiet --bin dictaphone --manifest-path (Join-Path $root 'Cargo.toml')
