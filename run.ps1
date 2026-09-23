# Start the dictaphone with the real whisper.cpp engine (large-v3 on GPU) and the local web UI.
#
# Usage:
#   .\run.ps1                    # default profile   -> data\default
#   .\run.ps1 laptop-realtek     # laptop mic        -> data\laptop-realtek   (isolated)
#   .\run.ps1 studio             # a better mic      -> data\studio           (isolated)
#
# Each PROFILE keeps its OWN recordings + approved text (so the laptop mic never mixes with your
# better mics), while the VOICE MEMORY (glossary, learned corrections, think-aloud markers) is
# SHARED across profiles at data\memory-shared.json — it's your vocabulary, not the microphone's.
# Pick the actual input device in the UI dropdown.
# Open http://127.0.0.1:7867 ; press Ctrl+C here to stop. Run one profile at a time.

param([string]$Profile = 'default')

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot

# Build artifacts go to the SSD scratch target dir (keeps the C: root tidy).
$env:CARGO_TARGET_DIR = 'C:\claude-target\dictaphone'

# Per-mic data profile — recordings / memory / approved text are isolated per profile.
$env:DICTAPHONE_DATA = Join-Path $root ('data\' + $Profile)
New-Item -ItemType Directory -Force -Path $env:DICTAPHONE_DATA | Out-Null

# Point the app at the downloaded engine + models. If any path is missing, the app falls back to the
# built-in fake engine (recording/review/handoff still work).
$env:DICTAPHONE_WHISPER_BIN   = Join-Path $root 'bin\whisper-cublas\Release\whisper-cli.exe'
$env:DICTAPHONE_WHISPER_MODEL = Join-Path $root 'models\ggml-large-v3.bin'
$env:DICTAPHONE_VAD_MODEL     = Join-Path $root 'models\ggml-silero-v5.1.2.bin'
$env:DICTAPHONE_WEB           = Join-Path $root 'web'

Write-Host ''
Write-Host ('  Dictaphone [{0}] -> http://127.0.0.1:7867   (Ctrl+C to stop)' -f $Profile) -ForegroundColor Cyan
Write-Host ('  data:   {0}' -f $env:DICTAPHONE_DATA) -ForegroundColor DarkGray
Write-Host ('  engine: {0}' -f $env:DICTAPHONE_WHISPER_MODEL) -ForegroundColor DarkGray
Write-Host '  Tip: choose your input device in the UI dropdown before recording.'
Write-Host ''

# Runs the (re)built debug binary. Add --release for an optimized build.
cargo run --quiet --manifest-path (Join-Path $root 'Cargo.toml')
