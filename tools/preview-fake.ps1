# Run the dictaphone web UI on the FAKE engine with throw-away data: no model, no GPU and no
# microphone needed (use Import with a fixture instead of recording). For UI checks and the Claude
# preview pane. Never touches data\ or the shared voice memory: data and memory live under %TEMP%.
#
# Usage:  .\tools\preview-fake.ps1 [-Port 7877] [-Fresh] [-Models]
#   -Models  three fake "models" named like the real set (large-v3 for EN, nb-large for NO/NN,
#            nb-medium to compare) so the Models (compare) tab can be exercised without a model.
param(
    [int]$Port = 7877,
    [switch]$Fresh,
    [switch]$Models
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$base = Join-Path ([IO.Path]::GetTempPath()) 'dictaphone-preview'
if ($Fresh -and (Test-Path $base)) { Remove-Item -Recurse -Force $base }
$data = Join-Path $base 'default'
New-Item -ItemType Directory -Force -Path $data | Out-Null

foreach ($v in 'DICTAPHONE_WHISPER_BIN', 'DICTAPHONE_WHISPER_MODEL', 'DICTAPHONE_VAD_MODEL', 'DICTAPHONE_MEMORY',
               'DICTAPHONE_MODELS', 'DICTAPHONE_WHISPER_SERVER_BIN', 'DICTAPHONE_FAKE_MODELS',
               'DICTAPHONE_MODEL_EN', 'DICTAPHONE_MODEL_NO', 'DICTAPHONE_MODEL_NN') {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
if ($Models) {
    $env:DICTAPHONE_FAKE_MODELS = 'large-v3,nb-large,nb-medium'
    $env:DICTAPHONE_MODEL_EN = 'large-v3'
    $env:DICTAPHONE_MODEL_NO = 'nb-large'
    $env:DICTAPHONE_MODEL_NN = 'nb-large'
}
$env:DICTAPHONE_DATA = $data
# Throw-away means throw-away: Approve in the preview writes approved\ under %TEMP% only, never the
# owner's clipboard (REGISTER 18; review 2026-09-24).
$env:DICTAPHONE_CLIPBOARD = '0'
$env:DICTAPHONE_WEB = Join-Path $root 'web'
# The script panel reads the real scripts but saves its takes under %TEMP%, never benchmark\.
$env:DICTAPHONE_SCRIPTS = Join-Path $root 'fixtures'
$env:DICTAPHONE_BENCH = Join-Path $base 'benchmark'
$env:DICTAPHONE_BIND = "127.0.0.1:$Port"
$env:CARGO_TARGET_DIR = 'C:\claude-target\dictaphone'

Write-Host "Dictaphone (FAKE engine) -> http://127.0.0.1:$Port   data: $data"
cargo run --quiet --bin dictaphone --manifest-path (Join-Path $root 'Cargo.toml')
