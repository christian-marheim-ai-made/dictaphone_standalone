# Run the dictaphone web UI on the FAKE engine with throw-away data: no model, no GPU and no
# microphone needed (use Import with a fixture instead of recording). For UI checks and the Claude
# preview pane. Never touches data\ or the shared voice memory: data and memory live under %TEMP%.
#
# Usage:  .\tools\preview-fake.ps1 [-Port 7877] [-Fresh]
param(
    [int]$Port = 7877,
    [switch]$Fresh
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$base = Join-Path ([IO.Path]::GetTempPath()) 'dictaphone-preview'
if ($Fresh -and (Test-Path $base)) { Remove-Item -Recurse -Force $base }
$data = Join-Path $base 'default'
New-Item -ItemType Directory -Force -Path $data | Out-Null

foreach ($v in 'DICTAPHONE_WHISPER_BIN', 'DICTAPHONE_WHISPER_MODEL', 'DICTAPHONE_VAD_MODEL', 'DICTAPHONE_MEMORY') {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}
$env:DICTAPHONE_DATA = $data
$env:DICTAPHONE_WEB = Join-Path $root 'web'
$env:DICTAPHONE_BIND = "127.0.0.1:$Port"
$env:CARGO_TARGET_DIR = 'C:\claude-target\dictaphone'

Write-Host "Dictaphone (FAKE engine) -> http://127.0.0.1:$Port   data: $data"
cargo run --quiet --manifest-path (Join-Path $root 'Cargo.toml')
