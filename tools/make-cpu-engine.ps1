# Derive a CPU-only whisper.cpp engine from the cuBLAS bundle.
#
# Copies whisper-cli.exe + whisper-server.exe and every DLL EXCEPT the CUDA backend and the CUDA
# runtime into bin\whisper-cpu. ggml loads backends dynamically (GGML_BACKEND_DL), so without
# ggml-cuda.dll the engine never initializes CUDA: it cannot touch the GPU at all, not even to
# enumerate devices. Use it when the card is busy, for tests, and for any verification that must
# stay off the GPU (owner rule 2026-09-23: ask before anything touches the card).
#
# Usage:  .\tools\make-cpu-engine.ps1            # from the repo root; idempotent
param(
    [string]$Src = (Join-Path $PSScriptRoot '..\bin\whisper-cublas\Release'),
    [string]$Dst = (Join-Path $PSScriptRoot '..\bin\whisper-cpu')
)
$ErrorActionPreference = 'Stop'

$cuda = @(
    'ggml-cuda.dll', 'cublas64_12.dll', 'cublasLt64_12.dll', 'cudart64_12.dll',
    'nvblas64_12.dll', 'nvrtc-builtins64_124.dll', 'nvrtc64_120_0.dll'
)
$exes = @('whisper-cli.exe', 'whisper-server.exe')

if (-not (Test-Path $Src)) { throw "cuBLAS bundle not found at $Src" }
New-Item -ItemType Directory -Force -Path $Dst | Out-Null

$files = Get-ChildItem -Path $Src -File | Where-Object {
    ($_.Extension -eq '.dll' -and $_.Name -notin $cuda) -or ($_.Name -in $exes)
}
foreach ($f in $files) { Copy-Item -Path $f.FullName -Destination $Dst -Force }

$leaked = Get-ChildItem -Path $Dst -File | Where-Object { $_.Name -in $cuda }
if ($leaked) { throw "CUDA files present in ${Dst}: $($leaked.Name -join ', ')" }
Write-Host ("CPU engine: {0} files -> {1}" -f $files.Count, (Resolve-Path $Dst))
