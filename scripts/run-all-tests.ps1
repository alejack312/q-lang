<#
.SYNOPSIS
    Runs the complete q-lang verification suite: Rust unit/integration/fuzz/system/perf tests,
    native release build, wasm32 WebAssembly build, and TypeScript SDK tests.

.DESCRIPTION
    Single reproducible entry point for local testing and CI pipelines (CSCI 2340 L17).
    Exits with a non-zero status code immediately if any stage fails.
#>

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

try {
    Write-Host "=== [1/4] Running Rust test suite (unit, integration, adversarial, fuzz, CLI system, perf) ===" -ForegroundColor Cyan
    cargo test
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== [2/4] Building native release CLI ===" -ForegroundColor Cyan
    cargo build --release
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`n=== [3/4] Building wasm32 WebAssembly artifact ===" -ForegroundColor Cyan
    cargo build --lib --release --target wasm32-unknown-unknown
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    New-Item -ItemType Directory -Force -Path "packages\sdk\wasm" | Out-Null
    Copy-Item "target\wasm32-unknown-unknown\release\q_lang.wasm" "packages\sdk\wasm\q_lang.wasm" -Force

    Write-Host "`n=== [4/4] Running TypeScript SDK & WebAssembly test suite ===" -ForegroundColor Cyan
    node --test packages\sdk\tests\sdk.test.ts
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`nALL q-lang VERIFICATION SUITES PASSED!" -ForegroundColor Green
}
finally {
    Pop-Location
}
