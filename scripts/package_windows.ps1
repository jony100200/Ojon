# Builds Ojon and makes a Windows zip: every Ojon program (the GUI's Low-bit tools run the
# ojon_* tools next to it), bundled data, guides,
# and a per-user installer. Output: dist\Ojon-<version>-windows-x64.zip
#
#   pwsh scripts\package_windows.ps1            # build, then package
#   pwsh scripts\package_windows.ps1 -SkipBuild # package what is already built
#
# CARGO_TARGET_DIR is honoured, so the build can live on another drive; -OutDir moves
# the zip the same way.
param(
    [int]$Jobs = 2,
    [switch]$SkipBuild,
    [string]$OutDir,
    [string]$TargetDir
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
if (-not $TargetDir) {
    $meta = cargo metadata --offline --locked --no-deps --format-version 1
    if ($LASTEXITCODE -ne 0) { throw "cargo metadata failed" }
    $TargetDir = ($meta | ConvertFrom-Json).target_directory
}
if (-not $OutDir) { $OutDir = Join-Path $root "dist" }

$version = (Select-String -Path Cargo.toml -Pattern '^version\s*=\s*"(.+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
if (-not $SkipBuild) {
    cargo build --release --locked --features gui --bins -j $Jobs
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
}

$name = "Ojon-$version-windows-x64"
$stage = Join-Path $OutDir $name
$zip = Join-Path $OutDir "$name.zip"
if ((Test-Path $stage) -or (Test-Path $zip) -or (Test-Path "$zip.sha256")) {
    throw "Release destination already exists; choose a fresh OutDir"
}
New-Item -ItemType Directory -Force $stage | Out-Null

$programs = @(
    "ojon.exe", "ojon-gui.exe", "ojon_encoder_int8.exe", "ojon_ple_encode.exe", "ojon_ple_pack.exe",
    # Low-bit tools (Quantize > Low-bit tools runs these from the install folder)
    "ojon_ldlq.exe", "ojon_pooled_experts.exe", "ojon_table_pack.exe", "ojon_expert_prune.exe",
    "ojon_vocab_extend.exe", "ojon_grams_from_capture.exe"
)
foreach ($exe in $programs) {
    $built = Join-Path $TargetDir "release\$exe"
    if (-not (Test-Path $built)) { throw "$exe is not built: run without -SkipBuild" }
    Copy-Item $built $stage
}
# Package tracked resources only; never copy an entire dirty development directory.
$files = git ls-files -- data docs recipes assets packaging/windows ROADMAP.md LICENSE README.md USER_GUIDE.md
if ($LASTEXITCODE -ne 0) { throw "git ls-files failed" }
foreach ($file in $files) {
    $relative = $file -replace '^packaging/windows/', ''
    $destination = Join-Path $stage $relative
    New-Item -ItemType Directory -Force (Split-Path $destination) | Out-Null
    Copy-Item -LiteralPath (Join-Path $root $file) -Destination $destination
}
Compress-Archive -Path $stage -DestinationPath $zip
$hash = (Get-FileHash $zip -Algorithm SHA256).Hash
Set-Content -Path "$zip.sha256" -Value "$hash  $name.zip" -Encoding ascii
"{0}  ({1:N1} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)
"SHA256 $hash"
