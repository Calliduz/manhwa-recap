# Build Manhwa Recap Studio Windows consumer distribution:
#   - dist\ManhwaRecapStudio\ManhwaRecapStudio.exe (standalone app folder)
#   - dist\ManhwaRecapStudio-0.1.0-win64-portable.zip (zero-install archive)
#   - dist\ManhwaRecapStudio-Setup-0.1.0-win64.exe (per-user installer, if Inno Setup 6 is installed)

$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$Version = "0.1.0"
$SpecPath = Join-Path $PSScriptRoot "manhwa_recap.spec"
$IssPath = Join-Path $PSScriptRoot "installer.iss"
$DistDir = Join-Path $RepoRoot "dist"
$AppDir = Join-Path $DistDir "ManhwaRecapStudio"
$AppExe = Join-Path $AppDir "ManhwaRecapStudio.exe"
$PortableZip = Join-Path $DistDir "ManhwaRecapStudio-$Version-win64-portable.zip"
$SetupExe = Join-Path $DistDir "ManhwaRecapStudio-Setup-$Version-win64.exe"

Push-Location $RepoRoot
try {
    Write-Host "==> Ensuring studio.ico exists..."
    python -c "from manhwa_recap.ui.launcher import ensure_studio_icon; print(ensure_studio_icon())"
    if ($LASTEXITCODE -ne 0) { throw "Failed to generate studio.ico" }

    Write-Host "==> Verifying PyInstaller is available..."
    $pyinstaller = Get-Command pyinstaller -ErrorAction SilentlyContinue
    if (-not $pyinstaller) {
        throw "PyInstaller not found. Install it with: pip install '.[build]'"
    }

    Write-Host "==> Building standalone app bundle via PyInstaller..."
    if (Test-Path $AppDir) { Remove-Item -Recurse -Force $AppDir }
    pyinstaller --noconfirm --clean $SpecPath
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed" }

    if (-not (Test-Path $AppExe)) {
        throw "Expected executable not found: $AppExe"
    }

    Write-Host "==> Packaging portable zip..."
    if (Test-Path $PortableZip) { Remove-Item -Force $PortableZip }
    Compress-Archive -Path $AppDir -DestinationPath $PortableZip -CompressionLevel Optimal

    Write-Host "==> Looking for Inno Setup 6 (ISCC.exe)..."
    $IsccCandidates = @(
        (Get-Command iscc -ErrorAction SilentlyContinue | ForEach-Object { $_.Source }),
        "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
        "C:\Program Files\Inno Setup 6\ISCC.exe",
        (Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe")
    ) | Where-Object { $_ -and (Test-Path $_) }

    $IsccExe = $IsccCandidates | Select-Object -First 1
    if ($IsccExe) {
        Write-Host "==> Compiling Windows installer with $IsccExe..."
        & $IsccExe $IssPath
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed" }
    } else {
        Write-Warning "Inno Setup 6 (ISCC.exe) not found. Skipping Setup.exe (portable zip is ready)."
        Write-Warning "Install with: winget install -e --id JRSoftware.InnoSetup"
    }

    Write-Host ""
    Write-Host "==> Build artifacts:"
    $artifacts = @($AppExe, $PortableZip)
    if (Test-Path $SetupExe) { $artifacts += $SetupExe }
    foreach ($art in $artifacts) {
        $item = Get-Item $art
        $mb = [Math]::Round($item.Length / 1MB, 1)
        $hash = (Get-FileHash -Path $art -Algorithm SHA256).Hash
        Write-Host "  $($item.Name)  ($mb MB)"
        Write-Host "    SHA256: $hash"
    }
} finally {
    Pop-Location
}
