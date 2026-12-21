#Requires -Version 5.1
<#
.SYNOPSIS
  Installs kiln Studio (desktop app + CLI) into %LOCALAPPDATA%\Programs\kiln Studio
  and creates Desktop + Start Menu shortcuts with the native K icon.
#>
param(
    [switch]$NoDesktopShortcut,
    [switch]$BuildFromSource
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$InstallDir = Join-Path $env:LOCALAPPDATA "Programs\kiln Studio"
$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"

if ($BuildFromSource) {
    Write-Host "Building kiln & kiln-studio in release mode..." -ForegroundColor Cyan
    Push-Location $RepoRoot
    try {
        cargo install --path . --quiet
        if ($LASTEXITCODE -ne 0) { throw "cargo install failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

$SrcStudio = Join-Path $CargoBin "kiln-studio.exe"
$SrcCli = Join-Path $CargoBin "kiln.exe"
if (-not (Test-Path $SrcStudio)) {
    $TargetStudio = Join-Path $RepoRoot "target\release\kiln-studio.exe"
    $TargetCli = Join-Path $RepoRoot "target\release\kiln.exe"
    if (Test-Path $TargetStudio) {
        $SrcStudio = $TargetStudio
        $SrcCli = $TargetCli
    } else {
        throw "Could not find kiln-studio.exe in $CargoBin or target\release. Pass -BuildFromSource or run 'cargo install --path .' first."
    }
}

Get-Process -Name "kiln-studio", "kiln" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
Copy-Item $SrcStudio (Join-Path $InstallDir "kiln-studio.exe") -Force
if (Test-Path $SrcCli) {
    Copy-Item $SrcCli (Join-Path $InstallDir "kiln.exe") -Force
}

$InstalledExe = Join-Path $InstallDir "kiln-studio.exe"

# Ensure InstallDir is on user PATH for `kiln` CLI
$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($UserPath -notlike "*$InstallDir*") {
    $NewPath = if ([string]::IsNullOrWhiteSpace($UserPath)) { $InstallDir } else { "$UserPath;$InstallDir" }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
}

# Create Start Menu & Desktop shortcuts using Windows Script Host
$WshShell = New-Object -ComObject WScript.Shell
$StartMenuDir = Join-Path ([Environment]::GetFolderPath("Programs")) "kiln Studio"
New-Item -ItemType Directory -Force -Path $StartMenuDir | Out-Null

$Shortcuts = @(
    (Join-Path $StartMenuDir "kiln Studio.lnk")
)
if (-not $NoDesktopShortcut) {
    $Shortcuts += (Join-Path ([Environment]::GetFolderPath("Desktop")) "kiln Studio.lnk")
}

foreach ($LnkPath in $Shortcuts) {
    $sc = $WshShell.CreateShortcut($LnkPath)
    $sc.TargetPath = $InstalledExe
    $sc.WorkingDirectory = $InstallDir
    $sc.Description = "kiln Studio — Local LLM Playground & QLoRA Forge"
    $sc.IconLocation = "$InstalledExe,0"
    $sc.Save()
}

Write-Host "Installed kiln Studio to $InstallDir" -ForegroundColor Green
Write-Host "Created Start Menu & Desktop shortcuts." -ForegroundColor Green
