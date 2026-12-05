# Installs DocNevis as one program, on Windows, with nothing else to install:
#
#   powershell -ExecutionPolicy ByPass -c "irm https://github.com/docnevis/docnevis/releases/latest/download/install.ps1 | iex"
#
# $env:DOCNEVIS_VERSION = "0.1.0" picks a release (default: the latest);
# $env:DOCNEVIS_INSTALL_DIR the folder (default: %LOCALAPPDATA%\Programs\docnevis).
# Running it again updates DocNevis.
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$repo = "docnevis/docnevis"
$version = if ($env:DOCNEVIS_VERSION) { $env:DOCNEVIS_VERSION } else { "latest" }
$dir = if ($env:DOCNEVIS_INSTALL_DIR) { $env:DOCNEVIS_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "Programs\docnevis" }

# Windows on Arm runs the x86_64 program.
$name = "docnevis-x86_64-pc-windows-msvc.exe"
if ($env:DOCNEVIS_DOWNLOAD_URL) {
    $base = $env:DOCNEVIS_DOWNLOAD_URL
} elseif ($version -eq "latest") {
    $base = "https://github.com/$repo/releases/latest/download"
} else {
    $base = "https://github.com/$repo/releases/download/v$($version.TrimStart('v'))"
}

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("docnevis-" + [System.Guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    Write-Host "Downloading $name..."
    $exe = Join-Path $tmp "docnevis.exe"
    $sums = Join-Path $tmp "SHA256SUMS"
    Invoke-WebRequest -UseBasicParsing -Uri "$base/$name" -OutFile $exe
    Invoke-WebRequest -UseBasicParsing -Uri "$base/SHA256SUMS" -OutFile $sums
    $line = Get-Content $sums | Where-Object { $_ -match " $([regex]::Escape($name))$" } | Select-Object -First 1
    if (-not $line) { throw "SHA256SUMS lists no $name." }
    $expected = ($line -split " ")[0].ToLower()
    $actual = (Get-FileHash -Algorithm SHA256 $exe).Hash.ToLower()
    if ($actual -ne $expected) { throw "$name does not match its published checksum (got $actual, expected $expected)." }

    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    $target = Join-Path $dir "docnevis.exe"
    if (Test-Path $target) {
        # The earlier version unpacked itself on its first run; free that space.
        try { & $target self remove *> $null } catch { }
        try { & $target self cache dist --remove *> $null } catch { }
    }
    Move-Item -Force $exe $target
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

$installed = & $target --version
Write-Host "Installed $installed to $target"
$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not (($userPath -split ";") -contains $dir)) {
    [Environment]::SetEnvironmentVariable("Path", (($userPath, $dir) -join ";").TrimStart(";"), "User")
    Write-Host "Added $dir to your PATH; open a new terminal to run it as ``docnevis``."
}
