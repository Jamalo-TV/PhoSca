$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = $PSScriptRoot
$build = Join-Path $root "desktop/build"
$cache = Join-Path $build "package-downloads"
$name = "PhoSca-Windows-x64"
$revision = git -C $root rev-parse HEAD
if ($LASTEXITCODE -ne 0) { throw "Git-Revision fehlt." }
git -C $root diff --quiet HEAD -- build_desktop.ps1 build_windows_release.ps1 desktop backend frontend/src frontend/public frontend/enterprise.html frontend/package.json frontend/package-lock.json frontend/vite.config.js alembic alembic.ini models LICENSE
if ($LASTEXITCODE -ne 0) { throw "Die Eingabedateien für den Release-Build müssen eingecheckt sein." }
$output = Join-Path $build ("windows-" + $revision.Substring(0, 7) + "-" + [DateTime]::UtcNow.ToString("yyyyMMdd-HHmmss-fff"))
$bundle = Join-Path $output $name
$prerequisites = Join-Path $bundle "Prerequisites"
New-Item -ItemType Directory -Path $prerequisites, $cache -Force | Out-Null

$pythonArchive = "cpython-3.11.18+20261201-x86_64-pc-windows-msvc-install_only.tar.gz"
$pythonUrl = "https://github.com/astral-sh/python-build-standalone/releases/download/20261201/$pythonArchive"
$pythonHash = "d43c7fd5ee3382cc92cdc4f7de18d075f9d8354565a7d47b2ca8d83ae0750e0d"
$pythonPath = Join-Path $cache $pythonArchive
if (!(Test-Path -LiteralPath $pythonPath)) {
    Invoke-WebRequest -UseBasicParsing -Uri $pythonUrl -OutFile $pythonPath
}
if ((Get-FileHash -LiteralPath $pythonPath).Hash -ine $pythonHash) { throw "Python-Prüfsumme stimmt nicht." }
tar.exe -xf $pythonPath -C $bundle "--exclude=*.pdb" "--exclude=python/Lib/test"
if ($LASTEXITCODE -ne 0) { throw "Python konnte nicht entpackt werden." }

$installers = @{
    "MicrosoftEdgeWebView2RuntimeInstallerX64.exe" = "https://go.microsoft.com/fwlink/?linkid=2124701"
    "vc_redist.x64.exe" = "https://aka.ms/vc14/vc_redist.x64.exe"
}
foreach ($installer in $installers.Keys) {
    $path = Join-Path $cache $installer
    if (!(Test-Path -LiteralPath $path)) {
        Invoke-WebRequest -UseBasicParsing -Uri $installers[$installer] -OutFile $path
    }
    $signature = Get-AuthenticodeSignature -LiteralPath $path
    if ($signature.Status -ne "Valid" -or $signature.SignerCertificate.Subject -notmatch "CN=Microsoft Corporation(?:,|$)") {
        throw "Microsoft-Signatur für $installer konnte nicht geprüft werden."
    }
    Copy-Item -LiteralPath $path -Destination $prerequisites
}

$source = Join-Path $output "source.tar"
git -C $root archive --format=tar --output=$source HEAD backend/app backend/requirements.txt desktop/run_backend.py alembic alembic.ini models LICENSE
if ($LASTEXITCODE -ne 0) { throw "Das Quellcode-Archiv konnte nicht erstellt werden." }
tar.exe -xf $source -C $bundle
if ($LASTEXITCODE -ne 0) { throw "Das Quellcode-Archiv konnte nicht entpackt werden." }
Remove-Item -LiteralPath $source

# The desktop backend disables PaddleOCR and the optional deep-learning enhancements.
$requirements = Join-Path $bundle "backend/requirements.txt"
$desktopRequirements = Get-Content -LiteralPath $requirements | Where-Object {
    $_ -notmatch "^(paddleocr|torch|torchvision|realesrgan|facexlib|gfpgan|simple-lama-inpainting)([<>=\s]|$)"
}
Set-Content -LiteralPath $requirements -Value $desktopRequirements -Encoding ascii
$python = Join-Path $bundle "python/python.exe"
& $python -I -m pip --isolated install --disable-pip-version-check --no-cache-dir --no-compile --only-binary=:all: -r $requirements
if ($LASTEXITCODE -ne 0) { throw "Die Python-Abhängigkeiten konnten nicht installiert werden." }
& $python -I -m pip check
if ($LASTEXITCODE -ne 0) { throw "Die installierten Abhängigkeiten sind inkonsistent." }
& $python -I -c "import cv2, onnxruntime, pillow_heif, rawpy; assert 'CPUExecutionProvider' in onnxruntime.get_available_providers()"
if ($LASTEXITCODE -ne 0) { throw "Die nativen Python-Module konnten nicht geladen werden." }

& (Join-Path $root "build_desktop.ps1") -OutputDirectory $bundle
$sdk = Join-Path $build "sdk"
Copy-Item -LiteralPath (Join-Path $sdk "LICENSE.txt") -Destination (Join-Path $prerequisites "WebView2-SDK-LICENSE.txt")
Copy-Item -LiteralPath (Join-Path $sdk "NOTICE.txt") -Destination (Join-Path $prerequisites "WebView2-SDK-NOTICE.txt")

@'
PhoSca Enterprise für Windows 10/11 (x64)

1. Das gesamte ZIP-Archiv in einen lokalen Ordner entpacken.
2. PhoSca.exe im entpackten Ordner starten.
3. Falls WebView2 oder Visual C++ fehlt, den entsprechenden Microsoft-
   Offline-Installer unter Prerequisites starten und PhoSca erneut öffnen.

Python und die Scanmodelle sind enthalten. Die Datenbank und die Scans
liegen unter %LOCALAPPDATA%\PhoSca\production. Bewahre beim Aktualisieren
den entpackten Programmordner getrennt von deinen Arbeitsordnern auf.

Quellcode und Modellinformationen: https://github.com/Jamalo-TV/PhoSca
'@ | Set-Content -LiteralPath (Join-Path $bundle "START-HIER.txt") -Encoding utf8
Set-Content -LiteralPath (Join-Path $bundle "REVISION.txt") -Value $revision -Encoding ascii
$archive = Join-Path $output "$name.zip"
tar.exe -a -cf $archive -C $output $name
if ($LASTEXITCODE -ne 0) { throw "Das Release-ZIP konnte nicht erstellt werden." }
$exe = Copy-Item -LiteralPath (Join-Path $bundle "PhoSca.exe") -Destination $output -PassThru
Get-FileHash -LiteralPath $archive, $exe.FullName | ForEach-Object {
    "$($_.Hash.ToLowerInvariant())  $([IO.Path]::GetFileName($_.Path))"
} | Set-Content -LiteralPath (Join-Path $output "SHA256SUMS.txt") -Encoding ascii
Write-Host $output
