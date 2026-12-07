param([switch]$Register, [string]$OutputDirectory)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$build = Join-Path $root "desktop/build"
$sdk = Join-Path $build "sdk"
$bundle = if ($OutputDirectory) { [IO.Path]::GetFullPath($OutputDirectory) } else { Join-Path $build "enterprise" }
$exe = Join-Path $bundle "PhoSca.exe"
if (!$OutputDirectory -and (Test-Path -LiteralPath $exe)) {
    try {
        $probe = [IO.File]::Open($exe, [IO.FileMode]::Open, [IO.FileAccess]::Write, [IO.FileShare]::None)
        $probe.Dispose()
    } catch [IO.IOException] {
        $bundle = Join-Path $build ("enterprise-" + [DateTime]::UtcNow.ToString("yyyyMMdd-HHmmss-fff"))
        $exe = Join-Path $bundle "PhoSca.exe"
    }
}
$ui = Join-Path $bundle "ui"
$version = "1.0.4022.49"
$compiler = Join-Path $env:WINDIR "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
$winforms = Join-Path $sdk "lib/net462/Microsoft.Web.WebView2.WinForms.dll"
$core = Join-Path $sdk "lib/net462/Microsoft.Web.WebView2.Core.dll"
$loader = Join-Path $sdk "build/native/x64/WebView2Loader.dll"

if (!(Test-Path -LiteralPath $loader) -or !(Test-Path -LiteralPath $winforms)) {
    New-Item -Path $sdk -ItemType Directory -Force | Out-Null
    $package = Join-Path $sdk "webview2.zip"
    Invoke-WebRequest -UseBasicParsing -Uri "https://api.nuget.org/v3-flatcontainer/microsoft.web.webview2/$version/microsoft.web.webview2.$version.nupkg" -OutFile $package
    Expand-Archive -LiteralPath $package -DestinationPath $sdk -Force
}

Push-Location (Join-Path $root "frontend")
try {
    if (!(Test-Path -LiteralPath "node_modules/vite/bin/vite.js")) {
        npm ci
        if ($LASTEXITCODE -ne 0) { throw "Frontend-Abhängigkeiten konnten nicht installiert werden." }
    }
    node node_modules/vite/bin/vite.js build --mode desktop --outDir $ui --emptyOutDir
    if ($LASTEXITCODE -ne 0) { throw "Die Oberfläche konnte nicht gebaut werden." }
    Copy-Item -LiteralPath "public/dm-serif-text.ttf" -Destination $ui
    Copy-Item -Path "public/*-LICENSE.txt" -Destination $ui
} finally { Pop-Location }

$icon = Join-Path $root "desktop/PhoSca.ico"
& $compiler /nologo /target:winexe /platform:x64 /codepage:65001 /utf8output "/out:$exe" "/win32icon:$icon" /reference:System.Web.Extensions.dll "/reference:$core" "/reference:$winforms" (Join-Path $root "desktop/PhoSca.cs") (Join-Path $root "desktop/FolderDialog.cs") (Join-Path $root "desktop/LocalBackend.cs")
if ($LASTEXITCODE -ne 0) { throw "PhoSca Enterprise konnte nicht gebaut werden." }
Copy-Item -LiteralPath $core, $winforms, $loader -Destination $bundle -Force
if (!$OutputDirectory) {
    Set-Content -LiteralPath (Join-Path $build "current-executable.txt") -Value $exe -Encoding utf8
}
if ($Register) {
    $programs = [Environment]::GetFolderPath([Environment+SpecialFolder]::Programs)
    $shortcutPath = Join-Path $programs "PhoSca Enterprise.lnk"
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    $shortcut.TargetPath = $exe
    $shortcut.WorkingDirectory = $bundle
    $shortcut.IconLocation = "$exe,0"
    $shortcut.Description = "PhoSca Enterprise"
    $shortcut.Save()
    Write-Host "PhoSca Enterprise wurde dem Startmenü hinzugefügt."
}
Write-Host $exe
