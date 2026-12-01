# Called from start_phosca.ps1 or a PowerShell session immediately before docker compose build.
param([switch]$Offline)

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
foreach ($name in @("GIT_COMMIT", "SOURCE_MODIFIED", "GITHUB_COMMIT", "GITHUB_BRANCH", "GITHUB_REPOSITORY")) {
    [Environment]::SetEnvironmentVariable("PHOSCA_$name", $null, "Process")
}
if (-not (Test-Path -LiteralPath (Join-Path $repoRoot ".git")) -or -not (Get-Command git -ErrorAction SilentlyContinue)) {
    return
}

function Read-GitOutput([string[]]$Arguments) {
    $ErrorActionPreference = "Continue"
    $output = & git --no-optional-locks -C $repoRoot @Arguments 2>$null
    if ($LASTEXITCODE -eq 0) { $output }
}

$head = Read-GitOutput @("rev-parse", "--verify", "HEAD")
if ($head -match '^[0-9a-f]{40}$') {
    $env:PHOSCA_GIT_COMMIT = $head
    $changes = Read-GitOutput @("status", "--porcelain", "--untracked-files=normal")
    if ($LASTEXITCODE -eq 0) {
        $env:PHOSCA_SOURCE_MODIFIED = ([bool]$changes).ToString().ToLowerInvariant()
    }
}
$origin = Read-GitOutput @("remote", "get-url", "origin")
if ($origin -notmatch '^(?:https://(?:[^/@]+@)?github\.com/|git@github\.com:|ssh://git@github\.com/)([a-z0-9][a-z0-9-]*/[a-z0-9_.-]+)/?$') { return }
$repository = $Matches[1] -replace '\.git$', ''
if (($repository -split '/')[1] -in @(".", "..")) { return }
$env:PHOSCA_GITHUB_REPOSITORY = $repository

if (-not $Offline) {
    # Query the default branch over HTTPS without prompting or exposing the origin URL.
    $oldPrompt = $env:GIT_TERMINAL_PROMPT
    $env:GIT_TERMINAL_PROMPT = "0"
    try {
        $publishedBranch = $null
        $publishedCommit = $null
        $refs = Read-GitOutput @("-c", "credential.interactive=false", "-c", "http.lowSpeedLimit=1",
            "-c", "http.lowSpeedTime=5", "ls-remote", "--symref", "https://github.com/$repository.git", "HEAD")
        foreach ($line in $refs) {
            if ($line -match '^ref:\s+refs/heads/([^\s]+)\s+HEAD$') { $publishedBranch = $Matches[1] }
            if ($line -match '^([0-9a-f]{40})\s+HEAD$') { $publishedCommit = $Matches[1] }
        }
        if ($publishedBranch -and $publishedCommit) {
            $env:PHOSCA_GITHUB_BRANCH = $publishedBranch
            $env:PHOSCA_GITHUB_COMMIT = $publishedCommit
            return
        }
    } finally {
        $env:GIT_TERMINAL_PROMPT = $oldPrompt
    }
}

$remoteHead = Read-GitOutput @("symbolic-ref", "--short", "refs/remotes/origin/HEAD")
if ($remoteHead -match '^origin/(.+)$') {
    $branch = $Matches[1]
} elseif ($repository -eq "Jamalo-TV/PhoSca") {
    $branch = "main"
} else {
    return
}
$remoteCommit = Read-GitOutput @("rev-parse", "--verify", "refs/remotes/origin/$branch")
if ($remoteCommit -match '^[0-9a-f]{40}$') {
    $env:PHOSCA_GITHUB_BRANCH = $branch
    $env:PHOSCA_GITHUB_COMMIT = $remoteCommit
}
