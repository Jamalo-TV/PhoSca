"""Build source shown in the owner dashboard. GitHub references are resolved before deployment."""

import os
from pathlib import Path
import re
import subprocess


_SHA = re.compile(r"[0-9a-f]{40}")
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+")
_GITHUB_ORIGIN = re.compile(r"(?:https://(?:[^/@]+@)?github\.com/|git@github\.com:|ssh://git@github\.com/)([^/]+/[^/]+)/?", re.I)


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=4, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.decode("utf-8", "replace").strip() if result.returncode == 0 else None


def build_version(pipeline_version: str) -> dict:
    local = os.environ.get("PHOSCA_GIT_COMMIT")
    dirty = {"true": True, "false": False}.get(os.environ.get("PHOSCA_SOURCE_MODIFIED", ""))
    remote = os.environ.get("PHOSCA_GITHUB_COMMIT")
    branch = os.environ.get("PHOSCA_GITHUB_BRANCH")
    repository = os.environ.get("PHOSCA_GITHUB_REPOSITORY")

    # Native development runs have no image metadata. Read only this checkout;
    # a source export nested inside another repository has no known revision.
    root = Path(__file__).resolve().parents[2]
    if local is None and (root / ".git").exists():
        local = _git(root, "rev-parse", "--verify", "HEAD")
        changes = _git(root, "status", "--porcelain", "--untracked-files=normal")
        dirty = None if changes is None else bool(changes)
        origin = _GITHUB_ORIGIN.fullmatch(_git(root, "remote", "get-url", "origin") or "")
        repository = origin[1].removesuffix(".git") if origin else None
        if repository:
            ref = _git(root, "symbolic-ref", "--short", "refs/remotes/origin/HEAD")
            branch = ref.removeprefix("origin/") if ref else None
            if not branch and repository.lower() == "jamalo-tv/phosca":
                branch = "main"
            remote = _git(root, "rev-parse", "--verify", f"refs/remotes/origin/{branch}") if branch else None

    local = local if _SHA.fullmatch(local or "") else None
    remote = remote if _SHA.fullmatch(remote or "") else None
    valid_repo = (_REPOSITORY.fullmatch(repository or "") and repository.split("/")[1] not in (".", ".."))
    return {
        "pipeline_version": pipeline_version,
        "git_commit": local,
        "source_modified": dirty if local else None,
        "github_commit": remote if valid_repo else None,
        "github_branch": (branch or None) if valid_repo else None,
        "github_commit_url": f"https://github.com/{repository}/commit/{remote}" if valid_repo and remote else None,
    }
