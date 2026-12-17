"""Download a pinned Hugging Face dataset repo with as few HTTP requests as possible.

Repos with many small files trip the Hub's per-request rate limit when fetched file by file
(``snapshot_download``). For those we ``git fetch`` the pinned commit in one packfile with
large-file smudging off, then ``git lfs pull`` the large files through the LFS batch API.
Every path is verified against the pinned commit's tree (path and size) before the source
is marked fetched. Needs network; used only at bundle-build time.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import unicodedata
from pathlib import Path
from typing import Any

# each LFS object is its own CDN GET; repos can hold 100k+ small objects
LFS_TRANSFERS = int(os.environ.get("TRACE_DB_LFS_TRANSFERS", "32"))
GIT_MIN_SMALL_FILES = 50  # non-LFS files; each costs a resolver request via the Hub client


def _git(args: list[str], cwd: Path, token: str | None) -> None:
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    if token:  # via env, never argv or URL: keeps it out of `ps`, logs, errors and .git/config
        env |= {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.https://huggingface.co/.extraHeader",  # not the LFS CDN
            "GIT_CONFIG_VALUE_0": f"Authorization: Bearer {token}",
        }
    r = subprocess.run(["git", "-c", "core.longpaths=true", *args], cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode:
        err = r.stderr.strip().splitlines()[-3:]
        if token:
            err = [line.replace(token, "<token>") for line in err]
        raise RuntimeError(f"git {' '.join(args[:3])} exited {r.returncode}: {' | '.join(err)}")


def tree(repo: str, revision: str) -> dict[str, Any]:
    """path -> RepoFile for the pinned commit (one paginated API listing)."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile

    items = HfApi().list_repo_tree(repo, repo_type="dataset", revision=revision, recursive=True)
    return {f.path: f for f in items if isinstance(f, RepoFile)}


def _rmtree(p: Path, tries: int = 5) -> None:
    """``shutil.rmtree`` that retries: after a failed ``git lfs pull`` its transfers can still be writing into
    ``.git/lfs`` for a moment ("Directory not empty")."""
    for i in range(tries):
        try:
            shutil.rmtree(p)
            return
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def fetch_git(repo: str, revision: str, dest: Path, files: dict[str, Any], workers: int) -> None:
    from huggingface_hub import get_token

    token = get_token()
    tmp = dest.parent / (dest.name + ".gitclone")
    have = ""
    if (tmp / ".git").is_dir():
        have = subprocess.run(["git", "rev-parse", "HEAD"], cwd=tmp, capture_output=True, text=True).stdout.strip()
    if have != revision:
        # Start clean unless a clone of this exact commit is already checked out: then resume,
        # keeping the LFS objects it already holds (git lfs skips objects it has).
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        _git(["init", "-q"], tmp, None)
        _git(["remote", "add", "origin", f"https://huggingface.co/datasets/{repo}"], tmp, None)
        try:
            _git(["fetch", "-q", "--depth", "1", "origin", revision], tmp, token)
        except RuntimeError:  # server refused a by-sha shallow fetch
            _git(["fetch", "-q", "origin"], tmp, token)
        _git(["checkout", "-q", revision], tmp, token)
    if any(f.lfs is not None for f in files.values()):
        # LFS batch API: one request per batch of objects, outside the per-file resolver quota.
        try:
            _git(["-c", f"lfs.concurrenttransfers={LFS_TRANSFERS}", "lfs", "pull"], tmp, token)
        except RuntimeError as e:  # leftover pointers are refetched one by one in fetch_repo
            print("warn", repo, str(e)[:300], flush=True)
    _rmtree(tmp / ".git")
    dest.mkdir(parents=True, exist_ok=True)
    for p in sorted(tmp.rglob("*")):
        if p.is_file():
            out = dest / p.relative_to(tmp)
            out.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, out)
    shutil.rmtree(tmp)


def case_aliases(paths: list[str]) -> dict[str, str]:
    """Paths that collide on a case- or normalization-insensitive filesystem (macOS APFS).

    The first path of each colliding group (sorted) keeps its name; the others are stored as
    ``<path>.~case<i>``. The map (original -> stored) is recorded in ``.fetched.json``.
    """
    groups: dict[str, list[str]] = {}
    for p in sorted(paths):
        groups.setdefault(unicodedata.normalize("NFC", p).casefold(), []).append(p)
    out: dict[str, str] = {}
    for g in groups.values():
        for i, p in enumerate(g[1:], 1):
            out[p] = f"{p}.~case{i}"
    return out


def colliding(paths: list[str]) -> list[str]:
    """Every member of every colliding group (the files whose bytes a bulk fetch may have mixed up)."""
    aliases = case_aliases(paths)
    keys = {unicodedata.normalize("NFC", p).casefold() for p in aliases}
    return [p for p in paths if unicodedata.normalize("NFC", p).casefold() in keys]


def verify(dest: Path, files: dict[str, Any], aliases: dict[str, str] | None = None) -> list[str]:
    aliases = aliases or {}
    bad = []
    for path, f in files.items():
        p = dest / aliases.get(path, path)
        if not p.is_file() or p.stat().st_size != f.size:
            bad.append(path)
    return bad


def _fetch_one(repo: str, revision: str, path: str, out: Path) -> None:
    """Download one file to an exact local path via a private temp dir (no case clashes, no stale cache)."""
    import tempfile

    from huggingface_hub import hf_hub_download

    with tempfile.TemporaryDirectory(dir=out.parent.parent if out.parent.parent.exists() else None) as td:
        got = hf_hub_download(repo, path, repo_type="dataset", revision=revision, local_dir=td)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.unlink(missing_ok=True)
        os.replace(got, out)


def fetch_repo(repo: str, revision: str, dest: Path, workers: int) -> str:
    """Fetch one pinned repo into ``dest``; returns the method used. Raises on verification failure."""
    from huggingface_hub import snapshot_download

    files = tree(repo, revision)
    aliases = case_aliases(list(files))
    small = sum(f.lfs is None for f in files.values())
    method = "git" if small >= GIT_MIN_SMALL_FILES else "hub"
    if method == "git":
        fetch_git(repo, revision, dest, files, workers)
    else:
        snapshot_download(repo, repo_type="dataset", revision=revision, local_dir=dest, max_workers=workers)
    # Case-colliding files overwrote each other: fetch every member to its own stored name.
    for path in colliding(list(files)):
        _fetch_one(repo, revision, path, dest / aliases.get(path, path))
    # Stragglers (e.g. LFS pointers that .gitattributes left unsmudged): refetch one by one.
    for path in verify(dest, files, aliases):
        _fetch_one(repo, revision, path, dest / aliases.get(path, path))
    bad = verify(dest, files, aliases)
    if bad:
        raise RuntimeError(f"{repo}: {len(bad)} files missing or wrong size, e.g. {bad[:3]}")
    (dest / ".fetched.json").write_text(
        json.dumps({"repo": repo, "revision": revision, "files": len(files), "method": method, "case_aliases": aliases})
    )
    return method
