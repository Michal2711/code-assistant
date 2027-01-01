"""Local copies of the chosen repositories."""
import os
import re
import subprocess
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path
from urllib.parse import quote

from assistant.config import DATA, REPOSITORIES

MAX_BYTES = 20_000_000
SUFFIXES = {".py", ".ipynb", ".ts", ".tsx", ".js", ".astro", ".md", ".toml", ".yaml", ".yml", ".sh"}
NAMES = {"Dockerfile", "Caddyfile", "requirements.txt"}


class NotPublic(Exception):
    """Visitors could not open links to such a repository, and its code should not be quoted."""


def git(*args: str, cwd: Path | None = None) -> str:
    # Large audio files and models are not needed, so Git LFS leaves only their pointers.
    environment = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0"}
    # Without saved passwords only public repositories can be read.
    done = subprocess.run(["git", "-c", "credential.helper=", *args], cwd=cwd, env=environment, capture_output=True, encoding="utf-8")
    if done.returncode and re.search("could not read Username|Repository not found|Authentication failed", done.stderr):
        raise NotPublic
    if done.returncode:
        raise RuntimeError(f"git {args[0]}: {done.stderr.strip()}")
    return done.stdout.strip()


def update(name: str) -> tuple[Path, str]:
    """Downloads the newest version and returns its folder and commit."""
    folder = DATA / "repositories" / name
    if not (folder / ".git").exists():
        git("clone", "--quiet", "--depth", "1", f"https://github.com/{REPOSITORIES.owner}/{name}.git", str(folder))
    else:
        git("fetch", "--quiet", "--depth", "1", "origin", "HEAD", cwd=folder)
        git("checkout", "--quiet", "--force", "--detach", "FETCH_HEAD", cwd=folder)
    return folder, git("rev-parse", "HEAD", cwd=folder)


def files(folder: Path) -> Iterator[tuple[str, str]]:
    """Paths and texts of the files worth searching. Only files kept in Git are read."""
    for path in git("ls-files", "-z", cwd=folder).split("\0"):
        file = folder / path
        if Path(path).suffix not in SUFFIXES and Path(path).name not in NAMES:
            continue
        if any(fnmatch(path, pattern) for pattern in REPOSITORIES.skip):
            continue
        if file.is_symlink() or not file.is_file() or file.stat().st_size > MAX_BYTES:
            continue
        yield path, file.read_text(encoding="utf-8", errors="replace")


def link(repo: str, commit: str, path: str, start: int | None, end: int | None) -> str:
    """Address of the exact lines. The commit keeps it right after later changes."""
    address = f"https://github.com/{REPOSITORIES.owner}/{repo}/blob/{commit}/{quote(path)}"
    return f"{address}#L{start}-L{end}" if start else address
