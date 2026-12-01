"""The environment for Setup install processes: on macOS, PATH also reaches the Homebrew folders (D0156).

An app opened from Finder gets launchd's short PATH (``/usr/bin:/bin:/usr/sbin:/sbin``), without
``/opt/homebrew/bin`` (Apple Silicon) or ``/usr/local/bin`` (Intel), so ``brew`` and the tools the install scripts
call (cmake, git from Homebrew) were not found. The two folders are appended, never prepended, and only when PATH
lacks them, so a user's own PATH order still wins. Other platforms get the environment unchanged.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping

HOMEBREW_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")


def with_homebrew_path(env: Mapping[str, str] | None = None, *, platform: str | None = None) -> dict[str, str]:
    """A copy of ``env`` (default ``os.environ``) whose PATH ends with the Homebrew folders it lacks, on macOS."""
    result = dict(os.environ if env is None else env)
    if (platform or sys.platform) != "darwin":
        return result
    entries = [entry for entry in result.get("PATH", "").split(":") if entry]
    missing = [folder for folder in HOMEBREW_BIN_DIRS if folder not in entries]
    if missing:
        result["PATH"] = ":".join(entries + missing)
    return result
