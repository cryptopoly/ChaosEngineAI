"""The Python under the engines that have a venv of their own (mflux, ltx-2-mlx, MTPLX, TensorFold).

A venv links to the Python it was made with. The packaged app's Python lives in the unpacked runtime, whose folder is
replaced by every app version, so a venv made with it dies at the next update. New venvs are therefore made with the
copy that stays (``voice_env._base_python``), and the ones made before that are moved onto it when the app starts.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

logger = logging.getLogger(__name__)

ADDON_VENVS = ("mflux-venv", "ltx2-venv", "mtplx-venv", "tensorfold-venv")
_UNPACKED_RUNTIME = "chaosengine-embedded-runtime"


def _on_unpacked_runtime() -> bool:
    return _UNPACKED_RUNTIME in str(sys.base_prefix)


def lasting_python() -> str:
    from backend_service.voice_env import _base_python

    return _base_python()


def installer_env() -> dict[str, str]:
    """``PYTHON`` for the install scripts in the packaged app. Elsewhere they pick one themselves."""
    return {"PYTHON": lasting_python()} if _on_unpacked_runtime() else {}


def python_is_gone(venv: Path) -> bool:
    """Whether ``venv`` is there but the Python it links to is not."""
    python = venv / "bin" / "python"
    return python.is_symlink() and not python.exists()


def python_gone_reason(engine: str, venv: Path) -> str | None:
    """Why an install that is still on disk no longer counts: an app update took the Python it was made with."""
    if not python_is_gone(venv):
        return None
    return f"{engine} no longer works: the Python it was installed with is gone. Install it again from the launch settings."


def repair_addon_venvs() -> None:
    """Move the engines' venvs that need it onto the Python that stays: no download, and no venv is ever deleted.

    One that cannot be moved keeps its files and reads as not installed once its Python is gone.
    """
    if not _on_unpacked_runtime():
        return
    root = Path.home() / ".chaosengine"
    venvs = [root / name for name in ADDON_VENVS if _needs_repair(root / name)]
    if not venvs:
        return
    try:
        python = lasting_python()
    except (OSError, RuntimeError):
        logger.warning("The engines' Python could not be copied", exc_info=True)
        return
    for venv in venvs:
        if _needs_repair(venv):  # an install may have replaced it during the copy
            _repair(venv, python)
    from backend_service.inference.capabilities import refresh_install_detection

    refresh_install_detection()


def _needs_repair(venv: Path) -> bool:
    try:
        made_with_the_runtime = _UNPACKED_RUNTIME in (venv / "pyvenv.cfg").read_text(encoding="utf-8")
    except OSError:
        return False
    return made_with_the_runtime or python_is_gone(venv)


def _repair(venv: Path, python: str) -> None:
    # The packages were built for one Python version and sit in a folder named after it.
    if not (venv / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages").is_dir():
        logger.warning("%s was made with another Python version and has to be installed again", venv.name)
        return
    from backend_service.inference._utils import _isolated_child_env

    config = venv / "pyvenv.cfg"
    old_config = config.read_bytes()
    # bin/python, python3 and python3.x: one links to the Python itself, the others to that one.
    old_links = {
        link: os.readlink(link)
        for link in (venv / "bin").glob("python*")
        if link.is_symlink() and os.path.isabs(os.readlink(link))
    }
    new_links: dict[Path, tuple[int, int]] = {}
    try:
        for link in old_links:
            _point(link, python)
            new_links[link] = _identity(link)
        # venv's own upgrade rewrites pyvenv.cfg, but leaves a link it finds, even a dead one: hence the lines above.
        for command in (
            [python, "-m", "venv", "--upgrade", "--without-pip", str(venv)],
            [str(venv / "bin" / "python"), "-c", "import sys; sys.exit(sys.prefix == sys.base_prefix)"],
        ):
            subprocess.run(command, check=True, capture_output=True, timeout=120, env=_isolated_child_env())
        logger.info("%s now runs on %s", venv.name, python)
    except (OSError, subprocess.SubprocessError):
        logger.warning("%s could not be repaired", venv.name, exc_info=True)
        with suppress(OSError):
            # The links of an install that started meanwhile must not go dead again.
            if _is_untouched(config, old_config, new_links):
                for link in new_links:
                    _point(link, old_links[link])
                config.write_bytes(old_config)


def _is_untouched(config: Path, old_config: bytes, new_links: dict[Path, tuple[int, int]]) -> bool:
    """Whether no install has started on the venv since the repair did. An install writes pyvenv.cfg anew, also when
    it keeps the links it finds; the repair's own upgrade names itself in that file."""
    text = config.read_bytes()
    return (text == old_config or b" --upgrade " in text) and all(_identity(link) == new for link, new in new_links.items())


def _identity(link: Path) -> tuple[int, int]:
    """Tells a link from another one with the same target."""
    info = link.lstat()
    return info.st_ino, info.st_mtime_ns


def _point(link: Path, target: str) -> None:
    """Replace ``link`` in one step, so it is never missing."""
    new = link.with_name(link.name + ".new")
    new.unlink(missing_ok=True)
    new.symlink_to(target)
    new.replace(link)
