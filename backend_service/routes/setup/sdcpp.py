"""stable-diffusion.cpp: install, cancel and remove the published build (D0297).

A thread downloads the pinned archives for this computer (``sdcpp_release``: a file of the wrong size or SHA-256 is
not kept), unpacks them beside the build in use, starts the program and asks it for a graphics card, and only then
records the new folder in ``install.json``. Until that write the previous install stays the one that runs, so a
failed or cancelled install changes nothing. A cancelled download carries on where it stopped the next time.

Only what the installer can prove it made is ever deleted: the folders that carry its marker, and the archives it noted
in ``downloads``. Anything else in there is somebody's.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from backend_service import sdcpp_release as release
from backend_service.routes.setup.tensorfold_native import InstallError, safe_extract, sha256_file
from backend_service.video_upscale.quality_addon import InstallCancelled, download_file

router = APIRouter()

# A first start can be slow: a virus scanner reads the files, a Mac compiles its shaders.
_START_TIMEOUT_S = 180
# In every folder the installer makes. In ``downloads`` it holds the names of the archives, one per line, so those of an
# earlier version of the app are known too.
_MARKER = "made-by-chaosengineai.txt"
# In a folder until its build is recorded: the process id and start time of the copy of the app that is making it.
_MAKING = "being-made.txt"
_STARTED = time.time()
_DLL_NOT_FOUND = 0xC0000135  # Windows' exit code for a program whose libraries are missing
_NO_VISUAL_CPP = "Windows lacks the Microsoft Visual C++ runtime this program needs."


class SdcppInstallError(InstallError):
    """``code`` picks the screens' own words for it; the message is the English detail."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class _Job:
    phase: str = "idle"  # idle | downloading | unpacking | checking | done | error | cancelled
    bytes_done: int = 0
    bytes_total: int = 0
    error_code: str | None = None
    error: str | None = None
    started_at: float = 0.0
    finished_at: float = 0.0
    cancel: threading.Event = field(default_factory=threading.Event)

    def running(self) -> bool:
        return self.phase in ("downloading", "unpacking", "checking")

    def to_dict(self) -> dict[str, Any]:
        return {"phase": self.phase, "running": self.running(), "cancelling": self.running() and self.cancel.is_set(),
                "bytesDone": self.bytes_done, "bytesTotal": self.bytes_total,
                "errorCode": self.error_code, "error": self.error,
                "startedAt": self.started_at, "finishedAt": self.finished_at}


_JOB = _Job()
_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------


def _open(request: urllib.request.Request, timeout: float) -> Any:
    from backend_service.helpers.hub_http import ssl_context  # noqa: PLC0415

    return urllib.request.urlopen(request, timeout=timeout, context=ssl_context())  # noqa: S310 - the pinned address


def _disk_error(root: Path, needed: int) -> SdcppInstallError:
    return SdcppInstallError("disk", f"There is not enough free disk space: about {needed / 1e9:.1f} GB is needed in {root}.")


def _fetch(build: release.Build, root: Path) -> None:
    downloads = root / "downloads"
    # One of two archives can be complete already, from an install cancelled during the other.
    complete = [archive for archive in build.archives
                if (downloads / archive.name).is_file() and sha256_file(downloads / archive.name) == archive.sha256]
    needed = build.disk_bytes - sum(archive.size for archive in complete)
    if shutil.disk_usage(root).free < needed:
        raise _disk_error(root, needed)
    before = 0
    for archive in build.archives:
        target = downloads / archive.name

        def on_bytes(count: int, before: int = before) -> None:
            _JOB.bytes_done = before + count

        _note_archive(downloads, archive.name)
        if archive not in complete:
            try:
                download_file(archive.url, target, archive.size, archive.sha256,
                              opener=_open, on_bytes=on_bytes, cancel=_JOB.cancel)
            except RuntimeError as exc:
                cause = exc.__cause__
                if isinstance(cause, OSError) and cause.errno == errno.ENOSPC:
                    raise _disk_error(root, needed) from exc
                # A cause is a connection that failed; without one the file came down and is not the pinned one.
                raise SdcppInstallError("network" if cause else "checksum", str(exc)) from exc
        before += archive.size
        _JOB.bytes_done = before


def _keep(name: str) -> bool:
    """The program, its libraries and the licence texts; upstream's web server and its start scripts are not used."""
    return name == release.program_name() or name.endswith((".dll", ".dylib", ".txt")) or ".so" in name


def _unpack(archives: tuple[release.Archive, ...], downloads: Path, folder: Path) -> None:
    """Everything the program needs side by side in ``folder``, which is where it looks for its libraries."""
    for archive in archives:
        unpacked = folder / "unpacked"
        with (downloads / archive.name).open("rb") as opened:
            # Checked again on the open file that is unpacked: it may have been changed since its download.
            digest = hashlib.sha256()
            for block in iter(lambda: opened.read(1 << 20), b""):
                digest.update(block)
            if digest.hexdigest() != archive.sha256:
                raise SdcppInstallError("checksum", f"{archive.name} was changed after its download; it was not unpacked.")
            opened.seek(0)
            safe_extract(opened, unpacked)  # a zip can be read from an open file
        for path in list(unpacked.rglob("*")):
            # A link names a file beside it; it is moved as it is, also when that file has moved already.
            if (path.is_symlink() or path.is_file()) and _keep(path.name):
                path.replace(folder / path.name)
        shutil.rmtree(unpacked, ignore_errors=True)
    program = folder / release.program_name()
    if not program.is_file():
        raise SdcppInstallError("archive", f"The download holds no {release.program_name()}.")
    program.chmod(program.stat().st_mode | 0o755)


def _run(program: Path, flag: str) -> subprocess.CompletedProcess[str]:
    try:
        return release.run_program(program, flag, _START_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SdcppInstallError("start", f"The program did not start ({exc}).") from exc


def check_program(folder: Path, build: release.Build) -> None:
    """Start the program: it must be the pinned commit and find a graphics card, or the install is given up."""
    program = folder / release.program_name()
    for flag in ("--version", "--list-devices"):
        result = _run(program, flag)
        output = f"{result.stdout}\n{result.stderr}".strip()
        if result.returncode != 0:
            missing = re.search(r"error while loading shared libraries: ([^\s:]+)", output)
            if result.returncode & 0xFFFFFFFF == _DLL_NOT_FOUND:
                raise SdcppInstallError("visualCpp", _NO_VISUAL_CPP)
            if missing:
                raise SdcppInstallError("library", f"This system lacks {missing.group(1)}, which the program needs.")
            raise SdcppInstallError("start", f"The program did not start (exit code {result.returncode}). {output[-400:]}")
        if flag == "--version" and release.REF[:7] not in output:
            raise SdcppInstallError("start", f"The program is not build {release.BUILD}: it says {output[:200]!r}.")
    # One "name<TAB>description" line per device. The archives load the processor and graphics parts as separate
    # libraries, and one that cannot be loaded is only missing from this list.
    devices = [line for line in result.stdout.splitlines() if "\t" in line]
    if not any(line.startswith("CPU") for line in devices):
        if sys.platform == "win32":
            raise SdcppInstallError("visualCpp", _NO_VISUAL_CPP)
        raise SdcppInstallError("library", "A library its processor part needs is missing, most likely libgomp.so.1. " + output[-400:])
    if not any(line.startswith(build.device) for line in devices):
        raise SdcppInstallError("noGpu", "The program started but found no graphics card it can use. " + output[-400:])


def _busy() -> bool:
    """Whether a picture, clip or upscale is being made, which starts the program again for every picture."""
    from backend_service.progress import IMAGE_PROGRESS, VIDEO_PROGRESS  # noqa: PLC0415

    return bool(IMAGE_PROGRESS.snapshot()["active"] or VIDEO_PROGRESS.snapshot()["active"])


def _note_archive(downloads: Path, name: str) -> None:
    downloads.mkdir(exist_ok=True)
    noted = _noted_archives(downloads)
    if name not in noted:
        (downloads / _MARKER).write_text("\n".join([*noted, name]), encoding="utf-8")


def _noted_archives(downloads: Path) -> list[str]:
    try:
        return [name for name in (downloads / _MARKER).read_text(encoding="utf-8").splitlines() if name]
    except (OSError, ValueError):
        return []


def _archives(root: Path) -> list[Path]:
    """The archives the installer fetched, whole or in part."""
    downloads = root / "downloads"
    files = [downloads / f"{name}{end}" for name in _noted_archives(downloads) for end in ("", ".part")]
    return [path for path in files if path.parent == downloads and path.is_file()]


def _process(pid: int) -> str:
    import psutil  # noqa: PLC0415 - in the backend's base install

    return f"{pid} {psutil.Process(pid).create_time():.0f}"


def _made_by_another_copy(folder: Path) -> bool:
    """Whether another copy of the app, which still runs, is making this folder. The system gives the process id of one
    that ended to another program, which started later."""
    import psutil  # noqa: PLC0415

    try:
        pid, started = (folder / _MAKING).read_text(encoding="utf-8").split()
        now = _process(int(pid)).split()[1]
    except (OSError, ValueError, psutil.Error):
        return False
    return int(pid) != os.getpid() and abs(float(now) - float(started)) < 5  # Linux works it out from the clock


def _folders(root: Path) -> list[Path]:
    """The builds the installer unpacked, and what is left of an install that was killed."""
    return [path for path in root.glob("*") if not path.is_symlink() and path.name != "downloads"
            and (path / _MARKER).is_file() and not _made_by_another_copy(path)]


def _delete_folder(folder: Path) -> None:
    """The marker goes last: what cannot be deleted now (Windows holds a file in use) is still known the next time."""
    for path in folder.iterdir():
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.name != _MARKER:
            path.unlink()
    (folder / _MARKER).unlink(missing_ok=True)
    folder.rmdir()


def _delete_archives(root: Path) -> None:
    for path in _archives(root):
        path.unlink()
    (root / "downloads" / _MARKER).unlink(missing_ok=True)
    with suppress(OSError):  # not there, or it holds a file of somebody else
        (root / "downloads").rmdir()


def _tidy() -> None:
    """Delete what is left of a killed install, the build an install replaced before this start of the app (another copy
    of the app may use it until then), and the archives once the pinned build is installed (until then an install
    carries on from them). Not while something is being made: that may still start an older build."""
    if _busy():
        return
    root = release.install_root()
    folders = _folders(root)  # before the record is read: a build that another copy finishes in between is not listed
    record = release.read_record()
    try:
        replaced_before = (root / "install.json").stat().st_mtime < _STARTED
    except FileNotFoundError:
        replaced_before = True  # nothing is installed
    except OSError:
        return
    else:
        if record is None:  # it cannot be read, so any of the folders may be the installed build
            return
    for folder in folders:
        if record and folder.name == record["folder"]:
            continue
        if replaced_before or (folder / _MAKING).exists():
            with suppress(OSError):
                _delete_folder(folder)
    if record and record.get("release") == release.RELEASE:
        with suppress(OSError):
            _delete_archives(root)


def _works_already(build: release.Build, root: Path) -> bool:
    """Whether the pinned build for this computer is installed and passes the check of a new one. Another window, or a
    copy of the app, may have installed it since the screen that asks was drawn. One that did not start when the app
    asked is installed again: that answer is kept, so it would still count as broken."""
    record = release.usable_record()
    if record is None or (record.get("release"), record.get("kind")) != (release.RELEASE, build.kind):
        return False
    try:
        check_program(root / record["folder"], build)
    except SdcppInstallError:  # damaged since: installed again
        return False
    return True


def _install() -> None:
    build, reason = release.choose(release.read_host())
    if build is None:
        raise SdcppInstallError("unsupported", release.REASONS[reason or "unsupported"])
    root = release.install_root()
    root.mkdir(parents=True, exist_ok=True)

    def step(phase: str) -> None:
        if _JOB.cancel.is_set():
            raise InstallCancelled("Install cancelled.")
        _JOB.phase = phase

    step("checking")
    if _works_already(build, root):
        return
    step("downloading")
    _fetch(build, root)
    name = f"{release.RELEASE}-{build.kind}"
    folder, number = root / name, 2
    while folder.exists():  # a reinstall goes beside the one in use, which may be running
        folder, number = root / f"{name}-{number}", number + 1
    folder.mkdir()
    try:
        (folder / _MAKING).write_text(_process(os.getpid()), encoding="utf-8")
        (folder / _MARKER).write_text("ChaosEngineAI made this folder and deletes it when it is no longer needed.\n", encoding="utf-8")
        step("unpacking")
        _unpack(build.archives, root / "downloads", folder)
        step("checking")
        check_program(folder, build)
        step("checking")  # a cancel during the check
        release.write_record(folder, build.kind)
    except BaseException:
        with suppress(OSError):
            _delete_folder(folder)
        raise
    with suppress(OSError):
        (folder / _MAKING).unlink()
    _tidy()


def _worker() -> None:
    try:
        _install()
        _JOB.phase = "done"
    except InstallCancelled:
        _JOB.phase = "cancelled"
    except Exception as exc:  # noqa: BLE001 - shown on the screen
        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
            # Unpacking: the archives themselves are there.
            exc = _disk_error(release.install_root(), _JOB.bytes_total * (release.DISK_FACTOR - 1))
        # ``safe_extract`` raises a plain InstallError for an archive it will not unpack.
        code = getattr(exc, "code", None) or ("archive" if isinstance(exc, InstallError) else "other")
        _JOB.error_code, _JOB.error = str(code), str(exc) or type(exc).__name__
        _JOB.phase = "error"
    finally:
        _JOB.finished_at = time.time()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


def status() -> dict[str, Any]:
    if _LOCK.acquire(blocking=False):  # no install starts meanwhile
        try:
            if not _JOB.running():
                _tidy()
        finally:
            _LOCK.release()
    # Read before the disk is: an install that ends meanwhile still counts as running in this answer, so the screen asks
    # again. The other way round it was told "done" together with "nothing installed".
    job = _JOB.to_dict()
    root = release.install_root()
    build, reason = release.choose(release.read_host())
    record = release.usable_record()
    found = release.resolve()
    own, broken = release.own_build(), release.broken_build()
    folders = _folders(root)
    return {
        # What runs now: "bundled", "own" (a person's own build), "installed" (by this button), or nothing.
        "source": found[0] if found else None,
        "path": str(found[1]) if found else None,
        "installed": record is not None,
        # Something of this installer is on the disk, if only a download that was cut short.
        "removable": bool(folders or _archives(root)),
        # Whole builds are there, but none is used: the record that names the one to use is gone or damaged, or that one
        # does not start any more. Remove deletes them too.
        "unusedBuild": record is None and any(not (folder / _MAKING).exists() for folder in folders),
        "installedBuild": record["build"] if record else None,
        "pinnedBuild": release.BUILD,
        "updateAvailable": bool(build and record and record["build"] < release.BUILD),
        "ownBuildOutdated": release.own_build_outdated(own) if own and own != broken else None,
        # The path of a person's build that cannot run here, so it is not the one in use.
        "brokenOwnBuild": str(broken) if broken else None,
        "canInstall": build is not None,
        "reasonCode": reason,
        "reason": release.REASONS[reason] if reason else None,
        "kind": build.kind if build else None,
        "downloadBytes": build.download_bytes if build else None,
        "diskBytes": build.disk_bytes if build else None,
        # The other way, for people who have the app's source.
        "buildScript": "scripts\\build-sdcpp.ps1" if sys.platform == "win32" else "scripts/build-sdcpp.sh",
        "job": job,
    }


@router.get("/api/setup/sdcpp")
def get_sdcpp_status() -> dict[str, Any]:
    return status()


@router.post("/api/setup/sdcpp/install")
def install_sdcpp() -> dict[str, Any]:
    """Start the install; while one runs, a second call changes nothing and answers with the running one."""
    build, _reason = release.choose(release.read_host())
    with _LOCK:
        if not _JOB.running():
            _JOB.__init__()  # type: ignore[misc]
            _JOB.phase, _JOB.started_at = "downloading", time.time()
            _JOB.bytes_total = build.download_bytes if build else 0  # with the first answer: the screens show it
            threading.Thread(target=_worker, name="sdcpp-install", daemon=True).start()
    return status()


@router.post("/api/setup/sdcpp/cancel")
def cancel_sdcpp_install() -> dict[str, Any]:
    _JOB.cancel.set()
    return status()


@router.delete("/api/setup/sdcpp")
def remove_sdcpp() -> dict[str, Any]:
    """Remove what this installer put on the disk; a person's own build is somewhere else and stays."""
    with _LOCK:
        if _JOB.running():
            raise HTTPException(status_code=409, detail="stable-diffusion.cpp is being installed. Cancel that first.")
        if _busy():
            raise HTTPException(status_code=409, detail="A picture or clip is being made. Try again when it is done.")
        root = release.install_root()
        try:
            for path in (root / "install.json", *root.glob(".install-*.tmp")):  # with what a save that was killed left
                path.unlink(missing_ok=True)
            for folder in _folders(root):
                _delete_folder(folder)
            _delete_archives(root)
        except OSError as exc:
            raise HTTPException(status_code=409, detail=f"Some files could not be removed: {exc}") from exc
        with suppress(OSError):  # it holds something of somebody else
            root.rmdir()
        _JOB.__init__()  # type: ignore[misc]
    return status()
