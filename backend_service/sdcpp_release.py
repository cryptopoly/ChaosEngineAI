"""stable-diffusion.cpp: the published build the app can install, who can use it, and which ``sd`` program runs (D0297).

The app's release bundles carry no ``sd``. Upstream publishes prebuilt archives of the commit the build scripts are
pinned to, so the app installs that one on request (``routes/setup/sdcpp.py``) into
``~/.chaosengine/sdcpp-installed-by-app/<release>-<kind>/``. A person's own build stays where the scripts put it, in
``~/.chaosengine/bin``, and is never touched.

Bumping the pin: ``REF`` must equal ``SDCPP_REF`` in ``scripts/build-sdcpp.sh`` (a test compares them). Then set
``BUILD`` to the number in the release's tag, copy every archive's name, size and digest from that release
(``gh api repos/leejet/stable-diffusion.cpp/releases/tags/<RELEASE>``; the Mac archive's name carries the build
machine's macOS version, so it changes), and read the limits below again in upstream's ``.github/workflows/build.yml``
at that commit. ``scripts/check-upstreams.py`` compares names, sizes and digests with the release.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend_service.helpers.atomic_file import write_atomic

REF = "400a53052b71177602590abfb33f8a39829d7d0a"
BUILD = 1352
RELEASE = f"master-{BUILD}-{REF[:7]}"
RELEASE_BASE = "https://github.com/leejet/stable-diffusion.cpp/releases/download"

# The Mac archive's programs carry "minos 26.0" (``otool -l``): upstream builds on GitHub's macOS 26 machine and sets
# no older target, so an older macOS refuses to start them.
MIN_MACOS = (26, 0)
# The Linux archives are built on Ubuntu 24.04 (``runs-on`` in build.yml), whose C library is glibc 2.39.
MIN_GLIBC = (2, 39)
# The oldest card in the Windows CUDA archive (``CMAKE_CUDA_ARCHITECTURES`` in build.yml starts at 61: GeForce GTX 10
# series). The Linux one starts at 50; those older cards stay on Vulkan there too.
MIN_COMPUTE = (6, 1)
# The CUDA archives are built with CUDA 12.8.1, whose release notes ask for these drivers (table 2, CUDA 12.x).
MIN_NVIDIA_DRIVER = {"win32": (528, 33), "linux": (525, 60, 13)}

# The archives stay on the disk while they are unpacked. The Mac one unpacks to 3.06 times its size, so 4.06 in all.
DISK_FACTOR = 5


@dataclass(frozen=True)
class Archive:
    name: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"{RELEASE_BASE}/{RELEASE}/{self.name}"


@dataclass(frozen=True)
class Build:
    kind: str  # "metal", "cuda" or "vulkan"
    device: str  # how ``sd-cli --list-devices`` names this build's graphics devices
    archives: tuple[Archive, ...]

    @property
    def download_bytes(self) -> int:
        return sum(archive.size for archive in self.archives)

    @property
    def disk_bytes(self) -> int:
        """Free space an install needs."""
        return self.download_bytes * DISK_FACTOR


MAC = Build("metal", "MTL", (
    Archive(f"sd-master-{REF[:7]}-bin-Darwin-macOS-26.7.3-arm64.zip", 49_982_121,
            "102e391f5a3cebfba1c31aa78d00bf3f26a6f5fcb013e5100797234af396a904"),
))
WINDOWS_CUDA = Build("cuda", "CUDA", (
    Archive(f"sd-master-{REF[:7]}-bin-win-cuda12-x64.zip", 469_140_199,
            "5418d1f04722f90dcbe6355371769899b677ada42e02af088ad62c6f86093b54"),
    Archive("cudart-sd-bin-win-cu12-x64.zip", 563_452_046,
            "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d"),
))
WINDOWS_VULKAN = Build("vulkan", "Vulkan", (
    Archive(f"sd-master-{REF[:7]}-bin-win-vulkan-x64.zip", 23_999_917,
            "8deed846e8ca3d3aff009f64bbde37b23719b9484e8fd091382640bfecce694a"),
))
LINUX_CUDA = Build("cuda", "CUDA", (  # published since master-1352 (upstream #2706); its CUDA runtime is inside
    Archive(f"sd-master-{REF[:7]}-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip", 1_110_108_999,
            "371de58a09cde25469771796e8d7fdd49d81d902bd8c722ec7bf110aa2abb4ef"),
))
LINUX_VULKAN = Build("vulkan", "Vulkan", (
    Archive(f"sd-master-{REF[:7]}-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip", 40_653_433,
            "62a5d3f3913ec80cda499c2d2bd52e6d2e49eff6aa021dfbb2a5aa2bb8193d61"),
))
BUILDS = (MAC, WINDOWS_CUDA, WINDOWS_VULKAN, LINUX_CUDA, LINUX_VULKAN)

# Why there is no build for a computer, by code. The screens have their own words for each code.
REASONS: dict[str, str] = {
    "macTooOld": "The ready-made build of stable-diffusion.cpp needs macOS 26 or newer.",
    "macIntel": "The app installs the ready-made build of stable-diffusion.cpp only on Macs with Apple silicon, "
                "and only when the app itself does not run through Rosetta.",
    "windowsArm": "There is no ready-made build of stable-diffusion.cpp for Windows on ARM.",
    "linuxArm": "There is no ready-made build of stable-diffusion.cpp for Linux on ARM.",
    "linuxTooOld": "The ready-made build of stable-diffusion.cpp needs a newer Linux system: glibc 2.39, as in "
                   "Ubuntu 24.04, Debian 13 or Fedora 40.",
    "noVulkanWindows": "The ready-made build of stable-diffusion.cpp needs a graphics driver with Vulkan, and none was "
                       "found. Install or update the driver of your graphics card.",
    "noVulkanLinux": "The ready-made build of stable-diffusion.cpp needs the Vulkan library, and it was not found. It is "
                     "the package libvulkan1 on Ubuntu and Debian, vulkan-loader on Fedora.",
    "unsupported": "There is no ready-made build of stable-diffusion.cpp for this computer.",
}


# ---------------------------------------------------------------------------
# Which build this computer can use
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Host:
    system: str  # sys.platform
    machine: str  # platform.machine(), lower case
    macos: tuple[int, ...] = ()
    glibc: tuple[int, ...] = ()  # empty when the C library is another one
    vulkan: bool = False
    nvidia: tuple[tuple[int, ...], tuple[int, ...]] | None = None  # (compute capability, driver version)


def _version(text: str | None) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text or ""))


def _glibc() -> tuple[int, ...]:
    try:
        name, _, version = (os.confstr("CS_GNU_LIBC_VERSION") or "").partition(" ")
    except (AttributeError, OSError, ValueError):
        return ()
    return _version(version) if name == "glibc" else ()


def has_vulkan() -> bool:
    """Whether the Vulkan loader is there. Graphics drivers put it on Windows, the distribution's package on Linux."""
    if sys.platform == "win32":
        return (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "vulkan-1.dll").is_file()
    try:
        ctypes.CDLL("libvulkan.so.1")
    except OSError:
        return False
    return True


_NVIDIA: list[tuple[tuple[int, ...], tuple[int, ...]]] = []


def _nvidia() -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """The compute capability and driver version of the card the program would use: of the discrete ones, it takes the
    one with the most free memory at that moment, the first on a tie (upstream's docs/guides/backend.md, "Automatic
    placement"; CUDA lists the fastest first). Remembered once a card is found; until then nvidia-smi is asked each
    time, so a driver installed meanwhile is noticed."""
    if not _NVIDIA:
        from backend_service.helpers.gpu import _SUBPROCESS_KWARGS  # noqa: PLC0415

        try:
            answer = subprocess.run(
                ["nvidia-smi", "--query-gpu=compute_cap,driver_version,memory.free", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, errors="replace", timeout=10, check=False, **_SUBPROCESS_KWARGS)
        except (OSError, subprocess.SubprocessError):
            return None
        rows = [[_version(value) for value in line.split(",")] for line in answer.stdout.splitlines()]
        cards = [(memory, compute, driver) for compute, driver, memory in (row for row in rows if len(row) == 3) if compute]
        if not cards:
            return None
        _, compute, driver = max(cards)
        _NVIDIA.append((compute, driver))
    return _NVIDIA[0]


def read_host() -> Host:
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        macos = _version(platform.mac_ver()[0])
        # macOS 26 calls itself 16 to a Python that was built with an older SDK; there was no other macOS 16.
        return Host("darwin", machine, macos=(26, *macos[1:]) if macos[:1] == (16,) else macos)
    if sys.platform == "win32":
        return Host("win32", machine, vulkan=has_vulkan(), nvidia=_nvidia())
    if sys.platform.startswith("linux"):
        return Host("linux", machine, glibc=_glibc(), vulkan=has_vulkan(), nvidia=_nvidia())
    return Host(sys.platform, machine)


def choose(host: Host) -> tuple[Build | None, str | None]:
    """``(build, None)`` for a computer the published archives run on, else ``(None, a code of REASONS)``."""
    x86 = host.machine in ("x86_64", "amd64")
    cuda = bool(host.nvidia and host.nvidia[0] >= MIN_COMPUTE
                and host.nvidia[1] >= MIN_NVIDIA_DRIVER.get(host.system, (10**6,)))
    if host.system == "darwin":
        if host.machine != "arm64":
            return None, "macIntel"
        return (MAC, None) if host.macos >= MIN_MACOS else (None, "macTooOld")
    if host.system == "win32":
        if not x86:
            return None, "windowsArm"
        if cuda:
            return WINDOWS_CUDA, None
        return (WINDOWS_VULKAN, None) if host.vulkan else (None, "noVulkanWindows")
    if host.system == "linux":
        if not x86:
            return None, "linuxArm"
        if host.glibc < MIN_GLIBC:
            return None, "linuxTooOld"
        if cuda:
            return LINUX_CUDA, None
        return (LINUX_VULKAN, None) if host.vulkan else (None, "noVulkanLinux")
    return None, "unsupported"


# ---------------------------------------------------------------------------
# What is installed, and which program runs
# ---------------------------------------------------------------------------


def _home() -> Path | None:
    # Windows has no HOME in a normal session.
    home = os.environ.get("HOME") or os.environ.get("USERPROFILE")
    return Path(home) if home else None


def install_root() -> Path:
    # Not "stable-diffusion.cpp": that is what a person's own ``git clone`` in ~/.chaosengine is called.
    return (_home() or Path.home()) / ".chaosengine" / "sdcpp-installed-by-app"


def program_name() -> str:
    return "sd-cli.exe" if os.name == "nt" else "sd-cli"


def read_record() -> dict[str, Any] | None:
    """What the app installed: ``folder``, ``build``, ``release`` and ``kind``; None when nothing usable is recorded."""
    if _home() is None:
        return None
    try:
        record = json.loads((install_root() / "install.json").read_text(encoding="utf-8"))
        folder = record["folder"]
        usable = Path(folder).name == folder and (install_root() / folder / program_name()).is_file()
        return record if usable and isinstance(record["build"], int) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_record(folder: Path, kind: str) -> None:
    write_atomic(install_root() / "install.json",
                 json.dumps({"folder": folder.name, "build": BUILD, "release": RELEASE, "kind": kind}, indent=2))


def own_build() -> Path | None:
    """The program the build scripts put into ``~/.chaosengine/bin``."""
    home = _home()
    for name in ("sd.exe", "sd") if home else ():
        path = home / ".chaosengine" / "bin" / name
        if path.exists():
            return path
    return None


def run_program(program: Path, flag: str, timeout: float) -> subprocess.CompletedProcess[str]:
    """Start ``sd`` with one flag and wait for its answer."""
    if sys.platform == "win32":
        # Without SEM_FAILCRITICALERRORS a missing DLL opens a dialog, and the start hangs until somebody closes it. The
        # program inherits the mode. It stays set: Microsoft asks every program to set it at its start.
        kernel32 = ctypes.windll.kernel32
        kernel32.SetErrorMode(kernel32.GetErrorMode() | 0x0001)
    return subprocess.run([str(program), flag], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, check=False)


def named_build() -> Path | None:
    """The program ``CHAOSENGINE_SDCPP_BIN`` names. Run from source, the desktop shell names the own build in it: that
    is still the own build."""
    named, own = os.environ.get("CHAOSENGINE_SDCPP_BIN"), own_build()
    return Path(named) if named and Path(named).exists() and not (own and os.path.samefile(named, own)) else None


def _starts(program: Path) -> bool | None:
    """Whether the program can run here, None while that is not known (``sd_starts``)."""
    from backend_service.sdcpp_image_runtime import sd_starts  # noqa: PLC0415

    return sd_starts(program)


def usable_record() -> dict[str, Any] | None:
    """``read_record``, or None when the program it names cannot run here (any more)."""
    record = read_record()
    return record if record and _starts(install_root() / record["folder"] / program_name()) is not False else None


def broken_build() -> Path | None:
    """A person's build that cannot run here, so it is passed over: the named one, else the own one."""
    return next((path for path in (named_build(), own_build()) if path and _starts(path) is False), None)


def own_build_outdated(own: Path) -> int | None:
    """The own build's number when it is older than a model in the catalogue needs, else None."""
    from backend_service.sdcpp_image_runtime import _MIN_SD_BUILDS, sd_build_number  # noqa: PLC0415

    number = sd_build_number(own)
    return number if number is not None and number < max(_MIN_SD_BUILDS.values(), default=0) else None


def resolve() -> tuple[str, Path] | None:
    """``(source, program)`` for the ``sd`` every picture, clip and upscale runs on, or None.

    1. ``bundled``: ``CHAOSENGINE_SDCPP_BIN``, set by a person or by the desktop shell for a copy inside the app.
    2. ``own``: a person's own build, which may be faster here, unless it is too old for a model in the
       catalogue and the installed one is newer. One that did not answer in time, as on a busy computer, is used only
       when there is no installed one.
    3. ``installed``: the build the app installed.

    One that cannot run here (without permission to, of another system, without a library it needs) is passed over.
    """
    own, named = own_build(), named_build()
    if named and _starts(named) is not False:
        return "bundled", named
    record = usable_record()
    starts = _starts(own) if own else False
    if starts or (starts is None and record is None):
        outdated = own_build_outdated(own) if record else None
        if outdated is None or outdated >= record["build"]:
            return "own", own
    return ("installed", install_root() / record["folder"] / program_name()) if record else None


def resolve_program() -> Path | None:
    found = resolve()
    return found[1] if found else None
