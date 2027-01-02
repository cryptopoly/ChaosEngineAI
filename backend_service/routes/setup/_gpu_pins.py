"""The versions the GPU runtime was tested with.

``backend_service/gpu_constraints.txt`` pins what the GPU runtime install brings; torch is pinned here and
tried first, with the newest build an index has as the fallback for a driver whose index lacks the pin. The
pins apply to the shipped setup (Windows and Linux, Python 3.12). Other hosts resolve as before.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

TORCH_PIN = "2.15.0"  # not 2.16: it removed torch.jit.script, which AudioSeal and spaCy still call (2026-12-30)
TORCHVISION_PIN = "0.29.2"  # the torchvision tested beside TORCH_PIN (it asks for torch 2.14 or newer)
TORCH_FLOOR_SPEC = "torch>=2.4.0"
CONSTRAINTS = Path(__file__).resolve().parents[2] / "gpu_constraints.txt"


def pins_apply(python_version: str | None) -> bool:
    return sys.platform in ("win32", "linux") and str(python_version or "").startswith("3.12.")


def torch_specs(python_version: str | None) -> list[str]:
    """What to ask pip for, in order: the tested torch, then whatever the indexes have."""
    pinned = [f"torch=={TORCH_PIN}"] if pins_apply(python_version) else []
    return [*pinned, TORCH_FLOOR_SPEC]


def constraint_flags(python_version: str | None) -> list[str]:
    return ["--constraint", str(CONSTRAINTS)] if pins_apply(python_version) else []


def pinned_names() -> set[str]:
    lines = CONSTRAINTS.read_text(encoding="utf-8").splitlines()
    return {line.split("==", 1)[0] for line in lines if "==" in line and not line.startswith("#")}


def _release(version: str) -> tuple[int, ...]:
    parts = []
    for part in version.split("+", 1)[0].split("."):
        if not part.isdigit():
            break
        parts.append(int(part))
    return tuple(parts)


def torchvision_spec(torch_version: str | None) -> str:
    """The torchvision that goes with a torch: the tested one for the pin, 0.(N + 15) up to torch 2.14, and the
    newest after that, since those builds accept any newer torch."""
    release = _release(torch_version or "")
    if release == _release(TORCH_PIN):
        return f"torchvision=={TORCHVISION_PIN}"
    if len(release) < 2 or release[0] != 2 or release[1] > 14:
        return "torchvision"
    return f"torchvision==0.{release[1] + 15}.*"


def torchvision_matches(extras_dir: Path, spec: str) -> bool:
    """True when ``extras_dir`` already holds the exact torchvision ``spec`` pins (``torchvision==X``).

    Every ``torchvision-*.dist-info`` there must carry that version (pip ``--target`` can leave an old one
    behind) and the package folder must exist. A spec without an exact version never matches.
    """
    name, sep, wanted = spec.partition("==")
    if name != "torchvision" or not sep or "*" in wanted or not (extras_dir / "torchvision").is_dir():
        return False
    versions = [
        entry.name[len("torchvision-"):-len(".dist-info")]
        for entry in extras_dir.glob("torchvision-*.dist-info")
    ]
    return bool(versions) and all(_release(v) == _release(wanted) for v in versions)


def install_torchvision(
    run_pip: Any, python: str, extras_dir: Path, index_url: str | None, torch_version: str | None,
) -> dict:
    """Put the matching torchvision beside torch, from the same index (None: PyPI), and return the attempt row.

    Image and video processors (and the fast video upscaler) import it. ``--no-deps`` keeps pip away from the
    torch just installed.
    """
    spec = torchvision_spec(torch_version)
    ok, output = run_pip(python, spec, extras_dir, index_url, ["--force-reinstall", "--no-deps"])
    return {"indexUrl": index_url, "phase": "torchvision", "package": spec, "ok": ok, "output": output[-2000:]}


def cap_to_tested_torch(latest: str, python_version: str | None) -> str:
    """``latest``, or the tested torch when ``latest`` is newer: an upgrade must not leave the tested set."""
    if not pins_apply(python_version) or _release(latest) <= _release(TORCH_PIN):
        return latest
    _, plus, local = latest.partition("+")
    return f"{TORCH_PIN}{plus}{local}"
