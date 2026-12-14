"""E2E check for the image Upscale action (Kandinsky ImageSR 2.0 on stable-diffusion.cpp).

Without the weights it checks the status route and that the refusals are plain; with them it upscales a small picture
2x through the app's own route and checks the size, the saved file and its metadata, then deletes the result. ``h`` is
the suite module; the function returns ``(status, reason, detail)`` for the suite's ``_check``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from e2e_phases.rtx4090_pass import _call

SIZE = (320, 240)


def _picture(path: Path) -> None:
    """A small colour gradient with a few hard edges, written without Pillow."""
    import struct
    import zlib

    width, height = SIZE
    rows = b"".join(
        b"\x00" + bytes(v for x in range(width) for v in ((x * 255) // width, (y * 255) // height, 255 if (x // 20 + y // 20) % 2 else 40))
        for y in range(height)
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def upscale_action(h: Any) -> tuple[str, str, dict[str, Any]]:
    code, status = _call(h, "GET", "/api/images/upscale")
    if code != 200 or not isinstance(status, dict):
        return "fail", f"/api/images/upscale HTTP {code}", {}
    if status.get("model", {}).get("scales") != [2, 4] or "installed" not in status:
        return "fail", f"unexpected status: {status}", {}
    code, _ = _call(h, "POST", "/api/images/upscale", {"path": "/nowhere/missing.png", "scale": 2})
    if code != 400:
        return "fail", f"a missing file answered HTTP {code}, expected 400", {}
    if not status.get("engineAvailable"):
        return "skip", "no sd binary here; the route and its refusal were checked", {}
    if not status.get("installed"):
        return "skip", "the upscaler is not downloaded (4.4 GB); the route and its refusal were checked", {}
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "e2e-upscale.png"
        _picture(source)
        code, body = _call(h, "POST", "/api/images/upscale", {"path": str(source), "scale": 2}, timeout=900.0)
    if code != 200 or not isinstance(body, dict):
        text = str(body)
        if h._is_memory_refusal(text) or (code == 503 and "memory" in text):
            return "skip", "host memory gate fired: " + text[:160], {}
        return "fail", f"HTTP {code} {text[:240]}", {}
    artifact = (body.get("artifacts") or [{}])[0]
    _call(h, "DELETE", f"/api/images/outputs/{artifact.get('artifactId')}")
    if (artifact.get("width"), artifact.get("height")) != (SIZE[0] * 2, SIZE[1] * 2):
        return "fail", f"wrong size: {artifact.get('width')}x{artifact.get('height')}", {}
    made = artifact.get("upscale") or {}
    if made.get("scale") != 2 or made.get("sourceName") != "e2e-upscale.png":
        return "fail", f"the saved picture does not say what it was made from: {made}", {}
    return "pass", "", {"seconds": artifact.get("durationSeconds")}
