"""Colour matching and the film's finish (B1490): each shot's colour moved toward its scene's first shot, one light
look over every shot, and fine grain over the whole film. Our own code (numpy and ffmpeg filters), no colour library.

The match is a mean and spread transfer in CIE Lab (Reinhard style): a few frames of each clip are sampled small by
ffmpeg, their Lab mean and standard deviation are measured, and the shot's Lab values are stretched about its own
mean and shifted toward the reference's. Every shift and stretch is clamped, and then scaled by the chosen strength,
so a bad reference (a black frame, a night shot next to a day one) can move a shot only so far. The match and the
look become one 3D LUT per shot (a ``.cube`` file), applied by ffmpeg's ``lut3d`` inside the shot's own intermediate
encode: frames never pass through Python and no clip is encoded twice. Grain is ffmpeg's ``noise`` on luma in the
final encode. The user's clips are never changed; turning it all off gives the same intermediates as before.

Scenes: a run of shots that share a place (the first place reference a shot ticks). A shot that ticks no place stays
in the scene before it. A project with no places is one scene. The reference of a scene is its first shot in the
film; a shot can be given another reference, or left unmatched.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from backend_service.storyboard.media import check_there

if TYPE_CHECKING:  # pragma: no cover
    from backend_service.storyboard.models import Project
    from backend_service.storyboard.render_plan import RenderPlan, ShotInput

COLOUR_VERSION = 1  # bump to redo every colour-matched intermediate
LOOKS = ("none", "warm", "cool", "film", "vivid")
MATCH_STRENGTHS = {"off": 0.0, "light": 0.35, "medium": 0.6, "strong": 0.85}
GRAIN_AMOUNTS = {"off": 0, "fine": 5, "medium": 9}  # ffmpeg ``noise`` strength on luma (0 to 100)
LUT_SIZE = 17
SAMPLE_FRAMES = 8
SAMPLE_W, SAMPLE_H = 96, 54

# The furthest the match may move a shot before strength is applied (Lab units: L is 0 to 100, a and b about -100 to
# 100) and the stretch it may give each channel's spread.
MAX_SHIFT = np.array([10.0, 6.0, 6.0])
MAX_STRETCH = np.array([[0.75, 1.33], [0.7, 1.4], [0.7, 1.4]])


# ---------------------------------------------------------------------------------------------
# sRGB <-> Lab (D65)

_M_RGB_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]])
_M_XYZ_RGB = np.linalg.inv(_M_RGB_XYZ)
_WHITE = np.array([0.95047, 1.0, 1.08883])
_EPS, _KAPPA = 216 / 24389, 24389 / 27


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """``(..., 3)`` sRGB in 0 to 1 to CIE Lab."""
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _M_RGB_XYZ.T / _WHITE
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """CIE Lab to ``(..., 3)`` sRGB, clipped to 0 to 1."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f ** 3 > _EPS, f ** 3, (116 * f - 16) / _KAPPA) * _WHITE
    linear = np.clip(xyz @ _M_XYZ_RGB.T, 0.0, 1.0)
    rgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.power(linear, 1 / 2.4) - 0.055)
    return np.clip(rgb, 0.0, 1.0)


# ---------------------------------------------------------------------------------------------
# Measuring and the transfer


@dataclass(frozen=True)
class Stats:
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @classmethod
    def of(cls, rgb: np.ndarray) -> "Stats":
        lab = srgb_to_lab(np.asarray(rgb, dtype=np.float64).reshape(-1, 3))
        return cls(tuple(float(x) for x in lab.mean(axis=0)), tuple(float(x) for x in lab.std(axis=0)))  # type: ignore[arg-type]


@dataclass(frozen=True)
class Transfer:
    """Lab' = pivot + stretch * (Lab - pivot) + shift, per channel."""

    pivot: tuple[float, float, float]
    stretch: tuple[float, float, float]
    shift: tuple[float, float, float]

    def apply_lab(self, lab: np.ndarray) -> np.ndarray:
        pivot = np.array(self.pivot)
        return pivot + np.array(self.stretch) * (lab - pivot) + np.array(self.shift)


def transfer(target: Stats, reference: Stats, strength: float) -> Transfer:
    """The clamped move of ``target`` toward ``reference`` at ``strength`` (0 leaves it, 1 is the full clamped move)."""
    strength = float(min(1.0, max(0.0, strength)))
    t_mean, r_mean = np.array(target.mean), np.array(reference.mean)
    t_std, r_std = np.maximum(np.array(target.std), 1e-3), np.maximum(np.array(reference.std), 1e-3)
    ratio = np.clip(r_std / t_std, MAX_STRETCH[:, 0], MAX_STRETCH[:, 1])
    shift = np.clip(r_mean - t_mean, -MAX_SHIFT, MAX_SHIFT)
    stretch = 1.0 + strength * (ratio - 1.0)
    return Transfer(tuple(float(x) for x in t_mean), tuple(float(x) for x in stretch),  # type: ignore[arg-type]
                    tuple(float(x) for x in strength * shift))  # type: ignore[arg-type]


def _saturate(rgb: np.ndarray, amount: float) -> np.ndarray:
    luma = (rgb @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    return luma + amount * (rgb - luma)


def apply_look(rgb: np.ndarray, look: str) -> np.ndarray:
    """One light grade on sRGB in 0 to 1. Each look is kept small: it finishes a film, it does not restyle it."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if look == "warm":
        rgb = rgb * np.array([1.035, 1.0, 0.955])
    elif look == "cool":
        rgb = rgb * np.array([0.965, 1.0, 1.04])
    elif look == "film":  # lifted blacks, a softer top, a little less colour
        rgb = _saturate(0.03 + 0.94 * rgb, 0.9)
        rgb = rgb - 0.04 * np.maximum(rgb - 0.8, 0.0) / 0.2 * (rgb - 0.8)
    elif look == "vivid":  # a touch more contrast and colour
        smooth = rgb * rgb * (3 - 2 * rgb)
        rgb = _saturate(0.8 * rgb + 0.2 * smooth, 1.12)
    elif look != "none":
        raise ValueError(f"unknown look: {look}")
    return np.clip(rgb, 0.0, 1.0)


def apply(rgb: np.ndarray, move: Transfer | None, look: str) -> np.ndarray:
    """What the shot's LUT does to sRGB values in 0 to 1: the match, then the look."""
    out = np.asarray(rgb, dtype=np.float64)
    if move is not None:
        out = lab_to_srgb(move.apply_lab(srgb_to_lab(out)))
    return apply_look(out, look)


def cube_text(move: Transfer | None, look: str, size: int = LUT_SIZE) -> str:
    """A ``.cube`` 3D LUT of ``apply`` (red changes fastest, as the format asks)."""
    axis = np.linspace(0.0, 1.0, size)
    b, g, r = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    out = apply(grid, move, look)
    lines = ["TITLE \"ChaosEngineAI colour\"", f"LUT_3D_SIZE {size}", "DOMAIN_MIN 0 0 0", "DOMAIN_MAX 1 1 1"]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in out]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# Scenes and references (from the project)


def scenes(project: "Project", shot_ids: Sequence[str]) -> list[list[str]]:
    """The film's shots (``shot_ids``, in film order) grouped into scenes by the place they tick."""
    places = {r.id for r in project.references.places}
    groups: list[list[str]] = []
    current: str | None = None
    for shot_id in shot_ids:
        shot = project.shot(shot_id)
        place = next((r for r in (shot.referenceImages if shot else []) if r in places), None)
        if not groups or (place is not None and current is not None and place != current):
            groups.append([shot_id])
        else:
            groups[-1].append(shot_id)
        if place is not None:
            current = place
    return groups


def references(project: "Project", shot_ids: Sequence[str]) -> dict[str, str | None]:
    """Each film shot's reference shot id, or None when it is not matched (a scene's first shot, a shot set to
    not match, or matching off). A chosen reference that is not in the film falls back to the scene's first shot."""
    settings = project.export.colour
    out: dict[str, str | None] = {}
    in_film = set(shot_ids)
    for group in scenes(project, shot_ids):
        for shot_id in group:
            chosen = settings.shotRefs.get(shot_id)
            ref = chosen if chosen in in_film else group[0]
            off = settings.match == "off" or shot_id in settings.shotsOff or ref == shot_id
            out[shot_id] = None if off else ref
    return out


def plan_entries(project: "Project", shots: list[dict[str, Any]], preview: bool) -> dict[str, Any] | None:
    """Fill each render-plan shot's ``match_ref`` and return the plan's ``colour`` block (None when nothing is on)."""
    settings = project.export.colour
    strength = MATCH_STRENGTHS[settings.match]
    grain = 0 if preview else GRAIN_AMOUNTS[settings.grain]  # grain is lost in a small preview; the export has it
    refs = references(project, [s["id"] for s in shots]) if strength > 0 else {}
    for entry in shots:
        if refs.get(entry["id"]):
            entry["match_ref"] = refs[entry["id"]]
    if not refs or not any(refs.values()):
        strength = 0.0
    if strength == 0 and settings.look == "none" and grain == 0:
        return None
    return {"match_strength": strength, "look": settings.look, "grain": grain}


# ---------------------------------------------------------------------------------------------
# The render side


def shot_key_part(shot: "ShotInput", plan: "RenderPlan") -> list[Any]:
    """What a shot's colour adds to its intermediate's cache key; ``[]`` when it gets no LUT, so turning colour off
    keeps the names (and the cached files) every shot had before."""
    ref = shot_reference(shot, plan)
    colour = plan.colour
    if colour is None or (ref is None and colour.look == "none"):
        return []
    ref_part = [ref.hash, ref.trim_in, ref.trim_out, ref.still] if ref is not None else None
    return ["colour", COLOUR_VERSION, ref_part, round(colour.match_strength, 4) if ref else 0, colour.look]


def shot_reference(shot: "ShotInput", plan: "RenderPlan") -> "ShotInput | None":
    if plan.colour is None or plan.colour.match_strength <= 0 or not shot.match_ref or shot.match_ref == shot.id:
        return None
    return next((s for s in plan.shots if s.id == shot.match_ref), None)


def sample_rgb(exe: str, path: str, *, still: bool, start: float = 0.0, end: float | None = None,
               frames: int = SAMPLE_FRAMES) -> np.ndarray:
    """A few frames of a clip (or the picture) at ``SAMPLE_W`` x ``SAMPLE_H`` as ``(n, h, w, 3)`` floats in 0 to 1."""
    args = [exe, "-v", "error", "-nostdin", "-protocol_whitelist", "file,pipe"]
    vf = f"scale={SAMPLE_W}:{SAMPLE_H}:flags=area,format=rgb24"
    if still:
        args += ["-i", path, "-frames:v", "1"]
    else:
        length = max(0.04, (end if end is not None else start + 1.0) - start)
        args += ["-ss", f"{start:.4f}", "-t", f"{length:.4f}", "-i", path, "-frames:v", str(frames)]
        vf = f"fps={frames / length:.6f}," + vf
    args += ["-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    result = subprocess.run(args, capture_output=True, timeout=120, stdin=subprocess.DEVNULL)
    size = SAMPLE_W * SAMPLE_H * 3
    count = len(result.stdout) // size
    if result.returncode != 0 or count == 0:
        tail = result.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no frames"]
        raise RuntimeError(f"could not sample colours from {Path(path).name}: {tail[0]}")
    data = np.frombuffer(result.stdout[: count * size], dtype=np.uint8).reshape(count, SAMPLE_H, SAMPLE_W, 3)
    return data.astype(np.float64) / 255.0


class Finisher:
    """Per render: measures clips (cached on disk by content hash and trims) and writes each shot's LUT on demand,
    only for shots whose intermediate is not cached yet."""

    def __init__(self, plan: "RenderPlan", work: Path, exe: str, project: Path | None = None) -> None:
        """``project``: its folder, when it may be deleted meanwhile (a preview; a render holds it)."""
        self.plan, self.work, self.exe, self.project = plan, work, exe, project
        self.stats_dir = work / "colour-stats"
        self._stats: dict[str, Stats] = {}

    def stats(self, shot: "ShotInput") -> Stats:
        key = hashlib.sha256(json.dumps([COLOUR_VERSION, shot.hash, shot.trim_in, shot.trim_out, shot.still,
                                         SAMPLE_FRAMES]).encode()).hexdigest()[:32]
        if key in self._stats:
            return self._stats[key]
        cached = self.stats_dir / f"{key}.json"
        try:
            data = json.loads(cached.read_text(encoding="utf-8"))
            found = Stats(tuple(data["mean"]), tuple(data["std"]))  # type: ignore[arg-type]
        except (OSError, ValueError, KeyError, TypeError):
            rgb = sample_rgb(self.exe, shot.video, still=shot.still, start=shot.trim_in, end=shot.trim_out)
            found = Stats.of(rgb)
            if self.project is not None:
                check_there(self.project)
            try:
                self.stats_dir.mkdir(exist_ok=True)
            except FileNotFoundError:
                return found  # the project was deleted while its clip was read: nothing to keep
            part = cached.with_name(f"{key}.{uuid.uuid4().hex[:8]}.part")  # a reader never sees half a file
            part.write_text(json.dumps({"mean": found.mean, "std": found.std}), encoding="utf-8")
            try:
                part.replace(cached)
            finally:
                part.unlink(missing_ok=True)
        self._stats[key] = found
        return found

    def move_for(self, shot: "ShotInput") -> Transfer | None:
        ref = shot_reference(shot, self.plan)
        if ref is None:
            return None
        assert self.plan.colour is not None
        return transfer(self.stats(shot), self.stats(ref), self.plan.colour.match_strength)

    def lut_filter(self, shot: "ShotInput", name: str) -> str | None:
        """Write the shot's LUT as ``name`` in the work folder and return the filter that applies it, or None when the
        shot gets no colour change."""
        if not shot_key_part(shot, self.plan):
            return None
        assert self.plan.colour is not None
        (self.work / name).write_text(cube_text(self.move_for(shot), self.plan.colour.look), encoding="utf-8")
        return f"lut3d=file={name}:interp=tetrahedral"


def grain_filter(amount: float) -> str:
    """Fine moving grain on luma only, the same over every frame of the film."""
    return f"noise=c0s={int(round(amount))}:c0f=t"
