"""The render plan: everything the assemble engine needs to make one film, already resolved.

The project store turns a project folder into a ``RenderPlan`` (absolute paths, absolute audio start
times plus, for anchored audio, the shot and offset the assembler places it by); the engine in ``assemble.py`` turns the plan into an MP4. The plan is
plain dataclasses with ``from_dict`` / ``to_dict`` so it can cross a process or a JSON file. Every
value is checked here, at the boundary, because a plan can be built from a ``project.json`` that came
from another machine or an agent: input paths must be absolute local regular files (never URLs, never
starting with ``-``, never with a line break), numbers must be finite and in range, and free text
that later reaches an ffmpeg filter is limited to printable characters.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

AUDIO_KINDS = ("music", "sfx", "voice", "import")
TRANSITION_TYPES = ("cut", "crossfade")
UPSCALE_METHODS = ("lanczos", "fast")

_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
# A URL or protocol prefix ("http:", "concat:", "file:"). One letter is a Windows drive ("C:\\").
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]+:")

MAX_METADATA_BYTES = 8192


class PlanError(ValueError):
    """A plan field is missing, out of range or unsafe. The message names the field."""


def _fail(where: str, message: str) -> PlanError:
    return PlanError(f"{where}: {message}")


def _check_path_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise _fail(where, "must be a non-empty path string")
    if any(ch in value for ch in "\n\r\x00"):
        raise _fail(where, "path must not contain a line break or NUL")
    if value.startswith("-"):
        raise _fail(where, "path must not start with '-'")
    if _SCHEME.match(value) or "://" in value:
        raise _fail(where, "must be a local file path, not a URL")
    if not Path(value).is_absolute():
        raise _fail(where, "path must be absolute")
    return value


def check_input_file(value: Any, where: str) -> str:
    """An absolute path to an existing regular file; returns it resolved."""
    text = _check_path_text(value, where)
    path = Path(text)
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise _fail(where, f"file not found: {path.name}") from exc
    if not resolved.is_file():
        raise _fail(where, f"not a regular file: {path.name}")
    return str(resolved)


def check_output_path(value: Any, where: str, suffix: str | None = None) -> str:
    text = _check_path_text(value, where)
    path = Path(text)
    if suffix and path.suffix.lower() != suffix:
        raise _fail(where, f"must end in {suffix}")
    if not path.parent.is_dir():
        raise _fail(where, "the folder for this path does not exist")
    if path.exists() and not path.is_file():
        raise _fail(where, "exists and is not a regular file")
    return text


def check_dir_path(value: Any, where: str) -> str:
    text = _check_path_text(value, where)
    path = Path(text)
    if path.exists() and not path.is_dir():
        raise _fail(where, "exists and is not a folder")
    return text


def _num(value: Any, where: str, *, lo: float | None = None, hi: float | None = None,
         lo_open: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _fail(where, "must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise _fail(where, "must be finite")
    if lo is not None and (number < lo or (lo_open and number == lo)):
        raise _fail(where, f"must be {'>' if lo_open else '>='} {lo}")
    if hi is not None and number > hi:
        raise _fail(where, f"must be <= {hi}")
    return number


def _int(value: Any, where: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _fail(where, "must be an integer")
    if not lo <= value <= hi:
        raise _fail(where, f"must be between {lo} and {hi}")
    return value


def _ident(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _ID.match(value):
        raise _fail(where, "must be 1 to 128 of A-Z a-z 0-9 _ . : -")
    return value


def _bool(value: Any, where: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(where, "must be true or false")
    return value


def _mapping(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _fail(where, "must be an object")
    return value


def _gain_db(value: Any, where: str) -> float:
    """A gain in dB; ``-inf`` (float or the string "-inf") means mute."""
    if value == "-inf" or (isinstance(value, float) and value == -math.inf):
        return -math.inf
    return _num(value, where, lo=-96.0, hi=24.0)


@dataclass
class Transition:
    type: str = "cut"
    seconds: float = 0.0

    @classmethod
    def from_dict(cls, data: Any, where: str) -> "Transition":
        if data is None:
            return cls()
        data = _mapping(data, where)
        kind = data.get("type", "cut")
        if kind not in TRANSITION_TYPES:
            raise _fail(f"{where}.type", f"must be one of {', '.join(TRANSITION_TYPES)}")
        seconds = _num(data.get("seconds", 0.0), f"{where}.seconds", lo=0.0, hi=10.0)
        if kind == "crossfade" and seconds <= 0:
            raise _fail(f"{where}.seconds", "a crossfade needs seconds > 0")
        return cls(type=kind, seconds=seconds if kind == "crossfade" else 0.0)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "seconds": self.seconds}


def _still(data: dict[str, Any], trim_out: Any, where: str) -> bool:
    still = _bool(data.get("still", False), f"{where}.still")
    if still and trim_out is None:
        raise _fail(f"{where}.trim_out", "a held picture needs its length (trim_out)")
    return still


def _spans(value: Any, where: str) -> list[tuple[float, float]]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > 100:
        raise _fail(where, "must be a list of at most 100 [start, end] pairs")
    out = []
    for i, pair in enumerate(value):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise _fail(f"{where}[{i}]", "must be [start, end]")
        a = _num(pair[0], f"{where}[{i}][0]", lo=0.0, hi=3600.0)
        b = _num(pair[1], f"{where}[{i}][1]", lo=a, hi=3600.0)
        out.append((a, b))
    return out


@dataclass
class ShotInput:
    id: str
    video: str
    hash: str
    trim_in: float = 0.0
    trim_out: float | None = None
    speed: float = 1.0
    native_sound_db: float = 0.0
    transition_in: Transition = field(default_factory=Transition)
    still: bool = False  # ``video`` is a picture held from trim_in to trim_out (the Editor's pictures)
    match_ref: str | None = None  # the shot whose colour this one is moved toward (``colour.py``); None: not matched
    # D0260: (start, end) seconds into the clip where it says its own lines; music and ambience dip under them
    speech: list[tuple[float, float]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any, where: str = "shot") -> "ShotInput":
        data = _mapping(data, where)
        trim_in = _num(data.get("trim_in", 0.0), f"{where}.trim_in", lo=0.0)
        trim_out = data.get("trim_out")
        if trim_out is not None:
            trim_out = _num(trim_out, f"{where}.trim_out", lo=trim_in, lo_open=True)
        return cls(
            id=_ident(data.get("id"), f"{where}.id"),
            video=check_input_file(data.get("video"), f"{where}.video"),
            hash=_ident(data.get("hash"), f"{where}.hash"),
            trim_in=trim_in,
            trim_out=trim_out,
            speed=_num(data.get("speed", 1.0), f"{where}.speed", lo=0.25, hi=4.0),
            native_sound_db=_gain_db(data.get("native_sound_db", 0.0), f"{where}.native_sound_db"),
            transition_in=Transition.from_dict(data.get("transition_in"), f"{where}.transition_in"),
            still=_still(data, trim_out, where),
            match_ref=_ident(data["match_ref"], f"{where}.match_ref") if data.get("match_ref") is not None else None,
            speech=_spans(data.get("speech"), f"{where}.speech"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "video": self.video, "hash": self.hash, "trim_in": self.trim_in,
            "trim_out": self.trim_out, "speed": self.speed,
            "native_sound_db": "-inf" if self.native_sound_db == -math.inf else self.native_sound_db,
            "transition_in": self.transition_in.to_dict(),
            **({"still": True} if self.still else {}),
            **({"match_ref": self.match_ref} if self.match_ref else {}),
            **({"speech": [[a, b] for a, b in self.speech]} if self.speech else {}),
        }


@dataclass
class AudioInput:
    id: str
    kind: str
    path: str
    start: float = 0.0
    duration: float | None = None
    trim_in: float = 0.0
    gain_db: float = 0.0
    fade_in: float = 0.0
    fade_out: float = 0.0
    duck: bool = False
    loop: bool = False
    # Audio anchored to a shot: the assembler starts it at that shot's rendered start plus the offset
    # (frame-exact), so it cannot drift from the picture; ``start`` is the fallback.
    anchor_shot: str | None = None
    anchor_offset: float = 0.0

    @classmethod
    def from_dict(cls, data: Any, where: str = "audio") -> "AudioInput":
        data = _mapping(data, where)
        kind = data.get("kind")
        if kind not in AUDIO_KINDS:
            raise _fail(f"{where}.kind", f"must be one of {', '.join(AUDIO_KINDS)}")
        duration = data.get("duration")
        if duration is not None:
            duration = _num(duration, f"{where}.duration", lo=0.0, lo_open=True, hi=24 * 3600)
        return cls(
            id=_ident(data.get("id"), f"{where}.id"),
            kind=kind,
            path=check_input_file(data.get("path"), f"{where}.path"),
            start=_num(data.get("start", 0.0), f"{where}.start", lo=0.0, hi=24 * 3600),
            duration=duration,
            trim_in=_num(data.get("trim_in", 0.0), f"{where}.trim_in", lo=0.0),
            gain_db=_num(data.get("gain_db", 0.0), f"{where}.gain_db", lo=-96.0, hi=24.0),
            fade_in=_num(data.get("fade_in", 0.0), f"{where}.fade_in", lo=0.0, hi=600.0),
            fade_out=_num(data.get("fade_out", 0.0), f"{where}.fade_out", lo=0.0, hi=600.0),
            duck=_bool(data.get("duck", kind == "music"), f"{where}.duck"),
            loop=_bool(data.get("loop", False), f"{where}.loop"),
            anchor_shot=_ident(data["anchor_shot"], f"{where}.anchor_shot") if data.get("anchor_shot") is not None else None,
            anchor_offset=_num(data.get("anchor_offset", 0.0), f"{where}.anchor_offset", lo=-3600.0, hi=24 * 3600),
        )

    def to_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id, "kind": self.kind, "path": self.path, "start": self.start,
            "duration": self.duration, "trim_in": self.trim_in, "gain_db": self.gain_db,
            "fade_in": self.fade_in, "fade_out": self.fade_out, "duck": self.duck, "loop": self.loop,
        }
        if self.anchor_shot is not None:
            out["anchor_shot"], out["anchor_offset"] = self.anchor_shot, self.anchor_offset
        return out


_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
FONT_SUFFIXES = (".ttf", ".otf", ".ttc")
LOGO_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
LOGO_CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
MAX_CARD_TEXT = 200
_FAMILY = re.compile(r"^[A-Za-z0-9 ]{0,64}\Z")
# Anything but a printable character or a plain space (control characters, line and paragraph separators, BOM).
_CARD_TEXT_BAD = re.compile(r"[\x00-\x1f\x7f-\x9f  ﻿]")


def _colour(value: Any, where: str) -> str:
    if not isinstance(value, str) or not _HEX.match(value):
        raise _fail(where, "must be a colour like #1A2B3C")
    return value.upper()


def _suffixed_file(value: Any, where: str, suffixes: tuple[str, ...]) -> str:
    path = check_input_file(value, where)
    if Path(path).suffix.lower() not in suffixes:
        raise _fail(where, f"must be one of {', '.join(suffixes)}")
    return path


@dataclass
class CardInput:
    """A title or end card: one line of text on a plain colour, in the brand typeface, with the logo above it.

    The text never reaches a filter: the assembler writes it to a file that ``drawtext`` reads with expansion
    off. It is still limited here to one printable line."""

    text: str
    seconds: float = 2.0
    background: str = "#000000"
    colour: str = "#FFFFFF"
    font_file: str | None = None
    logo: str | None = None
    font_family: str = ""  # the family inside ``font_file`` to use, when it is not the one the file opens as

    @classmethod
    def from_dict(cls, data: Any, where: str) -> "CardInput":
        data = _mapping(data, where)
        text = data.get("text", "")
        if not isinstance(text, str) or len(text) > MAX_CARD_TEXT or _CARD_TEXT_BAD.search(text):
            raise _fail(f"{where}.text", f"must be one printable line of at most {MAX_CARD_TEXT} characters")
        font = data.get("font_file")
        logo = data.get("logo")
        family = data.get("font_family", "")
        if not isinstance(family, str) or not _FAMILY.match(family):
            raise _fail(f"{where}.font_family", "must be a font's name")
        return cls(
            text=text.strip(),
            seconds=_num(data.get("seconds", 2.0), f"{where}.seconds", lo=0.5, hi=10.0),
            background=_colour(data.get("background", "#000000"), f"{where}.background"),
            colour=_colour(data.get("colour", "#FFFFFF"), f"{where}.colour"),
            font_file=_suffixed_file(font, f"{where}.font_file", FONT_SUFFIXES) if font is not None else None,
            logo=_suffixed_file(logo, f"{where}.logo", LOGO_SUFFIXES) if logo is not None else None,
            font_family=family,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "seconds": self.seconds, "background": self.background, "colour": self.colour,
                "font_file": self.font_file, "logo": self.logo, "font_family": self.font_family}


@dataclass
class LogoInput:
    """The brand logo drawn in a corner of every shot (not over the cards)."""

    path: str
    corner: str = "bottom-right"

    @classmethod
    def from_dict(cls, data: Any, where: str = "logo") -> "LogoInput":
        data = _mapping(data, where)
        corner = data.get("corner", "bottom-right")
        if corner not in LOGO_CORNERS:
            raise _fail(f"{where}.corner", f"must be one of {', '.join(LOGO_CORNERS)}")
        return cls(path=_suffixed_file(data.get("path"), f"{where}.path", LOGO_SUFFIXES), corner=corner)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "corner": self.corner}


@dataclass
class ColourInput:
    """The colour finish (``colour.py``): how far each shot with a ``match_ref`` moves toward it, the look on every
    shot, and the grain on the whole film."""

    match_strength: float = 0.0
    look: str = "none"
    grain: float = 0.0

    @classmethod
    def from_dict(cls, data: Any, where: str = "colour") -> "ColourInput":
        from backend_service.storyboard.colour import LOOKS

        data = _mapping(data, where)
        look = data.get("look", "none")
        if look not in LOOKS:
            raise _fail(f"{where}.look", f"must be one of {', '.join(LOOKS)}")
        return cls(match_strength=_num(data.get("match_strength", 0.0), f"{where}.match_strength", lo=0.0, hi=1.0),
                   look=look, grain=_num(data.get("grain", 0.0), f"{where}.grain", lo=0.0, hi=30.0))

    def to_dict(self) -> dict[str, Any]:
        return {"match_strength": self.match_strength, "look": self.look, "grain": self.grain}


@dataclass
class RenderPlan:
    width: int
    height: int
    fps: int
    out_path: str
    work_dir: str
    shots: list[ShotInput]
    preview: bool = False
    loudness_lufs: float | None = -16.0
    audio: list[AudioInput] = field(default_factory=list)
    metadata: dict[str, str] = field(default_factory=dict)
    captions_srt: str | None = None
    captions_style: dict[str, str] | None = None  # the burnt-in look (captions.check_look fields)
    stems_base: str | None = None  # write each audio lane as ``<stems_base>-stem-<lane>.wav`` (a full render only)
    upscale_to: tuple[int, int] | None = None  # scale the finished film to this size (lanczos) at the final encode
    # "fast": each shot goes through the AI upscaler to ``upscale_to`` and the film is joined at that size instead
    upscale_method: str = "lanczos"
    title_card: CardInput | None = None  # before the first shot (S15)
    end_card: CardInput | None = None  # after the last shot
    logo: LogoInput | None = None  # in a corner of every shot
    colour: ColourInput | None = None  # colour match, look and grain (B1490); None: the picture as it is
    native_gain_db: float = 0.0  # the clips' own sound as a layer, at the mix (B1491)
    # How far ducked lanes dip while a voice clip plays, from the voice clips' own times (B1491); None: the older
    # compressor keyed by the voice instead.
    duck_db: float | None = None

    @classmethod
    def from_dict(cls, data: Any) -> "RenderPlan":
        data = _mapping(data, "plan")
        width = _int(data.get("width"), "width", 16, 7680)
        height = _int(data.get("height"), "height", 16, 4320)
        if width % 2 or height % 2:
            raise _fail("width/height", "must be even (yuv420p)")
        shots_raw = data.get("shots")
        if not isinstance(shots_raw, list) or not shots_raw:
            raise _fail("shots", "must be a non-empty list")
        if len(shots_raw) > 500:
            raise _fail("shots", "at most 500 shots")
        shots = [ShotInput.from_dict(item, f"shots[{i}]") for i, item in enumerate(shots_raw)]
        audio_raw = data.get("audio", [])
        if not isinstance(audio_raw, list) or len(audio_raw) > 200:
            raise _fail("audio", "must be a list of at most 200 clips")
        audio = [AudioInput.from_dict(item, f"audio[{i}]") for i, item in enumerate(audio_raw)]
        for label, items in (("shots", shots), ("audio", audio)):
            ids = [item.id for item in items]
            if len(ids) != len(set(ids)):
                raise _fail(label, "ids must be unique")
        shot_ids = {shot.id for shot in shots}
        for i, clip in enumerate(audio):
            if clip.anchor_shot is not None and clip.anchor_shot not in shot_ids:
                raise _fail(f"audio[{i}].anchor_shot", "must name a shot in the plan")
        for i, shot in enumerate(shots):
            if shot.match_ref is not None and shot.match_ref not in shot_ids:
                raise _fail(f"shots[{i}].match_ref", "must name a shot in the plan")
        loudness = data.get("loudness_lufs", -16.0)
        if loudness is not None:
            loudness = _num(loudness, "loudness_lufs", lo=-70.0, hi=-5.0)
        metadata = _mapping(data.get("metadata", {}), "metadata")
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise _fail("metadata", "keys and values must be strings")
        if sum(len(k.encode()) + len(v.encode()) for k, v in metadata.items()) > MAX_METADATA_BYTES:
            raise _fail("metadata", f"must be at most {MAX_METADATA_BYTES} bytes")
        captions = data.get("captions_srt")
        if captions is not None:
            captions = check_input_file(captions, "captions_srt")
            if Path(captions).suffix.lower() != ".srt":
                raise _fail("captions_srt", "must be an .srt file")
        captions_style = data.get("captions_style")
        if captions_style is not None:
            from backend_service.storyboard.captions import check_look

            try:
                captions_style = check_look(captions_style)
            except ValueError as exc:
                raise _fail("captions_style", str(exc)) from exc
        stems_base = data.get("stems_base")
        if stems_base is not None:
            check_output_path(f"{stems_base}-stem.wav", "stems_base", ".wav")
        upscale_raw = data.get("upscale_to")
        upscale_to = None
        if upscale_raw is not None:
            if not isinstance(upscale_raw, (list, tuple)) or len(upscale_raw) != 2:
                raise _fail("upscale_to", "must be [width, height]")
            upscale_to = (_int(upscale_raw[0], "upscale_to", 16, 7680), _int(upscale_raw[1], "upscale_to", 16, 7680))
            if upscale_to[0] % 2 or upscale_to[1] % 2:
                raise _fail("upscale_to", "must be even (yuv420p)")
        upscale_method = data.get("upscale_method", "lanczos")
        if upscale_method not in UPSCALE_METHODS:
            raise _fail("upscale_method", f"must be one of {', '.join(UPSCALE_METHODS)}")
        cards = {key: CardInput.from_dict(data[key], key) if data.get(key) is not None else None
                 for key in ("title_card", "end_card")}
        logo = LogoInput.from_dict(data["logo"]) if data.get("logo") is not None else None
        return cls(
            width=width,
            height=height,
            fps=_int(data.get("fps"), "fps", 1, 120),
            preview=_bool(data.get("preview", False), "preview"),
            loudness_lufs=loudness,
            out_path=check_output_path(data.get("out_path"), "out_path", ".mp4"),
            work_dir=check_dir_path(data.get("work_dir"), "work_dir"),
            shots=shots,
            audio=audio,
            metadata=dict(metadata),
            captions_srt=captions,
            captions_style=captions_style,
            stems_base=stems_base,
            upscale_to=upscale_to,
            upscale_method=upscale_method,
            title_card=cards["title_card"],
            end_card=cards["end_card"],
            logo=logo,
            colour=ColourInput.from_dict(data["colour"]) if data.get("colour") is not None else None,
            native_gain_db=_num(data.get("native_gain_db", 0.0), "native_gain_db", lo=-60.0, hi=24.0),
            duck_db=_num(data["duck_db"], "duck_db", lo=0.0, hi=40.0) if data.get("duck_db") is not None else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width, "height": self.height, "fps": self.fps, "preview": self.preview,
            "loudness_lufs": self.loudness_lufs, "out_path": self.out_path, "work_dir": self.work_dir,
            "shots": [shot.to_dict() for shot in self.shots],
            "audio": [clip.to_dict() for clip in self.audio],
            "metadata": dict(self.metadata),
            "captions_srt": self.captions_srt,
            "captions_style": dict(self.captions_style) if self.captions_style else None,
            "stems_base": self.stems_base,
            "upscale_to": list(self.upscale_to) if self.upscale_to else None,
            "upscale_method": self.upscale_method,
            "title_card": self.title_card.to_dict() if self.title_card else None,
            "end_card": self.end_card.to_dict() if self.end_card else None,
            "logo": self.logo.to_dict() if self.logo else None,
            "colour": self.colour.to_dict() if self.colour else None,
            "native_gain_db": self.native_gain_db,
            "duck_db": self.duck_db,
        }

    def validate(self) -> "RenderPlan":
        """Re-run every check on a plan built in code rather than via ``from_dict``."""
        return RenderPlan.from_dict(self.to_dict())
