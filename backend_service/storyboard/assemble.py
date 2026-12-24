"""Join and mix a Storyboard film from a ``RenderPlan`` with the pinned ffmpeg.

Two stages (home-studio plan 5.4). (1) Each shot becomes a cached intermediate in ``work_dir``: one
size, fps, ``yuv420p``, timebase and 48 kHz stereo PCM in a ``.mov``, with trims, speed and the
clip's own sound gain applied, named by a hash of everything that changes its bytes, so redoing one
shot re-renders only that shot. (2) Runs of hard cuts are joined losslessly with the concat demuxer;
crossfades are ``xfade`` / ``acrossfade`` between those runs; then one audio graph mixes the film's
own sound with the voice, effect and music lanes (music ducked under voice), normalises loudness and
writes the MP4. Every ffmpeg call is an argument list with its filter graph in a script file and the
process working directory set to ``work_dir``, so no plan path or text is ever spliced into a filter.
The pure graph builders and timing maths live in ``assemble_graphs`` (re-exported here).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from backend_service.storyboard import colour as colour_module, encoders, ffmpeg_bin, fonts
from backend_service.storyboard.assemble_graphs import (  # noqa: F401 - re-exported for callers and tests
    SAMPLE_RATE,
    CardLayout,
    Lane,
    LogoOverlay,
    _f,
    anchored_audio,
    atempo_chain,
    build_card_graph,
    build_mix_graph,
    clip_speech_spans,
    end_fade,
    video_end_fade,
    native_fade_filter,
    build_shot_graph,
    build_xfade_graphs,
    caption_force_style,
    card_cache_key,
    card_frames,
    card_layout,
    compute_join_offsets,
    concat_list,
    parse_loudnorm,
    placed_frames,
    shot_cache_key,
    shift_unanchored,
    shot_frames,
)
from backend_service.storyboard.cards import ass_card, needs_shaping, text_width
from backend_service.storyboard.media import replace_file
from backend_service.storyboard.render_plan import CardInput, RenderPlan, Transition

META_PREFIX = "chaosengine"  # same tag convention as helpers/output_metadata.py

ProgressCb = Callable[[str, float], None]

_BASE_FILTERS = {
    "trim", "setpts", "fps", "scale", "pad", "setsar", "format", "settb", "tpad", "atrim", "asetpts",
    "aresample", "aformat", "volume", "apad", "anullsrc", "amix", "adelay", "afade", "anull",
}


class RenderCancelled(Exception):
    """The caller set the cancel event; ffmpeg was stopped and no output was left behind."""


class RenderError(RuntimeError):
    """ffmpeg failed or lacks a filter; the message is meant for the user."""


class ShotRenderError(RenderError):
    """One shot stopped the render (VID-04): the export names it. ``unreadable``: nothing of its file could be read."""

    def __init__(self, shot_id: str, message: str, unreadable: bool = False) -> None:
        super().__init__(message)
        self.shot_id, self.unreadable = shot_id, unreadable


@contextmanager
def _in_shot(shot_id: str, unreadable: bool = False) -> Iterator[None]:
    """A failure in here is this shot's. A cancel, and ffmpeg itself missing, stay what they are."""
    try:
        yield
    except (ValueError, RenderError, subprocess.TimeoutExpired) as exc:
        raise ShotRenderError(shot_id, str(exc), unreadable) from exc


@dataclass
class RenderResult:
    path: str
    duration_s: float
    shots_rendered: int
    shots_cached: int
    ffmpeg_version: str
    warnings: list[str] = field(default_factory=list)
    loudness: dict[str, Any] | None = None
    stems: list[str] = field(default_factory=list)  # file names written next to the film


def _filter_script_flag() -> str:
    """The option that reads a filter graph from a file: ffmpeg 9 removed ``-filter_complex_script``; ``-/filter_complex`` (7.0+) is its replacement."""
    match = re.match(r"(\d+)", ffmpeg_bin.ffmpeg_version())
    return "-filter_complex_script" if match and int(match.group(1)) < 7 else "-/filter_complex"


# ---------------------------------------------------------------------------------------------
# Running ffmpeg


def _run(args: list[str], *, cwd: Path, expected_s: float, report: Callable[[float], None],
         cancel_event: threading.Event | None) -> str:
    """Run ffmpeg, feed ``-progress`` into ``report``, stop it on cancel. Returns stderr."""
    if cancel_event is not None and cancel_event.is_set():
        raise RenderCancelled()
    cmd = [ffmpeg_bin.ffmpeg_exe(), "-nostdin", "-y", "-hide_banner", "-nostats",
           "-progress", "pipe:1", *args]
    proc = subprocess.Popen(cmd, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    tail: deque[str] = deque(maxlen=400)
    reader = threading.Thread(target=lambda: tail.extend(proc.stderr), daemon=True)  # type: ignore[arg-type]
    reader.start()
    cancelled = threading.Event()

    def watch() -> None:
        while proc.poll() is None:
            if cancel_event.wait(0.05):  # type: ignore[union-attr]
                cancelled.set()
                proc.terminate()
                return

    watcher = None
    if cancel_event is not None:
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
    report(0.0)
    assert proc.stdout is not None
    for line in proc.stdout:
        key, _, value = line.strip().partition("=")
        if key == "out_time_us" and value.lstrip("-").isdigit() and expected_s > 0:
            report(max(0.0, min(1.0, int(value) / 1e6 / expected_s)))
        elif key == "progress" and value == "end":
            report(1.0)
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    reader.join(timeout=5)
    if watcher is not None:
        watcher.join(timeout=1)
    if cancelled.is_set() or (cancel_event is not None and cancel_event.is_set()):
        raise RenderCancelled()
    stderr = "".join(tail)
    if proc.returncode != 0:
        lines = [x.strip() for x in stderr.splitlines() if x.strip()]
        errors = [x for x in lines if re.search(r"error|invalid|no such|failed|not found|unable", x, re.I)]
        raise RenderError("ffmpeg failed: " + " | ".join((errors or lines)[-4:]))
    return stderr


def _codec_args(plan: RenderPlan) -> list[str]:
    """H.264 arguments for the chosen encoder (libx264 when the binary has it, else a platform encoder)."""
    return ffmpeg_bin.h264_args(plan.preview, width=plan.width, height=plan.height, fps=plan.fps)


# Every intermediate is already the film's size, rate and yuv420p, but their colour tags differ (a JPEG decodes as
# full range): a run of cuts joined by copy changes those tags midway, and rebuilding the filter graph there ended a
# following crossfade at that point, losing the rest of the film. Keep the graph; its format filter converts.
_NO_REINIT = ("-reinit_filter", "0")


def _inp(path: str, *pre: str) -> list[str]:
    return ["-protocol_whitelist", ffmpeg_bin.PROTOCOLS, *pre, "-i", path]


PRUNE_AFTER_S = 7 * 24 * 3600
# Cached intermediates and the scratch files of a run (``<run id>-...``), the only names this engine writes.
_WORK_NAME = re.compile(r"(?:(?:shot|card)-[0-9a-f]{32}\.mov|[0-9a-f]{10}-.+)")


def prune_intermediates(work: Path, keep: set[str], now: float | None = None) -> list[str]:
    """Remove intermediates this plan does not use that were last used more than 7 days ago.

    Every trim, speed or size change makes a new intermediate, so without this ``work_dir`` only grows.
    The age is the file's own time (when it was made); one the current plan uses is always kept.
    """
    cutoff = (now if now is not None else time.time()) - PRUNE_AFTER_S
    removed: list[str] = []
    try:
        entries = list(work.iterdir())
    except OSError:
        return removed
    for path in entries:
        try:
            if (path.name in keep or not _WORK_NAME.fullmatch(path.name) or path.is_symlink()
                    or not path.is_file() or path.stat().st_mtime >= cutoff):
                continue
            path.unlink()
            removed.append(path.name)
        except OSError:
            pass
    return removed


_SCRATCH_NAME = re.compile(r"[0-9a-f]{10}-.+")
_PARTIAL_NAME = re.compile(r"\..+\.partial-[0-9a-f]{6,10}(?:-\w+)?\.(?:mp4|wav)")


def remove_leftovers(work: Path, exports: Path) -> list[str]:
    """Delete what a killed render left behind: its run-id scratch files and half-written ``.partial`` outputs.

    Call it only when no render of this project is running (the render manager runs one at a time). The
    finished per-shot intermediates (``shot-<hash>.mov``) are kept: they are what a resumed render reuses.
    """
    removed: list[str] = []
    for folder, pattern in ((work, _SCRATCH_NAME), (exports, _PARTIAL_NAME)):
        try:
            entries = list(folder.iterdir())
        except OSError:
            continue
        for path in entries:
            try:
                if pattern.fullmatch(path.name) and path.is_file() and not path.is_symlink():
                    path.unlink()
                    removed.append(path.name)
            except OSError:
                pass
    return removed


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


# ---------------------------------------------------------------------------------------------
# The render


def _fade_frames(transition: Transition, fps: int) -> int:
    """Crossfade length in whole frames (at least one); 0 for a cut."""
    return max(1, round(transition.seconds * fps)) if transition.type == "crossfade" else 0


def _required_filters(plan: RenderPlan, has_voice_duck: bool) -> set[str]:
    needed = set(_BASE_FILTERS)
    if any(s.speed != 1.0 for s in plan.shots):
        needed.add("atempo")
    if any(s.transition_in.type == "crossfade" for s in plan.shots[1:]):
        needed |= {"xfade", "acrossfade", "null"}
    if plan.loudness_lufs is not None:
        needed.add("loudnorm")
    if has_voice_duck:
        needed |= {"volume", "asetnsamples"} if plan.duck_db is not None else {"sidechaincompress", "asplit"}
    if any(a.loop for a in plan.audio):
        needed.add("aloop")
    if plan.captions_srt:
        needed.add("subtitles")
    cards = [c for c in (plan.title_card, plan.end_card) if c is not None]
    if cards:
        needed |= {"color"}
    if plan.logo or any(c.logo for c in cards):
        needed |= {"overlay"}
    return needed  # drawtext is optional: without it a card shows its colour and logo, and the render says so


def intermediate_names(plan: RenderPlan) -> list[str]:
    """The cached per-shot file name of every shot, in order (the resume manifest lists these); with the fast
    upscale, each shot's upscaled file follows the list."""
    names = [f"shot-{shot_cache_key(s, plan)[:32]}.mov" for s in plan.shots]
    if _fast_upscale_size(plan) is not None:
        names += [_fast_name(name, _fast_upscale_size(plan)) for name in names]  # type: ignore[arg-type]
    return names


# A shot upscaler: (shot intermediate, file to write, (width, height), cancel event, report(fraction)) -> None.
ShotUpscaler = Callable[[Path, Path, tuple[int, int], "threading.Event | None", Callable[[float], None]], None]
FAST_UPSCALE_VERSION = 1  # bump to redo every upscaled shot


def _fast_upscale_size(plan: RenderPlan) -> tuple[int, int] | None:
    """The size each shot is upscaled to with the fast method, or None when the film is not upscaled that way."""
    return plan.upscale_to if plan.upscale_method == "fast" and plan.upscale_to and not plan.preview else None


def _fast_name(name: str, size: tuple[int, int]) -> str:
    from backend_service.catalog.video_upscale_models import DEFAULT_MODEL_ID

    payload = json.dumps([FAST_UPSCALE_VERSION, name, DEFAULT_MODEL_ID, list(size)], separators=(",", ":"))
    return f"shot-{hashlib.sha256(payload.encode()).hexdigest()[:32]}.mov"


def _default_shot_upscaler() -> ShotUpscaler:
    from backend_service.video_upscale.engine import UpscaleError
    from backend_service.video_upscale.storyboard_hook import shot_upscaler

    try:
        return shot_upscaler()
    except UpscaleError as exc:  # the add-on is not installed: say which install step, in the render's status
        raise RenderError(str(exc)) from exc


def _fast_upscale(plan: RenderPlan, names: list[str], work: Path, run_id: str, scratch: list[Path],
                  upscaler: ShotUpscaler | None, progress: ProgressCb, cancel_event: threading.Event | None) -> list[str]:
    """Each shot intermediate through the AI upscaler to the final size (cached by name, model and size)."""
    size = _fast_upscale_size(plan)
    assert size is not None
    out: list[str] = []
    for index, name in enumerate(names):
        target = work / _fast_name(name, size)
        out.append(target.name)
        if target.is_file() and target.stat().st_size > 0:
            progress("upscale", (index + 1) / len(names))
            continue
        if upscaler is None:
            upscaler = _default_shot_upscaler()
        tmp = work / f"{run_id}-{target.name}"
        scratch.append(tmp)
        try:
            upscaler(work / name, tmp, size, cancel_event,
                     lambda f, i=index: progress("upscale", (i + max(0.0, min(1.0, f))) / len(names)))
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise RenderCancelled() from exc
            raise ShotRenderError(plan.shots[index].id, f"The fast upscale stopped on shot {index + 1}: {exc}") from exc
        if cancel_event is not None and cancel_event.is_set():
            raise RenderCancelled()
        os.replace(tmp, target)
    return out


STEMS = (("voice", "voice"), ("music", "music"), ("sfx", "sfx"), ("import", "import"))


def _write_stems(plan: RenderPlan, work: Path, film_input: list[str], lanes: list[Lane], total_samples: int,
                 total: float, progress: ProgressCb, cancel_event: threading.Event | None,
                 warnings: list[str], native_fade: tuple[float, float] | None = None) -> list[str]:
    """Each audio lane as its own 48 kHz stereo WAV the length of the film, plus the shots' own sound.

    A stem is the lane's clips with their gain, fades, trims, loops and positions, and nothing else: no
    ducking (that depends on the voice lane), no loudness normalisation. A lane with no clips has no file.
    """
    assert plan.stems_base
    base = Path(plan.stems_base)
    shot_sound = [*film_input, *(["-af", native_fade_filter(native_fade)] if native_fade else []), "-map", "0:a"]
    jobs: list[tuple[str, list[str]]] = [("shot-sound", shot_sound)]
    scripts: list[Path] = []
    for kind, name in STEMS:
        mine = [lane for lane in lanes if lane.clip.kind == kind]
        if not mine:
            continue
        renumbered = [Lane(lane.clip, n + 1, lane.source_seconds) for n, lane in enumerate(mine)]
        graph_text, mix_warnings = build_mix_graph(renumbered, total_samples, None)
        warnings += [f"{name} stem: {w}" for w in mix_warnings]
        graph = work / f"{uuid.uuid4().hex[:10]}-stem-{name}.txt"
        graph.write_text(graph_text, encoding="utf-8")
        scripts.append(graph)
        args = ["-f", "lavfi", "-i", f"anullsrc=channel_layout=stereo:sample_rate={SAMPLE_RATE}"]
        for lane in renumbered:
            args += _inp(lane.clip.path)
        jobs.append((name, [*args, _filter_script_flag(), graph.name, "-map", "[aout]"]))
    written: list[str] = []
    try:
        for index, (name, args) in enumerate(jobs):
            final = base.with_name(f"{base.name}-stem-{name}.wav")
            tmp = base.with_name(f".{base.name}-stem-{name}.partial-{uuid.uuid4().hex[:6]}.wav")
            try:
                _run([*args, "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "2", "-map_metadata", "-1",
                      "-t", _f(total), "-f", "wav", str(tmp)], cwd=work, expected_s=total,
                     report=lambda f, i=index: progress("stems", (i + f) / len(jobs)), cancel_event=cancel_event)
                os.replace(tmp, final)
                written.append(final.name)
            finally:
                _unlink(tmp)
    finally:
        for path in scripts:
            _unlink(path)
    return written


def _file_stamp(path: str | None) -> str:
    """Name, size and time of a file a card uses, so a changed font or logo makes a new card."""
    if not path:
        return ""
    try:
        info = Path(path).stat()
    except OSError:
        return path
    return f"{path}:{info.st_size}:{int(info.st_mtime)}"


def _caption_fonts_dir(plan: RenderPlan, work: Path, run_id: str, scratch: list[Path]) -> str | None:
    """A work folder holding the caption font's file, for libass to find the brand typeface by name (None without one)."""
    family = (plan.captions_style or {}).get("font")
    return _fonts_dir(fonts.font_file(family) if family else None, work, f"{run_id}-fonts", scratch)


def _fonts_dir(path: str | None, work: Path, name: str, scratch: list[Path]) -> str | None:
    if not path:
        return None
    folder = work / name
    folder.mkdir(exist_ok=True)
    target = folder / f"caption{Path(path).suffix.lower()}"
    shutil.copyfile(path, target)
    scratch += [target, folder]
    return folder.name


def _render_card(card: CardInput, which: str, plan: RenderPlan, work: Path, run_id: str, script: Callable[[str, str], str],
                 scratch: list[Path], report: Callable[[float], None], cancel_event: threading.Event | None,
                 warnings: list[str]) -> tuple[str, int, bool]:
    """A title or end card as a cached intermediate like a shot's. Returns (file name, frames, made now)."""
    frames = card_frames(card, plan.fps)
    has_text = bool(card.text)
    # libass for the letters that ``drawtext`` puts in the wrong order, for one the font lacks, and for a font that is
    # not the first in its file (SF-02)
    by_libass = "ass" in ffmpeg_bin.ffmpeg_filters() and (
        needs_shaping(card.text) or bool(card.font_file and (card.font_family or fonts.lacks(card.font_file, card.text))))
    if has_text and not by_libass and "drawtext" not in ffmpeg_bin.ffmpeg_filters():
        warnings.append(f"The {which} card shows no text: this build of ffmpeg has no 'drawtext' filter.")
        has_text = False
    if not has_text:
        card = dataclasses.replace(card, text="")
    layout: CardLayout = card_layout(card, plan.width, plan.height, text_width(card.font_file, card.text),
                                     card.logo is not None)
    key = card_cache_key(card, plan, layout, _file_stamp(card.font_file) + (f":ass:{card.font_family}" if by_libass else ""), _file_stamp(card.logo))
    name = f"card-{key[:32]}.mov"
    target = work / name
    if target.is_file() and target.stat().st_size > 0:
        report(1.0)
        return name, frames, False
    text_name = font_name = None
    if by_libass:
        text_name = script(f"{which}-card.ass", ass_card(card, plan.width, plan.height, layout.font_size, layout.text_y))
        font_name = _fonts_dir(card.font_file, work, f"{run_id}-{which}-fonts", scratch)
    elif has_text:
        text_name = script(f"{which}-card.txt", card.text)  # drawtext reads it with expansion off
        if card.font_file:
            font_name = f"{run_id}-{which}-font{Path(card.font_file).suffix.lower()}"
            shutil.copyfile(card.font_file, work / font_name)
            scratch.append(work / font_name)
    args: list[str] = []
    logo_input = None
    if card.logo and layout.logo_height:
        args += _inp(card.logo)
        logo_input = 0
    graph = script(f"{which}-card-graph.txt", build_card_graph(card, plan, frames, layout, text_name, font_name, logo_input))
    tmp = work / f"{run_id}-{name}"
    scratch.append(tmp)
    _run([*args, _filter_script_flag(), graph, "-map", "[v]", "-map", "[a]", *_codec_args(plan), "-c:a", "pcm_s16le",
          "-map_metadata", "-1", "-f", "mov", tmp.name], cwd=work, expected_s=frames / plan.fps, report=report,
         cancel_event=cancel_event)
    os.replace(tmp, target)
    return name, frames, True


def _still_info(shot: Any) -> dict[str, Any]:
    """What ``probe`` says of a clip, for a held picture: as long as it is held, no sound of its own."""
    return {"duration": float(shot.trim_out), "has_audio": False, "has_video": True}


def _upright_still(path: str, work: Path, run_id: str, scratch: list[Path]) -> str:
    """The picture turned the way its EXIF orientation says (phone photos), as a scratch PNG; the picture itself
    when it needs no turn or cannot be read here. The user's file is never changed (it may be a hard link to it)."""
    try:
        from PIL import Image, ImageOps  # lazy: only for a held picture

        with Image.open(path) as img:
            if img.getexif().get(0x0112, 1) in (None, 1):
                return path
            upright = ImageOps.exif_transpose(img)
            target = work / f"{run_id}-upright-{len(scratch)}.png"
            upright.save(target, format="PNG")
    except Exception:  # noqa: BLE001 - ffmpeg reads the picture as it is
        return path
    scratch.append(target)
    return str(target)


def _colour_filters_check(plan: RenderPlan, warnings: list[str]) -> RenderPlan:
    """The plan without the colour parts this ffmpeg cannot do (said in the warnings), so the film still renders and
    no intermediate is cached under a colour it did not get."""
    colour = plan.colour
    if colour is None:
        return plan
    filters = ffmpeg_bin.ffmpeg_filters()
    match, look, grain = colour.match_strength, colour.look, colour.grain
    if (match > 0 or look != "none") and "lut3d" not in filters:
        warnings.append("Colour matching and the look were left out: this build of ffmpeg has no 'lut3d' filter.")
        match, look = 0.0, "none"
    if grain and "noise" not in filters:
        warnings.append("Grain was left out: this build of ffmpeg has no 'noise' filter.")
        grain = 0.0
    if match == 0 and look == "none" and not grain:
        return dataclasses.replace(plan, colour=None)
    return dataclasses.replace(plan, colour=dataclasses.replace(colour, match_strength=match, look=look, grain=grain))


def render(plan: RenderPlan, progress_cb: ProgressCb | None = None,
           cancel_event: threading.Event | None = None, shot_upscaler: ShotUpscaler | None = None) -> RenderResult:
    plan = plan.validate()
    progress = progress_cb or (lambda stage, fraction: None)
    warnings: list[str] = []
    work = Path(plan.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    plan = _colour_filters_check(plan, warnings)
    prune_intermediates(work, set(intermediate_names(plan)))
    if plan.captions_srt and "subtitles" not in ffmpeg_bin.ffmpeg_filters():
        warnings.append("Captions were not burned in: this build of ffmpeg has no 'subtitles' filter. "
                        "The .srt file is still written.")
        plan = dataclasses.replace(plan, captions_srt=None)
    out = Path(plan.out_path)
    inputs = {str(Path(s.video)) for s in plan.shots} | {a.path for a in plan.audio}
    brand_files = [plan.logo.path] if plan.logo else []
    for card in (plan.title_card, plan.end_card):
        if card is not None:
            brand_files += [p for p in (card.logo, card.font_file) if p]
    inputs |= set(brand_files)
    if plan.captions_srt:
        inputs.add(plan.captions_srt)
    if out.exists() and str(out.resolve()) in inputs:
        raise RenderError("out_path must not be one of the input files")

    has_voice = any(a.kind == "voice" for a in plan.audio)
    has_voice_duck = (has_voice or any(s.speech for s in plan.shots)) and any(a.duck and a.kind != "voice" for a in plan.audio)
    missing = ffmpeg_bin.missing_filters(_required_filters(plan, has_voice_duck))
    if missing:
        raise RenderError(f"The bundled ffmpeg lacks the filters this film needs: {', '.join(missing)}")

    run_id = uuid.uuid4().hex[:10]
    scratch: list[Path] = []
    out_tmp = out.with_name(f".{out.stem}.partial-{run_id}.mp4")

    def script(name: str, text: str) -> str:
        path = work / f"{run_id}-{name}"
        path.write_text(text, encoding="utf-8")
        scratch.append(path)
        return path.name

    try:
        # Stage 1: per-shot intermediates.
        infos, spans = [], []
        for shot in plan.shots:
            with _in_shot(shot.id, unreadable=True):
                infos.append(_still_info(shot) if shot.still else ffmpeg_bin.probe(shot.video))
                if not infos[-1]["has_video"]:
                    raise RenderError(f"shot {shot.id}: the file has no video stream")
            with _in_shot(shot.id):
                spans.append(shot_frames(shot, infos[-1]["duration"], plan.fps))
        own = [span[0] for span in spans]
        spans = [(frames, a, b) for frames, (_, a, b) in
                 zip(placed_frames(spans, [s.speed for s in plan.shots], plan.fps), spans)]
        # Check the crossfades fit before spending time on any intermediate.
        compute_join_offsets([s[0] / plan.fps for s in spans],
                             [_fade_frames(s.transition_in, plan.fps) / plan.fps for s in plan.shots])
        names, frames_list, rendered, cached = [], [], 0, 0
        finisher = colour_module.Finisher(plan, work, ffmpeg_bin.ffmpeg_exe()) if plan.colour else None
        for index, (shot, info, span) in enumerate(zip(plan.shots, infos, spans)):
            frames, src_in, src_out = span
            frames_list.append(frames)
            # A shot given a frame more or less than its own rounding (``placed_frames``) is its own cached file.
            name = f"shot-{shot_cache_key(shot, plan)[:32]}{'' if frames == own[index] else f'-{frames}f'}.mov"
            names.append(name)
            target = work / name
            report = lambda f, i=index: progress("shots", (i + f) / len(plan.shots))  # noqa: E731
            if target.is_file() and target.stat().st_size > 0:
                cached += 1
                report(1.0)
                continue
            colour_filter = None
            if finisher is not None:  # the shot's colour LUT, applied in this same encode
                lut = work / f"{run_id}-colour{index}.cube"
                scratch.append(lut)
                try:
                    colour_filter = finisher.lut_filter(shot, lut.name)
                except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                    raise ShotRenderError(shot.id, f"shot {shot.id}: the colour match could not read the clip ({exc})") from exc
            graph = script(f"shot{index}.txt", build_shot_graph(shot, plan, info["has_audio"], frames,
                                                                 src_in, src_out, colour_filter))
            tmp = work / f"{run_id}-{name}"
            scratch.append(tmp)
            source = _inp(shot.video)
            if shot.still:  # a picture, looped at the film's rate for as long as it is held
                source = _inp(_upright_still(shot.video, work, run_id, scratch), "-loop", "1", "-framerate",
                              str(plan.fps), "-t", _f(src_out))
            with _in_shot(shot.id):
                _run([*source, _filter_script_flag(), graph, "-map", "[v]", "-map", "[a]",
                      *_codec_args(plan), "-c:a", "pcm_s16le", "-map_metadata", "-1", "-f", "mov",
                      tmp.name], cwd=work, expected_s=frames / plan.fps, report=report,
                     cancel_event=cancel_event)
            os.replace(tmp, target)
            rendered += 1
        if _fast_upscale_size(plan) is not None:
            # Stage 1a: the fast AI upscale per shot; from here on the film is made at the final size, so cards,
            # the logo and burnt-in captions are drawn sharp at that size and no lanczos pass follows.
            names = _fast_upscale(plan, names, work, run_id, scratch, shot_upscaler, progress, cancel_event)
            width, height = plan.upscale_to  # type: ignore[misc]
            plan = dataclasses.replace(plan, width=width, height=height, upscale_to=None)
        transitions = [s.transition_in for s in plan.shots]
        fade_frames = [0] + [_fade_frames(t, plan.fps) for t in transitions[1:]]

        # Stage 1b: the title and end cards (S15) join the film by a cut, before and after the shots.
        lead = 0  # segments before the first shot
        for which, card in (("title", plan.title_card), ("end", plan.end_card)):
            if card is None:
                continue
            card_name, card_count, made = _render_card(card, which, plan, work, run_id, script, scratch,
                                                       lambda f: progress("shots", 1.0), cancel_event, warnings)
            rendered += int(made)
            cached += int(not made)
            if which == "title":
                names.insert(0, card_name)
                frames_list.insert(0, card_count)
                fade_frames = [0, 0, *fade_frames[1:]]
                lead = 1
            else:
                names.append(card_name)
                frames_list.append(card_count)
                fade_frames.append(0)
        title_s = frames_list[0] / plan.fps if lead else 0.0

        # Stage 2a: group runs of cuts; crossfade between groups.
        timing = compute_join_offsets([f / plan.fps for f in frames_list],
                                      [f / plan.fps for f in fade_frames])
        total_samples = round(timing.total * SAMPLE_RATE)
        shots_end_s = timing.starts[-1] if plan.end_card else timing.total
        groups: list[list[int]] = []
        for i in range(len(names)):
            if i == 0 or fade_frames[i] > 0:
                groups.append([i])
            else:
                groups[-1].append(i)

        def group_input(g: int, members: list[int]) -> list[str]:
            if len(members) == 1:
                return _inp(names[members[0]])
            listing = script(f"group{g}.txt", concat_list([names[i] for i in members]))
            return _inp(listing, *_NO_REINIT, "-f", "concat", "-safe", "1")

        if len(groups) == 1:
            film_input = group_input(0, groups[0])
        else:
            group_files = []
            for g, members in enumerate(groups):
                if len(members) == 1:
                    group_files.append(names[members[0]])
                    continue
                gfile = work / f"{run_id}-group{g}.mov"
                scratch.append(gfile)
                _run([*group_input(g, members), "-map", "0", "-c", "copy", "-f", "mov", gfile.name],
                     cwd=work, expected_s=sum(frames_list[i] for i in members) / plan.fps,
                     report=lambda f: progress("join", 0.2 * f), cancel_event=cancel_event)
                group_files.append(gfile.name)
            group_frames = [sum(frames_list[i] for i in members) for members in groups]
            video_graph, audio_graph = build_xfade_graphs(
                group_frames, [fade_frames[m[0]] for m in groups],
                [timing.starts[m[0]] for m in groups], plan.fps)
            args: list[str] = []
            for name in group_files:
                args += _inp(name, *_NO_REINIT)
            joined_v, joined_a, joined = (work / f"{run_id}-join{part}.mov" for part in ("v", "a", ""))
            scratch += [joined_v, joined_a, joined]
            _run([*args, _filter_script_flag(), script("xfade-v.txt", video_graph), "-map", "[vout]",
                  *_codec_args(plan), "-f", "mov", joined_v.name],
                 cwd=work, expected_s=timing.total, report=lambda f: progress("join", 0.2 + 0.6 * f),
                 cancel_event=cancel_event)
            _run([*args, _filter_script_flag(), script("xfade-a.txt", audio_graph), "-map", "[aout]",
                  "-c:a", "pcm_s16le", "-f", "mov", joined_a.name],
                 cwd=work, expected_s=timing.total, report=lambda f: progress("join", 0.8 + 0.15 * f),
                 cancel_event=cancel_event)
            _run([*_inp(joined_v.name), *_inp(joined_a.name), "-map", "0:v", "-map", "1:a", "-c", "copy",
                  "-f", "mov", joined.name], cwd=work, expected_s=timing.total,
                 report=lambda f: progress("join", 0.95 + 0.05 * f), cancel_event=cancel_event)
            film_input = _inp(joined.name)
        progress("join", 1.0)

        # Stage 2b: one audio mix graph over the joined film and the lanes.
        lane_args: list[str] = []
        lanes: list[Lane] = []
        placed = shift_unanchored(anchored_audio(plan.audio, [s.id for s in plan.shots],
                                                 timing.starts[lead:lead + len(plan.shots)]), title_s)
        for n, clip in enumerate(placed):
            info = ffmpeg_bin.probe(clip.path)
            if not info["has_audio"]:
                raise RenderError(f"audio {clip.id}: the file has no audio stream")
            lanes.append(Lane(clip, n + 1, info["duration"]))
            lane_args += _inp(clip.path)
        captions_name = captions_fonts = None
        if plan.captions_srt:
            captions_name = f"{run_id}-captions.srt"
            shutil.copyfile(plan.captions_srt, work / captions_name)
            scratch.append(work / captions_name)
            captions_fonts = _caption_fonts_dir(plan, work, run_id, scratch)
        logo = None
        if plan.logo:
            lane_args += _inp(plan.logo.path)
            cards = plan.title_card is not None or plan.end_card is not None
            logo = LogoOverlay(len(lanes) + 1, plan.logo.corner, plan.width, plan.height,
                               title_s if cards else None, shots_end_s if cards else None)

        # D0260: where the clips say their own lines, in film seconds (music and ambience dip there)
        speech_spans = clip_speech_spans(plan.shots, timing.starts[lead:lead + len(plan.shots)])
        native_fade = None
        if plan.shots:
            last = lead + len(plan.shots) - 1
            native_fade = end_fade(plan.shots[-1], timing.starts[last], shots_end_s)
        # A final film without an end card ends on a fade to black over the same stretch as the sound's fade, so
        # the picture does not hold on a bright frame while the sound dies away. A preview keeps its fast copy.
        video_fade = (video_end_fade(timing.starts[lead + len(plan.shots) - 1], shots_end_s)
                      if plan.shots and not plan.preview and plan.end_card is None else None)
        loudness: dict[str, Any] | None = None
        target = plan.loudness_lufs
        loudnorm = None
        if target is not None:
            base = f"loudnorm=I={_f(target)}:TP=-1.5:LRA=11"
            if plan.preview:
                loudnorm = base
                loudness = {"passes": 1, "target_lufs": target}
            else:
                graph_text, _ = build_mix_graph(lanes, total_samples, f"{base}:print_format=json",
                                                     native_fade=native_fade, duck_db=plan.duck_db,
                                                     native_gain_db=plan.native_gain_db, speech_spans=speech_spans)
                graph = script("measure.txt", graph_text)
                stderr = _run([*film_input, *lane_args, _filter_script_flag(), graph,
                               "-map", "[aout]", "-f", "null", "-"], cwd=work, expected_s=timing.total,
                              report=lambda f: progress("measure", f), cancel_event=cancel_event)
                measured = parse_loudnorm(stderr) or {}
                keys = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
                try:
                    values = [float(measured[k]) for k in keys]
                except (KeyError, ValueError):
                    values = []
                if len(values) == len(keys) and all(math.isfinite(v) for v in values):
                    i, tp, lra, thresh, offset = values
                    loudnorm = (f"{base}:measured_I={_f(i)}:measured_TP={_f(tp)}:measured_LRA={_f(lra)}:"
                                f"measured_thresh={_f(thresh)}:offset={_f(offset)}:linear=true:"
                                f"print_format=json")
                    loudness = {"passes": 2, "target_lufs": target, "measured": measured}
                else:
                    warnings.append("loudness not normalised: the mix is silent or could not be measured")

        upscale_to = None if plan.preview else plan.upscale_to
        style = caption_force_style(plan.captions_style, plan.width, plan.height) if captions_name and plan.captions_style else None
        grain = plan.colour.grain if plan.colour and not plan.preview else 0.0
        graph_text, mix_warnings = build_mix_graph(lanes, total_samples, loudnorm, captions_name, upscale_to, style,
                                                   logo, captions_fonts, native_fade, video_fade, grain,
                                                   duck_db=plan.duck_db, native_gain_db=plan.native_gain_db,
                                                   speech_spans=speech_spans)
        warnings += mix_warnings
        graph = script("mix.txt", graph_text)
        video_args = (["-map", "[vout]", *_codec_args(plan)] if captions_name or upscale_to or logo or video_fade or grain
                      else ["-map", "0:v", "-c:v", "copy"])
        if grain:  # fresh noise every frame: capped, or the film grows five times (B1525 run fix 9)
            width, height = upscale_to or (plan.width, plan.height)
            video_args += encoders.grain_cap_args(ffmpeg_bin.h264_encoder(), width, height, plan.fps)
        meta_args = []
        if plan.metadata:
            comment = json.dumps(plan.metadata, ensure_ascii=True, separators=(",", ":"))
            meta_args = ["-metadata", f"comment={META_PREFIX}:{comment}"]
        stderr = _run([*film_input, *lane_args, _filter_script_flag(), graph, *video_args,
                       "-map", "[aout]", "-c:a", "aac", "-b:a", "128k" if plan.preview else "192k",
                       "-ar", str(SAMPLE_RATE), "-map_metadata", "-1", *meta_args,
                       "-movflags", "+faststart", "-f", "mp4", str(out_tmp)],
                      cwd=work, expected_s=timing.total, report=lambda f: progress("mix", f),
                      cancel_event=cancel_event)
        if loudness is not None and loudness["passes"] == 2:
            second = parse_loudnorm(stderr)
            loudness["normalization_type"] = (second or {}).get("normalization_type")
        replace_file(out_tmp, out)  # the old film may be being served (Windows): retried briefly
        duration = ffmpeg_bin.probe(out)["duration"]
        stems: list[str] = []
        if plan.stems_base and not plan.preview:
            try:
                stems = _write_stems(plan, work, film_input, lanes, total_samples, timing.total, progress,
                                     cancel_event, warnings, native_fade)
            except RenderError as exc:  # the film is done; say the stems are not
                warnings.append(f"Stems were not written: {exc}")
        return RenderResult(path=str(out), duration_s=duration, shots_rendered=rendered,
                            shots_cached=cached, ffmpeg_version=ffmpeg_bin.ffmpeg_version(),
                            warnings=warnings, loudness=loudness, stems=stems)
    finally:
        _unlink(out_tmp)
        for path in scratch:
            if path.is_dir() and not path.is_symlink():
                try:
                    path.rmdir()  # emptied first: its files come before it in the list
                except OSError:
                    pass
            else:
                _unlink(path)
