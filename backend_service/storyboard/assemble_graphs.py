"""The pure part of the Storyboard assembler: frame and join maths, cache keys and ffmpeg filter graphs.

No ffmpeg runs here and nothing touches the disk, so every function is unit-tested on its own; the
``assemble`` module runs ffmpeg with what these build and re-exports them, so existing imports keep working.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Callable, Sequence

from backend_service.storyboard.colour import grain_filter, shot_key_part as colour_key_part
from backend_service.storyboard.render_plan import AudioInput, CardInput, RenderPlan, ShotInput, Transition

ENGINE_VERSION = "2"  # 2: a clip near the film's shape fills the frame (FILL_TOLERANCE)
SAMPLE_RATE = 48000
END_FADE_SECONDS = 0.6  # the last shot's own sound fades out over this long (or its length, if shorter)


@dataclass
class JoinTiming:
    starts: list[float]  # where each shot starts on the final timeline
    total: float


def _f(value: float) -> str:
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def atempo_chain(speed: float) -> list[float]:
    """``atempo`` factors whose product is ``speed``, each within atempo's 0.5 to 2.0 range."""
    if not (speed > 0 and math.isfinite(speed)):
        raise ValueError("speed must be a positive number")
    factors: list[float] = []
    rest = speed
    while rest > 2.0:
        factors.append(2.0)
        rest /= 2.0
    while rest < 0.5:
        factors.append(0.5)
        rest /= 0.5
    if abs(rest - 1.0) > 1e-9:
        factors.append(rest)
    return factors


def compute_join_offsets(durations: Sequence[float], transitions: Sequence[float | Transition]) -> JoinTiming:
    """Start time of every shot and the film length when shot i joins shot i-1 by ``transitions[i]``.

    A transition is the crossfade length in seconds (0 for a cut) or a ``Transition``; the first is
    ignored. A crossfade overlaps the two shots, so each one shortens the film by its length, and the
    next ``xfade`` offset is measured on that shortened film: ``offset_i = length_so_far - d_i``.
    """
    if len(durations) != len(transitions):
        raise ValueError("durations and transitions must have the same length")
    fades = [float(t.seconds if isinstance(t, Transition) else t) for t in transitions]
    if not durations:
        return JoinTiming([], 0.0)
    for index, length in enumerate(durations):
        if not length > 0:
            raise ValueError(f"shot {index} has no length")
        fade_in = fades[index] if index > 0 else 0.0
        fade_out = fades[index + 1] if index + 1 < len(fades) else 0.0
        if fade_in < 0 or fade_out < 0:
            raise ValueError(f"shot {index}: transition seconds must not be negative")
        if fade_in + fade_out > length + 1e-9:
            raise ValueError(f"shot {index} ({length:.2f} s) is shorter than its crossfades "
                             f"({fade_in:.2f} s in + {fade_out:.2f} s out)")
    starts = [0.0]
    total = float(durations[0])
    for index in range(1, len(durations)):
        start = total - fades[index]
        starts.append(start)
        total = start + float(durations[index])
    return JoinTiming(starts, total)


def shot_cache_key(shot: ShotInput, plan: RenderPlan) -> str:
    payload = json.dumps([
        ENGINE_VERSION, shot.hash, plan.width, plan.height, plan.fps, plan.preview, shot.trim_in,
        shot.trim_out, shot.speed, "-inf" if shot.native_sound_db == -math.inf else shot.native_sound_db,
        *(["still"] if shot.still else []),  # only for held pictures, so the clips' cached files keep their names
        *colour_key_part(shot, plan),  # [] without a colour change, so those files keep their names too
    ], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def shot_frames(shot: ShotInput, source_duration: float, fps: int) -> tuple[int, float, float]:
    """(frames, source in, source out) for a shot after trims and speed."""
    src_in = shot.trim_in
    src_out = source_duration if shot.trim_out is None else min(shot.trim_out, source_duration)
    if src_out - src_in <= 1e-6:
        raise ValueError(f"shot {shot.id}: trim leaves nothing of a {source_duration:.2f} s clip")
    frames = max(1, round((src_out - src_in) / shot.speed * fps))
    return frames, src_in, src_out


def placed_frames(spans: Sequence[tuple[int, float, float]], speeds: Sequence[float], fps: int) -> list[int]:
    """Each shot's frames with its cut placed on the running total of the exact lengths (B1574): rounding each shot
    on its own lost 16 ms on every 3.6 s shot, so the cuts of a 63-shot music video drifted half a second off the
    beat and the film ended before the song. The error now never passes half a frame; each shot keeps at least one."""
    out: list[int] = []
    total, placed = 0.0, 0
    for (_frames, src_in, src_out), speed in zip(spans, speeds):
        total += (src_out - src_in) / speed
        end = max(placed + 1, round(total * fps))
        out.append(end - placed)
        placed = end
    return out


def _samples(frames: int, fps: int) -> int:
    return round(frames * SAMPLE_RATE / fps)


# A source this close to the film's shape (as a share of the ratio) fills the frame and loses a few pixels at two
# edges; any other is fitted inside it with black bars. Models make a size on their own grid (1080 x 1350 comes out
# as 1088 x 1344), which is under 3 % off at 720p and above for every catalogue model; the nearest pair of shapes
# on offer, 4:5 and 3:4, is 6.25 % apart and stays barred.
FILL_TOLERANCE = 0.05


def _scale_chain(plan: RenderPlan, colour: str | None = None) -> str:
    w, h = plan.width, plan.height
    ratio = f"{w}/{h}"
    # Fit the height when the source is wider than the film and near its shape (fill), or narrower and not near (bars).
    by_height = f"eq(gt(a,{ratio}),lt(abs(a/({ratio})-1),{FILL_TOLERANCE}))"
    scale = (f"scale=w='if({by_height},ceil(({h}*a-0.01)/2)*2,{w})':h='if({by_height},{h},ceil(({w}/a-0.01)/2)*2)'")
    colour = f"{colour}," if colour else ""  # before the bars, so they stay black
    return (f"fps={plan.fps},{scale},crop=w='min(iw,{w})':h='min(ih,{h})',{colour}"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1,format=yuv420p,settb=AVTB")


def build_shot_graph(shot: ShotInput, plan: RenderPlan, has_audio: bool, frames: int,
                     src_in: float, src_out: float, colour: str | None = None) -> str:
    """``colour`` is the shot's colour filter (``colour.Finisher.lut_filter``), applied in this same encode."""
    samples = _samples(frames, plan.fps)
    trim = f"start={_f(src_in)}:end={_f(src_out)}"
    video = f"[0:v]trim={trim},setpts=PTS-STARTPTS"
    if shot.speed != 1.0:
        video += f",setpts=PTS/{_f(shot.speed)}"
    video += (f",{_scale_chain(plan, colour)},tpad=stop_mode=clone:stop={frames},trim=end_frame={frames},"
              f"setpts=N/(FRAME_RATE*TB)[v]")
    if has_audio:
        audio = f"[0:a]atrim={trim},asetpts=PTS-STARTPTS"
        for factor in atempo_chain(shot.speed):
            audio += f",atempo={_f(factor)}"
        audio += f",aresample={SAMPLE_RATE},aformat=sample_fmts=s16:channel_layouts=stereo"
        if shot.native_sound_db == -math.inf:
            audio += ",volume=0"
        elif shot.native_sound_db != 0:
            audio += f",volume={_f(shot.native_sound_db)}dB"
    else:
        audio = f"anullsrc=channel_layout=stereo:sample_rate={SAMPLE_RATE},aformat=sample_fmts=s16"
    audio += f",apad=whole_len={samples},atrim=end_sample={samples},asetpts=N/SR/TB[a]"
    return f"{video};\n{audio}\n"


def build_xfade_graphs(group_frames: Sequence[int], fades: Sequence[int], starts: Sequence[float],
                       fps: int) -> tuple[str, str]:
    """Video and audio graphs that crossfade the inputs pairwise: ``fades[g]`` frames into group g,
    which starts at ``starts[g]`` on the (already shortened) film. They run as two ffmpeg calls:
    with many inputs, one call carrying both ``xfade`` and ``acrossfade`` can end the audio output
    before its first frame (seen with ffmpeg 7.1), while each half on its own is reliable."""
    video_lines = [f"[{g}:v]settb=AVTB,format=yuv420p[v{g}]" for g in range(len(group_frames))]
    audio_lines: list[str] = []
    video, audio = "v0", "0:a"
    for g in range(1, len(group_frames)):
        out_v, out_a = f"x{g}", f"y{g}"
        video_lines.append(f"[{video}][v{g}]xfade=transition=fade:duration={_f(fades[g] / fps)}:"
                           f"offset={_f(starts[g])}[{out_v}]")
        audio_lines.append(f"[{audio}][{g}:a]acrossfade=ns={_samples(fades[g], fps)}:c1=tri:c2=tri[{out_a}]")
        video, audio = out_v, out_a
    video_lines.append(f"[{video}]null[vout]")
    audio_lines.append(f"[{audio}]anull[aout]")
    return ";\n".join(video_lines) + "\n", ";\n".join(audio_lines) + "\n"


@dataclass
class Lane:
    clip: AudioInput
    input_index: int
    source_seconds: float


def upscale_filter(size: tuple[int, int]) -> str:
    """The final-encode upscale: lanczos to the chosen size (the film's aspect ratio is unchanged)."""
    return f"scale={size[0]}:{size[1]}:flags=lanczos,setsar=1"


_CAPTION_SIZE = {"small": 15, "medium": 18, "large": 23}  # libass units: 288 is the frame height of an SRT
_CAPTION_ALIGN = {"bottom": 2, "top": 6, "middle": 10}  # centred; force_style on an SRT takes the legacy SSA numbers


def caption_force_style(look: dict[str, str], width: int, height: int) -> str:
    """The ``force_style`` text for burnt-in captions. Values are checked again here, so nothing but our own
    words and numbers reaches the filter. Portrait frames get type scaled to their width so a line fits."""
    from backend_service.storyboard.captions import check_look

    look = check_look(look)
    position, size = look.get("position", "bottom"), look.get("size", "medium")
    colour = look.get("colour", "#FFFFFF")
    scale = min(width, height) / height if height else 1.0
    fontsize = max(8, round(_CAPTION_SIZE[size] * scale))
    bgr = f"{colour[5:7]}{colour[3:5]}{colour[1:3]}".upper()
    parts = [f"FontName={look['font']}"] if look.get("font") else []
    parts += [
        "Bold=1", f"Fontsize={fontsize * float(look.get('scale', 1)):.4g}", f"PrimaryColour=&H00{bgr}", "OutlineColour=&H00000000",
        "BackColour=&H80000000", "BorderStyle=1", "Outline=1.4", "Shadow=0.6",
        f"Alignment={_CAPTION_ALIGN[position]}", f"MarginV={0 if position == 'middle' else 22}", "MarginL=24", "MarginR=24",
        "Encoding=-1",  # libass: a line in Arabic or Hebrew runs from the right, with its full stop on the left
    ]
    return ",".join(parts)


def end_fade(shot: ShotInput, shot_start: float, shot_end: float) -> tuple[float, float] | None:
    """(start, length) in film seconds of the fade-out on the last shot's own sound, or None when it has none.

    The film's music and voice lanes keep their own fades; without this the last shot's sound stops dead at the
    cut. The fade is ``END_FADE_SECONDS`` long, clamped to the shot's length, and ends where the shot ends.
    """
    length = min(END_FADE_SECONDS, shot_end - shot_start)
    if shot.native_sound_db == -math.inf or length <= 0.01:
        return None
    return shot_end - length, length


def video_end_fade(shot_start: float, shot_end: float) -> tuple[float, float] | None:
    """(start, length) of the fade to black over the last shot's end, whatever its sound does."""
    length = min(END_FADE_SECONDS, shot_end - shot_start)
    return None if length <= 0.01 else (shot_end - length, length)


DUCK_ATTACK = 0.25  # the dip starts this long before a line, so the line lands on the lowered bed (B1491)
DUCK_RELEASE = 0.5  # and comes back up over this long after it
DUCK_FRAME = 960  # samples per volume step (20 ms at 48 kHz), so the ramps are smooth
# The clips' own sound under a spoken line (B1525 run fix 7): a clip model often adds its own speech-like sound when a
# character's mouth moves, which would babble under the line. It dips this far (about inaudible under a line at
# -14 dB RMS) under each line, whatever the music's dip, and comes back between lines so the shot's own sounds stay.
NATIVE_DUCK_DB = 20.0


def duck_spans(spans: Sequence[tuple[float, float]], total: float) -> list[tuple[float, float]]:
    """The voice lines' (start, end) seconds, sorted and joined where their ramps would meet, inside the film."""
    out: list[list[float]] = []
    for start, end in sorted((max(0.0, a), min(total, b)) for a, b in spans):
        if end <= start:
            continue
        if out and start - DUCK_ATTACK <= out[-1][1] + DUCK_RELEASE:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return [(a, b) for a, b in out]


def duck_volume(spans: Sequence[tuple[float, float]], duck_db: float) -> str | None:
    """A ``volume`` filter that dips by ``duck_db`` under each span with linear ramps, from known line times (no
    compressor, so the same film always mixes the same). None when nothing dips."""
    if duck_db <= 0 or not spans:
        return None
    depth = 1 - 10 ** (-duck_db / 20)
    terms = [f"clip((t-{_f(a - DUCK_ATTACK)})/{_f(DUCK_ATTACK)},0,1)*clip(({_f(b + DUCK_RELEASE)}-t)/{_f(DUCK_RELEASE)},0,1)"
             for a, b in spans]
    return f"asetnsamples=n={DUCK_FRAME}:p=0,volume=volume='1-{_f(round(depth, 6))}*({'+'.join(terms)})':eval=frame"


def clip_speech_spans(shots: Sequence[ShotInput], starts: Sequence[float]) -> list[tuple[float, float]]:
    """Film seconds where the shots' clips say their own lines (D0260): each span in the clip moved by the shot's
    rendered start, its trims and speed, and cut to the part the film plays."""
    out: list[tuple[float, float]] = []
    for shot, start in zip(shots, starts):
        end_src = shot.trim_out if shot.trim_out is not None else math.inf
        for a, b in shot.speech:
            a, b = max(a, shot.trim_in), min(b, end_src)
            if b > a:
                out.append((start + (a - shot.trim_in) / shot.speed, start + (b - shot.trim_in) / shot.speed))
    return out


def native_fade_filter(fade: tuple[float, float]) -> str:
    return f"afade=t=out:st={_f(fade[0])}:d={_f(fade[1])}"


def build_mix_graph(lanes: Sequence[Lane], total_samples: int, loudnorm: str | None,
                    captions_name: str | None = None,
                    upscale_to: tuple[int, int] | None = None,
                    captions_style: str | None = None,
                    logo: "LogoOverlay | None" = None,
                    captions_fonts: str | None = None,
                    native_fade: tuple[float, float] | None = None,
                    video_fade: tuple[float, float] | None = None,
                    grain: float = 0.0,
                    duck_db: float | None = None,
                    native_gain_db: float = 0.0,
                    speech_spans: Sequence[tuple[float, float]] = ()) -> tuple[str, list[str]]:
    """The audio graph (plus the corner logo and captions burn-in when asked). Returns (graph, warnings).

    ``native_fade`` is the (start, length) of the fade-out on the shots' own sound at the film's end.
    ``video_fade`` is the (start, length) of a fade to black on the picture at the film's end (the film is
    re-encoded then; the caller passes it for a final render only). ``grain`` is the film's grain strength (0: none).
    ``duck_db`` (B1491): ducked lanes dip by this much under the voice clips' own times (``duck_volume``); None keeps
    the older compressor keyed by the voice; with it, the clips' own sound also dips ``NATIVE_DUCK_DB`` under the
    voice clips. ``native_gain_db`` is the clips' own sound as a layer. ``speech_spans`` (D0260): film seconds where
    a clip says its own lines; with ``duck_db`` the ducked lanes dip there too, and the clips' own sound does not."""
    total = total_samples / SAMPLE_RATE
    warnings: list[str] = []
    lines = [f"[0:a]aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo,"
             f"apad=whole_len={total_samples},atrim=end_sample={total_samples}"
             f"{',' + native_fade_filter(native_fade) if native_fade else ''}"
             f"{',volume=' + _f(native_gain_db) + 'dB' if native_gain_db else ''}[nat]"]
    voice, ducked, plain = [], [], []
    voice_spans: list[tuple[float, float]] = []
    for n, lane in enumerate(lanes):
        clip = lane.clip
        available = lane.source_seconds - clip.trim_in
        if available <= 0.01:
            warnings.append(f"audio {clip.id}: trim_in is past the end of the clip; skipped")
            continue
        room = total - clip.start
        if room <= 0.01:
            warnings.append(f"audio {clip.id}: starts after the film ends; skipped")
            continue
        if clip.loop:
            length = clip.duration if clip.duration is not None else room
        else:
            length = min(clip.duration if clip.duration is not None else available, available)
        length = min(length, room)
        chain = (f"[{lane.input_index}:a]atrim=start={_f(clip.trim_in)},asetpts=PTS-STARTPTS,"
                 f"aresample={SAMPLE_RATE},aformat=sample_fmts=fltp:channel_layouts=stereo")
        if clip.loop:
            chain += f",aloop=loop=-1:size={max(1, round(available * SAMPLE_RATE))}"
        chain += f",atrim=duration={_f(length)},asetpts=N/SR/TB"
        if clip.gain_db != 0:
            chain += f",volume={_f(clip.gain_db)}dB"
        if clip.fade_in > 0:
            chain += f",afade=t=in:st=0:d={_f(min(clip.fade_in, length))}"
        if clip.fade_out > 0:
            fade = min(clip.fade_out, length)
            chain += f",afade=t=out:st={_f(length - fade)}:d={_f(fade)}"
        delay = round(clip.start * SAMPLE_RATE)
        if delay > 0:
            chain += f",adelay=delays={delay}S:all=1"
        chain += f",apad=whole_len={total_samples},atrim=end_sample={total_samples}[l{n}]"
        lines.append(chain)
        label = f"l{n}"
        if clip.kind == "voice":
            voice.append(label)
            voice_spans.append((clip.start, clip.start + length))
        elif clip.duck:
            ducked.append(label)
        else:
            plain.append(label)

    def bus(labels: list[str], name: str) -> str:
        if len(labels) == 1:
            lines.append(f"[{labels[0]}]anull[{name}]")
        else:
            joined = "".join(f"[{x}]" for x in labels)
            lines.append(f"{joined}amix=inputs={len(labels)}:normalize=0:duration=longest[{name}]")
        return name

    mix_inputs = ["nat"]
    if voice and duck_db is not None:  # the clips' own sound steps aside for the spoken lines (NATIVE_DUCK_DB)
        lines.append(f"[nat]{duck_volume(duck_spans(voice_spans, total), NATIVE_DUCK_DB)}[natd]")
        mix_inputs = ["natd"]
    speech = list(speech_spans) if duck_db is not None else []
    envelope = (duck_volume(duck_spans([*voice_spans, *speech], total), duck_db) if duck_db is not None and ducked
                else None)
    if (voice or speech) and duck_db is not None:
        if voice:
            mix_inputs.append(bus(voice, "vbus"))
        if ducked:
            music = bus(ducked, "dbus")
            if envelope:
                lines.append(f"[{music}]{envelope}[ducked]")
                music = "ducked"
            mix_inputs.append(music)
    elif voice:
        voice_bus = bus(voice, "vbus")
        if ducked:
            lines.append(f"[{voice_bus}]asplit=2[vmix][vkey]")
            music = bus(ducked, "dbus")
            lines.append(f"[{music}][vkey]sidechaincompress=threshold=0.02:ratio=10:attack=10:"
                         f"release=300:makeup=1[ducked]")
            mix_inputs += ["vmix", "ducked"]
        else:
            mix_inputs.append(voice_bus)
    else:
        plain = ducked + plain
    mix_inputs += plain
    tail = f"aresample={SAMPLE_RATE},atrim=end_sample={total_samples}[aout]"
    if loudnorm:
        tail = f"{loudnorm},{tail}"
    if len(mix_inputs) == 1:
        lines.append(f"[nat]{tail}")
    else:
        joined = "".join(f"[{x}]" for x in mix_inputs)
        lines.append(f"{joined}amix=inputs={len(mix_inputs)}:normalize=0:duration=first,{tail}")
    if captions_name or upscale_to or logo or video_fade or grain:
        source = "0:v"
        if logo:  # under the captions, so a caption is never hidden by the logo
            lines.append(logo_chain(logo, "0:v", "vlogo"))
            source = "vlogo"
        video = []  # captions are drawn at the project size, before any upscale
        if captions_name:
            styled = f":force_style='{captions_style}'" if captions_style else ""
            fonts = f":fontsdir={captions_fonts}" if captions_fonts else ""
            video.append(f"subtitles=filename={captions_name}{fonts}{styled}")
        if upscale_to:
            video.append(upscale_filter(upscale_to))
        if grain:  # at the final size, so it stays fine
            video.append(grain_filter(grain))
        if video_fade:  # last, so the fade also covers the captions and the logo
            video.append(f"fade=t=out:st={_f(video_fade[0])}:d={_f(video_fade[1])}")
        lines.append(f"[{source}]{','.join(video) or 'null'}[vout]")
    return ";\n".join(lines) + "\n", warnings


def anchored_audio(clips: Sequence[AudioInput], shot_ids: Sequence[str], starts: Sequence[float]) -> list[AudioInput]:
    """The clips with each anchored one's ``start`` taken from its shot's rendered start plus the offset.

    The rendered starts come from whole frames, so they can differ from the timeline's seconds by a few
    milliseconds per shot; anchoring here keeps a voice line on its shot however long the film is. A start
    before 0 becomes 0 (the plan's ``trim_in`` already skips the part before the film).
    """
    index = {shot_id: i for i, shot_id in enumerate(shot_ids)}
    out: list[AudioInput] = []
    for clip in clips:
        if clip.anchor_shot is not None and clip.anchor_shot in index:
            clip = dataclasses.replace(clip, start=max(0.0, starts[index[clip.anchor_shot]] + clip.anchor_offset))
        out.append(clip)
    return out


def concat_list(names: Sequence[str]) -> str:
    """A concat-demuxer list of file names relative to the list (safe under ``-safe 1``)."""
    out = []
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
            raise ValueError(f"unsafe concat entry {name!r}")
        out.append(f"file '{name}'")
    return "\n".join(out) + "\n"


_LOUDNORM_JSON = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def parse_loudnorm(stderr: str) -> dict[str, str] | None:
    found = _LOUDNORM_JSON.findall(stderr)
    if not found:
        return None
    try:
        data = json.loads(found[-1])
    except ValueError:
        return None
    return {str(k): str(v) for k, v in data.items()}


# ---------------------------------------------------------------------------------------------
# The brand kit on the film (S15): title and end cards, the corner logo


def card_frames(card: CardInput, fps: int) -> int:
    """A card's length in whole frames (at least one)."""
    return max(1, round(card.seconds * fps))


@dataclass(frozen=True)
class CardLayout:
    font_size: int
    text_y: int  # the centre line of the text
    logo_height: int  # 0: no logo
    logo_y: int  # the top of the logo


def card_layout(card: CardInput, width: int, height: int, text_width: "Callable[[int], float] | None",
                has_logo: bool) -> CardLayout:
    """Where the logo and text sit on a card. The text starts at 9 % of the frame height and shrinks until it fits 84 %
    of the width (``text_width(size)`` measures it in the card's typeface; None keeps the start size). With a logo, the
    logo sits above the middle and the text below; alone, either one is centred."""
    size = max(12, round(height * 0.09))
    if text_width is not None and card.text:
        limit = width * 0.84
        while size > 12 and text_width(size) > limit:
            size = max(12, int(size * 0.92))
    logo_h = (round(height * 0.22) // 2) * 2 if has_logo else 0
    if has_logo and card.text:
        return CardLayout(size, round(height * 0.66), logo_h, round(height * 0.44) - logo_h)
    return CardLayout(size, round(height / 2), logo_h, round((height - logo_h) / 2))


def card_cache_key(card: CardInput, plan: RenderPlan, layout: CardLayout, font_stamp: str, logo_stamp: str) -> str:
    payload = json.dumps([ENGINE_VERSION, "card-2", plan.width, plan.height, plan.fps, plan.preview, card.text, card.background,
                          card.colour, card.seconds, dataclasses.astuple(layout), font_stamp, logo_stamp],
                         separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _hex_ff(colour: str) -> str:
    """#RRGGBB as ffmpeg's 0xRRGGBB (the value was checked by the render plan)."""
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", colour):
        raise ValueError(f"not a colour: {colour!r}")
    return "0x" + colour[1:].upper()


_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")


def _safe_name(name: str) -> str:
    """A file name in the work folder that can sit in a filter option as is (no quoting, no separators)."""
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError(f"unsafe file name {name!r}")
    return name


def build_card_graph(card: CardInput, plan: RenderPlan, frames: int, layout: CardLayout,
                     text_name: str | None, font_name: str | None, logo_input: int | None) -> str:
    """One card as an intermediate like a shot's: a plain colour, the logo (input ``logo_input``) and the text,
    which ``drawtext`` reads from ``text_name`` (a file in the work folder) with expansion off, so no text the user
    typed is ever part of the graph. A ``text_name`` ending in .ass is a script for libass (``cards.ass_card``) and
    ``font_name`` then the folder with its font. Silent stereo sound of the same length."""
    w, h = plan.width, plan.height
    samples = _samples(frames, plan.fps)
    # The colour runs on and is cut to length at the end: trimmed before the logo overlay, the overlay drops a frame.
    lines = [f"color=c={_hex_ff(card.background)}:s={w}x{h}:r={plan.fps},format=yuv420p[bg]"]
    video = "bg"
    if logo_input is not None and layout.logo_height:
        lines.append(f"[{logo_input}:v]format=rgba,scale=-1:{layout.logo_height}[cardlogo]")
        lines.append(f"[{video}][cardlogo]overlay=x=(W-w)/2:y={layout.logo_y}:eof_action=repeat[withlogo]")
        video = "withlogo"
    chain = f"[{video}]"
    if text_name and text_name.endswith(".ass"):
        fonts = f":fontsdir={_safe_name(font_name)}" if font_name else ""
        chain += f"ass=filename={_safe_name(text_name)}{fonts},"
    elif text_name:
        font = f"fontfile={_safe_name(font_name)}:" if font_name else ""
        chain += (f"drawtext={font}textfile={_safe_name(text_name)}:expansion=none:fontcolor={_hex_ff(card.colour)}:"
                  f"fontsize={layout.font_size}:x=(w-text_w)/2:y={layout.text_y}-text_h/2,")
    chain += f"fps={plan.fps},format=yuv420p,setsar=1,settb=AVTB,trim=end_frame={frames},setpts=N/(FRAME_RATE*TB)[v]"
    lines.append(chain)
    lines.append(f"anullsrc=channel_layout=stereo:sample_rate={SAMPLE_RATE},aformat=sample_fmts=s16,"
                 f"atrim=end_sample={samples},asetpts=N/SR/TB[a]")
    return ";\n".join(lines) + "\n"


@dataclass(frozen=True)
class LogoOverlay:
    input_index: int
    corner: str
    width: int  # the film frame
    height: int
    start: float | None = None  # shown from here to ``end`` (the shots, not the cards); None: the whole film
    end: float | None = None


_CORNERS = {"top-left": ("M", "M"), "top-right": ("W-w-M", "M"), "bottom-left": ("M", "H-h-M"),
            "bottom-right": ("W-w-M", "H-h-M")}


def logo_chain(logo: LogoOverlay, source: str, out: str) -> str:
    """The corner logo: 12 % of the frame height, a margin of 4 % of the short side, over the shots only."""
    if logo.corner not in _CORNERS:
        raise ValueError(f"unknown corner {logo.corner!r}")
    logo_h = max(8, (round(logo.height * 0.12) // 2) * 2)
    margin = str(max(4, round(min(logo.width, logo.height) * 0.04)))
    x, y = (part.replace("M", margin) for part in _CORNERS[logo.corner])
    enable = ""
    if logo.start is not None and logo.end is not None:
        enable = f":enable='between(t,{_f(logo.start)},{_f(logo.end)})'"
    return (f"[{logo.input_index}:v]format=rgba,scale=-1:{logo_h}[logo];"
            f"\n[{source}][logo]overlay=x={x}:y={y}:eof_action=repeat{enable}[{out}]")


def shift_unanchored(clips: Sequence[AudioInput], seconds: float) -> list[AudioInput]:
    """Clips placed by time (not anchored to a shot) moved later by ``seconds``: the title card in front of the film."""
    if seconds <= 0:
        return list(clips)
    return [clip if clip.anchor_shot is not None else dataclasses.replace(clip, start=clip.start + seconds)
            for clip in clips]
