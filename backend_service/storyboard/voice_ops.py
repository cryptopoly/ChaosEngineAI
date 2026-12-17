"""The ops of one voice per character (B1489): a shot's spoken lines, and the cast's voices.

``set_lines`` replaces a shot's lines (``Shot.lines``); a speaker is a character id or name, empty for the narrator.
A line that keeps its id and its words keeps its voice clip; a line removed or reworded loses it (the clip and its
captions go, so the film never plays words the line no longer has) and is spoken again. ``set_voices`` gives
characters their voices in one Undo; ``line_voice`` moves lines the clip says (D0260) to a voice, or back (the Cast step's "Pick voices for me"); one character's voice is also set with
``edit_reference`` field ``voice``. ``ops`` registers them and calls ``apply_lines`` for ``add_shot`` / ``edit_shot``
field ``lines``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from backend_service.storyboard.cast_voices import resolve_speaker
from backend_service.storyboard.models import MAX_LINES, Id, Line, Project, Shot, SpokenLine, check_line, new_id
from backend_service.storyboard.ops import OpError, _Args, _shot


class LineArg(BaseModel):
    """A line as a writer or the Shots step gives it: ``speaker`` a character id or name, empty or "narrator" for the
    narrator; ``id`` keeps an existing line (and its clip while its words stay the same)."""

    model_config = ConfigDict(extra="forbid")

    id: Id | None = None
    speaker: Annotated[str, Field(max_length=200)] | None = None
    text: Annotated[str, Field(max_length=500), AfterValidator(check_line)]
    useVoice: bool | None = None  # D0260: spoken by a voice even on screen; None keeps the line's own choice


class SetLines(_Args):
    shotId: Id
    lines: list[LineArg] = Field(default_factory=list, max_length=MAX_LINES)


class LineVoice(_Args):
    """D0260: a line spoken by a voice instead of by its clip ("Speak it with a voice instead"), or back to the clip."""

    shotId: Id
    lineIds: list[Id] = Field(min_length=1, max_length=MAX_LINES)
    useVoice: bool = True


class SetVoices(_Args):
    voices: dict[Id, Line | None] = Field(min_length=1, max_length=50)


def _speaker(p: Project, raw: str | None) -> str | None:
    text = " ".join(str(raw or "").split())
    found = resolve_speaker(p, text)
    if found is None and text and text.lower() not in ("narrator", "voice-over", "voiceover", "none"):
        names = ", ".join(r.name.strip() or r.id for r in p.references.characters if not r.is_empty())
        raise OpError(f"'{text[:60]}' is not in the cast. A line's speaker is a cast name"
                      + (f" ({names})" if names else "") + ", or empty for the narrator.")
    return found


def apply_lines(p: Project, shot: Shot, lines: list[LineArg]) -> None:
    """Set ``shot.lines`` from ``lines`` (blank lines dropped), and drop the voice clips of the lines that went or were
    reworded, with their captions."""
    old = {line.id: line for line in shot.lines}
    fresh: list[SpokenLine] = []
    for arg in lines:
        text = " ".join(arg.text.split())
        if not text:
            continue
        speaker = _speaker(p, arg.speaker)
        before = old.get(arg.id) if arg.id else None
        keep = before is not None and before.text == text
        line_id = arg.id if arg.id and arg.id not in {f.id for f in fresh} else new_id("l")
        use_voice = arg.useVoice if arg.useVoice is not None else bool(before.useVoice if before else False)
        fresh.append(SpokenLine(id=line_id, text=text, speaker=speaker,
                                clipId=before.clipId if keep and before else None,
                                voiceUsed=before.voiceUsed if keep and before else None, useVoice=use_voice))
    kept = {line.clipId for line in fresh if line.clipId}
    gone = {line.clipId for line in shot.lines if line.clipId and line.clipId not in kept}
    if gone:
        p.audio = [a for a in p.audio if a.id not in gone]
        p.captions = [c for c in p.captions if c.clipId not in gone]
    shot.lines = fresh


def set_lines(p: Project, folder: Path, a: SetLines) -> None:
    apply_lines(p, _shot(p, a.shotId), a.lines)


def line_voice(p: Project, folder: Path, a: LineVoice) -> None:
    shot = _shot(p, a.shotId)
    lines = {line.id: line for line in shot.lines}
    unknown = [i for i in a.lineIds if i not in lines]
    if unknown:
        raise OpError(f"This shot has no line '{unknown[0]}'.")
    for line_id in a.lineIds:
        lines[line_id].useVoice = a.useVoice


def check_voice(p: Project, ref_id: str) -> None:
    """A voice belongs to a character: refuse a place, a style or an unknown id."""
    if p.reference(ref_id) is None:
        raise OpError(f"Unknown reference '{ref_id}'.")
    if not any(r.id == ref_id for r in p.references.characters):
        raise OpError("Only a character has a voice. A line without a speaker uses the film's narrator voice.")


def set_voices(p: Project, folder: Path, a: SetVoices) -> None:
    for ref_id in a.voices:
        check_voice(p, ref_id)
    for ref_id, voice in a.voices.items():
        ref = p.reference(ref_id)
        if ref is not None:
            ref.voice = (voice or "").strip() or None


def unspeak(p: Project, ref_id: str) -> None:
    """A removed character's lines become the narrator's."""
    for shot in p.shots:
        for line in shot.lines:
            if line.speaker == ref_id:
                line.speaker = None


VOICE_OPS: dict[str, tuple[type[_Args], Any, bool]] = {
    "set_lines": (SetLines, set_lines, True),
    "set_voices": (SetVoices, set_voices, True),
    "line_voice": (LineVoice, line_voice, True),
}
