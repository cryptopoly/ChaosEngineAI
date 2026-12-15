"""The music take op (the Timeline step): put a picked take on the music lane in place of the take there before.

``pick_score`` takes the listed music clips off (the takes ``score.pick`` found on the lane) and adds the new take as
an ordinary music clip at 0, so it gets the usual music level, ducking and fade (``ops.add_audio``); with no
``path`` it only takes them off. One Undo step. ``ops`` imports this module at its end and registers it in ``OPS``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field

from backend_service.storyboard.models import Id, Line, Project
from backend_service.storyboard.ops import MUSIC_FADE_OUT, AddAudio, OpError, _Args, add_audio


class PickScore(_Args):
    path: str | None = Field(None, min_length=1, max_length=4096)
    replace: list[Id] = Field(default_factory=list, max_length=50)
    label: Line = ""


def pick_score(p: Project, folder: Path, a: PickScore) -> None:
    for clip_id in a.replace:
        clip = p.clip(clip_id)
        if clip is None or clip.kind != "music":
            raise OpError(f"'{clip_id}' is not a music clip in this project.")
    gone = set(a.replace)
    p.audio = [c for c in p.audio if c.id not in gone]
    p.captions = [c for c in p.captions if c.clipId not in gone]
    if a.path:
        # A take is never shorter than 10 s, so it always gets the whole fade where the film ends.
        add_audio(p, folder, AddAudio(kind="music", path=a.path, start=0.0, label=a.label, fadeOut=MUSIC_FADE_OUT))


SCORE_OPS = {"pick_score": (PickScore, pick_score, True)}
SCORE_FILE_ARGS = {"pick_score": (("path", {"audio"}),)}
