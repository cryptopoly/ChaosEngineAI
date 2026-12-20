"""How a project's style references (S15) reach a still: as reference pictures or as words in the prompt.

A still model that draws from reference pictures (``picture_slots``) gets the first picture
of each style in the slots the shot's own cast leaves free, until the film has a cast picture. Any other model, a
shot whose cast fills every slot, a film whose cast has a picture, or a project set to ``words``, gets the style
written into the prompt instead: the style's own words and its palette as plain colour names. A style picture
carries its layout too: in a 63-shot film it became the frame of about 18 outdoor shots (B1571), while the cast
pictures, made in the style, already carry the look. The take records which (``settings.style``), and the Plan step shows
the same answer before anything renders (``style_mode``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from backend_service.storyboard import media
from backend_service.storyboard.models import Project, Reference, Shot
from backend_service.storyboard.palette import palette_words

StyleMode = Literal["pictures", "words", "none"]


def styles_in_use(project: Project) -> list[Reference]:
    """The style references that say something (a picture, a few words or a palette)."""
    if project.brand.styleUse == "off":
        return []
    return [r for r in project.references.styles if r.images or r.description.strip() or r.palette]


def picture_slots(variant: dict[str, Any] | None) -> int:
    """How many pictures of a character or a style the still model draws from (``media_input.picture_input`` with
    the use ``look``: the mflux edit models and the sd.cpp reference rows). A model that only redraws one start
    picture has none: a cast portrait given to it would set the layout of every shot, not carry the character."""
    if not variant:
        return 0
    from backend_service.helpers.media_input import look_picture_limit

    return look_picture_limit(variant)


def style_words(project: Project, styles: list[Reference] | None = None) -> str:
    """"Visual style: warm, hand-drawn shop front; colour palette of deep green, warm cream and amber." or ""."""
    styles = styles_in_use(project) if styles is None else styles
    looks = [r.description.strip().rstrip(".") for r in styles if r.description.strip()]
    colours: list[str] = []
    for ref in styles:
        colours.extend(c for c in ref.palette if c not in colours)
    parts = []
    if looks:
        parts.append(f"Visual style: {'; '.join(looks)}")
    if colours:
        parts.append(f"colour palette of {palette_words(colours[:6])}")
    return ("; ".join(parts) + ".") if parts else ""


def has_cast_picture(project: Project) -> bool:
    """Whether a character of the film has a picture (B1571: from then on the style goes in as words)."""
    return any(r.images for r in project.references.characters)


def style_mode(project: Project, variant: dict[str, Any] | None, used_slots: int = 0) -> StyleMode:
    styles = styles_in_use(project)
    if not styles:
        return "none"
    with_pictures = [r for r in styles if r.images]
    if (project.brand.styleUse == "auto" and with_pictures and not has_cast_picture(project)
            and picture_slots(variant) - used_slots > 0):
        return "pictures"
    return "words" if style_words(project, styles) else "none"


def apply_to_still(project: Project, shot: Shot, folder: Path, variant: dict[str, Any] | None,
                   paths: list[str], prompt: str) -> tuple[list[str], str, StyleMode]:
    """The reference paths and prompt for one still, with the project's style added one way or the other."""
    styles = [r for r in styles_in_use(project) if r.id not in shot.referenceImages]  # a shot that names a style has it already
    if not styles:
        return paths, prompt, "none"
    mode = style_mode(project, variant, len(paths))
    if mode == "pictures":
        room = picture_slots(variant) - len(paths)
        extra = [str(media.inside(folder, r.images[0].path)) for r in styles if r.images][:room]
        return [*paths, *extra], prompt, "pictures"
    words = style_words(project, styles)
    if not words or words in prompt:
        return paths, prompt, "words" if words else "none"
    return paths, f"{prompt.rstrip()} {words}".strip(), "words"


# Added to every clip prompt of a project when the video model makes sound. A film has one music track under all its
# shots; music inside the clips starts again at every cut. "No music" asks for music by name: on LTX-2.5 the same shot
# came out with more of it, so the line only says what is heard (D0236).
SCENE_SOUND_ONLY = "The only sound is the natural sound of the scene itself, recorded on location."


PROMPT_MAX = 4000  # what a clip request takes (``VideoGenerationRequest.prompt``)


def makes_sound(variant: dict[str, Any] | None) -> bool:
    """Whether the video model makes a clip's sound together with its picture (the ``audio`` tag of its row)."""
    return "audio" in ((variant or {}).get("styleTags") or [])


def apply_scene_sound(shot: Shot, variant: dict[str, Any] | None, prompt: str) -> str:
    """The clip prompt with ``SCENE_SOUND_ONLY`` at its end. A lip-synced shot is left alone: its sound is the vocal."""
    if shot.vocalClip or not makes_sound(variant) or SCENE_SOUND_ONLY in prompt:
        return prompt
    said = prompt.strip()[:PROMPT_MAX - len(SCENE_SOUND_ONLY) - 2].rstrip()
    end = "" if said.endswith((".", "!", "?")) else "."
    return f"{said}{end} {SCENE_SOUND_ONLY}"


def apply_to_motion(project: Project, shot: Shot, prompt: str) -> str:
    """A clip made from text alone (``startFrom: text``) has no still to carry the look: add the words."""
    if shot.startFrom != "text":
        return prompt
    words = style_words(project, [r for r in styles_in_use(project) if r.id not in shot.referenceImages])
    return f"{prompt.rstrip()} {words}".strip() if words and words not in prompt else prompt
