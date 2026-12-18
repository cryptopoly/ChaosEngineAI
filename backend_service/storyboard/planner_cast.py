"""The writer on the Style and Cast steps (WP3): the film's look in words, the characters a brief needs, and one
character's look, written by the loaded chat model when the owner asks.

Same call path as the shot planner (``planner.ask``'s model, its busy lock and its reply parsing) with a system
prompt of its own. Nothing here writes the project: the routes return text, and the step applies what the owner
keeps as an ordinary op (``edit_reference``, ``add_characters``), so Undo and the revision check hold. A look is
written in full (face, age, eyes, skin, hair, build, clothes and colours), the same words every picture of the
character is made from, so a seed cannot choose the eye colour. It starts with who the character is in plain words,
their apparent age and gender (``who``, a field the reply must fill), so a picture model never guesses either: a look
that said only "white hair cropped short" made an elderly woman an old man.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from backend_service.storyboard.models import Project
from backend_service.storyboard.planner import _BUSY, _CONTROL, PlanError, chat_model, parse_reply

MAX_SUGGESTED = 6
NAME_CHARS = 60
WHO_CHARS = 80
LOOK_CHARS = 700
STYLE_CHARS = 700

SYSTEM = (
    "You help plan a short film in a local video app. Pictures are made by an image model from the words you "
    "write, so write what can be seen, in plain concrete words.\n"
    "- A style is the look of the whole film: materials, light, colours, lens and film stock, era. Not the story, "
    "not the characters, no camera moves, no borders or frames.\n"
    "- A character's look is everything a picture needs to draw the same person every time: their apparent age and "
    "gender in plain words (for example \"a woman in her seventies\", \"a boy of ten\"), face shape, skin, eye "
    "colour, hair (colour, length, style), build, clothes with their colours and materials, and one detail that "
    "marks them out. One to three sentences. No backstory, no setting, no pose.\n"
    "- Never put text, logos or watermarks in a picture.\n"
    "Answer with JSON only, no other text."
)

_TEXT_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
_LOOK_SCHEMA = {"type": "object", "properties": {"who": {"type": "string"}, "text": {"type": "string"}},
                "required": ["who", "text"]}
_CAST_SCHEMA = {
    "type": "object",
    "properties": {"characters": {"type": "array", "minItems": 0, "maxItems": MAX_SUGGESTED, "items": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "who": {"type": "string"}, "look": {"type": "string"},
                       "voice": {"type": "string"}, "lead": {"type": "boolean"}},
        "required": ["name", "who", "look"]}}},
    "required": ["characters"],
}
VOICE_CHARS = 160
# D0260: the clip model speaks a character's lines in the clip, from these words (``clip_lines.voice_description``).
VOICE_ASK = ("voice (how they sound, in under 15 words: age and sex, accent, tone, pace, for example \"an elderly "
             "woman's voice, soft and hoarse, a Scottish accent, slow\")")
WHO_ASK = "who (their apparent age and gender in a few plain words, for example \"a woman in her seventies\")"


def _clean(value: Any, limit: int, one_line: bool = False) -> str:
    text = _CONTROL.sub("", str(value or "")).strip()
    text = re.sub(r"\s+", " ", text) if one_line else re.sub(r"[ \t]+", " ", text)
    return text[:limit].strip().strip('"').strip()


def look_with_who(who: Any, look: Any) -> str:
    """The look with who the character is in front ("a woman in her seventies. Gaunt face, ..."), so the age and the
    gender come first in every picture's words; the look as it is when it already starts with them or none is given."""
    who = _clean(who, WHO_CHARS, one_line=True).rstrip(".").strip()
    look = _clean(look, LOOK_CHARS)
    if not who or look.lower().startswith(who.lower()):
        return look
    return f"{who}. {look}"[:LOOK_CHARS].strip() if look else f"{who}."


def _brief(project: Project, brief: str | None) -> str:
    text = (brief if brief is not None else project.plan.brief).strip()
    if not text:
        raise PlanError("Write the brief on Overview first: the writer works from it.", "no-brief")
    return text


def _style_line(project: Project) -> str:
    from backend_service.storyboard.style import style_words, styles_in_use

    words = style_words(project, styles_in_use(project))
    return f"The film's style: {words}" if words else ""


def ask(state: Any, prompt: str, schema: dict[str, Any], max_tokens: int = 3000) -> tuple[dict[str, Any], dict[str, Any]]:
    """One call to the loaded chat model; (the parsed JSON, {model, seconds})."""
    model = chat_model(state)
    if model is None:
        raise PlanError("No chat model is loaded. Load one under Writer on Overview, or in Chat (get one under Chat > Models if none is installed), then ask again.", "no-model")
    if not _BUSY.acquire(blocking=False):
        raise PlanError("The writer is still answering the last request.", "busy")
    started = time.perf_counter()
    try:
        try:
            result = state.runtime.generate(prompt=prompt, history=[], system_prompt=SYSTEM, max_tokens=max_tokens,
                                            temperature=0.7, images=None, json_schema=schema)
        except RuntimeError as exc:
            raise PlanError(f"The chat model could not answer: {exc}", "model-error") from exc
    finally:
        _BUSY.release()
    return parse_reply(result.text), {"model": model["name"], "seconds": round(time.perf_counter() - started, 1)}


def style_words(state: Any, project: Project, folder: Path, brief: str | None = None) -> dict[str, Any]:
    """The film's look in words, from the brief."""
    prompt = (f"Brief: {_brief(project, brief)}\n"
              "Write the film's style in one to three sentences for an image model: materials, light, colours, lens "
              "and film stock, era. Answer as {\"text\": \"...\"}.")
    reply, facts = ask(state, prompt, _TEXT_SCHEMA)
    text = _clean(reply.get("text"), STYLE_CHARS)
    if not text:
        raise PlanError("The writer gave no words. Try again.", "bad-reply")
    return {"text": text, **facts}


_EXTRAS = re.compile(r"\b(?:passers?-?by|bystanders?|onlookers?|pedestrians?|crowds?|extras?|strangers?|"
                     r"background (?:people|figures?)|someone|somebody)\b", re.I)


def _extra(name: str, brief: str) -> bool:
    """A name that is only a background role ("Passerby", "Crowd") the brief does not mention: not a character
    (re-run 17 Dec: the cast of a one-person music video got a "Passerby")."""
    found = _EXTRAS.search(name)
    return bool(found) and not re.search(rf"\b{re.escape(found.group(0))}", brief or "", re.I)


SONG_ASK = ("This is a music video cut to its song: list only the performers and the people the brief names. An "
            "animal, an object or a place in a story shot (a bull, a whale, a vault) is not a character.")


def _named(name: str, brief: str) -> bool:
    """The brief names the character: its whole name, with or without spaces ("Crypto Raptor", "CryptoRaptor")."""
    squash = re.sub(r"[^a-z0-9]+", "", name.lower())
    return bool(squash) and (re.search(rf"\b{re.escape(name)}\b", brief, re.I) is not None
                             or (len(squash) >= 6 and squash in re.sub(r"[^a-z0-9]+", "", brief.lower())))


def song_cast(characters: list[dict[str, Any]], brief: str) -> list[dict[str, Any]]:
    """B1584: a music video's cast is its lead and the characters the brief names; the writer's other inventions
    ("Bull Trader" for "a bull and a bear facing off") were made into pictures no shot used, and a cast of more than
    the lead pasted the lead into shots that did not name it. With no lead marked, the first stays."""
    kept = [c for c in characters if c["inEveryShot"] or _named(c["name"], brief)]
    return kept or characters[:1]


def suggest_cast(state: Any, project: Project, folder: Path, brief: str | None = None) -> dict[str, Any]:
    """The characters the brief needs, each with a full look; names the cast already has are left out. The lead
    (the one the brief follows) is marked in every shot."""
    have = {r.name.strip().lower() for r in project.references.characters if r.name.strip()}
    lines = [f"Brief: {_brief(project, brief)}"]
    style = _style_line(project)
    if style:
        lines.append(style)
    if have:
        lines.append(f"The cast already has: {', '.join(sorted(have))}. Do not repeat them.")
    lines.append(f"List the characters this film needs, at most {MAX_SUGGESTED}, the ones seen on screen only: the "
                 "people the brief names or clearly needs, never passers-by, crowds or extras it does not mention. For "
                 f"each: name (a short name; invent one when the brief gives none), {WHO_ASK}, look (as the rules "
                 f"say, fitting the style), {VOICE_ASK}, lead (true for the one main character the film follows, else "
                 "false). Answer as {\"characters\": [{\"name\": \"...\", \"who\": \"...\", \"look\": \"...\", "
                 "\"voice\": \"...\", \"lead\": true}]}.")
    if project.song is not None:
        lines.append(SONG_ASK)
    reply, facts = ask(state, "\n".join(lines), _CAST_SCHEMA)
    raw = reply.get("characters")
    out: list[dict[str, Any]] = []
    seen = set(have)
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        name = _clean(item.get("name"), NAME_CHARS, one_line=True)
        look = look_with_who(item.get("who"), item.get("look") or item.get("description"))
        if not name or name.lower() in seen or _extra(name, project.plan.brief if brief is None else brief):
            continue
        seen.add(name.lower())
        voice = _clean(item.get("voice"), VOICE_CHARS, one_line=True)
        out.append({"name": name, "description": look, "inEveryShot": bool(item.get("lead")),
                    **({"voiceDescription": voice} if voice else {})})
        if len(out) >= MAX_SUGGESTED:
            break
    if sum(1 for c in out if c["inEveryShot"]) > 1:  # one lead at most
        first = next(i for i, c in enumerate(out) if c["inEveryShot"])
        for i, c in enumerate(out):
            c["inEveryShot"] = i == first
    if project.song is not None:
        out = song_cast(out, project.plan.brief if brief is None else brief)
    if not out and not have:
        raise PlanError("The writer found no characters in the brief. Add one yourself, or go on without.", "bad-reply")
    return {"characters": out, **facts}


def describe(state: Any, project: Project, folder: Path, ref_id: str, name: str | None = None) -> dict[str, Any]:
    """One character's (or place's) look in full, from the brief, the style and the words it has."""
    ref = project.reference(ref_id)
    if ref is None or any(r.id == ref.id for r in project.references.styles):
        raise ValueError(f"Unknown character or place '{ref_id}'.")
    is_place = any(r.id == ref.id for r in project.references.places)
    who = _clean(name if name is not None else ref.name, NAME_CHARS, one_line=True) or (
        "this place" if is_place else "this character")
    lines = [f"Brief: {project.plan.brief.strip() or '(none)'}"]
    style = _style_line(project)
    if style:
        lines.append(style)
    others = [f"{r.name}: {r.description}" for r in project.references.characters
              if r.id != ref.id and r.name.strip() and r.description.strip()]
    if others and not is_place:
        lines.append("Other characters (make this one clearly different): " + "; ".join(others)[:1500])
    if ref.description.strip():
        lines.append(f"What is written so far about {who}: {ref.description.strip()}")
    if is_place:
        lines.append(f"Describe the place {who} for an image model in one to three sentences: what is there, the "
                     "materials, the light and the colours, fitting the style. No people. Answer as {\"text\": \"...\"}.")
    else:
        lines.append(f"Describe how {who} looks, as the rules say, fitting the style and keeping what is written so "
                     f"far. Give {WHO_ASK} and the look as text. Answer as {{\"who\": \"...\", \"text\": \"...\"}}.")
    reply, facts = ask(state, "\n".join(lines), _TEXT_SCHEMA if is_place else _LOOK_SCHEMA)
    text = _clean(reply.get("text"), LOOK_CHARS) if is_place else look_with_who(reply.get("who"), reply.get("text"))
    if not text:
        raise PlanError("The writer gave no words. Try again.", "bad-reply")
    return {"text": text, **facts}
