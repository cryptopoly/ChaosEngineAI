"""Film from an idea (S8): the loaded chat model proposes shots, reworks one shot, or answers the direction chat.

It calls the model through ``state.runtime.generate``, the same path Chat and the Chat Studio tools use (no
second client), with a JSON schema where the engine takes one. Nothing here writes the project: the routes
return proposals, and the user applies them as ordinary ops (``apply_plan``, ``edit_shot``,
``plan_changes``), so Undo, Redo and the revision check hold. The model sees the brief, the format, the cast
and the style (words and palette; the pictures themselves only when the loaded model reads images) and the
shots so far, by number, with each shot's characters. A cast member is named in a prompt, not described: the still
adds their look and picture (``cast.apply_to_still``). Each shot's ``characters`` names, and the cast names its words
use, become ``referenceImages`` and ``castOut`` ids (``cast_fields``, B1309; unknown names are dropped and named in the
note). A proposal is fitted to the asked length within the shot cap (``fit``), and shots written as the title or end
card the brief asks for are left out (the app makes those cards). Its reply is cleaned before anyone sees it: lengths cut to the project limits, one
line titles, seconds in range, shot numbers that do not exist dropped.
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

from backend_service.storyboard import media
from backend_service.storyboard.models import Project, Shot
from backend_service.storyboard.palette import palette_words
from backend_service.storyboard.shot_checks import MAX_SHOT_SECONDS, MAX_SPEECH_SHOT_SECONDS

MIN_SHOTS, MAX_SHOTS = 4, 8  # the range the model chooses from when the length asks for no more
# The most shots one proposal writes. A shot's prompts are 150 to 250 tokens of JSON, so 30 shots fit one reply of
# the chat model (``_reply_tokens``), and 30 shots of 4 s (the shortest cap a film's size sets, ``lead.ready``) is
# the longest Length offered, 2 minutes. A longer film is planned in parts: Fill or the direction chat adds shots.
PLAN_MAX_SHOTS = 30
CLIP_MAX_SECONDS = 10.0  # a clip model makes about 10 s at most
# What the writer is asked for (D0247): shots of 2 to 5 s, 8 s when someone speaks in them, the same limits the shot
# list checks read (``shot_checks``), so a written list does not start with "too long" notes.
PLAN_SHOT_SECONDS = MAX_SHOT_SECONDS
PLAN_SPEECH_SECONDS = MAX_SPEECH_SHOT_SECONDS
FILL_RATIO = 0.9  # a proposal more than 10 % under the asked length is filled (longer shots, then more shots)
MAX_IMAGES = 4
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_BUSY = threading.Lock()


class PlanError(Exception):
    """A readable refusal; ``code`` lets the UI offer the right next step (``no-model``, ``busy``, ``bad-reply``)."""

    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


SYSTEM = (
    "You plan short films for a local video app. A film is a list of shots. Each shot becomes one still picture, "
    "made from its stillPrompt by an image model, and then a short clip, made from that still and its motionPrompt "
    "by a video model.\n"
    "Rules for every shot:\n"
    "- title: 2 to 5 words.\n"
    "- stillPrompt: one frame written for an image model: the subject, the setting, the light, the framing and the "
    "colours, in 1 to 3 concrete sentences. No camera moves, no on-screen text, no logos.\n"
    "- motionPrompt: one sentence: what moves in the shot and how the camera moves. Then one short sentence with the "
    "sounds heard in the shot, for example footsteps, wind or an engine. Do not write about music at "
    "all, not even that there is none: the film gets one score under all its shots.\n"
    f"- seconds: between 2 and {PLAN_SHOT_SECONDS:g}, or up to {PLAN_SPEECH_SECONDS:g} when someone speaks in the "
    "shot (short shots look better; a longer film needs more shots).\n"
    "- characters: the names of the characters seen in the shot, exactly as the cast lists them; [] when none. A "
    "character marked (in every shot) belongs in every shot's list unless that shot is meant to be without them.\n"
    "- A character left out of a shot (not in its characters list, or listed as left out below): do not name them "
    "anywhere in that shot's stillPrompt or motionPrompt, or the picture shows them without their look.\n"
    "- A character the cast lists: call them by their name in the stillPrompt and say what they do in this shot: "
    "their pose, action and where they face, never just standing facing us (for example \"Mia kneels by the fire, "
    "her back to us\"), and "
    "do not describe their face, hair, body or clothes there: the app adds each cast member's look, and their "
    "picture, to every shot they are in. Only a cast member marked (no look yet) is described, in the same words in "
    "every shot.\n"
    "- Anyone or anything else the story returns to (a person not in the cast, an animal, a toy, a vehicle, a place): "
    "describe it in the same full words in every shot it appears in, its size, material, colours, hair or markings and "
    "clothes, never only its name (each picture is made without seeing the others).\n"
    "- Follow the visual style and palette when one is given.\n"
    "Answer with JSON only, no other text."
)

_SHOT_FIELDS = {
    "title": {"type": "string"},
    "stillPrompt": {"type": "string"},
    "motionPrompt": {"type": "string"},
    "seconds": {"type": "number"},
    "characters": {"type": "array", "items": {"type": "string"}},  # cast names (B1309), mapped to ids by cast_fields
    # Words said aloud (B1489), asked for only when the brief wants speech (``LINES_ASK``); speakers mapped by line_fields.
    "lines": {"type": "array", "items": {"type": "object", "properties": {"speaker": {"type": "string"},
                                                                         "text": {"type": "string"}},
                                         "required": ["text"]}},
}
LINES_ASK = (" Someone speaks in this film: give each shot \"lines\", the words said aloud in it, as "
             "[{\"speaker\": a cast name or \"\" for the narrator, \"text\": the words}], at most two short lines, [] "
             "when nobody speaks there. Never put the words in the motionPrompt.")
_REQUIRED = ["title", "stillPrompt", "motionPrompt", "seconds"]

def propose_schema(low: int = MIN_SHOTS, high: int = MAX_SHOTS) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "shots": {"type": "array", "minItems": low, "maxItems": high,
                      "items": {"type": "object", "properties": _SHOT_FIELDS, "required": _REQUIRED}},
            "note": {"type": "string"},
        },
        "required": ["shots"],
    }


PROPOSE_SCHEMA = propose_schema()


def _more_schema(count: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {"add": {"type": "array", "minItems": 1, "maxItems": count + 2, "items": {
            "type": "object", "properties": {"after": {"type": "integer"}, **_SHOT_FIELDS},
            "required": ["after", *_REQUIRED]}}},
        "required": ["add"],
    }

REWORK_SCHEMA = {
    "type": "object",
    "properties": {**_SHOT_FIELDS, "why": {"type": "string"}},
    "required": ["stillPrompt", "why"],
}

DIRECT_SCHEMA = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "edits": {"type": "array", "items": {"type": "object", "properties": {"shot": {"type": "integer"}, **_SHOT_FIELDS},
                                              "required": ["shot"]}},
        "add": {"type": "array", "items": {"type": "object", "properties": {"after": {"type": "integer"}, **_SHOT_FIELDS},
                                            "required": ["after", "stillPrompt"]}},
        "remove": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["reply"],
}


# ---- cleaning what the model wrote ----
def _text(value: Any, limit: int, one_line: bool = False) -> str:
    text = _CONTROL.sub("", str(value or "")).strip()
    if one_line:
        text = re.sub(r"[\r\n\t]+", " ", text)
    return text[:limit].strip()


def _seconds(value: Any, default: float = 4.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):  # NaN or infinity (a model can write 1e999)
        return default if number != number else (10.0 if number > 0 else 1.0)
    return max(1.0, min(10.0, round(number * 2) / 2))  # a clip model makes about 10 s at most


def _items(value: Any) -> list[Any]:
    """A list from the model's answer, or an empty one when it wrote something else there (a number, a word)."""
    return value if isinstance(value, list) else []


def clean_shot(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    shot = {
        "title": _text(raw.get("title"), 200, one_line=True),
        "stillPrompt": _text(raw.get("stillPrompt"), 4000),
        "motionPrompt": _text(raw.get("motionPrompt"), 4000),
        "seconds": _seconds(raw.get("seconds")),
    }
    return shot if shot["stillPrompt"] or shot["title"] else None


def mentioned(project: Project, raw: Any) -> list[str]:
    """The cast characters a shot's own words name (title, stillPrompt, motionPrompt; whole words, any case), in cast
    order. The planner tells the model to call a cast member by name, so a shot that names one has them in it even
    when the model left its ``characters`` list short."""
    if not isinstance(raw, dict):
        return []
    text = " ".join(str(raw.get(key) or "") for key in ("title", "stillPrompt", "motionPrompt"))
    out = []
    for ref in project.references.characters:
        name = " ".join(ref.name.split())
        if name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.I):
            out.append(ref.id)
    return out


def cast_fields(project: Project, raw: Any, keep: list[str] | None = None) -> tuple[dict[str, Any], list[str]]:
    """The shot's cast from the model's ``characters`` names (B1309) and the cast names its words use (``mentioned``):
    ``referenceImages`` (the shot's places and styles in ``keep``, then the characters) and ``castOut`` (every-shot
    characters it left out), plus the listed names that match no character, which are dropped. No cast, or neither a
    ``characters`` list nor a cast name in the words: no change ({})."""
    names = raw.get("characters") if isinstance(raw, dict) else None
    if not project.references.characters:
        return {}, []
    named_in_words = mentioned(project, raw)
    if not isinstance(names, list):
        if not named_in_words:
            return {}, []
        names = []
    by_key: dict[str, str] = {}
    for ref in project.references.characters:
        by_key[ref.id.lower()] = ref.id
        if ref.name.strip():
            by_key.setdefault(" ".join(ref.name.split()).lower(), ref.id)
    named: list[str] = []
    unknown: list[str] = []
    for value in names[:50]:
        text = _text(value, 200, one_line=True)
        ref_id = by_key.get(" ".join(text.split()).lower())
        if ref_id is None:
            if text and text not in unknown:
                unknown.append(text)
        elif ref_id not in named:
            named.append(ref_id)
    named.extend(i for i in named_in_words if i not in named)
    characters = {r.id for r in project.references.characters}
    others = [i for i in keep or [] if i not in characters and project.reference(i) is not None]
    refs = (others + named)[:8]
    out = [r.id for r in project.references.characters if r.inEveryShot and r.id not in refs]
    return {"referenceImages": refs, "castOut": out}, unknown


def line_fields(project: Project, raw: Any) -> dict[str, Any]:
    """``{"lines": [{speaker, text}]}`` from the model's ``lines`` (B1489): a speaker the cast does not have becomes
    the narrator (None), blank lines go, two lines a shot at most. {} when it wrote none, and always in a film cut to
    its song (B1581): the song sings the words, so a lyric the writer copies in is not a line to speak."""
    from backend_service.storyboard.cast_voices import resolve_speaker

    if project.song is not None:
        return {}
    items = raw.get("lines") if isinstance(raw, dict) else None
    out = []
    for item in _items(items)[:2]:
        text = _text(item.get("text") if isinstance(item, dict) else item, 500, one_line=True)
        if text:
            speaker = resolve_speaker(project, item.get("speaker")) if isinstance(item, dict) else None
            out.append({"speaker": speaker, "text": text})
    return {"lines": out} if out else {}


def _unknown_note(unknown: list[str]) -> str:
    return f" Left out names that are not in the cast: {', '.join(unknown[:8])}." if unknown else ""


def parse_reply(text: str) -> dict[str, Any]:
    """The JSON object in a model reply (thinking, a code fence or a sentence around it are ignored)."""
    from backend_service.helpers.request_guards import strip_json_fence
    from backend_service.reasoning_split import strip_thinking_tokens

    body = strip_json_fence(strip_thinking_tokens(text or "")).strip()
    try:
        value = json.loads(body)
    except ValueError:
        start, end = body.find("{"), body.rfind("}")
        if start == -1 or end <= start:
            raise PlanError("The model did not answer with a plan. Try again, or load a larger chat model.", "bad-reply") from None
        try:
            value = json.loads(body[start:end + 1])
        except ValueError:
            raise PlanError("The model's answer was not readable. Try again, or load a larger chat model.", "bad-reply") from None
    if not isinstance(value, dict):
        raise PlanError("The model did not answer with a plan. Try again.", "bad-reply")
    return value


# ---- what the model is told ----
def _format_line(project: Project) -> str:
    d = project.defaults
    return f"Format: {d.exportPreset} at {d.resolution} ({d.width}x{d.height})."


def _refs_lines(project: Project) -> list[str]:
    lines: list[str] = []
    for label, refs in (("Character", project.references.characters), ("Place", project.references.places)):
        for ref in refs:
            every = " (in every shot)" if label == "Character" and ref.inEveryShot else ""
            bare = " (no look yet)" if label == "Character" and not ref.description.strip() and not ref.images else ""
            if ref.name or ref.description or every:
                lines.append(f"{label}: {ref.name or 'unnamed'}{every}{bare}"
                             f"{': ' + ref.description if ref.description else ''}")
    from backend_service.storyboard.style import styles_in_use

    for ref in styles_in_use(project):
        bits = [ref.description.strip()] if ref.description.strip() else []
        if ref.palette:
            bits.append(f"palette {palette_words(ref.palette)}")
        lines.append(f"Visual style{' ' + repr(ref.name) if ref.name else ''}: {'; '.join(bits) or 'see the pictures'}")
    return lines


def context(project: Project, brief: str | None = None, film_seconds: float | None = None) -> str:
    brief = project.plan.brief if brief is None else brief
    film_seconds = project.plan.filmSeconds if film_seconds is None else film_seconds
    lines = [f"Project: {project.name}", _format_line(project)]
    if film_seconds:
        lines.append(f"Target length: about {round(film_seconds)} seconds.")
    if brief.strip():
        lines.append(f"Brief: {brief.strip()}")
    lines.extend(_refs_lines(project))
    return "\n".join(lines)


def _left_out_names(project: Project, shot: Shot) -> str:
    """The names of the characters a shot casts out (``castOut``), for the writer: a cast-out character gets no look
    words even when the shot's text names them, so the writer is told to drop the name (D0285)."""
    names = [r.name.strip() for r in project.references.characters if r.id in shot.castOut and r.name.strip()]
    return ", ".join(names)


def shots_text(project: Project) -> str:
    if not project.shots:
        return "There are no shots yet."
    from backend_service.storyboard.cast import shot_cast

    rows = []
    for number, shot in enumerate(project.shots, 1):
        cast = ", ".join(r.name or "unnamed" for r in shot_cast(project, shot))
        out = _left_out_names(project, shot)
        rows.append(f"Shot {number}: {shot.title or 'untitled'} ({shot.seconds:g} s){' [locked]' if shot.locked else ''}\n"
                    f"  still: {shot.stillPrompt or '-'}\n  motion: {shot.motionPrompt or '-'}"
                    + (f"\n  characters: {cast or '-'}" if project.references.characters else "")
                    + (f"\n  left out (do not name): {out}" if out else ""))
    total = sum(shot.seconds for shot in project.shots)
    return f"Current shots ({len(project.shots)}, {total:g} s in all):\n" + "\n".join(rows)


def reference_pictures(project: Project, folder: Path, limit: int = MAX_IMAGES) -> tuple[list[str], list[str]]:
    """Base64 JPEGs (512 px) of the style pictures first, then the cast, one per reference; and which could not be
    read and why, without the person's folders."""
    from PIL import Image, UnidentifiedImageError

    out: list[str] = []
    unread: list[str] = []
    refs = project.references.styles + project.references.characters + project.references.places
    for ref in refs:
        if len(out) >= limit or not ref.images:
            continue
        try:
            with Image.open(media.inside(folder, ref.images[0].path)) as image:
                rgb = image.convert("RGB")
                rgb.thumbnail((512, 512))
                buffer = io.BytesIO()
                rgb.save(buffer, format="JPEG", quality=85)
        except media.MediaError as exc:
            unread.append(str(exc))
            continue
        except (OSError, ValueError) as exc:
            why = "not a picture the app can read" if isinstance(exc, UnidentifiedImageError) \
                else getattr(exc, "strerror", None) or str(exc)  # str() of a file error holds the full path
            unread.append(f"{Path(ref.images[0].path).name}: {why}")
            continue
        out.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
    return out, unread


# ---- calling the model ----
def chat_model(state: Any) -> dict[str, Any] | None:
    loaded = getattr(getattr(state, "runtime", None), "loaded_model", None)
    if loaded is None:
        return None
    return {"name": loaded.name, "ref": loaded.ref, "vision": bool(getattr(loaded, "visionEnabled", False))}


def ask(state: Any, project: Project, folder: Path, prompt: str, schema: dict[str, Any],
        history: list[dict[str, str]] | None = None, max_tokens: int = 6000) -> tuple[dict[str, Any], dict[str, Any]]:
    """One model call; returns (the parsed JSON, facts for the UI: model name and seconds taken)."""
    model = chat_model(state)
    if model is None:
        raise PlanError("No chat model is loaded. Load one to plan with it.", "no-model")
    if not _BUSY.acquire(blocking=False):
        raise PlanError("The model is still answering the last request.", "busy")
    started = time.perf_counter()
    try:
        images, unread = reference_pictures(project, folder) if model["vision"] else (None, [])
        if unread:
            state.add_log("storyboard", "warning", f"Planning for {project.name} without {len(unread)} of its "
                                                   f"pictures: {'; '.join(unread)}")
        state.add_log("storyboard", "info", f"Planning with {model['name']} for {project.name}")
        try:
            result = state.runtime.generate(prompt=prompt, history=history or [], system_prompt=SYSTEM,
                                            max_tokens=max_tokens, temperature=0.7, images=images or None,
                                            json_schema=schema)
        except RuntimeError as exc:
            raise PlanError(f"The chat model could not answer: {exc}", "model-error") from exc
    finally:
        _BUSY.release()
    facts = {"model": model["name"], "seconds": round(time.perf_counter() - started, 1),
             "sawPictures": bool(images)}
    return parse_reply(result.text), facts


def shot_cap(longest: float | None) -> dict[str, Any]:
    """The longest shot to plan with: what fits in memory at the film's size (``lead.ready.longest_clip``) when that is
    below the clip model's limit, else the limit. ``reason``: "memory" or "model"."""
    if longest:
        return {"seconds": min(float(longest), CLIP_MAX_SECONDS), "reason": "memory"}
    return {"seconds": CLIP_MAX_SECONDS, "reason": "model"}


def shot_range(film_seconds: float | None, count: int | None, cap: float) -> tuple[int, int]:
    """How many shots to ask for: a count the person picked, raised to the fewest that can fill the length at shots
    of ``cap`` seconds; else from that fewest (at least 4, or the shots of about 5 s a short film holds) to the most
    shots of about 5 s the length holds (at least 8, or one a 2 s shot for a short film). Never more than
    ``PLAN_MAX_SHOTS``. A 60 s film with 10 s clips is 6 to 12 shots; with a 4 s cap, 15; a 10 s film 2 to 5."""
    fewest = math.ceil(film_seconds / cap) if film_seconds else 0
    if count:
        exact = min(PLAN_MAX_SHOTS, max(count, fewest))
        return exact, exact
    if not film_seconds:
        return MIN_SHOTS, MAX_SHOTS
    low = min(PLAN_MAX_SHOTS, max(fewest, min(MIN_SHOTS, math.ceil(film_seconds / 5))))
    high = min(PLAN_MAX_SHOTS, max(low, min(MAX_SHOTS, math.ceil(film_seconds / 2)), math.ceil(film_seconds / 5)))
    return low, high


_COUNT_WORDS = {"a single": 1, "single": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
                "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}
_SHOT_COUNT = re.compile(r"(?:(\w+)\s+)?\b(\d{1,2}|a single|single|one|two|three|four|five|six|seven|eight|nine|ten|"
                         r"eleven|twelve)(?:\s+|-)(?:short\s+|quick\s+|long\s+)?shots?\b", re.I)
# Words before a number that make it some of the shots, not how many there are ("the first two shots").
_NOT_A_COUNT = {"first", "last", "next", "final", "opening", "closing", "other", "the", "these", "those", "both"}


def shots_asked(brief: str) -> int | None:
    """The number of shots a brief asks for in so many words ("in three shots", "a 2-shot film", "a single shot"),
    or None when it names none or names different numbers. Read in app code: the writer is told the exact count."""
    found: set[int] = set()
    for match in _SHOT_COUNT.finditer(brief or ""):
        before, word = (match.group(1) or "").lower(), match.group(2).lower()
        if before in _NOT_A_COUNT:
            continue
        number = int(word) if word.isdigit() else _COUNT_WORDS[word]
        if 1 <= number <= PLAN_MAX_SHOTS:
            found.add(number)
    return found.pop() if len(found) == 1 else None


def _reply_tokens(high: int) -> int:
    return max(6000, 400 * high)


def _total(shots: list[dict[str, Any]]) -> float:
    return round(sum(float(s.get("seconds") or 0) for s in shots), 1)


def stretch(shots: list[dict[str, Any]], target: float, cap: float) -> int:
    """Lengthen the shortest shots half a second at a time, none past ``cap``, until the shots add up to ``target``
    or every one is at the cap. Changes ``shots`` in place; returns how many shots got longer."""
    changed: set[int] = set()
    total = _total(shots)
    while total < target - 0.25:
        room = [i for i, s in enumerate(shots) if float(s["seconds"]) + 0.5 <= cap]
        if not room:
            break
        i = min(room, key=lambda n: (float(shots[n]["seconds"]), n))
        shots[i]["seconds"] = float(shots[i]["seconds"]) + 0.5
        total += 0.5
        changed.add(i)
    return len(changed)


MIN_FIT_SECONDS = 2.0  # fitting a plan to the length never makes a shot shorter than this


def fit(shots: list[dict[str, Any]], target: float, cap: float) -> int:
    """Make the shots add up to ``target`` (to the half second), as far as the limits allow: the shortest get longer,
    none past ``cap``, when the film is short; the longest get shorter, none under ``MIN_FIT_SECONDS``, when it is long.
    Changes ``shots`` in place; returns how many shots changed length."""
    longer = stretch(shots, target, cap)
    shorter: set[int] = set()
    total = _total(shots)
    while total > target + 0.25:
        room = [i for i, s in enumerate(shots) if float(s["seconds"]) - 0.5 >= MIN_FIT_SECONDS]
        if not room:
            break
        i = max(room, key=lambda n: (float(shots[n]["seconds"]), -n))
        shots[i]["seconds"] = float(shots[i]["seconds"]) - 0.5
        total -= 0.5
        shorter.add(i)
    return longer + len(shorter)


_CARD_SHOT = re.compile(r"\b(?:title|end|opening|closing)[\s-]+(?:card|title|screen)\b|\bend credits\b|\btitle sequence\b", re.I)


def drop_card_shots(shots: list[dict[str, Any]]) -> int:
    """Take out shots the model wrote as the title or end card (the app makes those cards itself, from the export
    settings ``apply_plan`` turns on). Only a shot whose title names such a card goes. Returns how many went."""
    keep = [s for s in shots if not _CARD_SHOT.search(str(s.get("title") or ""))]
    gone = len(shots) - len(keep)
    if keep and gone:
        shots[:] = keep
        return gone
    return 0


def _listing(shots: list[dict[str, Any]]) -> str:
    return "\n".join(f"Shot {n}: {s.get('title') or 'untitled'} ({float(s['seconds']):g} s)\n  still: "
                     f"{s.get('stillPrompt') or '-'}\n  motion: {s.get('motionPrompt') or '-'}"
                     for n, s in enumerate(shots, 1))


def _ask_more(state: Any, project: Project, folder: Path, shots: list[dict[str, Any]], target: float,
              cap: float, count: int) -> list[dict[str, Any]]:
    """``shots`` with up to ``count`` more the model writes where they belong in the story (a new list)."""
    prompt = (f"{context(project)}\n\nThe shots so far ({len(shots)}, {_total(shots):g} s in all):\n{_listing(shots)}\n\n"
              f"The film must run about {round(target)} seconds, so it is {target - _total(shots):g} s short. Write "
              f"{count} more shots that belong in this story, each up to {cap:g} seconds, and say where each goes. "
              'Answer as {"add": [{"after": number of the shot it follows, 0 for the start, "title": ..., '
              '"stillPrompt": ..., "motionPrompt": ..., "seconds": ..., "characters": [names]}]}.')
    reply, _facts = ask(state, project, folder, prompt, _more_schema(count), max_tokens=_reply_tokens(count))
    out = [dict(s) for s in shots]
    added: list[tuple[int, dict[str, Any]]] = []
    for raw in _items(reply.get("add"))[:count]:
        shot = clean_shot(raw)
        if shot is None:
            continue
        try:
            after = max(0, min(len(shots), int(raw.get("after"))))
        except (TypeError, ValueError, OverflowError):
            after = len(shots)
        shot["seconds"] = min(shot["seconds"], cap)
        added.append((after, {**shot, **cast_fields(project, raw)[0]}))
    for after, shot in sorted(added, key=lambda pair: pair[0], reverse=True):  # from the end: earlier places hold
        out.insert(after, shot)
    return out


def fill(state: Any, project: Project, folder: Path, shots: list[dict[str, Any]], target: float,
         cap: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Shots that reach ``target`` within ``cap`` a shot when they can: longer shots first, then, still more than
    10 % short, more shots from the model (once). Returns the shots and what was done: ``stretched`` and ``added``
    shots, the ``total``, and ``short`` when the film is still under 90 % of the target."""
    shots = [dict(s) for s in shots]
    done = {"stretched": 0, "added": 0}
    if _total(shots) < target * FILL_RATIO:
        done["stretched"] = stretch(shots, target, cap)
    if _total(shots) < target * FILL_RATIO and len(shots) < PLAN_MAX_SHOTS:
        need = min(PLAN_MAX_SHOTS - len(shots), math.ceil((target - _total(shots)) / cap))
        try:
            more = _ask_more(state, project, folder, shots, target, cap, need)
        except PlanError as exc:  # the stretched shots stay; the card says the film is still short
            state.add_log("storyboard", "warning", f"Could not add shots to fill {round(target)} s: {exc}")
        else:
            done["added"] = len(more) - len(shots)
            shots = more[:PLAN_MAX_SHOTS]
            stretch(shots, target, cap)
    total = _total(shots)
    return shots, {**done, "total": total, "short": total < target * FILL_RATIO}


def propose(state: Any, project: Project, folder: Path, brief: str, film_seconds: float | None,
            count: int | None, longest: float | None = None) -> dict[str, Any]:
    """``longest``: the longest shot this computer can render at the film's size, when that is below the usual 10 s.
    Asks for as many shots as the length needs at that cap (``shot_range``), then fills the reply when it falls more
    than 10 % short (``fill``). The cap used is logged and returned (``shotCap``, ``capReason``)."""
    if not brief.strip() and not project.plan.brief.strip():
        raise PlanError("Write a few words about the film first.", "no-brief")
    cap = min(longest, PLAN_SHOT_SECONDS) if longest else PLAN_SHOT_SECONDS
    low, high = shot_range(film_seconds, count or shots_asked(brief or project.plan.brief), cap)
    want = f"exactly {low}" if low == high else f"{low} to {high}"
    length = f" whose seconds add up to about {round(film_seconds)}" if film_seconds else ""
    limit = (f" No shot is longer than {longest:g} seconds: this computer cannot render a longer one at this size."
             if longest and longest < PLAN_SHOT_SECONDS else "")
    reason = "memory" if longest and longest < PLAN_SHOT_SECONDS else "model"
    state.add_log("storyboard", "info",
                  f"Plan for {project.name}: {f'{round(film_seconds)} s asked' if film_seconds else 'no length asked'}, "
                  f"shots up to {cap:g} s ({'what fits in memory at the film size' if reason == 'memory' else 'the shot length asked for'}), "
                  f"{want} shots")
    from backend_service.keep_going.project_state import wants_cards

    where = {"titleCard": "before the first shot", "endCard": "after the last shot"}
    cards = [where[c] for c in wants_cards(brief or project.plan.brief)]
    card = (f" The app shows the film's title on its own card {' and '.join(cards)}: write no shot for the title and no "
            "text in any shot.") if cards else ""
    prompt = (f"{context(project, brief, film_seconds)}\n\nWrite {want} shots{length} that tell this film from start to "
              f"finish.{limit}{card} "
              'Answer as {"shots": [{"title": ..., "stillPrompt": ..., "motionPrompt": ..., "seconds": ..., '
              '"characters": [names]}], "note": "one sentence on the idea"}.')
    from backend_service.keep_going.project_state import wants_voice

    if project.song is None and wants_voice(brief or project.plan.brief):
        prompt += LINES_ASK
    reply, facts = ask(state, project, folder, prompt, propose_schema(low, high), max_tokens=_reply_tokens(high))
    shots: list[dict[str, Any]] = []
    unknown: list[str] = []
    for raw in _items(reply.get("shots")):
        shot = clean_shot(raw)
        if shot is None or len(shots) >= high + 4:
            continue
        cast, missing = cast_fields(project, raw)
        unknown.extend(n for n in missing if n not in unknown)
        lines = line_fields(project, raw)
        top = max(cap, min(longest, PLAN_SPEECH_SECONDS) if longest else PLAN_SPEECH_SECONDS) if lines else cap
        shot["seconds"] = min(shot["seconds"], top)
        shots.append({**shot, **cast, **lines})
    if not shots:
        raise PlanError("The model answered without any shots. Try again, or say more in the brief.", "bad-reply")
    cards_dropped = drop_card_shots(shots) if cards else 0
    filled = None
    if film_seconds and _total(shots) < film_seconds * FILL_RATIO:
        shots, filled = fill(state, project, folder, shots, film_seconds, cap)
        state.add_log("storyboard", "info", f"Plan for {project.name} filled to {filled['total']:g} s: "
                      f"{filled['stretched']} shots longer, {filled['added']} added")
    # The Shots step lands the reply as the film's shots: they add up to the asked length when the limits allow.
    fitted = fit(shots, float(film_seconds), cap) if film_seconds else 0
    if fitted or cards_dropped:
        state.add_log("storyboard", "info", f"Plan for {project.name}: {fitted} shot lengths fitted to "
                      f"{_total(shots):g} of {round(film_seconds or 0)} s, {cards_dropped} title card shots left out")
    return {"shots": shots, "note": (_text(reply.get("note"), 400) + _unknown_note(unknown)).strip(), **facts,
            "shotCap": cap, "capReason": reason, "maxShots": PLAN_MAX_SHOTS, "filled": filled,
            "fitted": fitted, "total": _total(shots)}


def _history(raw: list[dict[str, str]], limit: int = 12) -> list[dict[str, str]]:
    return [{"role": m["role"], "text": _text(m.get("text"), 4000)} for m in raw[-limit:]
            if m.get("role") in ("user", "assistant") and m.get("text")]


# The Shots step's Rewrite (an empty message): the same moment, written again, at the same length.
REWRITE_ASK = ("write this shot again: the same moment in the story, told a fresh way (another framing, angle or "
               "light), with the same characters and the same length")


def rework(state: Any, project: Project, folder: Path, shot: Shot, message: str,
           history: list[dict[str, str]]) -> dict[str, Any]:
    number = next(i for i, s in enumerate(project.shots, 1) if s.id == shot.id)
    ask_for = message.strip() or REWRITE_ASK
    out = _left_out_names(project, shot)
    keep_out = (f"Shot {number} leaves out {out}: do not name them in its prompts unless the person asks for them.\n"
                if out else "")
    prompt = (f"{context(project)}\n\n{shots_text(project)}\n\nRework shot {number} only. The person asks: "
              f"{ask_for}\n{keep_out}"
              'Answer as {"title": ..., "stillPrompt": ..., "motionPrompt": ..., "seconds": ..., "characters": [names], '
              '"why": "one or two sentences on what you changed and why"}.')
    reply, facts = ask(state, project, folder, prompt, REWORK_SCHEMA, _history(history), max_tokens=4000)
    cleaned = clean_shot({"title": shot.title, "motionPrompt": shot.motionPrompt, "seconds": shot.seconds, **reply})
    if cleaned is None or not cleaned["stillPrompt"]:
        raise PlanError("The model did not write a new prompt. Try again with a clearer ask.", "bad-reply")
    cast, unknown = cast_fields(project, reply, shot.referenceImages)
    why = (_text(reply.get("why"), 600) or "No reason given.") + _unknown_note(unknown)
    return {"shot": {**cleaned, **cast}, "why": why, **facts}


def _number_to_id(project: Project, value: Any) -> str | None:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return project.shots[number - 1].id if 1 <= number <= len(project.shots) else None


def _kept_before(project: Project, shot_id: str | None, removed: list[str]) -> str | None:
    """``shot_id``, or the nearest shot before it that stays, when the same answer removes it."""
    if shot_id is None or shot_id not in removed:
        return shot_id
    ids = [s.id for s in project.shots]
    for candidate in reversed(ids[:ids.index(shot_id)]):
        if candidate not in removed:
            return candidate
    return None


def direct(state: Any, project: Project, folder: Path, message: str) -> dict[str, Any]:
    """The project-level direction chat: a reply, and the changes it proposes as ``plan_changes`` arguments."""
    chat = [{"role": m.role, "text": m.text} for m in project.planChat]
    prompt = (f"{context(project)}\n\n{shots_text(project)}\n\nThe person directing the film says: {message.strip()}\n"
              "Change only what they ask for. You may edit, add or remove shots, or re-plan the whole film. "
              "Never change a locked shot. "
              'Answer as {"reply": "a short answer to the person", '
              '"edits": [{"shot": number, "title"?, "stillPrompt"?, "motionPrompt"?, "seconds"?, "characters"?: [names]}], '
              '"add": [{"after": number of the shot it follows, 0 for the start, "title", "stillPrompt", "motionPrompt", "seconds", '
              '"characters": [names]}], '
              '"remove": [shot numbers]}. Leave a list empty when nothing changes there.')
    reply, facts = ask(state, project, folder, prompt, DIRECT_SCHEMA, _history(chat))
    locked = {s.id for s in project.shots if s.locked}
    unknown: list[str] = []
    edits = []
    for raw in _items(reply.get("edits")):
        shot_id = _number_to_id(project, raw.get("shot")) if isinstance(raw, dict) else None
        if not shot_id or shot_id in locked:
            continue
        change: dict[str, Any] = {"shotId": shot_id}
        for key, limit in (("title", 200), ("stillPrompt", 4000), ("motionPrompt", 4000)):
            if raw.get(key):
                change[key] = _text(raw[key], limit, one_line=key == "title")
        if raw.get("seconds") is not None:
            change["seconds"] = _seconds(raw["seconds"])
        target = project.shot(shot_id)
        cast, missing = cast_fields(project, raw, target.referenceImages if target else None)
        unknown.extend(n for n in missing if n not in unknown)
        change.update(cast)
        if len(change) > 1:
            edits.append(change)
    remove = [sid for sid in dict.fromkeys(_number_to_id(project, n) for n in _items(reply.get("remove")))
              if sid and sid not in locked]
    add = []
    for raw in _items(reply.get("add"))[:12]:
        shot = clean_shot(raw)
        if shot is None:
            continue
        after = raw.get("after")
        after_id = None if after in (0, "0", None) else _number_to_id(project, after)
        if after not in (0, "0", None) and after_id is None:
            after_id = project.shots[-1].id if project.shots else None  # a number past the end: at the end
        cast, missing = cast_fields(project, raw)
        unknown.extend(n for n in missing if n not in unknown)
        add.append({**shot, **cast, "after": _kept_before(project, after_id, remove)})
    text = (_text(reply.get("reply"), 2000) or "Done.") + _unknown_note(unknown)
    return {"reply": text, "changes": {"edits": edits, "add": add, "remove": remove},
            **facts}
