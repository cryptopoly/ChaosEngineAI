"""One voice per character (B1489): which voice each cast member speaks with, and the voice of each spoken line.

A character keeps a voice id (``Reference.voice``) for all their lines; a line with no speaker is the narrator's, the
film's own voice (``Defaults.voice``). ``pick`` gives the characters with no voice one each, from the voices that can
speak here: matched to the character's words where the voices say (a woman, an old man), never one already in use
(another character's or the narrator's) while an unused one is left, and the better-graded voices first. It reads
only the voice list it is given (``voice_speak.list_voices``), so it is pure and runs outside the project lock.
"""

from __future__ import annotations

import re
from typing import Any

from backend_service.storyboard.models import Project, Reference, SpokenLine

# Words in a character's name or look that say who they are. Plain English: the writer writes the looks in English.
_FEMALE = re.compile(r"\b(she|her|hers|woman|women|girl|lady|mother|mum|mom|grandmother|grandma|aunt|sister|daughter|"
                     r"wife|queen|princess|actress|waitress|female|madam|mrs|ms|miss|nun|witch|bride|niece)\b", re.I)
_MALE = re.compile(r"\b(he|him|his|man|men|boy|guy|gentleman|father|dad|grandfather|grandpa|uncle|brother|son|"
                   r"husband|king|prince|actor|waiter|male|sir|mr|monk|wizard|groom|nephew|beard|bearded)\b", re.I)
_OLD = re.compile(r"\b(old|older|elderly|aged|grey-haired|gray-haired|white-haired|grandmother|grandma|grandfather|"
                  r"grandpa|seasoned|wrinkled|veteran|retired|\d{2,}s|(?:[5-9]\d)[- ]year[- ]old)\b", re.I)
_YOUNG = re.compile(r"\b(young|youthful|teen|teenage|teenager|child|kid|girl|boy|student|little|(?:[0-9]|1\d)[- ]year[- ]old)\b",
                    re.I)
_GRADES = ("A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "D-", "F+", "F")


def guess(ref: Reference) -> dict[str, str | None]:
    """``{"gender": "female" | "male" | None, "age": "old" | "young" | None}`` from the character's name and look."""
    text = f"{ref.name} {ref.description} {ref.prompt}"
    female, male = len(_FEMALE.findall(text)), len(_MALE.findall(text))
    gender = "female" if female > male else "male" if male > female else None
    old, young = bool(_OLD.search(text)), bool(_YOUNG.search(text))
    return {"gender": gender, "age": "old" if old and not young else "young" if young and not old else None}


def usable(voices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The voices ``pick`` chooses from: ready to speak here, not a cloned one (a person's voice is chosen by hand) and
    not "Describe a voice" (it needs words of its own)."""
    return [v for v in voices if v.get("available") and v.get("kind") in ("builtin", "preset")
            and (v.get("capabilities") or {}).get("speak", True)]


def _language_rank(voice: dict[str, Any]) -> int:
    language = str(voice.get("language") or "").lower()
    return 0 if language.startswith("en") else 1 if language == "auto" else 2


def _grade_rank(voice: dict[str, Any]) -> int:
    grade = voice.get("grade")
    return _GRADES.index(grade) if grade in _GRADES else len(_GRADES) // 2


def _age_of(voice: dict[str, Any]) -> str | None:
    about = str(voice.get("about") or "")
    return "old" if re.search(r"\b(seasoned|mature|older|elder|low and mellow|deep)\b", about, re.I) else (
        "young" if re.search(r"\b(youthful|young|bright|playful|sunny)\b", about, re.I) else None)


def _score(voice: dict[str, Any], want: dict[str, str | None]) -> tuple[int, ...]:
    gender = voice.get("gender")
    wrong_gender = 1 if want["gender"] and gender and gender != want["gender"] else 0
    age = _age_of(voice)
    wrong_age = 1 if want["age"] and age and age != want["age"] else 0
    no_age = 1 if want["age"] and age is None else 0
    return (wrong_gender, _language_rank(voice), wrong_age, no_age, _grade_rank(voice))


def pick(project: Project, voices: list[dict[str, Any]]) -> dict[str, str]:
    """``{character id: voice id}`` for every filled character with no voice, one each, in cast order. A voice in use
    (another character's, the narrator's) is taken again only once every usable voice is in use. Empty when no voice
    can speak here."""
    pool = usable(voices)
    if not pool:
        return {}
    used = [r.voice for r in project.references.characters if r.voice]
    if project.defaults.voice:
        used.append(project.defaults.voice)
    out: dict[str, str] = {}
    for ref in project.references.characters:
        if ref.voice or ref.is_empty():
            continue
        want = guess(ref)
        ranked = sorted(pool, key=lambda v: (used.count(v["id"]), *_score(v, want), str(v["id"])))
        chosen = ranked[0]["id"]
        out[ref.id] = chosen
        used.append(chosen)
    return out


def voice_for(project: Project, line: SpokenLine, fallback: str | None = None) -> str | None:
    """The voice a line is spoken with: its speaker's, else the narrator's (the film's voice), else ``fallback`` (the
    app's own default voice)."""
    if line.speaker:
        ref = project.reference(line.speaker)
        if ref is not None and ref.voice:
            return ref.voice
    return project.defaults.voice or fallback


def speaker_name(project: Project, line: SpokenLine) -> str:
    ref = project.reference(line.speaker) if line.speaker else None
    return (ref.name.strip() if ref is not None else "") or ("Narrator" if not line.speaker else line.speaker)


def resolve_speaker(project: Project, value: Any) -> str | None:
    """A character id from what a writer gave: an id, or a name in any case. None for the narrator (empty, "narrator",
    or a name the cast does not have)."""
    text = " ".join(str(value or "").split())
    if not text or text.lower() in ("narrator", "voice-over", "voiceover", "none"):
        return None
    for ref in project.references.characters:
        if ref.id == text or (ref.name.strip() and " ".join(ref.name.split()).lower() == text.lower()):
            return ref.id
    return None
