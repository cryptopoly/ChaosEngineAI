"""Who is in a shot (B1309): the one place a shot's effective cast is worked out, and how it reaches a still.

A character marked ``inEveryShot`` is in every shot except the shots that list it in ``castOut``; a shot also
has the references it ticks itself (``referenceImages``: characters, places or styles). So a shot's effective
references are its ticked ones, in their order, followed by every ``inEveryShot`` character it neither ticks
nor leaves out. Nothing else decides this: the still request, the stale fingerprint and the planner all call
``effective_references`` / ``shot_cast``.

A still always gets the cast's names and looks written into its prompt in the same words in every shot, so
identity comes from words even when no picture can go in. The cast's pictures go in too when the still model
takes reference pictures (``style.picture_slots``, the storyboard's capability check), characters first.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from backend_service.storyboard.models import Project, Reference, Shot

CastMode = Literal["pictures", "words", "none"]
MAX_LOOK_CHARS = 300  # one character's look in the still prompt
MAX_CAST_CHARS = 1200  # the whole cast sentence


def effective_references(project: Project, shot: Shot) -> list[str]:
    """The reference ids a shot's still uses: its ticked references, then the every-shot characters it keeps."""
    ids = [i for i in shot.referenceImages if project.reference(i) is not None]
    for ref in project.references.characters:
        if ref.inEveryShot and ref.id not in ids and ref.id not in shot.castOut:
            ids.append(ref.id)
    return ids


_PRONOUNS = re.compile(r"\b(?:he|she|him|her|his|hers|himself|herself)\b", re.I)


def implied(project: Project, ref: Reference, text: str) -> bool:
    """Whether a shot's words show ``ref`` (B1570): its name or a part of it, the kind word of a non-human ("the
    raptor", ``kinds.character_words``), or, for the only character of the cast, he or she."""
    from backend_service.storyboard.kinds import character_words

    name = " ".join(ref.name.split())
    words = [name, *(part for part in name.split() if len(part) >= 3), *character_words(ref.name, ref.description)]
    for word in filter(None, words):
        if re.search(rf"(?<!\w){re.escape(word)}(?:s|es)?(?!\w)", text, re.I):
            return True
    cast = [r for r in project.references.characters if not r.is_empty()]
    return len(cast) == 1 and cast[0].id == ref.id and bool(_PRONOUNS.search(text))


def unseen(project: Project, shot: Shot) -> list[str]:
    """The every-shot characters a written shot neither ticks, leaves out nor shows in its words (``implied``): a lone
    lead was pasted into the newspaper close-up and the wall of trading screens (B1570)."""
    text = " ".join((shot.title, shot.stillPrompt, shot.motionPrompt))
    if not shot.stillPrompt.strip():
        return []
    return [r.id for r in project.references.characters if r.inEveryShot and r.id not in shot.castOut
            and r.id not in shot.referenceImages and not implied(project, r, text)]


_PEOPLE = re.compile(
    r"\b(?:he|she|him|her|his|hers|himself|herself|they|them|their|who|whose|m[ae]n|wom[ae]n|boys?|girls?|persons?|"
    r"people|child(?:ren)?|kids?|lady|ladies|guys?|figures?|silhouettes?|someone|somebody|crowds?|couples?|crew|"
    r"characters?|protagonist|heroine|hero|faces?|eyes?|hands?|fingers?|lips|hair|shoulders?)\b", re.I)
_ROLE = re.compile(r"\b\w{2,}(?:er|or|man|woman|ist|ian|eer)\b", re.I)  # "keeper", "sailor", "pianist"
_ENGLISH = re.compile(r"\b(?:the|a|an|of|and|in|on|with)\b", re.I)


def ticked_unshown(project: Project, ticks: list[str], text: str) -> list[str]:
    """The every-shot characters in ``ticks`` that the words of a shot plainly do not show (B1699): no name of theirs,
    no word for a person and no role from their look. The writer ticked the lead for a wide view of a lighthouse in a
    storm, and the picture had her standing in it. In doubt (another language, any person in the words) a tick stays."""
    if len(_ENGLISH.findall(text)) < 3 or _PEOPLE.search(text):
        return []
    words = {w.lower() for w in re.findall(r"\w+", text)}
    return [r.id for r in project.references.characters if r.id in ticks and r.inEveryShot
            and not implied(project, r, text) and not words & {w.lower() for w in _ROLE.findall(r.description)}]


def shot_cast(project: Project, shot: Shot) -> list[Reference]:
    """The characters in a shot, in the order of ``effective_references``."""
    characters = {r.id: r for r in project.references.characters}
    return [characters[i] for i in effective_references(project, shot) if i in characters]


def tidy(shot: Shot, cast_out_wins: bool) -> None:
    """Keep ``referenceImages`` and ``castOut`` apart: the list the caller just set wins an id named in both."""
    if cast_out_wins:
        shot.referenceImages = [i for i in shot.referenceImages if i not in shot.castOut]
    else:
        shot.castOut = [i for i in shot.castOut if i not in shot.referenceImages]


def _shortened(text: str, limit: int) -> str:
    """``text`` in at most ``limit`` characters, cut between two words: "along his left jawline", cut inside a word,
    told the picture model "along his lef"."""
    if len(text) <= limit:
        return text
    head, space, _ = text[:limit + 1].rpartition(" ")
    return (head if space else text[:limit]).rstrip(" ,;:.")


def cast_words(cast: list[Reference]) -> str:
    """'Characters: Mia, red-haired woman in a yellow raincoat; Tom.' written the same way in every shot, or ''."""
    parts = []
    for ref in cast:
        name = ref.name.strip() or "unnamed character"
        look = _shortened(" ".join(ref.description.split()), MAX_LOOK_CHARS).rstrip(".")
        parts.append(f"{name}, {look}" if look else name)
    if not parts:
        return ""
    return _shortened(f"Characters: {'; '.join(parts)}", MAX_CAST_CHARS - 1) + "."


_LOOK_SPLIT = re.compile(r"[.,;:]")
_LEAD_IN = r"(?:(?:who\s+)?(?:is\s+)?(?:wearing|dressed\s+in|in|with|has)\s+)?(?:(?:a|an|the|her|his|their)\s+)?"


def strip_looks(prompt: str, cast: list[Reference]) -> str:
    """``prompt`` without the phrases of the cast's looks it repeats (B1528): the app adds each look once in
    ``cast_words``, so a writer's copy ("Mia, in a yellow raincoat, runs") is said twice and weighs too much. A phrase
    of two words or more from a look, whole words (a hyphen joins words) and any case, goes with a lead-in ("wearing
    a", "in", "with"), and only in a sentence that names that character, so another person or a thing described with
    the same words stays; a sentence that would lose all its words stays whole. The punctuation left behind is tidied.
    Names and one-word phrases stay."""
    parts = re.split(r"([.!?;]+(?:\s+|$))", prompt)
    changed = False
    for i in range(0, len(parts), 2):
        sentence = parts[i]
        out = sentence
        for ref in cast:
            name = " ".join(ref.name.split())
            if not name or not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", sentence, flags=re.I):
                continue
            phrases = {" ".join(part.split()) for part in _LOOK_SPLIT.split(ref.description)}
            for phrase in sorted((p for p in phrases if len(p.split()) >= 2), key=len, reverse=True):
                body = r"\s+".join(re.escape(word) for word in phrase.split())
                out = re.sub(rf"(?<![\w-]){_LEAD_IN}{body}(?![\w-])", "\x00", out, flags=re.I)
        if out == sentence:
            continue
        tidy = _tidy(out)
        if re.search(r"\w", tidy):
            parts[i] = tidy
            changed = True
    if not changed:
        return prompt
    return " ".join("".join(parts).split()).strip(" ,;:")


def _tidy(out: str) -> str:
    """One sentence (its removed phrases marked with NUL) without them and the punctuation they leave."""
    out = re.sub(r"\x00(?:\s*[,;:]?\s*\x00)+", "\x00", out)
    out = re.sub(r"\s*,\s*\x00\s*,\s*", " ", out).replace("\x00", "")  # "Mia, <look>, runs": "Mia runs"
    out = re.sub(r"\s+([,.;:])", r"\1", out)
    out = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", out)
    out = re.sub(r"\(\s*[,;:]?\s*\)", "", out)
    out = re.sub(r"\(\s*[,;:]\s*", "(", out)
    out = re.sub(r"\s*[,;:]\s*\)", ")", out)
    return " ".join(out.split()).strip(" ,;:")


NO_SLOTS_NOTE = "The still model takes no reference pictures, so {names} went in as words only."


def note_reason(note: str) -> str:
    """Why a take's cast went in as words only, from its ``castNote``: "model" (the still model takes no reference
    picture) or "not-made" (the cast picture did not exist yet)."""
    return "model" if note.startswith(NO_SLOTS_NOTE.split("{")[0]) else "not-made"


def apply_to_still(project: Project, shot: Shot, paths: list[str], slots: int,
                   prompt: str) -> tuple[list[str], str, CastMode, str]:
    """(reference paths, prompt, how the cast went in, a note for the take) for one still.

    ``paths`` are the pictures of the shot's effective references, characters first (``generators.reference_paths``);
    ``slots`` is how many the still model takes. The cast's words are added to the prompt whatever the model."""
    cast = shot_cast(project, shot)
    paths = paths[:max(0, slots)]
    words = cast_words(cast)
    if words and words not in prompt:
        prompt = f"{strip_looks(prompt, cast).rstrip()} {words}".strip()
    if not cast:
        return paths, prompt, "none", ""
    with_pictures = [r for r in cast if r.images]
    if with_pictures and slots > 0:
        missing = ", ".join(r.name.strip() or "unnamed" for r in cast if not r.images)
        return paths, prompt, "pictures", f"No pictures of {missing} yet, so they went in as words only." if missing else ""
    names = ", ".join(r.name.strip() or "unnamed" for r in cast)
    if with_pictures:
        note = NO_SLOTS_NOTE.format(names=names)
    else:
        note = f"No pictures of {names} yet, so they went in as words only."
    return paths, prompt, "words", note


def cast_mode(project: Project, variant: dict[str, Any] | None) -> CastMode:
    """How the every-shot characters reach this still model: as pictures, as words only, or not at all."""
    from backend_service.storyboard.style import picture_slots

    every = [r for r in project.references.characters if r.inEveryShot]
    if not every:
        return "none"
    return "pictures" if picture_slots(variant) > 0 and any(r.images for r in every) else "words"
