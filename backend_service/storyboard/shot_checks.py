"""Shot list checks (B1488): what to change in a shot list before anything renders, read by app code alone.

Six checks, each a warning, never a block: three or more shots in a row of the same length (``equal-run``; never shots
cut to a song's beats, B1573), the
same person at the same size in two shots in a row (``same-size``), a shot longer than video models hold
(``long``), and three things video models do badly, read from a shot's words: readable text (``text``), fights and
carried bodies (``fight``) and objects passed from hand to hand (``hand-over``). The numbers and the list come from
the research note ``research/ai-film-techniques-2026-12-14.md`` in the private hub (techniques 4, 8 and 10).

``check`` works on plain ``ShotFacts`` (so a shot template can be checked before it is a project), ``check_project``
on a project's shots: only shots that will still be made are flagged (not locked, not footage, no picture or clip
yet). Each note says which shot it sits on (``at``), its ``key`` (``code:shot id``, what "Keep as is" stores in
``Flow.checksKept``) and, where an obvious one exists, a ``fix``: ``lengths`` (``set_lengths`` arguments), ``edit``
(``edit_shot`` arguments: the size words swapped) or ``rewrite`` (an ask for the writer, ``planner.rework``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

# Technique 4 (Kalshi, Air Head, Anamnesis, Chua): make 5 s, use 2 to 4; at most 5 s a shot, 8 s with speech; no
# three shots in a row of equal length.
MAX_SHOT_SECONDS = 5.0
MAX_SPEECH_SHOT_SECONDS = 8.0
EQUAL_RUN = 3
EQUAL_TOLERANCE = 0.25  # lengths closer than this read as the same length
VARY_STEP = 1.0  # how far "Vary the lengths" moves a shot; the run keeps its total where the length limit allows
VARY_HALF_STEP = 0.5  # the step when the run is already at the limit: the run gets this much shorter per three shots
MIN_VARIED_SECONDS = 2.0  # never vary a shot below this (technique 4: use 2 to 4 s)
# Technique 10 (Patchwright, coverage guides): never the same person at the same size twice in a row.
# Technique 8 (Wistia, Kalshi, Washed Out, Anamnesis): flag fights, carried bodies, objects changing hands, readable text.

CODES = ("equal-run", "same-size", "long", "text", "fight", "hand-over")
RISKY = ("text", "fight", "hand-over")

_I = re.IGNORECASE
# Shot sizes as a prompt names them, closest first. Abbreviations count only in capitals ("CU", not "cu").
_SIZES: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    ("extreme-close", (re.compile(r"\bextreme(?:ly)?[ -]close[ -]?ups?\b", _I), re.compile(r"\bmacro shot\b", _I),
                       re.compile(r"\bECU\b"))),
    ("medium-close", (re.compile(r"\bmedium[ -]close[ -]?ups?\b", _I), re.compile(r"\bchest[ -]up\b", _I),
                      re.compile(r"\bMCU\b"))),
    ("close", (re.compile(r"\bclose[ -]?ups?\b", _I), re.compile(r"\btight shot\b", _I),
               re.compile(r"\bhead and shoulders\b", _I), re.compile(r"\bCU\b"))),
    ("over-shoulder", (re.compile(r"\bover[ -]the[ -]shoulder\b", _I), re.compile(r"\bOTS\b"))),
    ("insert", (re.compile(r"\binsert shot\b", _I), re.compile(r"\bdetail shot\b", _I))),
    ("medium", (re.compile(r"\bmedium(?:[ -]wide)? shot\b", _I), re.compile(r"\bmid[ -]shot\b", _I),
                re.compile(r"\bwaist[ -]up\b", _I), re.compile(r"\bcowboy shot\b", _I), re.compile(r"\bMS\b"))),
    ("full", (re.compile(r"\bfull[ -](?:body|length|figure) shot\b", _I), re.compile(r"\bfull shot\b", _I),
              re.compile(r"\bfull[ -]body\b", _I), re.compile(r"\bhead to toe\b", _I))),
    ("wide", (re.compile(r"\b(?:extreme |very )?wide(?:[ -]angle)?[ -](?:shot|view|frame)\b", _I),
              re.compile(r"\bwide[ -]angle\b", _I), re.compile(r"\bextreme wide\b", _I),
              re.compile(r"\bestablishing shot\b", _I), re.compile(r"\blong shot\b", _I),
              re.compile(r"\baerial (?:shot|view)\b", _I), re.compile(r"\b(?:WS|LS|EWS)\b"))),
)
# The size "Change the size" moves a shot to, and the words it writes in place of the old size.
OTHER_SIZE = {"extreme-close": "medium", "close": "medium", "medium-close": "wide", "medium": "close",
              "full": "close", "wide": "medium", "over-shoulder": "close"}
SIZE_WORDS = {"medium": "medium shot", "close": "close-up", "wide": "wide shot", "insert": "insert shot",
              "over-shoulder": "over-the-shoulder shot", "full": "full shot", "medium-close": "medium close-up",
              "extreme-close": "extreme close-up"}  # the last five: what a shot template writes (``shot_templates``)

_NEGATION = re.compile(r"\b(?:no|not|without|never|nor|free of|instead of)\b[^.;:!?]{0,24}$", _I)
_RISKY: dict[str, re.Pattern[str]] = {
    "text": re.compile(
        r"\b(?:signs?|signpost|signboard|signage|billboards?|posters?|banners?|placards?|headlines?|newspapers?|"
        r"letters?|lettering|handwrit\w*|written|writing|texts?|inscriptions?|captions?|labels?|logos?|menus?|"
        r"scoreboards?|(?:license|number) plates?|title cards?|subtitles?|graffiti|words|that (?:says|reads)|"
        r"spell(?:s|ed|ing)|(?:phone|computer|laptop|tv|monitor) screens?)\b", _I),
    "fight": re.compile(
        r"\b(?:fights?|fighting|fought|fist ?fights?|sword ?fights?|brawl\w*|punch(?:es|ed|ing)?|duel\w*|spars|"
        r"sparring|wrestl\w*|grappl\w*|tackl\w*|combat|battles?|battling|stab(?:s|bed|bing)?|scuffl\w*|melee|"
        r"gunfights?|shoot-?outs?|attack(?:s|ed|ing)?|shoot(?:s|ing)? at|"
        r"(?:kick|hit|strike|shove|push|grab)(?:s|es|ing)? (?:him|her|them|the man|the woman)|"
        r"(?:carr(?:y|ies|ying|ied)|drag(?:s|ging|ged)?) (?:him|her|them|a body|the body|an? (?:child|boy|girl|man|"
        r"woman|person)|the (?:child|boy|girl|man|woman|wounded))|in (?:his|her|their) arms)\b", _I),
    "hand-over": re.compile(
        r"\b(?:hand(?:s|ed|ing)? (?:over|back|him|her|them|it)|hand(?:s|ed|ing)? (?:a|an|the|his|her|their) "
        r"[\w-]+(?: [\w-]+)? to|pass(?:es|ed|ing)? (?:him|her|them|it)|pass(?:es|ed|ing)? (?:a|an|the|his|her|"
        r"their) [\w-]+(?: [\w-]+)? to|giv(?:es|e|ing) (?:him|her|them) (?:a|an|the|his|her|their)|"
        r"offer(?:s|ed|ing)? (?:him|her|them) (?:a|an|the)|tak(?:es|e|ing) (?:a|an|the|his|her|their) [\w-]+ from|"
        r"exchang(?:e|es|ed|ing) (?:a|an|the|gifts|glances? and)|swap(?:s|ped|ping)? (?:the|their))\b", _I),
}
_SPEECH = re.compile(
    r"[\"“][^\"”]{3,}[\"”]|\b(?:says?|said|speaks?|speaking|talks?|talking|asks?|replies|repl(?:y|ied)|"
    r"whispers?|shouts?|yells?|sings?|singing|tells?|calls? out|dialogue|lines?)\b", _I)

# What the writer is asked for each risky note (simple asks: the lead may be a small local model).
ASKS = {
    "text": "No words, letters, signs or screens that must be read in the picture.",
    "fight": "No fight and no one carried: show the moment just before or just after, or a face reacting.",
    "hand-over": "Nothing passes from one hand to another: show the object already in the other hand, or one hand "
                 "only.",
}
ASK_TAIL = "Keep the same moment in the story, the same characters and the same length."


@dataclass(frozen=True)
class ShotFacts:
    """What the checks read of one shot. ``cast``: the character ids in it. ``open``: it will still be made (only
    open shots are flagged and changed). ``speech``: someone speaks or sings in it (longer shots are fine then)."""

    id: str
    seconds: float
    still: str = ""
    motion: str = ""
    title: str = ""
    cast: frozenset[str] = field(default_factory=frozenset)
    open: bool = True
    speech: bool | None = None  # None: read from the words
    # B1573: its length is cut to the song's beats (a cut plan's or a music video's out point): never flagged for
    # equal lengths nor given a new one, which broke the beat cut and left the film short of the song.
    song_cut: bool = False


def shot_size(text: str) -> tuple[str, int, int] | None:
    """The size a prompt names first: ``(size, start, end)`` of the words, or None when it names none."""
    best: tuple[str, int, int] | None = None
    for size, patterns in _SIZES:
        for pattern in patterns:
            m = pattern.search(text or "")
            if m and (best is None or m.start() < best[1]):
                best = (size, m.start(), m.end())
    return best


def _hits(code: str, text: str) -> list[str]:
    """The words of ``text`` that set off a risky check, leaving out negated ones ("no text", "without a sign")."""
    out: list[str] = []
    for m in _RISKY[code].finditer(text or ""):
        if not _NEGATION.search(text[max(0, m.start() - 40):m.start()]):
            out.append(m.group(0))
    return out


def speaks(facts: ShotFacts) -> bool:
    if facts.speech is not None:
        return facts.speech
    return bool(_SPEECH.search(f"{facts.still} {facts.motion}"))


def length_limit(facts: ShotFacts) -> float:
    return MAX_SPEECH_SHOT_SECONDS if speaks(facts) else MAX_SHOT_SECONDS


def resized(text: str, span: tuple[int, int], size: str) -> str:
    """``text`` with the size words at ``span`` swapped for ``size``'s, keeping a capital and fixing "a" / "an"."""
    start, end = span
    words = SIZE_WORDS[size]
    if text[start:start + 1].isupper():
        words = words[0].upper() + words[1:]
    before = text[:start]
    article = re.search(r"\b(an?) $", before, _I)
    if article:
        wanted = "an" if words[0].lower() in "aeiou" else "a"
        if article.group(1)[0].isupper():
            wanted = wanted.capitalize()
        before = before[:article.start(1)] + wanted + " "
    return before + words + text[end:]


def varied(shots: list[ShotFacts]) -> dict[str, float]:
    """New lengths for a run of equal shots: in each three, one shorter, one longer, one the same, so the run keeps
    its total; a shot already at its length limit is not made longer (the run then gets half a step shorter)."""
    out: dict[str, float] = {}
    open_shots = [s for s in shots if s.open]
    for i in range(0, len(open_shots), 3):
        group = open_shots[i:i + 3]
        if len(group) < 2:
            break
        a, b = group[0], group[1]
        up = min(VARY_STEP, max(0.0, length_limit(b) - b.seconds))
        if up > 0 and a.seconds - up >= MIN_VARIED_SECONDS:
            out[a.id], out[b.id] = round(a.seconds - up, 2), round(b.seconds + up, 2)
        elif b.seconds - VARY_HALF_STEP >= MIN_VARIED_SECONDS:
            out[b.id] = round(b.seconds - VARY_HALF_STEP, 2)
    return out


def _note(code: str, at: str, shot_ids: list[str], fix: dict[str, Any] | None = None, **facts: Any) -> dict[str, Any]:
    return {"key": f"{code}:{at}", "code": code, "at": at, "shotIds": shot_ids, "fix": fix, **facts}


def _equal_runs(shots: list[ShotFacts]) -> list[dict[str, Any]]:
    notes: list[dict[str, Any]] = []
    i = 0
    while i < len(shots):
        j = i + 1
        while j < len(shots) and abs(shots[j].seconds - shots[i].seconds) < EQUAL_TOLERANCE:
            j += 1
        run = shots[i:j]
        if len(run) >= EQUAL_RUN and any(s.open for s in run) and not any(s.song_cut for s in run):
            lengths = varied(run)
            fix = {"kind": "lengths", "seconds": lengths} if lengths else None
            notes.append(_note("equal-run", run[0].id, [s.id for s in run], fix, seconds=round(run[0].seconds, 2),
                               count=len(run)))
        i = j
    return notes


def check(shots: Iterable[ShotFacts]) -> list[dict[str, Any]]:
    """Every check on shots in film order. A note: ``key``, ``code``, ``at`` (the shot it sits on), ``shotIds``,
    ``fix`` (or None) and the facts its sentence needs (``seconds``, ``count``, ``limit``, ``size``, ``newSize``,
    ``words``)."""
    shots = list(shots)
    notes = _equal_runs(shots)
    for n, facts in enumerate(shots):
        if not facts.open:
            continue
        limit = length_limit(facts)
        if facts.seconds > limit + 1e-6:
            notes.append(_note("long", facts.id, [facts.id], {"kind": "lengths", "seconds": {facts.id: limit}},
                               seconds=round(facts.seconds, 2), limit=limit, speech=limit > MAX_SHOT_SECONDS))
        found = shot_size(facts.still)
        if n > 0 and found and found[0] in OTHER_SIZE:
            prev = shots[n - 1]
            prev_size = shot_size(prev.still)
            shared = facts.cast & prev.cast
            if prev_size and prev_size[0] == found[0] and shared:
                new = OTHER_SIZE[found[0]]
                fix = {"kind": "edit", "shotId": facts.id, "stillPrompt": resized(facts.still, found[1:], new)}
                notes.append(_note("same-size", facts.id, [prev.id, facts.id], fix, size=found[0], newSize=new,
                                   cast=sorted(shared)))
        words = f"{facts.still}. {facts.motion}"  # only what is seen: a title never reaches the picture
        for code in RISKY:
            hits = _hits(code, words)
            if hits:
                notes.append(_note(code, facts.id, [facts.id], {"kind": "rewrite", "shotId": facts.id,
                                                                  "ask": rewrite_ask([code])},
                                   words=list(dict.fromkeys(h.lower() for h in hits))[:3]))
    order = {s.id: i for i, s in enumerate(shots)}
    notes.sort(key=lambda note: (order.get(note["at"], 0), CODES.index(note["code"])))
    return notes


def rewrite_ask(codes: Iterable[str]) -> str:
    """The writer's ask for a shot's risky notes, in one short paragraph."""
    parts = [ASKS[c] for c in dict.fromkeys(codes) if c in ASKS]
    return " ".join(["Write this shot again.", *parts, ASK_TAIL])


# -- a project's shots --------------------------------------------------------------------------------------------


def _is_open(shot: Any) -> bool:
    if shot.locked or shot.holdStill or shot.startFrom == "upload":
        return False
    take = shot.active()
    return take is None or not (take.still or take.clip)


def facts_of(project: Any) -> list[ShotFacts]:
    from backend_service.storyboard.cast import effective_references

    characters = {r.id for r in project.references.characters}
    out = []
    for shot in sorted(project.shots, key=lambda s: s.order):
        cast = frozenset(i for i in effective_references(project, shot) if i in characters)
        speech = True if shot.vocalClip or shot.lines else None  # a vocal, or lines said aloud (B1489)
        out.append(ShotFacts(id=shot.id, seconds=float(shot.seconds), still=shot.stillPrompt, motion=shot.motionPrompt,
                             title=shot.title, cast=cast, open=_is_open(shot), speech=speech,
                             song_cut=project.song is not None and shot.trimOut is not None))
    return out


def check_project(project: Any, include_kept: bool = False) -> list[dict[str, Any]]:
    """The notes on a project's shots; ``include_kept`` keeps the ones the owner chose to keep as they are (marked
    ``kept``)."""
    kept = set(project.flow.checksKept)
    notes = check(facts_of(project))
    for note in notes:
        note["kept"] = note["key"] in kept
    return notes if include_kept else [n for n in notes if not n["kept"]]
