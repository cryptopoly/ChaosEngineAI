"""Shot list templates (B1492): the shape of a film the writer fills in, as app data.

A template is a list of beats (``Beat``), each a purpose and its shots (``Slot``: size, length, who is seen, whether a
line is spoken there and whether the music peaks there). Three ship: a 30 s trailer, a one-minute dialogue scene and a
music video. Their beats, sizes and lengths come from the research note ``research/ai-film-techniques-2026-12-14.md``
in the private hub (section "Shot list templates"), adjusted so the list passes the shot list checks
(``shot_checks``): no three shots of one length in a row, no person at one size twice in a row, no shot over 5 s
(8 s with speech).

``skeleton`` lays a template out for a film's length: beats grow or shrink (within each beat's ``most``), lengths are
scaled, kept between 2 s and the limit, fitted to the length, then checked and corrected in app code. A music video
with a song is cut to the song instead (``song_skeleton``): each section of the song is a beat (intro: the world,
verse: the story, chorus: the performance, bridge: something different, outro: the ending) and its cuts land on the
song's beats (``cutplan.split_section``). The writer (``planner_template``) only writes the words of each slot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from backend_service.storyboard.shot_checks import (
    MAX_SHOT_SECONDS,
    MAX_SPEECH_SHOT_SECONDS,
    MIN_VARIED_SECONDS,
    OTHER_SIZE,
    SIZE_WORDS,
    ShotFacts,
    check,
)

TEMPLATE_IDS = ("trailer", "dialogue", "music-video")
CHOICES = ("auto", "none", *TEMPLATE_IDS)  # ``Plan.template``: auto picks from the brief and the song
MIN_SLOT_SECONDS = MIN_VARIED_SECONDS  # 2 s: no template shot is shorter
STEP = 0.5  # lengths are laid out in half seconds


@dataclass(frozen=True)
class Slot:
    """One shot of a template. ``who``: "A", "B" (one person seen), "AB" (both) or "" (the writer decides)."""

    size: str
    seconds: float
    who: str = ""
    speech: bool = False
    peak: bool = False


@dataclass(frozen=True)
class Beat:
    id: str
    purpose: str  # what the writer is told this part of the film does
    slots: tuple[Slot, ...]  # its shots at the template's own length
    most: int  # the most shots it grows to in a longer film


@dataclass(frozen=True)
class Template:
    id: str
    seconds: float  # the length its slots add up to
    beats: tuple[Beat, ...]
    words: str  # one sentence for the writer about the whole film
    drops: tuple[str, ...] = ()  # beats left out first when a short film has no room for one shot each


def _s(size: str, seconds: float, who: str = "", speech: bool = False, peak: bool = False) -> Slot:
    return Slot(size, seconds, who, speech, peak)


# Trailer, 30 s: hook, world and person, trouble, a montage that speeds up, a last sting (the 60 s trailer anatomy of
# the research note, compressed; lengths near its 28.6 s example of 4.5 to 2.5 s shots).
TRAILER = Template("trailer", 30.0, (
    Beat("hook", "One striking picture that makes us curious. Nothing is explained yet.", (_s("wide", 3.0),), 2),
    Beat("world", "The world and the main character: the place at its calmest, then the main character in their "
                  "everyday life.", (_s("wide", 3.5), _s("medium", 3.0, "A")), 4),
    Beat("trouble", "Trouble arrives: the moment everything changes, then the main character's reaction.",
         (_s("close", 4.0), _s("medium", 3.5, "A")), 5),
    Beat("montage", "A fast run of moments from the rest of the story, each shot shorter than the one before.",
         (_s("wide", 3.0), _s("close", 2.5, "A"), _s("medium", 2.0), _s("wide", 2.0)), 10),
    Beat("sting", "The last surprise: one final picture before the title that leaves a question open.",
         (_s("close", 3.5, "A", peak=True),), 1),
), "This is a trailer: it shows the film's world and its trouble without telling the ending.",
    ("world", "hook", "trouble"))

# Dialogue scene, one minute: standard coverage (wide, mediums, an insert, over-the-shoulders, the listener's face,
# close-ups for the key lines, then out again). The research note's 12 s "spare for pauses" is spread over the lines.
DIALOGUE = Template("dialogue", 60.0, (
    Beat("place", "Where the scene happens, with both people in it, before anyone speaks.", (_s("wide", 5.0, "AB"),), 2),
    Beat("open", "The first lines: one of them speaks, the other answers.",
         (_s("medium", 5.0, "A", True), _s("medium", 6.0, "B", True)), 4),
    Beat("detail", "A detail that matters to the scene, while the talk goes on.", (_s("insert", 2.0),), 2),
    Beat("exchange", "The talk goes back and forth between them.",
         (_s("over-shoulder", 5.0, "A", True), _s("over-shoulder", 6.0, "B", True),
          _s("over-shoulder", 5.5, "A", True)), 6),
    Beat("turn", "The turn: the listener's face as what was said lands. Nobody speaks.", (_s("close", 3.0, "B"),), 1),
    Beat("key", "The key lines: the most important thing each of them says.",
         (_s("close", 6.5, "A", True, True), _s("close", 6.0, "B", True)), 4),
    Beat("release", "The release: what is left after the talk, then the place again.",
         (_s("medium", 5.0, "AB"), _s("wide", 5.0, "AB")), 2),
), "This is one dialogue scene between two people, A and B, in one place.", ("detail", "turn", "release", "place", "exchange"))

# Music video: intro to the world, verse to the story, chorus to the performance, bridge to something different,
# outro to the ending (the research note's map). Without a song, a one-minute song shape.
_ROLE_PURPOSE = {
    "intro": "The world of the song: the place and its light.",
    "verse": "The story of the song: what happens to the main character, told in pictures.",
    "chorus": "The chorus: the main character performs, the biggest moment of the song.",
    "bridge": "Something different: another place, time or colour, before the last chorus.",
    "outro": "How it ends: the place again, calmer.",
}
_ROLE_SLOTS = {
    "intro": (_s("wide", 3.5), _s("medium", 2.5)),
    "verse": (_s("medium", 3.5, "A"), _s("wide", 3.0), _s("insert", 2.0), _s("close", 3.5, "A")),
    "chorus": (_s("close", 4.0, "A", peak=True), _s("medium", 3.0, "A", peak=True), _s("wide", 3.0, "A", peak=True)),
    "bridge": (_s("wide", 4.0), _s("close", 2.0)),
    "outro": (_s("wide", 3.5), _s("medium", 2.5)),
}
MUSIC_VIDEO = Template("music-video", 60.0, (
    Beat("intro", _ROLE_PURPOSE["intro"], _ROLE_SLOTS["intro"], 3),
    Beat("verse", _ROLE_PURPOSE["verse"], _ROLE_SLOTS["verse"], 6),
    Beat("chorus", _ROLE_PURPOSE["chorus"], _ROLE_SLOTS["chorus"], 6),
    Beat("verse", _ROLE_PURPOSE["verse"], (_s("wide", 3.0), _s("medium", 2.5, "A"), _s("close", 4.5, "A")), 6),
    Beat("chorus", _ROLE_PURPOSE["chorus"], (_s("close", 4.0, "A", peak=True), _s("medium", 3.5, "A", peak=True),
                                             _s("wide", 2.5, "A", peak=True)), 6),
    Beat("bridge", _ROLE_PURPOSE["bridge"], _ROLE_SLOTS["bridge"], 3),
    Beat("outro", _ROLE_PURPOSE["outro"], _ROLE_SLOTS["outro"], 3),
), "This is a music video: the pictures follow the song; only chorus close-ups show the singer singing.",
    ("bridge", "verse", "intro", "outro", "chorus"))

TEMPLATES = {t.id: t for t in (TRAILER, DIALOGUE, MUSIC_VIDEO)}


# -- which template ---------------------------------------------------------------------------------------------

_TRAILER = re.compile(r"\btrailers?\b|\bteaser\b", re.I)
_MUSIC_VIDEO = re.compile(r"\bmusic[ -]video\b|\bvideo for (?:the|my|our|a) song\b|\blyric video\b", re.I)
_DIALOGUE = re.compile(r"\bdialogue\b|\bdialog\b|\bconversation\b|\bargu(?:e|es|ing|ment)\b|\binterrogation\b|"
                       r"\b(?:talks?|talking|speaks?|speaking) (?:to|with)\b|\bscene between\b", re.I)


# "no dialogue", "not a trailer": the word is there, but the brief says it is not that kind of film (B0153).
_NEGATED = re.compile(r"\b(?:no|without(?: any)?|not?(?: a| an| any)?|zero|never)\s+(?:[\w-]+\s+){0,1}$", re.I)


def _asks(words: re.Pattern[str], brief: str) -> bool:
    return any(not _NEGATED.search(brief[max(0, m.start() - 30):m.start()]) for m in words.finditer(brief))


def suggest(project: Any) -> str:
    """The template a film's kind asks for: a music video when it has a song or its brief says so, a trailer or a
    dialogue scene when the brief says so; else "none" (a free shot list). The length alone picks nothing."""
    brief = project.plan.brief or ""
    if project.song is not None or _asks(_MUSIC_VIDEO, brief):
        return "music-video"
    if _asks(_TRAILER, brief):
        return "trailer"
    if _asks(_DIALOGUE, brief):
        return "dialogue"
    return "none"


def chosen(project: Any) -> str:
    """The template in force: the owner's pick, or the suggestion when the pick is Automatic."""
    pick = getattr(project.plan, "template", "auto") or "auto"
    return suggest(project) if pick == "auto" else pick


# -- laying a template out ----------------------------------------------------------------------------------------


def limit_of(slot: Slot, cap: float | None = None) -> float:
    top = MAX_SPEECH_SHOT_SECONDS if slot.speech else MAX_SHOT_SECONDS
    return min(top, cap) if cap else top


def _half(value: float) -> float:
    return round(value / STEP) * STEP


def _facts(rows: list[dict[str, Any]]) -> list[ShotFacts]:
    """What the checks read of laid-out slots: the size as its words, who is seen as the cast. A slot that leaves who
    is seen to the writer counts as showing A (the writer often puts the main character there), so no two shots in a
    row share a size unless they show different people."""
    return [ShotFacts(id=str(i), seconds=r["seconds"], still=SIZE_WORDS[r["size"]], speech=r["speech"],
                      cast=frozenset(r["who"] or "A")) for i, r in enumerate(rows)]


def settle(rows: list[dict[str, Any]], beats: list[float] | None = None) -> list[dict[str, Any]]:
    """Correct laid-out slots until the checks pass: a repeated size takes the other size, a run of equal lengths is
    varied (``shot_checks.varied``, which keeps the run's total), or with a song's ``beats`` a cut moves to a
    neighbouring beat inside its section (the shots keep landing on the music and the sections)."""
    for _ in range(4 * len(rows) + 4):
        notes = [n for n in check(_facts(rows)) if n["code"] in ("same-size", "equal-run")]
        if not any(_settle_one(rows, note, beats) for note in notes):
            break  # nothing left, or nothing more that can change
    return rows


def _settle_one(rows: list[dict[str, Any]], note: dict[str, Any], beats: list[float] | None) -> bool:
    """One correction for one note; False when it cannot be corrected here."""
    run = [int(i) for i in note["shotIds"]]
    if note["code"] == "same-size":
        row = rows[int(note["at"])]
        row["size"] = OTHER_SIZE[row["size"]]
        return True
    before = [r["seconds"] for r in rows]
    if beats is not None:
        _move_cut(rows, run, beats)
    elif note["fix"]:
        for key, seconds in note["fix"]["seconds"].items():
            rows[int(key)]["seconds"] = seconds
    else:  # a run at 2 s: its middle shot takes half a second from the longest shot elsewhere
        _borrow(rows, run[1], set(run))
    return [r["seconds"] for r in rows] != before


def _borrow(rows: list[dict[str, Any]], index: int, run: set[int]) -> None:
    row = rows[index]
    others = [i for i, r in enumerate(rows) if i not in run and r["seconds"] - STEP >= MIN_SLOT_SECONDS]
    if row["seconds"] + STEP <= row["limit"] and others:
        rows[max(others, key=lambda i: rows[i]["seconds"])]["seconds"] -= STEP
        row["seconds"] += STEP


def _move_cut(rows: list[dict[str, Any]], run: list[int], beats: list[float]) -> None:
    """Move a cut inside an equal run, between two shots of one section, to the nearest other beat that keeps both
    between 2 s and their limit (half a second when no beat does)."""
    for i, j in zip(run, run[1:]):
        a, b = rows[i], rows[j]
        if a.get("section") != b.get("section"):
            continue
        cut = a["start"] + a["seconds"]
        end = b["start"] + b["seconds"]
        near = sorted((t for t in beats if abs(t - cut) >= 0.3), key=lambda t: abs(t - cut))
        for t in [*near[:8], cut + STEP, cut - STEP]:
            if MIN_SLOT_SECONDS <= t - a["start"] <= a["limit"] and MIN_SLOT_SECONDS <= end - t <= b["limit"]:
                a["seconds"] = a["trimOut"] = round(t - a["start"], 3)
                b["start"], b["seconds"] = round(t, 3), round(end - t, 3)
                b["trimOut"] = b["seconds"]
                return


def _row(beat: Beat, slot: Slot, seconds: float, cap: float | None) -> dict[str, Any]:
    return {"beat": beat.id, "purpose": beat.purpose, "size": slot.size, "who": slot.who, "speech": slot.speech,
            "peak": slot.peak, "seconds": seconds, "limit": limit_of(slot, cap)}


def _beat_slots(beat: Beat, count: int) -> list[Slot]:
    """``count`` shots for a beat: its own slots, cut short or repeated in turn."""
    return [beat.slots[i % len(beat.slots)] for i in range(count)]


def skeleton(template_id: str, film_seconds: float | None, cap: float | None = None) -> list[dict[str, Any]]:
    """The template's shots for a film of ``film_seconds`` (its own length when None): each a dict with ``beat``,
    ``purpose``, ``size``, ``who``, ``speech``, ``peak``, ``seconds`` and ``limit``. Within each beat's shot range
    the lengths add up to the film's length; a film too short or too long for that is as close as the limits go."""
    template = TEMPLATES[template_id]
    target = float(film_seconds or template.seconds)
    scale = target / template.seconds
    beats = list(template.beats)
    counts = [max(1, min(b.most, round(scale * len(b.slots)))) for b in beats]
    most_shots = max(1, int(target // 2.5))  # a short film: shots of at least about 2.5 s, so lengths can vary
    drops = list(template.drops)
    while sum(counts) > most_shots:
        many = [i for i, c in enumerate(counts) if c > 1]
        if many:
            counts[max(many, key=lambda i: counts[i])] -= 1
            continue
        while drops and drops[0] not in [b.id for b in beats]:
            drops.pop(0)
        if not drops or len(beats) == 1:
            break
        gone = max(i for i, b in enumerate(beats) if b.id == drops[0])
        del beats[gone], counts[gone]
    rows: list[dict[str, Any]] = []
    for beat, count in zip(beats, counts):
        want = sum(s.seconds for s in beat.slots) * scale
        slots = _beat_slots(beat, count)
        have = sum(s.seconds for s in slots)
        for slot in slots:
            seconds = _half(slot.seconds * want / have)
            rows.append(_row(beat, slot, max(MIN_SLOT_SECONDS, min(limit_of(slot, cap), seconds)), cap))
    _alternate(rows, template)
    for _ in range(4):  # varying a run at its limit shortens it: fit again, then check again
        _fit(rows, target)
        settle(rows)
        if abs(sum(r["seconds"] for r in rows) - target) <= 0.25:
            break
    return rows


def _alternate(rows: list[dict[str, Any]], template: Template) -> None:
    """In a two-person template the spoken slots take turns, A, B, A..., in film order, and a silent shot of one
    person shows the listener (the one who did not speak last), after whom the speaker goes on. A short film keeps only the first slots of some beats,
    which in the template's own order are all A's: without this the other person would never speak."""
    if not any(s.speech and s.who == "B" for b in template.beats for s in b.slots):
        return
    last = ""
    for row in rows:
        if row["who"] not in ("A", "B"):
            continue
        other = "B" if last == "A" else "A"
        if row["speech"]:
            row["who"] = last = other
        elif last:
            row["who"] = other  # the listener's face; the next line is the speaker's again
            last = other


def _fit(rows: list[dict[str, Any]], target: float) -> None:
    """Half a second at a time: the shortest shot with room gets longer, or the longest above 2 s shorter, until the
    shots add up to ``target`` or none can move."""
    total = sum(r["seconds"] for r in rows)
    while total < target - 0.25:
        room = [r for r in rows if r["seconds"] + STEP <= r["limit"]]
        if not room:
            break
        row = min(room, key=lambda r: r["seconds"] / r["limit"])
        row["seconds"] += STEP
        total += STEP
    while total > target + 0.25:
        room = [r for r in rows if r["seconds"] - STEP >= MIN_SLOT_SECONDS]
        if not room:
            break
        row = max(room, key=lambda r: r["seconds"] / r["limit"])
        row["seconds"] -= STEP
        total -= STEP


# -- a music video cut to its song --------------------------------------------------------------------------------


def _roles(sections: list[dict[str, Any]]) -> list[str]:
    """Each song section's part: intro, verse, chorus, bridge or outro. A named label is read as it says; the
    analysis's letters (alike parts share one) make the most repeated, loudest letter the chorus, a letter heard once
    after a chorus the bridge, the first and last parts the intro and outro unless they are the chorus."""
    labels = [str(s.get("label") or "").lower() for s in sections]
    named = {"intro": "intro", "outro": "outro", "end": "outro", "chorus": "chorus", "hook": "chorus",
             "refrain": "chorus", "bridge": "bridge", "middle": "bridge", "verse": "verse", "pre": "verse"}
    letters = [lab for lab in labels if re.fullmatch(r"[a-z]", lab)]
    chorus = None
    if letters:
        def weight(letter: str) -> tuple[int, float]:
            energy = [float(s.get("energy") or 0) for s, lab in zip(sections, labels) if lab == letter]
            return letters.count(letter), sum(energy) / len(energy)
        chorus = max(dict.fromkeys(letters), key=weight)
        if letters.count(chorus) < 2:
            chorus = None
    out: list[str] = []
    for i, label in enumerate(labels):
        role = next((r for word, r in named.items() if word in label), None)
        if role is None and label == chorus:
            role = "chorus"
        if role is None and re.fullmatch(r"[a-z]", label) and letters.count(label) == 1 and "chorus" in out:
            role = "bridge"
        if role is None:
            role = "intro" if i == 0 else "outro" if i == len(labels) - 1 and len(labels) > 2 else "verse"
        out.append(role)
    return out


def _cuts(start: float, end: float, beats: list[float], top: float) -> list[float]:
    """``cutplan.split_section``'s cuts on the beats; a section it splits into three or more pieces of one length
    (all at the limit) is split into one piece more, so the lengths can vary inside it."""
    from backend_service.storyboard.cutplan import split_section

    cuts = split_section(start, end, beats, top, MIN_SLOT_SECONDS)
    pieces = [b - a for a, b in zip([start, *cuts], cuts)]
    if len(pieces) >= 3 and max(pieces) - min(pieces) < 0.25:  # one more piece leaves room to vary
        cuts = split_section(start, end, beats, (end - start) / (len(pieces) + 1) + 0.6, MIN_SLOT_SECONDS)
    return cuts


SECTION_REACH = 2.0  # seconds a film may end short of its asked length to end on a section of the song


def song_length(song: Any, film_seconds: float | None) -> float:
    """How much of the song the film uses: all of it when the film's length is automatic (None), else the asked
    length ended on the song: a section's end within ``SECTION_REACH`` under it, else the last beat under it."""
    if not film_seconds or film_seconds >= song.seconds - 0.05:
        return float(song.seconds)
    target = max(MIN_SLOT_SECONDS, float(film_seconds))
    edges = [t for s in song.sections for t in (s.start, s.end) if MIN_SLOT_SECONDS <= t <= target + 1e-6]
    if edges and target - max(edges) <= SECTION_REACH:
        return round(max(edges), 3)
    beats = [t for t in song.beats if MIN_SLOT_SECONDS <= t <= target + 1e-6]
    return round(max(beats), 3) if beats else target


def song_skeleton(song: Any, film_seconds: float | None = None, cap: float | None = None) -> list[dict[str, Any]]:
    """The music video cut to ``song`` (to ``song_length``: the whole song when ``film_seconds`` is None): per section
    a beat, cuts on its beats, every shot 2 s to 5 s (or ``cap``). Each row also has ``start`` (in the song) and ``trimOut`` (its length, so the clip ends on the cut)."""
    from backend_service.storyboard.cutplan import _merge_short

    total = song_length(song, film_seconds)
    sections = [{"start": s.start, "end": min(s.end, total), "label": s.label, "energy": s.energy}
                for s in song.sections if s.start < total]
    if not sections or sections[0]["start"] > 0.01:
        sections.insert(0, {"start": 0.0, "end": sections[0]["start"] if sections else total, "label": "intro"})
    if sections[-1]["end"] < total - 0.01:
        sections.append({"start": sections[-1]["end"], "end": total, "label": "outro"})
    sections = _merge_short([s for s in sections if s["end"] > s["start"]], MIN_SLOT_SECONDS)
    top = min(MAX_SHOT_SECONDS, cap) if cap else MAX_SHOT_SECONDS
    beats = list(song.beats)
    rows: list[dict[str, Any]] = []
    for number, (section, role) in enumerate(zip(sections, _roles(sections))):
        cuts = _cuts(section["start"], section["end"], beats, top)
        cursor = section["start"]
        beat = Beat(role, _ROLE_PURPOSE[role], _ROLE_SLOTS[role], 99)
        for n, cut in enumerate(cuts):
            seconds = round(cut - cursor, 3)
            if seconds < 0.5 and rows:  # a sliver left by rounding joins the shot before it
                rows[-1]["seconds"] = rows[-1]["trimOut"] = round(rows[-1]["seconds"] + seconds, 3)
            elif seconds >= 0.5:
                row = _row(beat, beat.slots[n % len(beat.slots)], seconds, cap)
                row.update({"start": round(cursor, 3), "trimOut": seconds, "limit": top, "section": number})
                rows.append(row)
            cursor = cut
    _snap_cuts(rows, beats)
    settle(rows, beats)
    return rows


def _snap_cuts(rows: list[dict[str, Any]], beats: list[float]) -> None:
    """A cut inside a section that missed the beats (an even split) moves to the nearest beat both shots allow."""
    for a, b in zip(rows, rows[1:]):
        if a["section"] != b["section"] or not beats:
            continue
        cut, end = a["start"] + a["seconds"], b["start"] + b["seconds"]
        if min(abs(t - cut) for t in beats) <= 0.01:
            continue
        for t in sorted(beats, key=lambda t: abs(t - cut))[:6]:
            if MIN_SLOT_SECONDS <= t - a["start"] <= a["limit"] and MIN_SLOT_SECONDS <= end - t <= b["limit"]:
                a["seconds"] = a["trimOut"] = round(t - a["start"], 3)
                b["start"], b["seconds"] = round(t, 3), round(end - t, 3)
                b["trimOut"] = b["seconds"]
                break


def layout(project: Any, template_id: str, film_seconds: float | None, cap: float | None = None) -> list[dict[str, Any]]:
    """The template's shots for this project: a music video with a song is cut to the song."""
    if template_id == "music-video" and project.song is not None and project.song.sections:
        return song_skeleton(project.song, film_seconds, cap)  # the asked length; automatic: the whole song
    return skeleton(template_id, film_seconds, cap)


def describe(project: Any, film_seconds: float | None, cap: float | None = None) -> dict[str, Any]:
    """What the Overview picker shows: the owner's pick, the suggestion, the template in force, each template's shot
    count at this length, and the shots of the one in force."""
    pick = getattr(project.plan, "template", "auto") or "auto"
    used = chosen(project)
    out = []
    for template_id in TEMPLATE_IDS:
        rows = layout(project, template_id, film_seconds, cap)
        out.append({"id": template_id, "shots": len(rows), "seconds": round(sum(r["seconds"] for r in rows), 1),
                    "beats": list(dict.fromkeys(r["beat"] for r in rows))})
    rows = layout(project, used, film_seconds, cap) if used in TEMPLATES else []
    slots = [{k: r[k] for k in ("beat", "size", "who", "speech", "peak")} | {"seconds": round(r["seconds"], 2)}
             for r in rows]
    return {"chosen": pick, "suggested": suggest(project), "used": used, "templates": out, "slots": slots,
            "song": used == "music-video" and project.song is not None and bool(project.song.sections)}
