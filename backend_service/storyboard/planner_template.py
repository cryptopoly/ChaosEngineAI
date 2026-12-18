"""Shots written from a shot list template (B1492): the app lays the film out, the writer fills in the words.

``shot_templates.layout`` gives every shot its beat, size, length, who is seen and whether a line is spoken there.
The writer (the loaded chat model, through ``planner.ask``) is sent a short numbered list of those slots, at most
``CHUNK`` at a time, and writes only each shot's title, picture words, motion words, characters and lines. The app
then puts its own facts back: the length, the size words at the start of "What we see" (so the shot list checks read
the size), the cast of a slot that names who is seen (A and B are the first two characters of the cast), the speaker
of a line the writer left without one (a cast speaker it named stays, heard off screen when not seen), and for a music video the out point that ends the clip on the song's beat. A music video's slots
name their time in the song and the lyric lines sung there (``song_words``, B1568). A slot the writer skipped is
asked for once more, then written from the template's own words. The reply has ``planner.propose``'s shape, so the
Shots step lands it the same way (``apply_plan``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend_service.storyboard import planner, shot_templates, song_words
from backend_service.storyboard.models import Project
from backend_service.storyboard.shot_checks import SIZE_WORDS, ShotFacts, check, resized, shot_size

CHUNK = 10  # slots per writer call: a short list a small local model fills in reliably
BEAT_TITLES = {"hook": "Hook", "world": "The world", "trouble": "Trouble", "montage": "Montage", "sting": "Last surprise",
               "place": "The place", "open": "First lines", "detail": "Detail", "exchange": "Back and forth",
               "turn": "The turn", "key": "Key lines", "release": "Release", "intro": "Intro", "verse": "Verse",
               "chorus": "Chorus", "bridge": "Bridge", "outro": "Outro"}
_FIELDS = {k: planner._SHOT_FIELDS[k] for k in ("title", "stillPrompt", "motionPrompt", "characters", "lines")}  # noqa: SLF001


def _schema(count: int) -> dict[str, Any]:
    return {"type": "object", "properties": {"shots": {"type": "array", "minItems": count, "maxItems": count, "items": {
        "type": "object", "properties": _FIELDS, "required": ["title", "stillPrompt", "motionPrompt"]}}},
        "required": ["shots"]}


def people(project: Project) -> dict[str, Any]:
    """A and B of the template: the first two characters of the cast, as far as there are any."""
    cast = [r for r in project.references.characters if not r.is_empty()]
    return dict(zip("AB", cast))


def _who_text(who: str, names: dict[str, Any]) -> str:
    if not who:
        return ""
    seen = [names[w].name if w in names and names[w].name else w for w in who]
    return " and ".join(seen)


def _cast_line(names: dict[str, Any], template_id: str) -> str:
    if template_id == "dialogue":
        if len(names) == 2:
            return f"A is {names['A'].name}. B is {names['B'].name}."
        return "A and B are the two people of the scene: name them, and call each by the same name in every shot."
    if names:
        return f"A is {names['A'].name}, the main character."
    return "A is the main character: name them, and call them by the same name in every shot."


def framed(still: str, size: str) -> str:
    """``still`` with the slot's size words at its start: the writer's own size words are swapped when they name
    another size; none are added in front."""
    found = shot_size(still)
    if found is None:
        words = SIZE_WORDS[size]
        return f"{words[0].upper()}{words[1:]}. {still}".strip()
    return still if found[0] == size else resized(still, found[1:], size)


def _slot_line(number: int, row: dict[str, Any], names: dict[str, Any], lines_anywhere: bool,
               lyrics: list[tuple[float, float, str]] | None = None) -> str:
    who = _who_text(row["who"], names)
    bits = [f"{BEAT_TITLES.get(row['beat'], row['beat'])}: {SIZE_WORDS[row['size']]}", f"{row['seconds']:g} s"]
    if who:
        bits.append(f"we see {who}")
    if row["speech"]:
        bits.append(f"{who or 'someone'} speaks one short line")
    elif not lines_anywhere:
        bits.append("no one speaks")
    if row["peak"]:
        bits.append("the music peaks")
    if row.get("start") is not None:  # B1568: a shot cut to the song says where it is in the song and what is sung
        start = float(row["start"])
        end = start + float(row["seconds"])
        bits.append(song_words.describe(start, end, None, song_words.sung(lyrics or [], start, end), bool(lyrics)))
    return f"{number}. {', '.join(bits)}. {row['purpose']}"


def _ask_slots(state: Any, project: Project, folder: Path, head: str, rows: list[dict[str, Any]], first: int,
               names: dict[str, Any], lines_anywhere: bool, written: list[dict[str, Any]],
               lyrics: list[tuple[float, float, str]] | None = None) -> tuple[list[Any], dict]:
    so_far = ""
    if written:
        so_far = "\nThe shots before these: " + "; ".join(
            f"{n}. {s.get('title') or 'untitled'}" for n, s in enumerate(written[-6:], first - min(6, len(written))))
    listing = "\n".join(_slot_line(first + i, row, names, lines_anywhere, lyrics) for i, row in enumerate(rows))
    words = ('"lines": [{"speaker": a cast name, "text": the words}] for a shot where someone speaks, else []'
             if (any(r["speech"] for r in rows) and project.song is None) or lines_anywhere else '"lines": []')
    prompt = (f"{head}{so_far}\n\nWrite shots {first} to {first + len(rows) - 1}, one entry for each, in this order. The "
              "app sets each shot's length and framing: start its stillPrompt with the framing named, and keep to "
              f"what the shot is for.\n{listing}\n"
              'Answer as {"shots": [{"title": ..., "stillPrompt": ..., "motionPrompt": ..., "characters": [names], '
              f"{words}}}]}}.")
    reply, facts = planner.ask(state, project, folder, prompt, _schema(len(rows)),
                               max_tokens=planner._reply_tokens(len(rows)))  # noqa: SLF001
    return planner._items(reply.get("shots")), facts  # noqa: SLF001


def _shot(project: Project, row: dict[str, Any], raw: Any, names: dict[str, Any], lines_ok: bool) -> dict[str, Any]:
    """One slot's shot: the writer's words with the template's length, size, cast and speaker put back."""
    shot = planner.clean_shot(raw)
    if shot is None or not shot["stillPrompt"]:
        purpose = row["purpose"]
        shot = {"title": BEAT_TITLES.get(row["beat"], row["beat"]), "stillPrompt": purpose, "motionPrompt": "",
                "seconds": row["seconds"]}
    shot["seconds"] = round(float(row["seconds"]), 3)
    shot["stillPrompt"] = framed(shot["stillPrompt"], row["size"])
    shot["title"] = shot["title"] or BEAT_TITLES.get(row["beat"], row["beat"])
    if row.get("trimOut") is not None:
        shot["trimOut"] = round(float(row["trimOut"]), 3)
    seen = [names[w] for w in row["who"] if w in names]
    if row["who"] and len(seen) == len(row["who"]):  # the template says who is seen, and the cast has them
        cast, _unknown = planner.cast_fields(project, {"characters": [r.name for r in seen]})
    else:
        cast, _unknown = planner.cast_fields(project, raw)
        if not row["who"]:  # B1570: a slot that names no one has the every-shot characters only when its words show them
            cast = _no_one_named(project, shot, cast)
    lines = planner.line_fields(project, raw) if lines_ok else {}
    if lines and row["speech"] and len(row["who"]) == 1 and row["who"] in names:
        # The writer's speaker stands when it is a cast member, seen or not: a line from someone not in the picture
        # is heard off screen (the listener's face while the other talks). Only a line it gave no cast speaker is
        # the slot's person's.
        lines = {"lines": [line if line["speaker"] else {**line, "speaker": names[row["who"]].id}
                           for line in lines["lines"]]}
    return {**shot, **cast, **lines}


def _no_one_named(project: Project, shot: dict[str, Any], cast: dict[str, Any]) -> dict[str, Any]:
    from backend_service.storyboard.cast import implied

    text = " ".join((shot["title"], shot["stillPrompt"], shot.get("motionPrompt") or ""))
    refs = list(cast.get("referenceImages") or [])
    out = list(cast.get("castOut") or [])
    out += [r.id for r in project.references.characters
            if r.inEveryShot and r.id not in refs and r.id not in out and not implied(project, r, text)]
    return {**cast, "referenceImages": refs, "castOut": out} if out or cast else cast


def facts(project: Project, shots: list[dict[str, Any]]) -> list[ShotFacts]:
    characters = {r.id for r in project.references.characters}
    return [ShotFacts(id=str(n), seconds=float(s["seconds"]), still=s["stillPrompt"], motion=s["motionPrompt"],
                      title=s["title"], speech=True if s.get("lines") else None,
                      song_cut=project.song is not None and s.get("trimOut") is not None,
                      cast=frozenset(i for i in s.get("referenceImages", []) if i in characters))
            for n, s in enumerate(shots)]


def propose(state: Any, project: Project, folder: Path, brief: str, film_seconds: float | None, template_id: str,
            longest: float | None = None) -> dict[str, Any]:
    """The template's shots for the brief, written by the loaded chat model slot by slot (``planner.propose``'s
    shape, plus ``template``, ``beats`` and ``checks``: the shot list checks' notes still open on the result)."""
    from backend_service.keep_going.project_state import wants_voice

    if not brief.strip() and not project.plan.brief.strip():
        raise planner.PlanError("Write a few words about the film first.", "no-brief")
    template = shot_templates.TEMPLATES[template_id]
    rows = shot_templates.layout(project, template_id, film_seconds, longest)
    names = people(project)
    # B1581: a film cut to its song takes no lines from the writer (the song sings the words)
    lines_anywhere = template_id != "dialogue" and project.song is None and wants_voice(brief or project.plan.brief)
    head = (f"{planner.context(project, brief, film_seconds)}\n\n{template.words} {_cast_line(names, template_id)} "
            f"The film has {len(rows)} shots.")
    lyrics = song_words.cues(project) if any(r.get("start") is not None for r in rows) else []
    if lyrics:
        head += (" Each shot is cut to the song and names its time in the song and the words sung there: picture "
                 "what those words are about, so the pictures follow the lyrics in time. Never tell the lyrics' story "
                 "ahead of the song, and never repeat an earlier shot's picture.")
    state.add_log("storyboard", "info", f"Plan for {project.name} from the {template_id} template: {len(rows)} shots, "
                                        f"{sum(r['seconds'] for r in rows):g} s")
    shots: list[dict[str, Any]] = []
    model: dict[str, Any] = {}
    for start in range(0, len(rows), CHUNK):
        part = rows[start:start + CHUNK]
        raws, model = _ask_slots(state, project, folder, head, part, start + 1, names, lines_anywhere, shots, lyrics)
        missing = [i for i in range(len(part)) if i >= len(raws) or planner.clean_shot(raws[i]) is None]
        if missing:  # asked once more, for the slots it skipped
            again, _ = _ask_slots(state, project, folder, head, [part[i] for i in missing], start + missing[0] + 1,
                                  names, lines_anywhere, shots, lyrics)
            raws = list(raws) + [None] * (len(part) - len(raws))
            for i, raw in zip(missing, again):
                raws[i] = raw
        for row, raw in zip(part, list(raws) + [None] * len(part)):
            shots.append(_shot(project, row, raw, names, row["speech"] or lines_anywhere))
    cap = min(longest, planner.PLAN_SHOT_SECONDS) if longest else planner.PLAN_SHOT_SECONDS
    notes = check(facts(project, shots))
    return {"shots": shots, "note": f"Written from the {template_id} shot list template.", **model,
            "shotCap": cap, "capReason": "memory" if cap < planner.PLAN_SHOT_SECONDS else "model",
            "maxShots": len(rows), "filled": None, "fitted": 0, "total": planner._total(shots),  # noqa: SLF001
            "template": template_id, "beats": [r["beat"] for r in rows], "checks": len(notes)}
