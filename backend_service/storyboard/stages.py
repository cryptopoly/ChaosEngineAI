"""The step flow (schema 4; the audit's stage rail before it): the project's steps, each with a status, a short status
line, one sentence and one action.

Steps, in order: overview, song, style, cast, shots, pictures, clips, lipsync, timeline, export (``STAGE_IDS``). Each
is ``{"id", "applies", "optional", "status", "message", "say", "action", "short"}``: ``status`` is ``not-started``,
``in-progress``, ``done`` or ``needs-attention``; ``message`` is the sentence in English and ``say`` its key in
``SENTENCES`` with its numbers, for the app's language; ``action`` is a code the app maps to its one primary button (None
when the step has nothing to press); ``short`` is the step bar's short status line as a code and its numbers
(``{"code": "count", "n": 3, "total": 8}`` reads "3 of 8"; the app words it). Song and lip sync apply only with a
song attached (a Music video start shows them anyway; that template is the app's). ``current`` is the first step
that applies and is not done, passing over an optional step nobody started. Built from the coverage, quality and
readiness blocks, so the step bar never disagrees with them.

One function per step (``_overview`` ... ``_export``): a work package that changes one step's rule edits only its
function and its test, and says so (``studio-flow-contract.md``). Old stage ids map to these
(``LEGACY_STAGE_IDS``): look to style, drafts to pictures, final to clips, sound to timeline, check to export.
"""

from __future__ import annotations

import re
from typing import Any

from backend_service.storyboard.models import Project

STAGE_IDS = ("overview", "song", "style", "cast", "shots", "pictures", "clips", "lipsync", "timeline", "export")
STATUSES = ("not-started", "in-progress", "done", "needs-attention")
# Stage ids before the step flow, and the step each one is now.
LEGACY_STAGE_IDS = {"look": "style", "drafts": "pictures", "final": "clips", "sound": "timeline", "check": "export"}
LENGTH_SLACK = 1.0  # seconds the shots may differ from the film's length and still read as matching it


# The step line's sentences. The page shows them in its own language under the same key (`filmSteps.line` in
# studio.json), agents and the command line read the English. ``{n|shot|shots}`` is a count with its word.
SENTENCES: dict[str, str] = {
    "overview.done": "The film is set up.",
    "overview.noBrief": "The film is set up; no brief yet. Say what the film is about.",
    "overview.todo": "Say what the film is, how long and how big, and which models make it.",
    "song.done": "The song is attached.",
    "song.todo": "Add the song this film is cut to.",
    "style.done": "The film's style is picked.",
    "style.skipped": "No style picture: the shots follow the words.",
    "style.pickOne": "Pick the picture the whole film follows.",
    "style.todo": "Make style pictures and pick the one the whole film follows (optional).",
    "cast.none": "This film has no characters.",
    "cast.todo": "Add the characters and pick one picture of each (optional).",
    "cast.done": "Every character has a picture.",
    "cast.left": "Make and pick a picture for {n|character|characters}.",
    "shots.cut": "Cut the song into shots.",
    "shots.write": "Write the shots.",
    "shots.blank": "{n|shot has|shots have} no words yet.",
    "shots.length": "The shots add up to {total}; the film is set to {target}.",
    "shots.done": "The shots are written.",
    "shotsFirst": "Write the shots first.",
    "pictures.making": "The pictures are being made.",
    "pictures.paused": "Making the pictures is paused.",
    "pictures.done": "Every shot has a picture.",
    "pictures.noneNeeded": "No shot needs a picture of its own.",
    "pictures.failed": "{n|picture|pictures} did not render.",
    "pictures.left": "Make a picture for {n|shot and pick it.|shots and pick one for each.}",
    "clips.making": "The clips are being made.",
    "clips.paused": "Making the clips is paused.",
    "clips.failed": "{n|clip|clips} did not render.",
    "clips.left": "Make a clip for {n|shot and pick it.|shots and pick one for each.}",
    "clips.stale": "{n|shot changed since its clip was made.|shots changed since their clips were made.}",
    "clips.done": "Every shot has a clip.",
    "lipsync.noSong": "Attach a song to lip-sync its singing.",
    "lipsync.todo": "Lip-sync the singing (optional): give each shot its vocal.",
    "lipsync.done": "{synced} of {total} shots lip-synced.",
    "lipsync.failed": "{synced} of {total} shots lip-synced. {n|clip|clips} did not render.",
    "lipsync.waiting": "{synced} of {total} shots lip-synced. {n|clip|clips} to make.",
    "lipsync.gaps": "{synced} of {total} shots lip-synced. {n|shot|shots} can be fixed.",
    "timeline.song": "The film plays the song.",
    "timeline.music": "The music is in.",
    "timeline.noMusic": "This film has no music.",
    "timeline.score": "The film needs its score: about {seconds} s of music under every shot.",
    "timeline.sound": "The sound is in place.",
    "timeline.todo": "Add music, voice or effects (optional).",
    "timeline.loud": "{n|shot plays its|shots play their} own sound over the song.",
    "export.stops": "{n|point stops|points stop} the export.",
    "export.part": "The film was exported without {n|shot|shots} that had no clip.",
    "export.done": "The film is exported.",
    "export.worth": "{n|point is|points are} worth a look before you export.",
    "export.todo": "Nothing stops the export. Export the film.",
}
_COUNT = re.compile(r"\{(\w+)\|([^|}]+)\|([^}]+)\}")


def _sentence(key: str, values: dict[str, Any]) -> str:
    return _COUNT.sub(lambda m: _n(values[m[1]], m[2], m[3]), SENTENCES[key]).format(**values)


def _stage(stage_id: str, status: str, key: str, action: str | None, short: dict[str, Any], applies: bool = True,
           optional: bool = False, **values: Any) -> dict[str, Any]:
    return {"id": stage_id, "applies": applies, "optional": optional, "status": status,
            "message": _sentence(key, values), "say": {"key": key, **values}, "action": action, "short": short}


def _short(code: str, **numbers: float | int) -> dict[str, Any]:
    # A length to a tenth, as the step line and the Shots length card give it (polish review n8).
    places = 1 if code == "length" else None
    return {"code": code, **{k: (round(v, places) if isinstance(v, float) else v) for k, v in numbers.items()}}


def _n(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _clock(seconds: float) -> str:
    # Under a minute to a tenth, as the Shots length card shows it (polish review n8: 23.5 s read "24 s" here).
    if round(seconds, 1) < 60:
        return f"{round(seconds, 1):g} s"
    s = int(round(seconds))
    return f"{s // 60}:{s % 60:02d}"


def _batch_state(project: Project) -> tuple[str | None, set[str], Any]:
    """The state of the batch that counts now: the running one, else the earliest that still counts (queued, or paused
    with steps nobody has made since: a paused batch that a later batch or the shots' own takes cover is left behind,
    ``batch_queue.superseded``); the kinds of step it has left (``still``, ``clip``), and the batch. A step is live
    for the batch while it has a step of its kind left: Pictures for pictures, Clips for clips (review M2). Run 2:
    the newest batch was read, so clips queued behind running pictures showed "Clips · Making"."""
    from backend_service.storyboard.batch_queue import superseded

    live = [b for b in project.batches if b.state in ("queued", "running")
            or (b.state == "paused" and not superseded(project, b))]
    if not live:
        return None, set(), None
    record = next((b for b in live if b.state == "running"), live[0])
    kinds = {r.kind for r in record.results if r.state in ("queued", "running")}
    if not kinds and record.state == "queued":
        kinds = {r.kind for r in record.results} or {"clip"}
    return record.state, kinds, record


def _live(state: str | None) -> str | None:
    """``making`` or ``paused``: the step's short line while its batch is live (review M2)."""
    return None if state is None else "paused" if state == "paused" else "making"


def _run_short(code: str, record: Any, kind: str) -> dict[str, Any]:
    """The live batch's own count for its step: the pictures (or clips) it has made of the ones it makes."""
    of_kind = [r for r in record.results if r.kind == kind]
    return _short(code, n=sum(1 for r in of_kind if r.state == "done"), total=len(of_kind))


def makes_picture(shot: Any) -> bool:
    """The shot makes a picture of its own (the app's ``makesPicture``): not one that starts from its words, carries
    on from the shot before or is the owner's own footage."""
    return shot.startFrom == "generate"


def has_no_words(shot: Any) -> bool:
    """The Shots step's "no words" (the app's ``hasNoPrompt``): nothing to see and nothing that moves, or a shot that
    makes its own picture with no picture yet and no words for one."""
    see = bool(shot.stillPrompt.strip() or shot.title.strip())
    if not see and not shot.motionPrompt.strip():
        return True
    take = shot.active()
    return shot.startFrom == "generate" and not (take is not None and take.still) and not see


def has_picture(shot: Any) -> bool:
    """The Pictures step counts a shot done when it has a picture, or needs none (it starts from text or from the
    shot before). A clip made here is not a picture (B1525 fix D): a clip made from words alone left the shot with
    none. The owner's own clip is their footage, so it counts. A picture whose file is gone does not (ST-7), unless the
    clip made from it is there: the film plays that."""
    if shot.startFrom in ("text", "previous-shot"):
        return True
    take = shot.active()
    if take is None:
        return False
    lost = shot.status == "missing" and shot._picture_gone  # noqa: SLF001
    return bool((take.still and not lost) or (take.clip and take.origin == "upload"))


def clip_needs_picture(project: Project, shot: Any) -> bool:
    """A clip of this shot made now would come from words alone and ignore the film's look (B1525 fix D): the shot
    makes its own picture and has none yet, and a cast member is in it or the film has a picked style or cast
    picture. The lead and Do the rest make its picture first; a shot that lost its files is the person's to decide
    (ST-7), so it is not one of them."""
    if not makes_picture(shot) or has_picture(shot) or shot.status == "missing":
        return False
    from backend_service.storyboard.cast import effective_references

    return bool(effective_references(project, shot)) or any(r.has_picture() for r in project.references.all())


def clips_without_picture(project: Project) -> list[str]:
    """The shots whose clip in the film was made here from words alone while the film has a look to follow (B1525 fix
    D): the clip ignores the cast and style pictures. Export's check warns about them."""
    out = []
    for shot in sorted(project.shots, key=lambda s: s.order):
        take = shot.active()
        if take is not None and take.clip and take.origin != "upload" and clip_needs_picture(project, shot):
            out.append(shot.id)
    return out


def _overview(project: Project) -> dict[str, Any]:
    # Done only once the brief has words (D0290, STUDIO-20): shots with no brief read "set up, no brief yet".
    if project.plan.brief.strip():
        return _stage("overview", "done", "overview.done", None, _short("done"))
    if project.shots:
        return _stage("overview", "in-progress", "overview.noBrief",
                      None, _short("no-brief"))
    return _stage("overview", "not-started", "overview.todo",
                  None, _short("todo"))


def _song(project: Project) -> dict[str, Any]:
    if project.song is not None:
        return _stage("song", "done", "song.done", None, _short("done"))
    return _stage("song", "not-started", "song.todo", "attach-song", _short("todo"),
                  applies=False, optional=True)


def _style(project: Project) -> dict[str, Any]:
    styles = project.references.styles
    if any(s.has_picture() for s in styles):
        return _stage("style", "done", "style.done", None, _short("picked"), optional=True)
    if project.flow.styleSkipped:
        return _stage("style", "done", "style.skipped", None, _short("skipped"),
                      optional=True)
    if any(s.candidates for s in styles):
        return _stage("style", "in-progress", "style.pickOne", "open-style",
                      _short("pick-one"), optional=True)
    return _stage("style", "not-started", "style.todo",
                  "open-style", _short("todo"), optional=True)


def in_a_shot(project: Project) -> set[str]:
    """The characters in at least one shot: ticked, or in every shot and not left out (``cast.effective_references``)."""
    from backend_service.storyboard.cast import effective_references

    return {i for shot in project.shots for i in effective_references(project, shot)}


def _cast(project: Project) -> dict[str, Any]:
    characters = [r for r in project.references.characters if not r.is_empty()]
    if not characters:
        if project.flow.castSkipped:
            return _stage("cast", "done", "cast.none", None, _short("no-cast"), optional=True)
        return _stage("cast", "not-started", "cast.todo",
                      "open-cast", _short("todo"), optional=True)
    # Once some character is in a shot, a character who is in none of them does not hold the film up (review M5): the
    # Cast step names them as in no shot, with Remove. Before that, every character counts.
    used = in_a_shot(project) if project.shots else set()
    everyone = len(characters)
    if any(r.id in used for r in characters):
        characters = [r for r in characters if r.id in used]
    picked = sum(1 for r in characters if r.has_picture())
    if picked == len(characters):
        # Fewer than Cast shows: the line says why (SF-21).
        short = _short("picked", n=picked, total=picked) if picked == everyone else _short("in-film", n=picked, total=everyone)
        return _stage("cast", "done", "cast.done", None, short, optional=True)
    left = len(characters) - picked
    # The step line says what to do while the step is to do, and what is once it is done (review M4).
    return _stage("cast", "in-progress", "cast.left",
                  "open-cast", _short("count", n=picked, total=len(characters)), optional=True, n=left)


def _shots(project: Project) -> dict[str, Any]:
    song = project.song
    if not project.shots:
        return _stage("shots", "not-started", "shots.cut" if song else "shots.write",
                      "cut-plan" if song else "plan-shots", _short("todo"))
    # One count with the rows' own "No words yet" (m7): an Extend shot with no words counts too.
    blank = [s for s in project.shots if s.startFrom != "upload" and has_no_words(s)]
    if blank:
        return _stage("shots", "needs-attention", "shots.blank",
                      "open-shots", _short("blank", n=len(blank)), n=len(blank))
    total = sum(float(s.seconds) for s in project.shots)
    target = project.plan.filmSeconds
    if song is None and target and abs(total - target) >= LENGTH_SLACK:
        return _stage("shots", "in-progress", "shots.length",
                      "open-shots", _short("length", seconds=total, target=float(target)),
                      total=_clock(total), target=_clock(target))
    if song is not None:  # cut to its song: the clips overlap the cuts, so their own lengths add up to more than the film
        from backend_service.storyboard.timeline import compute_timeline

        total = compute_timeline(project).total
    return _stage("shots", "done", "shots.done", None,
                  _short("shots", n=len(project.shots), seconds=total))


def _pictures(project: Project, batch: str | None, record: Any = None) -> dict[str, Any]:
    """``batch``: the state of a live batch with pictures left to make (``record``), else None."""
    shots = project.shots
    if not shots:
        return _stage("pictures", "not-started", "shotsFirst", None, _short("todo"))
    done = [s for s in shots if has_picture(s)]
    # The count is of the pictures made (m6): a shot that starts from its words, carries on from the shot before or is
    # the owner's footage makes none, so it is not counted.
    own = [s for s in shots if makes_picture(s)]
    every = len(done) == len(shots)
    made = sum(1 for s in own if has_picture(s))
    count = _short("count", n=made, total=len(own)) if own else _short("done" if every else "todo")
    # A live batch makes its step the one under way, done or not (variations of a finished step too; review M2).
    live = _live(batch)
    if live == "making":
        return _stage("pictures", "in-progress", "pictures.making", "watch-batch",
                      _run_short("making", record, "still"))
    if live == "paused":
        return _stage("pictures", "in-progress", "pictures.paused", "resume-batch",
                      _run_short("paused", record, "still"))
    if every:
        return _stage("pictures", "done", "pictures.done" if own else "pictures.noneNeeded",
                      None, count)
    failed = [s for s in shots if s.status == "failed" and not has_picture(s)]
    if failed:
        return _stage("pictures", "needs-attention", "pictures.failed", "retry-failed", count, n=len(failed))
    left = len(shots) - len(done)
    return _stage("pictures", "in-progress" if any(has_picture(s) for s in own) else "not-started",
                  "pictures.left", "make-pictures", count, n=left)


def _clips(project: Project, qual: dict[str, Any], timeline: Any, batch: str | None, record: Any = None) -> dict[str, Any]:
    """``batch``: the state of a live batch with clips left to make (``record``), else None."""
    shots = project.shots
    if not shots:
        return _stage("clips", "not-started", "shotsFirst", None, _short("todo"))
    ready = {s.id for s in timeline.shots if s.ready}
    made = sum(1 for s in shots if s.id in ready)
    count = _short("count", n=made, total=len(shots))
    live = _live(batch)
    if live == "making":
        return _stage("clips", "in-progress", "clips.making", "watch-batch",
                      _run_short("making", record, "clip"))
    if live == "paused":
        return _stage("clips", "in-progress", "clips.paused", "resume-batch",
                      _run_short("paused", record, "clip"))
    failed = [s for s in shots if s.status == "failed" and has_picture(s)]
    if failed:
        return _stage("clips", "needs-attention", "clips.failed", "retry-failed", count, n=len(failed))
    missing = [s for s in shots if s.id not in ready]
    if missing:
        return _stage("clips", "in-progress" if len(missing) < len(shots) else "not-started",
                      "clips.left", "make-clips", count, n=len(missing))
    stale = {s.id for s in shots if s.status == "stale"} | set(qual["staleShots"])
    if stale:
        return _stage("clips", "needs-attention", "clips.stale", "remake-stale", count, n=len(stale))
    return _stage("clips", "done", "clips.done", None, count)


def _lipsync(project: Project, cov: dict[str, Any] | None) -> dict[str, Any]:
    if project.song is None or cov is None:
        return _stage("lipsync", "not-started", "lipsync.noSong", None, _short("todo"),
                      applies=False, optional=True)
    counts = cov["counts"]
    if not counts["sings"] and cov["source"] is None:
        return _stage("lipsync", "not-started", "lipsync.todo",
                      "assign-vocals", _short("todo"), optional=True)
    gaps = [r for r in cov["shots"] if r["state"] == "skipped" and r["fix"]]
    short = _short("count", n=counts["synced"], total=counts["total"])
    synced = {"synced": counts["synced"], "total": counts["total"]}
    failed = [r for r in cov["shots"] if r["state"] == "waiting" and getattr(project.shot(r["shotId"]), "status", "") == "failed"]
    if failed:
        return _stage("lipsync", "needs-attention", "lipsync.failed", "make-lipsync", short, optional=True,
                      n=len(failed), **synced)
    if counts["waiting"]:
        return _stage("lipsync", "in-progress", "lipsync.waiting", "make-lipsync", short, optional=True,
                      n=counts["waiting"], **synced)
    if gaps:
        return _stage("lipsync", "needs-attention", "lipsync.gaps", "open-coverage", short, optional=True,
                      n=len(gaps), **synced)
    return _stage("lipsync", "done", "lipsync.done", None, short, optional=True, **synced)


def _timeline(project: Project, ready: dict[str, Any], clips_done: bool) -> dict[str, Any]:
    """Done once the music is in, or the film has none (no music model, or the brief says so); the clips' own sound
    being loud under the music is worth a look."""
    from backend_service.keep_going.project_state import says_no_music
    from backend_service.storyboard.score import has_score, score_seconds, wants_score

    loud = next((i for i in ready["worthFixing"] if i["code"] == "clip-sound-audible"), None)
    if project.song is not None:
        stage = _stage("timeline", "done", "timeline.song", None, _short("song-in"))
    elif has_score(project):
        stage = _stage("timeline", "done", "timeline.music", None, _short("music-in"))
    elif project.defaults.musicModel == "none":
        stage = _stage("timeline", "done", "timeline.noMusic", None, _short("no-music"))
    elif wants_score(project):
        # The film's score is part of a finished film unless the brief says it has none (score.py): never skipped.
        return _stage("timeline", "needs-attention" if clips_done else "not-started",
                      "timeline.score", "make-score", _short("no-music-yet"), seconds=score_seconds(project))
    elif says_no_music(project.plan.brief):
        stage = _stage("timeline", "done", "timeline.noMusic", None, _short("no-music"))
    elif project.audio:
        stage = _stage("timeline", "done", "timeline.sound", None, _short("done"), optional=True)
    else:
        return _stage("timeline", "not-started", "timeline.todo", "open-mixer",
                      _short("todo"), optional=True)
    if loud is not None:
        return _stage("timeline", "needs-attention", "timeline.loud", "open-mixer", stage["short"], optional=stage["optional"],
                      n=len(loud["shotIds"]))
    return stage


def _export(ready: dict[str, Any], clips_done: bool, exported: bool, left_out: int = 0) -> dict[str, Any]:
    """``left_out``: the shots with no clip, which an export leaves out."""
    stops, worth = ready["stops"], ready["worthFixing"]
    if stops:
        # Something that stops the export: say so. After an export it is a new stop.
        return _stage("export", "needs-attention" if clips_done or exported else "not-started",
                      "export.stops", "open-check",
                      _short("stops", n=len(stops)), n=len(stops))
    if exported and left_out:
        # An export that left shots out is not the finished film (m10): it says how many, and is not done.
        return _stage("export", "needs-attention",
                      "export.part", "open-check",
                      _short("exported-part", n=left_out), n=left_out)
    if exported:
        return _stage("export", "done", "export.done", "export", _short("exported"))
    if worth:
        return _stage("export", "not-started",
                      "export.worth", "open-check", _short("todo"), n=len(worth))
    return _stage("export", "not-started", "export.todo", "export", _short("todo"))


def stages(project: Project, timeline: Any, cov: dict[str, Any] | None, qual: dict[str, Any],
           ready: dict[str, Any], exported: bool = False) -> dict[str, Any]:
    """``{"current": step id or None, "stages": [...]}`` in ``STAGE_IDS`` order."""
    batch, kinds, record = _batch_state(project)
    clips = _clips(project, qual, timeline, batch if "clip" in kinds else None, record)
    clips_done = clips["status"] == "done"
    out = [_overview(project), _song(project), _style(project), _cast(project), _shots(project),
           _pictures(project, batch if "still" in kinds else None, record), clips, _lipsync(project, cov),
           _timeline(project, ready, clips_done),
           _export(ready, clips_done, exported, sum(1 for s in timeline.shots if not s.ready))]
    # A batch being made or paused makes its step current (review M2): that is where the work is. Else Style and Cast,
    # optional but before the shots, stay current until done or skipped (the flow's order, 1 to 8); other optional
    # steps not started yet (lip sync) are passed over.
    # Overview with shots but no brief is not done (D0290) yet the work has moved on, so it is not current.
    current = next((s["id"] for s in out if s["short"].get("code") in ("making", "paused")), None) or next(
        (s["id"] for s in out if s["applies"] and s["status"] != "done"
         and not (s["optional"] and s["status"] == "not-started" and s["id"] not in ("style", "cast"))
         and s["short"].get("code") != "no-brief"), None)
    return {"current": current, "stages": out}
