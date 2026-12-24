"""Do the rest for me (WP9, D0243 default 10): the project lead's run with a narrower job.

The run is the same Keep going run as the lead's (the hours limit, Stop, Carry on, the nudge cap, the GPU swap), with
this adapter (``Run.adapter == "rest"``) in place of the Storyboard one. It goes through the steps that are not done,
in the flow's order: style, cast, shots, pictures, clips, music. It stops before Export.

What needs no writing the app does itself, between turns (``View.act``): it makes candidate pictures for a style or
character that has words but none, and picks the FIRST candidate of each one with none picked, marked "Writer's pick"
(``Flow.writerPicks``). What needs the writer (a style or a character in words, the shots) is a nudge to the lead, and
only a film with such words to write needs a chat model (``writes`` on the plan's step). Once the shots are written,
their pictures and then their clips need no writing, so the app starts them itself (pictures at full size, each clip at
its shot's clip size, as the lead's tool does), and after the lines and the ambience it makes the music itself from the
brief's words, as the Timeline's Make music does (B1525 fix C): the writer that stepped aside for the last render stays
out (``renders_next``).
The takes and the music the run made are marked "Writer's pick" too.

A film with no cast (D0244): with a chat model loaded, the run asks the writer for the cast from the brief (the Cast
step's own suggestion, ``planner_cast.suggest_cast``), adds it in one op, then makes and picks one picture of each as
above (made with the picked style picture as reference). Asked once per project: a writer that finds no one leaves
the cast skipped. Once the shots are written and before any shot picture (B1488), the app reads the shot list checks
(``storyboard.shot_checks``) and fixes what it can once: it varies runs of equal lengths and changes a repeated size
itself, and asks the writer (``planner.rework``) to write each shot with readable text, a fight or a hand-over again,
all in one op. Long shots are left to the owner: shortening them would undo the film's length. A film with no shots
and a shot list template in force (B1492) gets its shots from the template in app code (``shot_list``). Skipped: a
style the owner skipped, the cast the owner skipped (``flow.castSkipped``) or that no chat model can write, the music
when the film has none (No music, a brief that says so, or no music model here).
``plan`` is the same reading as plain data, for the header's progress and the phase 7 check.

Spoken lines (B1489): on the sound step (``timeline``), before the music, the app speaks the lines left itself, each
with its speaker's voice (``storyboard/spoken.py``; every cast member with no voice gets one first). Only the
narrator's lines and those of a speaker off screen are spoken there: a line whose speaker is in the picture is said by
the clip itself, made with the clips (D0260, ``clip_lines``; the step's ``inClip`` counts them). Without a
voice ready here the lines are left silent and the step says so (``speech`` on the step). Before the pictures and the
clips, a shot too short for its lines (estimated from their words) is lengthened up to 8 s (``line_fit``), and every
clip batch does it again right before its first clip, whoever started it (``batch.py``, D0257).

Ambience (B1491): after the lines and before the music, the app makes one ambience bed per scene itself
(``storyboard/ambience.py``): with the project's sound model when one can run here, else cut from the scene's own
clip sound (``ambience`` and ``ambienceFrom`` on the step). A scene with neither is left without a bed.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

from backend_service.keep_going import rest_stop
from backend_service.keep_going.adapters import View
from backend_service.keep_going.project_state import (
    FILM_SPARE_SECONDS,
    FilmState,
    _numbers,
    film_state,
    no_music_model,
    says_no_music,
)
from backend_service.storyboard.deps import app_fills_in

ADAPTER = "rest"
ORDER = ("style", "cast", "shots", "pictures", "clips", "timeline")
CANDIDATES_A_GO = 1  # the run takes the first one; the owner makes more on the step when they want a choice
COMPLETE = "complete_rest"
FAILED = "step_failed"

# Candidate jobs this adapter started, per (project, reference): a failure of one of them stops the run once.
_STARTED: dict[tuple[str, str], str] = {}
# Projects whose cast the writer was asked for (D0244): asked once, so a writer that finds no one is not asked again.
_CAST_ASKED: set[str] = set()
# Projects whose shot list checks the run fixed (B1488): once, so a writer that keeps a fight is not asked again.
_CHECKS_FIXED: set[str] = set()
REWRITES_MAX = 8  # the most shots the writer is asked to write again in one run (each is one call to the chat model)
# What the run changes itself: the writer rewrites the risky shots; a long shot stays the owner's call.
_RUN_FIXES = ("equal-run", "same-size")
_LOCK = threading.Lock()


def _words(ref: Any) -> str:
    return " ".join(str(ref.prompt or ref.description or "").split())


def _unpicked_styles(project: Any) -> list[Any]:
    return [] if any(s.has_picture() for s in project.references.styles) else list(project.references.styles)


def _cast_left(project: Any) -> list[Any]:
    return [r for r in project.references.characters if not r.is_empty() and not r.has_picture()]


def _pictures_left(project: Any) -> list[int]:
    """The shots with no picture yet, and those whose picture would be another one now (its words, its cast, the size
    or the picture model changed): the clip is then made from the new one."""
    from backend_service.storyboard.deps import picture_behind
    from backend_service.storyboard.stages import has_picture

    shots = sorted(project.shots, key=lambda s: s.order)
    return [n for n, shot in enumerate(shots, start=1) if shot.startFrom != "upload"
            and (not has_picture(shot) or not shot.locked and picture_behind(project, shot))]


def _untied(project: Any) -> dict[str, list[str]]:
    """Per shot id, the cast characters its words name that are not in the shot (not ticked, not in every shot, and
    not left out on purpose): the shot's picture would not use their picture. A shot with a picture or a clip is left
    as it is (ST-1): ticking a character there would make it stale, and the run would make it again."""
    from backend_service.storyboard.cast import effective_references
    from backend_service.storyboard.planner import mentioned

    out: dict[str, list[str]] = {}
    for shot in project.shots:
        take = shot.active()
        if take is not None and (take.still or take.clip):
            continue
        raw = {"title": shot.title, "stillPrompt": shot.stillPrompt, "motionPrompt": shot.motionPrompt}
        have = set(effective_references(project, shot)) | set(shot.castOut)
        missing = [i for i in mentioned(project, raw) if i not in have]
        room = 8 - len(shot.referenceImages)
        if missing and room > 0:
            out[shot.id] = missing[:room]
    return out


def _unseen(project: Any) -> dict[str, list[str]]:
    """Per shot id with no picture yet, the every-shot characters its words do not show (``cast.unseen``, B1570). Not a
    shot whose files are gone: it was made with the cast it has (ST-7)."""
    from backend_service.storyboard.cast import unseen
    from backend_service.storyboard.stages import has_picture

    out: dict[str, list[str]] = {}
    for shot in project.shots:
        if not has_picture(shot) and shot.status != "missing":
            left = unseen(project, shot)
            if left:
                out[shot.id] = left
    return out


def _made(shot: Any) -> bool:
    take = shot.active()
    return take is not None and bool(take.clip)


def _to_write(project: Any, film: FilmState) -> list[int]:
    """The shots with no words for their picture that nothing is made of yet: the run writes no made shot again
    (D0303)."""
    from backend_service.storyboard.stages import has_no_words

    out = []
    for n, shot in enumerate(sorted(project.shots, key=lambda s: s.order), start=1):
        take = shot.active()
        if (n in film.no_prompt or shot.startFrom != "upload" and has_no_words(shot)) \
                and not (take is not None and (take.still or take.clip)):
            out.append(n)
    return out


def _shots_due(project: Any, film: FilmState) -> bool:
    """The writer has something to do on the shots step: the shots themselves, words for one, or the film's length
    while a shot with no clip yet can still change it."""
    from backend_service.storyboard.stages import _shots

    if not project.shots or _to_write(project, film):
        return True
    return _shots(project)["status"] == "in-progress" and not all(_made(s) for s in project.shots)


def _cast_to_tie(project: Any) -> bool:
    return bool(_untied(project) or _unseen(project))


def tie_cast(store: Any, project_id: str) -> None:
    """Tick in each shot the cast characters its words name, and leave out of a shot not made yet the every-shot
    characters its words do not show (B1570), in one Undo, so each picture has the cast its words say."""

    def change(p: Any, folder: Any) -> None:
        untied, out = _untied(p), _unseen(p)
        for shot in p.shots:
            shot.referenceImages = [*shot.referenceImages, *untied.get(shot.id, [])]
            shot.castOut = [*shot.castOut, *(i for i in out.get(shot.id, []) if i not in shot.castOut)]

    with app_fills_in():
        store.mutate(project_id, None, change, "tie_cast")


# What the lead may not do yet while the run is on a step (the flow's order): no shot before the style and cast
# pictures are picked, and no shot picture or clip before the shots, so every shot's picture can use the cast.
_BEFORE_SHOTS = ("style", "cast")
ORDER_REFUSED = ("Not yet: this run goes in order, and it is on the {step} step. The app makes and picks the style "
                 "and cast pictures first, then the shots are written with their cast, then the shot pictures are "
                 "made with those pictures. Do only the step you were sent, or end your turn.")


# B1525 fix D: on the pictures step the lead said the stills were done and asked for clips; seven clips came from
# words alone. The clips wait for the pictures; the app starts them itself once the pictures are made.
PICTURES_FIRST_REFUSED = ("Not yet: this run is on the pictures step, and some shots have no picture. A clip made now "
                          "would come from words alone and ignore the cast and style pictures. End your turn: the app "
                          "makes the pictures, then the clips from those pictures, itself.")
_CLIP_KINDS = ("clip", "redo-clip", "more-clips")

# B1525 fix K: on the style step the lead made two plain portraits the film never used, and the writer stayed loaded
# while it waited on them. While the run is on, a render outside the project's own flow is refused, and the answer
# names what the step wants instead. The sound step may make the film's music when the app sends it to.
PLAIN_RENDERS = ("generate_image", "generate_video", "speak", "make_music", "make_sound")
OFF_PLAN_REFUSED = ("Not part of this run: Do the rest is on the {step} step, and {tool} would make a file the film "
                    "does not use. This step wants {wants}. Do only that, or end your turn.")
_STEP_WANTS = {
    "style": "the look in words (storyboard_project add_ref, kind \"style\"); the app makes the pictures itself",
    "cast": "each character in words (storyboard_project edit_ref with a description); the app makes the pictures "
            "itself",
    "shots": "the shots in words (storyboard_shot add or edit)",
    "pictures": "nothing from you: the app makes the shot pictures itself from the shots' words",
    "clips": "nothing from you: the app makes the clips itself from the shot pictures",
    "timeline": "the film's music only (make_music, once), when the app sends you to it",
}


def _off_plan(step: str, name: str) -> str | None:
    if name not in PLAIN_RENDERS or (step == "timeline" and name == "make_music"):
        return None
    wants = _STEP_WANTS.get(step, "only what the app sent you to do")
    return OFF_PLAN_REFUSED.format(step=step, tool=name, wants=wants)


# D0303: the run leaves finished shots as they are, so its lead writes none of them again.
MADE_REFUSED = ("Not this one: shot {n} is made, and this run leaves finished shots as they are. Change only the shots "
                "you were sent, or end your turn.")
_REMAKES = ("redo", "end_image", "vocal")  # actions after which a made shot is to be made again
_REMAKING_FIELDS = ("stillPrompt", "motionPrompt", "seconds", "seed", "startFrom", "lines")


def _made_refusal(project_id: str | None, args: dict[str, Any]) -> str | None:
    action, fields = str(args.get("action") or ""), args.get("fields") or {}
    if not project_id or not (action in _REMAKES or action == "edit" and ("lines" in args or any(k in fields for k in _REMAKING_FIELDS))):
        return None
    from backend_service.storyboard.store import default_store

    try:
        project = default_store().load(project_id)
    except Exception:  # noqa: BLE001 - a project that cannot be read: the tool says so
        return None
    shots = sorted(project.shots, key=lambda s: s.order)
    number = next((n for n, s in enumerate(shots, start=1) if s.id == args.get("shot_id")), None)
    if number is None or not _made(shots[number - 1]) or shots[number - 1].status != "done" or shots[number - 1].redo:
        return None
    return MADE_REFUSED.format(n=number)


def order_refusal(step: str | None, name: str, args: dict[str, Any], project_id: str | None = None) -> str | None:
    """Why the lead may not make this call on ``step`` of the run (None: it may, or no run is on)."""
    if step is None:
        return None
    off_plan = _off_plan(step, name)
    if off_plan:
        return off_plan
    if name == "storyboard_generate" and step in (*_BEFORE_SHOTS, "shots"):
        return ORDER_REFUSED.format(step=step)
    if name == "storyboard_generate" and step == "pictures" and str(args.get("what") or "both") in _CLIP_KINDS:
        return PICTURES_FIRST_REFUSED
    if name == "storyboard_shot" and str(args.get("action") or "") in ("add", "import") and step in _BEFORE_SHOTS:
        return ORDER_REFUSED.format(step=step)
    return _made_refusal(project_id, args) if name == "storyboard_shot" else None


def _clips_left(film: FilmState) -> list[int]:
    """The clips the run makes: a shot of the person's own footage waits for them, not for the run."""
    return sorted((set(film.needs_clip) | set(film.needs_redo)) - set(film.own_footage) | set(film.missing_files))


def music_wanted(project: Any, film: FilmState, can_make: Callable[[], str | None] | None = None) -> bool:
    """The film still needs its music: none in (a song, a music clip), the owner did not choose No music, the brief
    does not say none, and a music model can run here (``can_make`` gives why not, None when it can)."""
    if film.music or project.defaults.musicModel == "none" or says_no_music(project.plan.brief):
        return False
    return (can_make or no_music_model)() is None


def cast_to_write(project: Any, can_write: Callable[[], bool] | None) -> bool:
    """The film has no cast and the writer can suggest one (D0244): the owner did not skip the cast, a chat model is
    loaded (``can_write``), and the writer was not asked yet for this project."""
    if project.flow.castSkipped or any(not r.is_empty() for r in project.references.characters):
        return False
    with _LOCK:
        asked = project.id in _CAST_ASKED
    return not asked and can_write is not None and can_write()


_SPEECH_CHECK: list[Any] = [0.0, None, []]  # when, why no line can be spoken here (None: one can), the voice list


def _cached_no_speech() -> str | None:
    """``spoken.can_speak`` read at most every 30 s, like the music check (the voice list with it)."""
    import time

    from backend_service.storyboard.spoken import can_speak, list_voices

    now = time.monotonic()
    if now - _SPEECH_CHECK[0] > MUSIC_CHECK_SECONDS:
        voices: list[Any] = []
        try:
            voices = list_voices()
        except Exception:  # noqa: BLE001 - can_speak below says why
            voices = []
        _SPEECH_CHECK[:] = [now, can_speak(lambda: voices) if voices else can_speak(), voices]
    return _SPEECH_CHECK[1]


def _in_clip(project: Any) -> int:
    from backend_service.storyboard.spoken import in_clip_count

    return in_clip_count(project)


def lines_wanted(project: Any, can_speak: Callable[[], str | None] | None = None,
                 voices: Callable[[], list[Any]] | None = None) -> tuple[int, str | None]:
    """(lines left to speak, why they cannot be spoken here or None). Lines whose speaker no voice here fits are not
    counted (bug N): the speech job leaves them unspoken and the Cast card says why, so the run goes on to the music
    instead of speaking them again. ``voices``: the voice list (default: the one read with the real ``can_speak``;
    none, so nothing is left out, when a test passes its own ``can_speak`` only)."""
    from backend_service.storyboard.line_fit import song_driven
    from backend_service.storyboard.spoken import left, no_fit_lines

    if song_driven(project):  # B1582: the song sings the words; a line there is spoken only when the owner asks
        return 0, None
    count = len(left(project))
    if not count:
        return 0, None
    why = (can_speak or _cached_no_speech)()
    listed = voices() if voices is not None else (_SPEECH_CHECK[2] if can_speak in (None, _cached_no_speech) else [])
    if why is None and listed:
        count -= no_fit_lines(project, listed)
    return (count, why) if count else (0, None)
_AMBIENCE_CHECK: list[Any] = [0.0, None, None]  # when, for which sound model choice, and what it found


def _cached_sound_model(project: Any) -> tuple[Any, Any]:
    """``ambience.sound_model`` read at most every 30 s, like the music check."""
    import time

    from backend_service.storyboard.ambience import sound_model

    now, choice = time.monotonic(), project.defaults.soundModel
    if now - _AMBIENCE_CHECK[0] > MUSIC_CHECK_SECONDS or _AMBIENCE_CHECK[1] != choice:
        _AMBIENCE_CHECK[:] = [now, choice, sound_model(project)]
    return _AMBIENCE_CHECK[2]


def ambience_wanted(project: Any, model_check: Callable[[Any], tuple[Any, Any]] | None = None) -> tuple[int, str | None]:
    """(ambience beds the sound step makes, how: ``"model"`` or ``"clips"``); (0, None) for none. None for a film
    driven by its song (B1575, B1582: whatever lines its shots carry): rain and traffic under a mastered song only
    muddy it. The Timeline's own ambience button still makes them when asked."""
    from backend_service.storyboard.ambience import wanted

    if project.song is not None:
        return 0, None

    return wanted(project, model_check or _cached_sound_model)


def checks_to_fix(project: Any, can_write: Callable[[], bool] | None) -> list[dict[str, Any]]:
    """The shot list checks this run would act on (B1488): none once it did, else the app's own fixes and, with a
    writer loaded, the risky shots."""
    from backend_service.storyboard.shot_checks import RISKY, check_project

    with _LOCK:
        if project.id in _CHECKS_FIXED:
            return []
    writer = can_write is not None and can_write()
    return [n for n in check_project(project) if n["fix"] and (n["code"] in _RUN_FIXES or (writer and n["code"] in RISKY))]


def fix_checks(app_request: Any, store: Any, project_id: str, can_write: Callable[[], bool] | None,
               rewrite: Callable[..., dict[str, Any]] | None = None) -> None:
    """Fix the shot list checks once (B1488), in one op (one Undo): new lengths for runs of equal shots, the other
    size for a repeated one, and the writer's new words for each risky shot. A writer that cannot answer leaves the
    rest of its shots as they are; the run goes on."""
    from backend_service.storyboard.planner import PlanError, rework
    from backend_service.storyboard.shot_checks import SIZE_WORDS, rewrite_ask
    from backend_service.storyboard.ops import run_op

    project = store.load(project_id)
    notes = checks_to_fix(project, can_write)
    with _LOCK:
        _CHECKS_FIXED.add(project_id)
    edits: dict[str, dict[str, Any]] = {}
    risky: dict[str, list[str]] = {}
    sizes: dict[str, str] = {}
    for note in notes:
        fix = note["fix"]
        if fix["kind"] == "lengths":
            for shot_id, seconds in fix["seconds"].items():
                edits.setdefault(shot_id, {})["seconds"] = seconds
        elif fix["kind"] == "edit":
            edits.setdefault(fix["shotId"], {})["stillPrompt"] = fix["stillPrompt"]
            sizes[fix["shotId"]] = note["newSize"]
        else:
            risky.setdefault(fix["shotId"], []).append(note["code"])
    write = rewrite or (lambda shot, ask: rework(app_request.app.state.chaosengine, project,
                                                 store.folder(project_id), shot, ask, []))
    for shot_id, codes in list(risky.items())[:REWRITES_MAX]:
        shot = project.shot(shot_id)
        ask = rewrite_ask(codes)
        if shot_id in sizes:
            ask += f" Frame it as a {SIZE_WORDS[sizes[shot_id]]}."
        try:
            new = write(shot, ask)["shot"]
        except PlanError:
            break
        change = edits.setdefault(shot_id, {})
        for key in ("title", "stillPrompt", "motionPrompt"):
            if new.get(key) and new[key] != change.get(key, getattr(shot, key)):  # the same words change nothing
                change[key] = new[key]
    changes = [{"shotId": shot_id, **change} for shot_id, change in edits.items() if change]
    if changes:
        run_op(store, project_id, store.load(project_id).revision, "plan_changes", {"edits": changes})


def fit_to_lines(store: Any, project_id: str, seconds: dict[str, float]) -> None:
    """Lengthen the shots whose lines need more time (``line_fit.lengths``, up to 8 s), in one op (one Undo)."""
    from backend_service.storyboard.ops import run_op

    run_op(store, project_id, store.load(project_id).revision, "set_lengths", {"seconds": seconds})


def plan(project: Any, film: FilmState, can_make: Callable[[], str | None] | None = None,
         can_write: Callable[[], bool] | None = None, can_speak: Callable[[], str | None] | None = None,
         sound_check: Callable[[Any], tuple[Any, Any]] | None = None,
         clip_model: Callable[[], str | None] | None = None) -> dict[str, Any]:
    """``{"steps": [{"id", "state"}], "current": step id or None}``; ``state`` is ``done``, ``skipped`` or ``todo``.
    ``current`` is the first ``todo``: where the run is, or starts. ``writes`` on a step: words are missing there, so
    it needs a chat model; every other step the app does alone. ``can_write``: a chat model is loaded to write a cast
    for a film with none (absent: none is). ``clip_model``: the one a start names in a film on Automatic."""
    states: dict[str, str] = {}
    styles = project.references.styles
    states["style"] = ("done" if any(s.has_picture() for s in styles)
                       else "skipped" if project.flow.styleSkipped else "todo")
    filled = [r for r in project.references.characters if not r.is_empty()]
    if filled:
        states["cast"] = "todo" if _cast_left(project) else "done"
    else:
        states["cast"] = "todo" if cast_to_write(project, can_write) else "skipped"
    states["shots"] = "todo" if _shots_due(project, film) or _cast_to_tie(project) else "done"
    states["pictures"] = "done" if project.shots and not _pictures_left(project) else "todo"
    # A shot's clip is counted as left only once the shot has its picture (``needs_clip``): while pictures are left,
    # so are the clips made from them.
    states["clips"] = "done" if project.shots and not _clips_left(film) and states["pictures"] == "done" else "todo"
    music = film.music or project.defaults.musicModel == "none" or says_no_music(project.plan.brief)
    music_todo = not music and music_wanted(project, film, can_make)
    states["timeline"] = ("done" if film.music else "skipped" if music
                          else "todo" if music_todo else "skipped")
    lines, no_speech = lines_wanted(project, can_speak)
    if lines and no_speech is None:
        states["timeline"] = "todo"
    beds, beds_from = ambience_wanted(project, sound_check)
    if beds:
        states["timeline"] = "todo"
    writes = {"style": states["style"] == "todo" and not any(r.candidates or _words(r) for r in styles),
              "cast": cast_to_write(project, can_write) or any(not (r.candidates or _words(r)) for r in _cast_left(project)),
              "shots": _shots_due(project, film)}
    steps: list[dict[str, Any]] = [{"id": step, "state": states[step], **({"writes": True} if writes.get(step) else {})}
                                   for step in ORDER]
    if project.shots:  # what these two make, shot by shot, for the dialog: a clip made again keeps its size
        pictures, shots = _pictures_left(project), sorted(project.shots, key=lambda s: s.order)
        clips = [shots[n - 1] for n in sorted({*pictures, *_clips_left(film)}) if n <= len(shots) and not shots[n - 1].locked]
        steps[ORDER.index("pictures")]["shotIds"] = [shots[n - 1].id for n in pictures]
        steps[ORDER.index("clips")].update(zip(("draftIds", "fullIds"), _by_size(project, clips, clip_model)))
    if lines:  # the sound step also speaks the lines (B1489): how many, whether music follows, why not when it cannot
        steps[-1].update({"lines": lines, "music": music_todo, "speech": no_speech})
    said = _in_clip(project)
    if said:  # lines the clips say themselves (D0260): made with the clips, never spoken on this step
        steps[-1]["inClip"] = said
    if beds:  # and makes the ambience beds (B1491): how many, from what
        steps[-1].update({"ambience": beds, "ambienceFrom": beds_from, "music": music_todo})
    return {"steps": steps, "current": next((s["id"] for s in steps if s["state"] == "todo"), None)}


_MUSIC_CHECK: list[Any] = [0.0, None]  # when, and why no music can be made (None: it can)
MUSIC_CHECK_SECONDS = 30.0


def _cached_no_music() -> str | None:
    """``no_music_model`` read at most every 30 s: the lead's snapshot is read every two seconds."""
    import time

    now = time.monotonic()
    if now - _MUSIC_CHECK[0] > MUSIC_CHECK_SECONDS:
        _MUSIC_CHECK[:] = [now, no_music_model()]
    return _MUSIC_CHECK[1]


_CLIP_MODEL: list[Any] = [0.0, None]  # when, and the id of the clip model Automatic picks
_LIP_SYNC_MODEL: list[Any] = [0.0, None]  # the same for a film with a vocal to lip-sync


def _cached_clip_model(state: Any, project: Any = None) -> str | None:
    """The clip model a start names in a film on Automatic (``lead.ready.pin_models``), read at most every 30 s, like
    the music check: a model may make its drafts larger than half the film's size."""
    import time

    from backend_service.mcp_bridge.models import film_model
    from backend_service.storyboard.automatic import has_vocal, lip_sync_model

    now, sings = time.monotonic(), has_vocal(project)
    kept = _LIP_SYNC_MODEL if sings else _CLIP_MODEL
    if now - kept[0] > MUSIC_CHECK_SECONDS:
        try:
            picked = (lip_sync_model(state, installed_only=True) if sings else None) or film_model(state, "video") or {}
            kept[:] = [now, picked.get("id")]
        except Exception:  # noqa: BLE001 - the count then goes by half the film's size
            kept[:] = [now, None]
    return kept[1]


def chat_loaded(state: Any) -> Callable[[], bool] | None:
    """Whether the app's chat model is loaded (the writer), read when asked; None without an app state."""
    if state is None:
        return None
    return lambda: getattr(getattr(state, "runtime", None), "loaded_model", None) is not None


def plan_for(project: Any, folder: Any, state: Any = None) -> dict[str, Any]:
    """``plan`` for a loaded project and its folder (the lead's snapshot), with ``making``: the app is making
    something for the project now (pictures, clips, lines, ambience or music), so the run card says what only then,
    never while the run only waits (re-run 17 Dec: "Making the sound" through a two-minute wait)."""
    out = plan(project, film_state(project, folder), _cached_no_music, chat_loaded(state), _cached_no_speech,
               clip_model=lambda: _cached_clip_model(state, project))
    out["making"] = making(project)
    return out


def making(project: Any) -> bool:
    """Something is being made for the project now: candidate pictures, a batch, the lines, the ambience or the
    music."""
    from backend_service.storyboard.ambience import running as ambience_running

    pid = project.id
    return bool(any(j.state in ("queued", "running") for j in _project_jobs(pid)) or _speaking(pid)
                or ambience_running(pid) or _music_running(pid)
                or any(b.state in ("queued", "running") for b in project.batches))


# -- what the app does itself ---------------------------------------------------------------------------------------


def _marks(project: Any, since: float, jobs: list[Any], pauses: list[list[float]] | None = None) -> list[str]:
    """Takes and music this run made that are in use and not marked yet. What was started while the run was paused is
    the owner's own work."""
    from backend_service.keep_going import assets as kg_assets

    have = set(project.flow.writerPicks)
    started = {r.takeId: b.createdAt for b in project.batches for r in b.results if r.takeId}
    out: list[str] = []
    for shot in project.shots:
        take = shot.active()
        at = started.get(take.id, take.createdAt) if take is not None else 0.0
        if any(stop <= at <= on for stop, on in pauses or []):
            continue
        if take is not None and take.createdAt >= since and take.id not in have:
            out.append(take.id)
    made = [a for a in kg_assets.made_files(jobs, since) if a.kind == "music"]
    if made:
        hashes = {kg_assets._hash(Path(a.path)) for a in made}  # noqa: SLF001
        out += [a.id for a in project.audio if a.kind == "music" and a.id not in have and a.source.hash in hashes]
    return out


def mark(store: Any, project_id: str, ids: list[str]) -> None:
    def change(p: Any, folder: Any) -> None:
        p.flow.writerPicks = [*p.flow.writerPicks, *(i for i in ids if i not in p.flow.writerPicks)][-2000:]

    store.mutate(project_id, None, change, "writer_pick", reversible=False)


def pick_first(store: Any, project_id: str, ref_id: str) -> None:
    """Pick the reference's first candidate, marked as the writer's (one Undo, like the owner's own pick)."""
    from backend_service.storyboard.flow_ops import writer_pick

    def change(p: Any, folder: Any) -> None:
        ref = p.reference(ref_id)
        if ref is not None and ref.candidates and not ref.has_picture():
            writer_pick(p, folder, ref_id, ref.candidates[0].id)

    with app_fills_in():  # no finished shot is made again for it (D0303)
        store.mutate(project_id, None, change, "pick_candidate")


def suggest_cast(app_request: Any, project: Any, folder: Any) -> list[dict[str, Any]]:
    """The writer's cast from the brief, as the Cast step asks for it. A writer that finds no one gives []."""
    from backend_service.storyboard import planner_cast
    from backend_service.storyboard.planner import PlanError

    try:
        return list(planner_cast.suggest_cast(app_request.app.state.chaosengine, project, folder)["characters"])
    except PlanError as exc:
        if exc.code == "bad-reply":
            return []
        raise


def add_cast(store: Any, project_id: str, characters: list[dict[str, Any]]) -> None:
    """Add the writer's characters in one op (one Undo), as the Cast step's suggestion does."""
    from backend_service.storyboard.ops import run_op

    if characters:
        with app_fills_in():
            run_op(store, project_id, store.load(project_id).revision, "add_characters", {"characters": characters[:12]})


def start_candidates(app_request: Any, project: Any, ref_id: str) -> None:
    """Queue ``CANDIDATES_A_GO`` pictures of the reference from its own words. ``ValueError`` says why it cannot."""
    from backend_service.storyboard import candidates

    job = candidates.check(project, candidates.CandidateRequest(refId=ref_id, count=CANDIDATES_A_GO))
    started = candidates.start(app_request, job)
    with _LOCK:
        _STARTED[(project.id, ref_id)] = started.id


def _failed(project_id: str, ref_id: str, jobs: Callable[[str], list[Any]]) -> str | None:
    """The error of the last candidate job this run started for the reference, once, when it failed or was
    cancelled; None otherwise (also when it was not this run's)."""
    with _LOCK:
        mine = _STARTED.get((project_id, ref_id))
    if mine is None:
        return None
    job = next((j for j in jobs(project_id) if j.id == mine), None)
    if job is None or job.state not in ("failed", "cancelled"):
        return None
    with _LOCK:
        _STARTED.pop((project_id, ref_id), None)  # Carry on tries again
    if job.state == "cancelled":
        return f"The pictures of '{job.refId}' were stopped."
    return job.error or "The pictures could not be made."


def _project_jobs(project_id: str) -> list[Any]:
    from backend_service.storyboard import candidates

    return candidates.of_project(project_id)


_AMBIENCE_STARTED: dict[str, str] = {}  # project id -> the ambience job this run started


def start_ambience(app_request: Any, store: Any, project_id: str) -> None:
    """Make the ambience beds left (``ambience.start``), with the sound model when one can run here."""
    from backend_service.storyboard import ambience

    job = ambience.start(store, project_id, app_request)
    with _LOCK:
        _AMBIENCE_STARTED[project_id] = job.id


def _ambience_failed(project_id: str) -> str | None:
    """The error of the ambience job this run started, once, when it failed, was stopped or left beds unmade."""
    from backend_service.storyboard import ambience

    with _LOCK:
        mine = _AMBIENCE_STARTED.get(project_id)
    job = ambience.get(mine, project_id) if mine else None
    if job is None or job.state in ("queued", "running"):
        return None
    with _LOCK:
        _AMBIENCE_STARTED.pop(project_id, None)  # Carry on tries again
    if job.state == "done" and len(job.made) >= job.total:
        return None
    if job.state == "done":
        return "Some scenes got no ambience. Check the sound card on the Timeline step."
    return "The ambience was stopped." if job.state == "cancelled" else (job.error or "The ambience could not be made.")


_LINES_STARTED: dict[str, str] = {}  # project id -> the speech job this run started


def check_lip_sync(app_request: Any, project: Any, folder: Any) -> None:
    """A start is refused while the film's clips model cannot follow the vocal of a shot whose clip the run would make:
    it would make every picture first, and then fail at each of those clips."""
    from backend_service.routes.storyboard import _project_variant
    from backend_service.storyboard.automatic import film_model_id, has_vocal, lip_sync_refusal, lip_syncs

    if not has_vocal(project):
        return
    clips = plan_for(project, folder, app_request.app.state.chaosengine)["steps"][ORDER.index("clips")]
    ids = {*clips.get("draftIds", ()), *clips.get("fullIds", ())}
    if not any(lip_syncs(shot) for shot in project.shots if shot.id in ids):
        return
    refusal = lip_sync_refusal(app_request, project,
                               _project_variant(app_request, "video", film_model_id(app_request, project, "video"))[0])
    if refusal:
        raise ValueError(refusal)


def check_caller(app_request: Any, project: Any) -> None:
    """The run speaks the film's lines for whoever starts it: refused here, before anything is made, when that would be
    in a cloned voice they may not use (B1649). A film with no shots yet gets its lines in the run, so there the voices
    alone count."""
    from backend_service import voice_clone_safety
    from backend_service.storyboard import spoken
    from backend_service.storyboard.line_fit import song_driven
    from backend_service.storyboard.models import dump

    if song_driven(project):
        return  # the run speaks none of its lines
    spoken.check_caller(project, app_request)
    if not project.shots and voice_clone_safety.film_clones(dump(project)):
        voice_clone_safety.require_clone_allowed(app_request)


def start_lines(app_request: Any, store: Any, project_id: str) -> None:
    """Speak the lines left of the project (``spoken.start``), each with its speaker's voice, for whoever started or
    carried on the run."""
    from backend_service.storyboard import spoken

    job = spoken.start(store, project_id, request=app_request)
    with _LOCK:
        _LINES_STARTED[project_id] = job.id


def _speaking(project_id: str) -> bool:
    from backend_service.storyboard import spoken

    return any(j.state in ("queued", "running") for j in spoken.of_project(project_id))


def _lines_failed(project_id: str) -> str | None:
    """The error of the speech job this run started, once, when it failed or was stopped; None otherwise."""
    from backend_service.storyboard import spoken

    with _LOCK:
        mine = _LINES_STARTED.get(project_id)
    job = spoken.get(mine, project_id) if mine else None
    if job is None or job.state in ("queued", "running"):
        return None
    with _LOCK:
        _LINES_STARTED.pop(project_id, None)  # Carry on tries again
    if job.state == "done" and len(job.spoken) >= job.total:
        return None  # it spoke every line it had: the lines left now are new ones
    if job.state == "done":  # it ended and lines are still left (reworded meanwhile, or no voice): stop, not loop
        return "Some lines could not be spoken. Check them on the Shots step."
    return "The spoken lines were stopped." if job.state == "cancelled" else (job.error or "The lines could not be spoken.")


_BATCHES_STARTED: dict[str, list[str]] = {}  # project id -> the picture or clip batches this run started last


def _full_clip(project: Any, shot: Any) -> bool:
    """The clip the film shows for the shot, or showed until its new picture, is a full-size one, or larger than a draft
    would be: it is never replaced by a draft (D0306). Where nobody noted which it was, any clip of the shot counts."""
    from backend_service.storyboard.deps import clip_in_film
    from backend_service.storyboard.quality import outdoes_draft

    shown, clips = clip_in_film(shot), [t for t in shot.takes if t.clip]
    if shown == "":
        return False
    return any(outdoes_draft(project, shot, t) for t in [t for t in clips if t.id == shown] or clips)


def _by_size(project: Any, shots: list[Any],
             clip_model: Callable[[], str | None] | None = None) -> tuple[list[str], list[str]]:
    """The ids of ``shots`` whose clip the run makes as a draft, and of those it makes at full size: what the dialog
    says (``plan``), and what the run does once the new pictures are in (``start_clips``)."""
    if clip_model is not None and project.defaults.videoModel is None and any(t.clip for s in shots for t in s.takes):
        project = project.model_copy(update={"defaults": project.defaults.model_copy(update={"videoModel": clip_model()})})
    small = [s.id for s in shots if s.clipSize == "draft" and not _full_clip(project, s)]
    return small, [s.id for s in shots if s.id not in small]


def start_pictures(app_request: Any, store: Any, project_id: str) -> None:
    """Start the shot pictures left at full size, as the lead's ``storyboard_generate what "still"`` does: the words
    are there (the shots step comes first), so no chat model is needed."""
    from backend_service.routes.storyboard import start_batch

    project = store.load(project_id)
    shots = sorted(project.shots, key=lambda s: s.order)
    ids = [shots[n - 1].id for n in _pictures_left(project) if not shots[n - 1].locked]
    if not ids:
        raise ValueError("Every shot left without a picture is locked. Unlock it, then carry on.")
    batch = start_batch(app_request, project_id, None, "still", ids, False, False)
    with _LOCK:
        _BATCHES_STARTED[project_id] = [batch.id]


def start_clips(app_request: Any, store: Any, project_id: str) -> None:
    """Start the clips left, each shot at its clip size as the lead's ``storyboard_generate what "clip"`` does, but a
    full-size clip is made again at full size (``clipSize`` starts as draft): no writing is needed once the pictures
    are made, so the writer that stepped aside for the pictures stays out (B1525 fix C). The batch refits the lines
    first (D0257)."""
    from backend_service.routes.storyboard import start_batch

    project = store.load(project_id)
    check_lip_sync(app_request, project, store.folder(project_id))  # a vocal given since the start
    shots = sorted(project.shots, key=lambda s: s.order)
    from backend_service.storyboard.stages import clip_needs_picture

    # A shot that should start from its own picture and has none waits for it (B1525 fix D).
    wanted = [shots[n - 1] for n in _clips_left(film_state(project, store.folder(project_id)))
              if 0 < n <= len(shots) and not shots[n - 1].locked and not clip_needs_picture(project, shots[n - 1])]
    if not wanted:
        raise ValueError("No clip is left to make: every shot with a picture has its clip, or is locked.")
    small, full = _by_size(project, wanted)
    ids = [start_batch(app_request, project_id, None, "clip", shot_ids, False, draft).id
           for shot_ids, draft in ((small, True), (full, False)) if shot_ids]
    with _LOCK:
        _BATCHES_STARTED[project_id] = ids


def _batch_failed(project: Any) -> str | None:
    """Why the batches this run started did not make every picture or clip, once; None while they run or when they
    did."""
    with _LOCK:
        mine = _BATCHES_STARTED.get(project.id)
    records = [b for b in project.batches if mine and b.id in mine]
    if not records or any(b.state in ("queued", "running") for b in records):
        return None
    with _LOCK:
        _BATCHES_STARTED.pop(project.id, None)  # Carry on tries again
    stills = all(b.what == "still" for b in records)
    if any(b.state == "cancelled" for b in records):
        return "The pictures were stopped." if stills else "The clips were stopped."
    if any(b.state == "failed" for b in records):
        return ("Some pictures could not be made. Check them on the Pictures step." if stills
                else "Some clips could not be made. Check them on the Clips step.")
    return None


_MUSIC: dict[str, dict[str, Any]] = {}  # project id -> {"state": running | done | stopped | failed, "error"} (B1525 fix C)


def music_batch(project_id: str) -> str:
    """What the job queue knows the film's music by, so Stop finds it while it waits."""
    return f"rest-music-{project_id}"


def start_music(app_request: Any, store: Any, project_id: str) -> None:
    """Make the film's music the way the Timeline's Make music does (``score.make``: one take from the brief's words,
    put on the music lane), in a thread, and mark it the writer's pick. No writing first, so the writer that stepped
    aside for the lines and the ambience stays out (B1525 fix C)."""
    from backend_service.helpers.job_queue import HEAVY_JOBS
    from backend_service.progress import GenerationCancelled
    from backend_service.storyboard import score

    with _LOCK:
        _MUSIC[project_id] = {"state": "running", "error": None}

    def run() -> None:
        try:
            label = f"Score for {store.load(project_id).name}"[:60]
            with HEAVY_JOBS.slot("music", "ui", label, batch=music_batch(project_id)):  # ``score.make`` runs inside it
                project = score.make(app_request, project_id, 1, None, None, place=True)["project"]
            made = [a.id for a in project.audio if a.kind == "music" and a.status == "ok"]
            if made:
                mark(store, project_id, made)
            outcome: dict[str, Any] = {"state": "done", "error": None}
        except GenerationCancelled:  # Stop, while it waited: nothing was made and nothing failed
            outcome = {"state": "stopped", "error": None}
        except Exception as exc:  # noqa: BLE001 - said once by the next read
            detail = getattr(exc, "detail", None)
            if isinstance(detail, dict):
                detail = detail.get("message")
            outcome = {"state": "failed", "error": str(detail or exc) or "The music could not be made."}
        with _LOCK:
            _MUSIC[project_id] = outcome

    threading.Thread(target=run, name=f"rest-music-{project_id}", daemon=True).start()


def _music_running(project_id: str) -> bool:
    with _LOCK:
        return (_MUSIC.get(project_id) or {}).get("state") == "running"


def _music_failed(project_id: str) -> str | None:
    with _LOCK:
        job = _MUSIC.get(project_id)
        if job is None or job["state"] != "failed":
            return None
        _MUSIC.pop(project_id, None)  # Carry on tries again
    return job["error"]


FOLDER_GONE = "The film's folder cannot be found. Put it back where it was, then carry on."


def _step_render(project: Any, step: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The lead's call for the pictures or the clips of ``step`` (of ``plan``), for the price of the batch."""
    if step["id"] == "pictures":
        return "storyboard_generate", {"project_id": project.id, "what": "still", "shot_ids": step.get("shotIds")}
    full = step.get("fullIds")  # the larger of the two batches decides
    return "storyboard_generate", {"project_id": project.id, "what": "clip", "shot_ids": full or step.get("draftIds"),
                                   "draft": not full}


class RestAdapter:
    """``read`` returns the app's own next move (``act``), a stop before any nudge (``before_nudge``: done, or a step
    that failed), or the nudge for the lead. An ``act`` that renders names its render in ``extra["render"]``, a Studio
    tool and its arguments: what it costs decides whether the writer leaves the card first. ``busy`` holds the run while
    candidate pictures or a batch the owner started are being made."""

    name = ADAPTER

    def __init__(self, loader: Callable[[str], tuple[Any, Any]] | None = None,
                 jobs: Callable[[str], list[Any]] | None = None,
                 starter: Callable[[Any, Any, str], None] | None = None,
                 can_make: Callable[[], str | None] | None = None, store: Any = None,
                 can_write: Callable[[], bool] | None = None,
                 writer: Callable[[Any, Any, Any], list[dict[str, Any]]] | None = None,
                 can_speak: Callable[[], str | None] | None = None,
                 speaker: Callable[[Any, Any, str], Any] | None = None,
                 rewrite: Callable[..., dict[str, Any]] | None = None,
                 sound_check: Callable[[Any], tuple[Any, Any]] | None = None,
                 ambience_starter: Callable[[Any, Any, str], None] | None = None,
                 template_writer: Callable[..., dict[str, Any]] | None = None,
                 picture_starter: Callable[[Any, Any, str], None] | None = None,
                 clip_starter: Callable[[Any, Any, str], None] | None = None,
                 music_starter: Callable[[Any, Any, str], None] | None = None) -> None:
        self._loader = loader
        self._jobs = jobs or _project_jobs
        self._starter = starter or start_candidates
        self._can_make = can_make
        self._store = store
        self._can_write = can_write
        self._writer = writer or suggest_cast
        self._can_speak = can_speak
        self._speaker = speaker or start_lines


        self._rewrite = rewrite  # the writer's rework of one shot (B1488); None: ``planner.rework``
        self._sound_check = sound_check  # the sound model beds are made with (B1491); None: the real cached check
        self._ambience_starter = ambience_starter or start_ambience
        self._template_writer = template_writer  # the shots from a template (B1492); None: ``planner_template.propose``
        self._picture_starter = picture_starter or start_pictures  # the shot pictures once the shots are written
        self._clip_starter = clip_starter or start_clips  # the clips once the pictures are made (B1525 fix C)
        self._music_starter = music_starter or start_music  # the music after the lines and the ambience

    def store(self) -> Any:
        if self._store is None:
            from backend_service.storyboard.store import default_store

            self._store = default_store()
        return self._store

    def load(self, project_id: str) -> tuple[Any, Any]:
        if self._loader is not None:
            return self._loader(project_id)
        store = self.store()
        project = store.load(project_id)
        return project, film_state(project, store.folder(project.id))

    def renders_next(self, project_id: str | None, picks: bool = False) -> bool:
        """The run's next move is a render the app makes itself with no writing before it (B1525 run fix 11): a
        candidate picture for a style or a character that has words and none yet, the shot pictures once the shots are
        written (unless the shot list checks have the writer rewrite one first), the clips once the pictures are made,
        the spoken lines, the ambience or the music (B1525 fix C).
        While it is, the chat model that stepped aside for the last render stays out (``helpers.chat_room``) and the
        run goes on without waiting for it, so back-to-back renders cost one unload and one reload. Read with the
        writer counted as loaded, and without side effects (a failure is read by the next ``read``).
        ``picks``: a move of the app's own that only leads to the next one counts too (a picture made is picked, the cast
        goes into the shots), so a writer that is out for all renders in a row (``swap_run``) does not come back for it."""
        if not project_id:
            return False
        try:
            project, film = self.load(project_id)
        except Exception:  # noqa: BLE001 - an unreadable project renders nothing
            return False
        writer = lambda: True  # noqa: E731 - what the run does once the writer is back
        steps = plan(project, film, self._can_make, writer, self._can_speak, self._sound_check)
        current = steps["current"]
        if current in ("style", "cast"):
            if cast_to_write(project, writer):
                return False
            refs = (_unpicked_styles(project) if current == "style" else []) + _cast_left(project)
            return any(picks if r.candidates else _words(r) for r in refs)
        if current == "shots":
            return picks and _cast_to_tie(project)
        if current in ("pictures", "clips"):  # the app starts both itself and carries on with a paused batch (ST-4)
            from backend_service.storyboard.shot_checks import RISKY

            return bool(current == "clips" or film.batch_paused
                        or not any(n["code"] in RISKY for n in checks_to_fix(project, writer)))
        if current == "timeline":
            step = steps["steps"][-1]
            return bool((step.get("lines") and not step.get("speech")) or step.get("ambience")
                        or music_wanted(project, film, self._can_make))
        return False

    def finished(self, project_id: str | None) -> bool:
        """Every step is done or skipped: the controller stops the run at once (its read says ``complete_rest``)
        rather than wait for the chat model to come back. Read without side effects."""
        if not project_id:
            return False
        try:
            project, film = self.load(project_id)
        except Exception:  # noqa: BLE001 - an unreadable project: the read says what is wrong
            return False
        return plan(project, film, self._can_make, self._can_write, self._can_speak, self._sound_check)["current"] is None

    def halt(self, project_id: str) -> None:
        """The owner pressed Stop: the app's own work ends after the step being made (ST-4)."""
        rest_stop.halt(project_id)

    def busy(self, project_id: str | None) -> bool:
        if not project_id:
            return False
        if any(j.state in ("queued", "running") for j in self._jobs(project_id)):
            return True
        if _speaking(project_id):
            return True
        from backend_service.storyboard.ambience import running as ambience_running

        if ambience_running(project_id) or _music_running(project_id):
            return True
        try:
            project, _film = self.load(project_id)
        except Exception:  # noqa: BLE001 - an unreadable project is not busy; the read says what is wrong
            return False
        return any(b.state in ("queued", "running") for b in project.batches)

    def read(self, *, goal: str, project_id: str | None, outcome: Any = None, last_reply: str = "",
             jobs: list[Any] | None = None, since: float = 0.0, renders_ok: bool = False,
             pauses: list[list[float]] | None = None) -> View:
        from backend_service.storyboard.store import ProjectNotFound

        if not project_id:
            return View(before_nudge=(FAILED, "This run has no project."))
        try:
            project, film = self.load(project_id)
        except ProjectNotFound:
            return View(project_id=project_id, before_nudge=(FAILED, FOLDER_GONE))
        except Exception as exc:  # noqa: BLE001 - the project is broken: the run stops and says so
            return View(project_id=project_id, before_nudge=(FAILED, f"The project could not be read: {exc}"))
        store_ids = _marks(project, since, jobs or [], pauses)
        steps = plan(project, film, self._can_make, self._can_write, self._can_speak, self._sound_check)
        current = steps["current"]
        signature = {**film.snapshot(), "refs": [(r.id, len(r.candidates), r.picked) for r in project.references.all()],
                     "marks": len(project.flow.writerPicks)}
        base = {"signature": signature, "project_id": project.id, "extra": {"film": film, "rest": steps}}
        if store_ids:
            return View(**base, act=lambda _req: mark(self.store(), project.id, store_ids))
        if current is None:
            return View(**base, summary=self._summary(project, steps), complete=COMPLETE, before_nudge=(COMPLETE, None))
        if current in ("style", "cast"):
            own = self._reference_step(project, current)
            if own is not None:
                base["extra"]["render"] = own.pop("render", None)
                return View(**base, **own)
        if current == "shots" and _cast_to_tie(project):
            return View(**base, act=lambda _req: tie_cast(self.store(), project.id))
        if current == "shots":  # a film with no shots and a template: the app lays it out, the writer fills it (B1492)
            from backend_service.keep_going.shot_list import template_due, write_template

            template = template_due(project, self._can_write)
            if template is not None:
                return View(**base, act=lambda req: write_template(req, self.store(), project.id, template,
                                                                   self._template_writer))
        if current == "timeline":
            own = (self._lines_step(project, steps) or self._ambience_step(project, steps)
                   or self._music_step(project, film))
            if own is not None:
                base["extra"]["render"] = own.pop("render", None)
                return View(**base, **own)


        if current in ("pictures", "clips") and film.batch_paused:  # Carry on: only its steps left are made (ST-4)
            base["extra"]["render"] = ("storyboard_batch", {"action": "resume", "project_id": project.id,
                                                            "batch_id": film.batch_paused})
            return View(**base, act=lambda req: rest_stop.resume_paused(req, self.store(), project.id, film.batch_paused))
        gone = film.files_gone() if current in ("pictures", "clips") else None
        if gone:  # a picture the person chose or their own footage is not replaced by the run (ST-7)
            _batch_failed(project)  # the clips failed for this: not said again once the files are back
            return View(**base, before_nudge=(FAILED, gone))
        if current == "pictures" and checks_to_fix(project, self._can_write):
            return View(**base, act=lambda req: fix_checks(req, self.store(), project.id, self._can_write,
                                                           self._rewrite))
        if current in ("pictures", "clips"):  # shots too short for their lines grow before their clips are made
            from backend_service.storyboard.line_fit import lengths

            grow = lengths(project)
            if grow:
                return View(**base, act=lambda _req: fit_to_lines(self.store(), project.id, grow))
            error = _batch_failed(project)  # no writing needed: the app starts them (B1525 fix C)
            if error:
                return View(**base, before_nudge=(FAILED, error))
            start = self._picture_starter if current == "pictures" else self._clip_starter
            base["extra"]["render"] = _step_render(project, next(s for s in steps["steps"] if s["id"] == current))
            return View(**base, act=lambda req: start(req, self.store(), project.id))
        summary = self._summary(project, steps)
        if current == "shots" and project.shots and not _to_write(project, film) and (target := project.plan.filmSeconds):
            base["extra"]["lengthOff"] = (abs(film.seconds - target), f"{film.seconds:.0f} s instead of {round(target)} s", target)
        return View(**base, summary=summary, next_step=self._next_step(project, film, current, jobs or [], since))

    # -- style and cast ------------------------------------------------------------------------------------------

    def _reference_step(self, project: Any, step: str) -> dict[str, Any] | None:
        """The app's own move for the style or the cast, or None when the lead must write first."""
        pid = project.id
        if step == "cast" and cast_to_write(project, self._can_write):
            return {"act": lambda req: self._write_cast(req, pid)}
        refs = _unpicked_styles(project) if step == "style" else _cast_left(project)
        for ref in refs:
            error = _failed(pid, ref.id, self._jobs)
            if error:
                return {"before_nudge": (FAILED, error)}
            if any(j.refId == ref.id and j.state in ("queued", "running") for j in self._jobs(pid)):
                return {"summary": "Pictures are being made.", "wait": True}
            if ref.candidates:
                return {"act": lambda _req, rid=ref.id: pick_first(self.store(), pid, rid)}
            if _words(ref):
                return {"act": lambda req, rid=ref.id: self._starter(req, project, rid),
                        "render": ("generate_image", {"model": project.defaults.imageModel})}
        return None

    def _write_cast(self, app_request: Any, project_id: str) -> None:
        """Ask the writer for the cast once (D0244) and add it. A writer that finds no one leaves the cast skipped;
        a writer that cannot answer stops the run with its reason (Carry on asks again)."""
        store = self.store()
        project = store.load(project_id)
        characters = self._writer(app_request, project, store.folder(project_id))
        with _LOCK:
            _CAST_ASKED.add(project_id)
        add_cast(store, project_id, characters)

    # -- spoken lines (B1489) -------------------------------------------------------------------------------------

    def _lines_step(self, project: Any, steps: dict[str, Any]) -> dict[str, Any] | None:
        """The app speaks the lines left before the music: wait while they are spoken, stop once when that failed."""
        step = steps["steps"][-1]
        if not step.get("lines") or step.get("speech"):
            return None
        pid = project.id
        if _speaking(pid):
            return {"summary": "The spoken lines are being made.", "wait": True}
        error = _lines_failed(pid)
        if error:
            return {"before_nudge": (FAILED, error)}
        return {"act": lambda req: self._speaker(req, self.store(), pid), "render": ("speak", {})}

    # -- ambience beds (B1491) -----------------------------------------------------------------------------------

    def _ambience_step(self, project: Any, steps: dict[str, Any]) -> dict[str, Any] | None:
        """The app makes the ambience beds after the lines and before the music: wait while they are made, stop once
        when that failed."""
        if not steps["steps"][-1].get("ambience"):
            return None
        pid = project.id
        from backend_service.storyboard.ambience import running

        if running(pid):
            return {"summary": "The ambience is being made.", "wait": True}
        error = _ambience_failed(pid)
        if error:
            return {"before_nudge": (FAILED, error)}
        made = steps["steps"][-1].get("ambienceFrom") == "model"  # else cut from the clips' own sound: no model runs
        return {"act": lambda req: self._ambience_starter(req, self.store(), pid), "render": ("make_sound", {}) if made else None}

    # -- the music (B1525 fix C) --------------------------------------------------------------------------------

    def _music_step(self, project: Any, film: FilmState) -> dict[str, Any] | None:
        """After the lines and the ambience, the app makes the music itself, from the brief's words, as the
        Timeline's Make music does: wait while it is made, stop once when that failed."""
        if not music_wanted(project, film, self._can_make):
            return None
        pid = project.id
        if _music_running(pid):
            return {"summary": "The music is being made.", "wait": True}
        error = _music_failed(pid)
        if error:
            return {"before_nudge": (FAILED, error)}
        return {"act": lambda req: self._music_starter(req, self.store(), pid),
                "render": ("make_music", {"model": project.defaults.musicModel, "instrumental": True})}

    # -- the lead's part ---------------------------------------------------------------------------------------

    @staticmethod
    def _summary(project: Any, steps: dict[str, Any]) -> str:
        done = [s["id"] for s in steps["steps"] if s["state"] != "todo"]
        last = steps["steps"][-1]
        sound = [w for w, on in (("spoken lines", last.get("lines")), ("ambience", last.get("ambience"))) if on]
        names = {"timeline": " and ".join([*sound, "music"]) if sound else "music"}
        left = [names.get(s["id"], s["id"]) for s in steps["steps"] if s["state"] == "todo"]
        head = (f'Do the rest for the owner of "{project.name}" (id {project.id}, revision {project.revision}): the '
                "steps that are not done, in order, then stop. Never render or export the film: the owner checks it "
                "and exports it.")
        return (f"{head} Done or skipped: {', '.join(names.get(d, d) for d in done) or 'nothing yet'}. "
                f"Still to do: {', '.join(left) or 'nothing'}.")

    def _next_step(self, project: Any, film: FilmState, step: str, jobs: list[Any], since: float) -> str:
        pid = project.id
        if film.batch_paused:
            return (f"Resume the paused batch: storyboard_batch action resume, project_id {pid}, batch_id "
                    f"{film.batch_paused}, revision {project.revision}, then wait_for_job.")
        if step == "style":
            return (f'The film needs its look in words: storyboard_project add_ref with project_id {pid}, kind "style", '
                    'name "Style", and a description of one or two sentences from the brief (light, colour, lens, '
                    "texture). No images: the app makes the pictures from the words.")
        if step == "cast":
            ref = _cast_left(project)[0]
            return (f"Describe the character \"{ref.name or ref.id}\" in one or two sentences from the brief (face, "
                    f"age, hair, clothes): storyboard_project edit_ref with project_id {pid}, ref_id {ref.id} and "
                    "description. The app makes the picture from the words.")
        if step == "shots":
            return self._shots_step(project, film)
        if step == "clips":
            numbers = _clips_left(film)
            return (f'storyboard_generate with project_id {pid}, what "clip" (shots {_numbers(numbers)})'
                    f"{film._ids(numbers)}, then wait_for_job.")  # noqa: SLF001
        from backend_service.keep_going import assets as kg_assets

        made = [a for a in kg_assets.loose(kg_assets.made_files(jobs, since), film.hashes, {"music"})]
        if made:
            return (f'storyboard_audio add with project_id {pid}, kind "music", path "{made[0].path}" (the track this '
                    "run already made; do not make new music).")
        model = f", model {project.defaults.musicModel}" if project.defaults.musicModel else ""
        return (f"make_music once for the whole film (instrumental true unless the brief asks for singing, seconds "
                f"{min(600, round(film.seconds) + FILM_SPARE_SECONDS)}{model}), wait_for_job, then storyboard_audio add "
                f'kind "music" with the track\'s path (project_id {pid}).')

    @staticmethod
    def _shots_step(project: Any, film: FilmState) -> str:
        pid = project.id
        target = project.plan.filmSeconds
        cast = [r for r in project.references.characters if not r.is_empty()]
        names = (" Name the characters in the prompts and list their ids in fields.referenceImages: "
                 + ", ".join(f"{r.name or r.id} = {r.id}" for r in cast) + ".") if cast else ""
        if not project.shots:
            from backend_service.storyboard.planner import shots_asked

            asked = shots_asked(project.plan.brief)
            length = f" The shots add up to {round(target)} s, each 2 to 5 s (up to 8 s when someone speaks)." if target else ""
            length += f" The brief asks for {asked} shot{'s' if asked != 1 else ''}: write exactly {asked}." if asked else ""
            return (f"Write the film's shots from the brief: storyboard_shot add with project_id {pid}, one per shot, "
                    "fields {title, stillPrompt (what we see), motionPrompt (what moves, the camera, the sounds heard; "
                    f"never music), seconds}}.{length}{names}{_lines_hint(project)}")
        blank = _to_write(project, film)
        if blank:
            song = _song_slots(project, blank)
            if song:
                return song
            return (f"Write the picture for shot {_numbers(blank)}{film._ids(blank)}: storyboard_shot "  # noqa: SLF001
                    f"edit with project_id {pid}, the shot_id and fields {{stillPrompt, motionPrompt}}, in the story "
                    "of the brief.")
        left = [n for n, s in enumerate(sorted(project.shots, key=lambda s: s.order), start=1) if not _made(s)]
        only = f" Change only shot {_numbers(left)}: the others are made." if len(left) < len(project.shots) else ""
        more = " or storyboard_shot add for more of the story" if film.seconds < (target or 0) else ": shorten them, add none"
        return (f"The shots run {film.seconds:.0f} s and the film is {round(target or 0)} s: make them add up within "
                f"a second, with storyboard_shot edit fields.seconds (0.5 to 60 s, a clip is at most about 10 s)"
                f"{more} (project_id {pid}).{only}{_line_floors(project)}{names}")


SONG_SLOTS = 10  # shots of a film cut to its song asked for in one nudge, each with its song time and lyric (B1568)


def _song_slots(project: Any, numbers: list[int]) -> str | None:
    """For a film cut to its song: the first ``SONG_SLOTS`` shots to write, each with its time in the song and the
    words sung under it (``song_words``), so the pictures follow the lyrics in time. None without a song."""
    from backend_service.storyboard.song_words import for_shots

    places = for_shots(project)
    shots = sorted(project.shots, key=lambda s: s.order)
    asked = [n for n in sorted(set(numbers)) if 0 < n <= len(shots) and shots[n - 1].id in places][:SONG_SLOTS]
    if not asked:
        return None
    rows = "; ".join(f"shot {n} (shot_id {shots[n - 1].id}): {places[shots[n - 1].id]}" for n in asked)
    left = len(set(numbers)) - len(asked)
    more = f" The other {left} come next." if left > 0 else ""
    return (f"Write the picture for these {len(asked)} shots: storyboard_shot edit with project_id {project.id}, the "
            "shot_id and fields {stillPrompt, motionPrompt}. The film is cut to its song: picture what the words sung "
            "under each shot are about, in the story of the brief, so the pictures follow the lyrics in time; never "
            f"repeat an earlier shot's picture. {rows}.{more}")


def _line_floors(project: Any) -> str:
    """The shortest each shot with lines may be (``line_fit``): the app lengthens a shorter one back before its
    picture, so a cut there undoes itself and the same ask comes back (check 17 Dec: shot 6 cut to 4 s, back to 5 s)."""
    import math

    from backend_service.storyboard.line_fit import STEP, _open, needed, song_driven
    from backend_service.storyboard.shot_checks import MAX_SPEECH_SHOT_SECONDS

    if song_driven(project):  # B1581: nothing is lengthened for its lines in a film cut to its song
        return ""
    floors = []
    for number, shot in enumerate(sorted(project.shots, key=lambda s: s.order), start=1):
        want = needed(project, shot)
        if want and _open(shot):
            floors.append(f"shot {number} at least {min(MAX_SPEECH_SHOT_SECONDS, math.ceil(want / STEP) * STEP):g} s")
    if not floors:
        return ""
    return (" Shots with lines need the time their words take, and the app lengthens a shorter one back: "
            f"{', '.join(floors)}. Change the other shots.")


def _lines_hint(project: Any) -> str:
    """When the brief asks for speech (B1489): where the words go, so the app speaks them in each speaker's voice."""
    from backend_service.keep_going.project_state import wants_voice

    if project.song is not None or not wants_voice(project.plan.brief):  # B1581: the song sings the words
        return ""
    return (" Words said aloud go in lines [{speaker, text}] (speaker: a cast name, empty for the narrator), one "
            "or two short lines a shot, never in the motionPrompt. Put the speaker in the shot's characters: the clip "
            "then says the line itself.")


def is_rest(run: Any) -> bool:
    return getattr(run, "adapter", None) == ADAPTER
