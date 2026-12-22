"""Shot variations: more pictures of a shot, or more clips from one picture, to pick from.

A variation is an ordinary take with a new seed. It is never made the take the film uses (the owner picks with
``pick_take``); the one exception is a shot with no take in use, which gets the first variation so it is not left
empty. One request is one batch of ``what`` ``more-stills`` or ``more-clips``, with ``count`` (1, 2 or 4) steps per
shot, so a batch holds several steps for the same shot and kind: each result carries its ``variation`` number, the
take whose picture a clip starts from (``fromTake``, fixed when the batch starts, so a later pick does not move it)
and the size it is made at (``draft``). A variation batch never touches a shot's status: its live state is read from
the batch record.

Size rule: a variation is made at the size of what it varies unless the request says ``draft`` true or false. It
reads the size the take recorded (``clipWidth``, ``stillWidth``), not only ``renderPass``, because a clip made at the
draft size on a full still is marked final. A new take is ``draft`` when either half was made at the draft size.

Also here, to keep ``batch`` and ``ops`` near their size caps: the 50 take limit checked before a batch starts
(every kind of batch), the estimate for a variation batch, and the ``remove_takes`` op (Discard).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from backend_service.storyboard import deps
from backend_service.storyboard.models import MAX_TAKES, BatchResult, Id, Project, Shot, Take, new_id
from backend_service.storyboard.store import StoreError

if TYPE_CHECKING:
    from backend_service.storyboard.batch import Batch

VARIATIONS = ("more-stills", "more-clips")
COUNTS = (1, 2, 4)
BAD_COUNT = "Ask for 1, 2 or 4 variations."
NOT_A_VARIATION = "count and takeId go with more-stills or more-clips only."
TAKE_NEEDS_CLIPS = "takeId goes with more-clips: it names the take whose picture the clips start from."
TAKE_NEEDS_ONE_SHOT = "takeId names a take of one shot. Give that shot alone in shotIds."
NOTHING = {
    "more-stills": "No shot here can get more pictures: each one is locked, an upload, or does not make its own picture.",
    "more-clips": "No shot here can get more clips: each one is locked, an upload, or has no picture yet.",
}
SOURCE_GONE = "The picture these clips start from was discarded."


def _refused(message: str) -> Exception:
    from backend_service.storyboard.batch import BatchRefused

    return BatchRefused(message)


def check_request(what: str, count: Any, take_id: str | None, shot_ids: list[str] | None) -> int:
    """The count a batch uses (1 for a batch that is not a variation); a request that makes no sense is refused."""
    if what not in VARIATIONS:
        if count not in (None, 1) or take_id:
            raise _refused(NOT_A_VARIATION)
        return 1
    count = 1 if count is None else count
    if isinstance(count, bool) or count not in COUNTS:
        raise _refused(BAD_COUNT)
    if take_id is not None:
        if what != "more-clips":
            raise _refused(TAKE_NEEDS_CLIPS)
        if shot_ids is None or len(set(shot_ids)) != 1:
            raise _refused(TAKE_NEEDS_ONE_SHOT)
    return int(count)


def number(project: Project, shot: Shot) -> int:
    """The shot's place in the film, counted from 1 (what people call "shot 3")."""
    ordered = sorted(project.shots, key=lambda s: s.order)
    return next((n for n, s in enumerate(ordered, start=1) if s.id == shot.id), 0)


def limit_text(project: Project, shot: Shot) -> str:
    takes = len(shot.takes)
    return f"Shot {number(project, shot)} has {takes} take{'' if takes == 1 else 's'}. A shot holds {MAX_TAKES}. Discard some first."


def _why_not(shot: Shot, what: str, take_id: str | None = None) -> str | None:
    """Why this shot cannot get that kind of variation, with ``{n}`` for its number; None when it can."""
    if shot.startFrom == "upload":
        return "Shot {n} is an upload. Import another clip for it instead."
    if what == "more-stills":
        if shot.startFrom != "generate":
            return "Shot {n} does not start from a picture it makes, so there is no picture to make again."
        return None
    if shot.startFrom == "generate":
        take = shot.take(take_id) if take_id else shot.active()
        if take is None or not take.still:
            if take_id:
                return "That take of shot {n} has no picture. Pick a take that has one."
            return "Shot {n} has no picture yet. Make its picture first, then ask for more clips."
        if shot.status == "missing" and take is shot.active() and shot._picture_gone:  # noqa: SLF001
            return "Shot {n}'s picture file is missing. Make its picture again first."
    return None


def can_vary(shot: Shot, what: str) -> bool:
    return _why_not(shot, what) is None


def still_varies(project: Project, shot: Shot, what: str, from_take: str | None) -> str | None:
    """Why a waiting step of a paused run can no longer be made (B1506): the same rule a new run is planned by, read
    again at resume, with the picture the step starts from. None when it still can."""
    return skip_reason(project, shot, what, from_take if from_take and shot.take(from_take) is not None else None)


def skip_reason(project: Project, shot: Shot, what: str, take_id: str | None = None) -> str | None:
    why = _why_not(shot, what, take_id)
    return why.format(n=number(project, shot)) if why else None


def plan(project: Project, shots: list[Shot], what: str, count: int, take_id: str | None,
         refusal: str | None = None) -> list[tuple[str, str, str | None]]:
    """(shot id, kind, skip reason): ``count`` steps for each shot that can get the variation, shot by shot, and one
    skipped step for each that cannot. ``refusal`` is why the video model cannot start a clip from a picture."""
    kind = "still" if what == "more-stills" else "clip"
    if take_id is not None and shots and shots[0].take(take_id) is None:
        takes = ", ".join(t.id for t in shots[0].takes)
        raise _refused(f"Shot {number(project, shots[0])} has no take '{take_id}'."
                       + (f" Its takes: {takes}." if takes else " It has no takes."))
    steps: list[tuple[str, str, str | None]] = []
    for shot in shots:
        reason = skip_reason(project, shot, what, take_id)
        if reason is None and kind == "clip" and shot.startFrom in ("generate", "previous-shot"):
            reason = refusal
        steps += [(shot.id, kind, reason)] if reason else [(shot.id, kind, None)] * count
    return steps


def nothing(what: str, steps: list[tuple[str, str, str | None]]) -> str:
    """The refusal when no step can run: the one shot's own reason, else the general sentence."""
    reasons = list(dict.fromkeys(reason for _, _, reason in steps if reason))
    return reasons[0] if len(steps) == 1 and reasons else NOTHING[what]


def room(project: Project, steps: list[tuple[str, str, str | None]], variation: bool) -> list[tuple[str, str, str | None]]:
    """The 50 take limit, checked before anything is made (a 51st take used to fail after its render).

    A variation request that would pass the limit is refused whole. In the other batches a full shot's steps are
    skipped with the sentence, and the batch is refused when that leaves nothing to make."""
    new: dict[str, int] = {}
    for shot_id, kind, reason in steps:
        if reason is None:
            new[shot_id] = new.get(shot_id, 0) + 1 if variation else 1
    full: dict[str, str] = {}
    for shot_id, count in new.items():
        shot = project.shot(shot_id)
        if shot is None:
            continue
        if not variation:
            active = shot.active()
            has_still_step = any(s == shot_id and k == "still" and r is None for s, k, r in steps)
            if not has_still_step and active is not None and active.still and not active.clip:
                continue  # the clip completes the take that holds the still: no new take
        if len(shot.takes) + count > MAX_TAKES:
            full[shot_id] = limit_text(project, shot)
    if not full:
        return steps
    if variation:
        raise _refused(next(iter(full.values())))
    out = [(s, k, full[s] if r is None and s in full else r) for s, k, r in steps]
    if not any(r is None for _, _, r in out):
        raise _refused(next(iter(full.values())))
    return out


# ---- the size rule ----
def half_is_draft(project: Project, take: Take, kind: str, sizes: dict[str, tuple[int, int]] | None) -> bool | None:
    """Whether that half of the take was made at the draft size, from the size it recorded; None when it recorded
    none or drafts are not smaller here."""
    from backend_service.storyboard.quality import _half

    draft = (sizes or {}).get(kind)
    full = project.defaults.width * project.defaults.height
    size = _half(take.settings or {}, kind, last=kind == "clip" or not take.clip)
    if draft is None or size is None or draft[0] * draft[1] >= full:
        return None
    return size["width"] * size["height"] <= (draft[0] * draft[1] + full) / 2


def _made_draft(project: Project, shot: Shot, take: Take, kind: str, sizes: dict[str, tuple[int, int]] | None) -> bool:
    """That half was a draft of the film as it was then: a clip made at the full size of a smaller film was none."""
    from backend_service.storyboard.quality import draft_sizes, film_then

    film = film_then(project, shot, take, kind)
    known = half_is_draft(film, take, kind, sizes if film is project or not sizes else draft_sizes(film))
    return take.renderPass == "draft" if known is None else known


def rule_draft(project: Project, shot: Shot, what: str, source: Take | None,
               sizes: dict[str, tuple[int, int]] | None) -> bool:
    """The size a variation is made at when the request does not say: the size of what it varies. More clips: the
    size of the source take's clip, else of its still. More pictures: the size of the still in use. No take: draft."""
    take = shot.active() if what == "more-stills" or source is None else source
    if take is None:
        return True
    for kind in (("still",) if what == "more-stills" else ("clip", "still")):
        if getattr(take, kind):
            return _made_draft(project, shot, take, kind, sizes)
    return take.renderPass == "draft"


# ---- the batch side ----
def prepare(batch: "Batch", project: Project, results: list[BatchResult]) -> None:
    """Number each step of a new variation batch, and fix the take its clips start from and the size it is made at."""
    seen: dict[str, int] = {}
    for result in results:
        shot = project.shot(result.shotId)
        if result.state == "skipped" or shot is None:
            continue
        seen[shot.id] = result.variation = seen.get(shot.id, 0) + 1
        source = (shot.take(batch.take_id) if batch.take_id else shot.active()) if result.kind == "clip" else None
        if source is not None and source.still and shot.startFrom == "generate":
            result.fromTake = source.id
        result.draft = batch.draft if batch.draft is not None else rule_draft(project, shot, batch.what, source, batch.draft_sizes)
    adopt(batch, results)


def adopt(batch: "Batch", results: list[BatchResult]) -> None:
    """Give a batch (new or resumed) what its waiting steps recorded: each shot's source take and size."""
    for result in results:
        if result.state == "queued" and result.variation is not None:
            batch._sources[result.shotId] = result.fromTake
            batch._shot_pass[result.shotId] = "draft" if result.draft else "final"


def result_for(record: Any, shot_id: str, kind: str) -> BatchResult | None:
    """The step of this shot and kind a variation batch is on: the running one, else the next one waiting."""
    mine = [r for r in record.results if r.shotId == shot_id and r.kind == kind]
    return next((r for r in mine if r.state == "running"), None) or next((r for r in mine if r.state == "queued"), None)


def numbering(record: Any, result: BatchResult | None) -> tuple[int, int] | None:
    """(this variation, how many the shot gets in this batch), for the job queue's label."""
    if record is None or result is None or result.variation is None:
        return None
    total = max((r.variation or 0) for r in record.results if r.shotId == result.shotId and r.kind == result.kind)
    return result.variation, total


def start_take(batch: "Batch", shot: Shot) -> Take | None:
    """The take whose picture a variation clip starts from; refused when it was discarded since the batch started."""
    source = batch._sources.get(shot.id)
    if source is None:
        return shot.active()
    take = shot.take(source)
    if take is None:
        raise StoreError(SOURCE_GONE)
    return take


def store_output(batch: "Batch", p: Project, folder: Path, shot_id: str, kind: str, path: Path, info: dict[str, Any]) -> None:
    """Store one variation as a new take. The take in use and the shot's status stay as they are."""
    from backend_service.storyboard.batch import _STILL_KEYS, put_media

    shot = p.shot(shot_id)
    if shot is None:
        return
    if len(shot.takes) >= MAX_TAKES:
        raise StoreError(limit_text(p, shot))
    result = batch._result(p, shot_id, kind)
    take = Take(id=new_id("t"), createdAt=time.time(), origin="batch", renderPass=batch._pass(shot_id))  # type: ignore[arg-type]
    source = shot.take(result.fromTake) if result is not None and result.fromTake else None
    if kind == "clip" and result is not None and result.fromTake and (source is None or not source.still):
        raise StoreError(SOURCE_GONE)
    if kind == "clip" and source is not None:
        take.still = source.still
        take.hashes = {"still": source.hashes["still"]} if "still" in source.hashes else {}
        take.settings = {k: v for k, v in source.settings.items() if k in _STILL_KEYS}
        if _made_draft(p, shot, source, "still", batch.draft_sizes):
            take.renderPass = "draft"  # either half at the draft size makes the take a draft
    put_media(folder, shot, take, kind, path, info)
    if kind == "still":
        deps.note_still(p, shot, take)
    shot.takes.append(take)
    deps.stamp(p, shot, take)  # as if it were picked: its own style and lines (B1512)
    if result is not None:
        result.state, result.takeId = "done", take.id
    if shot.activeTake is None:  # the one exception: a shot with no take in use is not left empty
        shot.activeTake = take.id
        if shot.status in ("idle", "failed"):  # a make that failed left no take; this one is now the shot's
            shot.status = "done"


def resume_steps(batch: "Batch", project: Project, record: Any) -> None:
    """Before a paused variation batch resumes: a waiting clip whose source take was discarded is cancelled with a
    note, a step whose shot can no longer get that variation (``still_varies``) is skipped with the reason, and the
    batch is refused when the steps left would pass the take limit."""
    from backend_service.storyboard.store import CANNOT_RESUME_NOTE

    left: dict[str, int] = {}
    for result in record.results:
        shot = project.shot(result.shotId)
        if result.state != "queued" or shot is None:
            continue
        if result.fromTake and shot.take(result.fromTake) is None:
            result.state, result.error = "cancelled", CANNOT_RESUME_NOTE
            continue
        why = still_varies(project, shot, batch.what, result.fromTake)
        if why is not None:  # B1506: the shot changed while paused (now an upload, or starts from another shot)
            result.state, result.error = "skipped", why
            continue
        left[shot.id] = left.get(shot.id, 0) + 1
    for shot_id, count in left.items():
        shot = project.shot(shot_id)
        if shot is not None and len(shot.takes) + count > MAX_TAKES:
            raise _refused(limit_text(project, shot))
    adopt(batch, record.results)


# ---- the estimate ----
def steps(project: Project, shots: list[Shot], what: str, count: int, take_id: str | None) -> list[tuple[Shot, str]]:
    """(shot, kind) for ``estimate.plan_steps``: ``count`` steps for every shot the variation works on."""
    return [(project.shot(shot_id), kind) for shot_id, kind, reason in plan(project, shots, what, count, take_id)  # type: ignore[misc]
            if reason is None]


def refusal(project: Project, what: str, shot_ids: list[str] | None, count: int, take_id: str | None) -> str | None:
    """The sentence a batch with this request would be refused with before it starts, or None (locks aside)."""
    wanted = None if shot_ids is None else set(shot_ids)
    shots = [s for s in project.shots if (s.id in wanted if wanted is not None else can_vary(s, what) and not s.locked)]
    try:
        planned = plan(project, shots, what, count, take_id)
        if not any(reason is None for _, _, reason in planned):
            return nothing(what, planned)
        room(project, planned, True)
    except StoreError as exc:
        return str(exc)
    return None


def estimate(project: Project, folder: Path, *, what: str, shot_ids: list[str] | None, count: int | None,
             take_id: str | None, draft: bool | None, image: dict[str, Any] | None, draft_image: dict[str, Any] | None,
             video: dict[str, Any] | None, sizes: dict[str, tuple[int, int]], why_image: str | None = None,
             why_video: str | None = None, hardware: Any = None) -> dict[str, Any]:
    """Time, memory and disk for a variation batch: the ordinary estimate with every step repeated ``count`` times,
    each shot priced at the size the batch would make it at. Adds ``count``, ``draft`` (None when the shots differ),
    the ``width`` and ``height`` it is priced at, and ``refusal``: why a batch would not start, when it would not."""
    from backend_service.storyboard import estimate as base

    count = check_request(what, count, take_id, shot_ids)
    kind = "still" if what == "more-stills" else "clip"
    planned = base.plan_steps(project, what, shot_ids, count, take_id)
    groups: dict[bool, list[str]] = {}
    for shot in {shot.id: shot for shot, _ in planned}.values():
        source = (shot.take(take_id) if take_id else shot.active()) if kind == "clip" else None
        is_draft = draft if draft is not None else rule_draft(project, shot, what, source, sizes)
        groups.setdefault(bool(is_draft), []).append(shot.id)
    why = why_image if kind == "still" else why_video
    # Measured takes count by the size each half recorded (a draft-size clip on a take marked final prices drafts).
    parts = [base.estimate(project, folder, what=what, shot_ids=ids, count=count, take_id=take_id,
                           image_variant=draft_image if is_draft else image, video_variant=video, missing=[],
                           hardware=hardware, render_pass="draft" if is_draft else "final", sizes=sizes if is_draft else None,
                           by_size=sizes)
             for is_draft, ids in groups.items()]
    if not parts:
        parts = [base.estimate(project, folder, what=what, shot_ids=shot_ids, count=count, take_id=take_id,
                               image_variant=image, video_variant=video, missing=[], hardware=hardware)]
    out = merge(parts)
    out["missing"] = [why] if planned and why else []
    out["count"] = count
    out["draft"] = next(iter(groups)) if len(groups) == 1 else (draft if not groups else None)
    size = None if out["draft"] is None else (sizes.get(kind) if out["draft"] else None) or (project.defaults.width, project.defaults.height)
    out["width"], out["height"] = size if size else (None, None)
    out["refusal"] = refusal(project, what, shot_ids, count, take_id)
    return out


def merge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimates of different shots or sizes as one: counts, time and disk add up (time and disk are unknown when
    one part's is), the larger peak, and ``measured`` only when every part was."""
    out = dict(parts[0])
    for part in parts[1:]:
        for key in ("shots", "stills", "clips"):
            out[key] += part[key]
        for key in ("seconds", "diskMb", "stillSeconds", "clipSeconds"):
            both = out[key] is not None and part[key] is not None
            out[key] = round(out[key] + part[key], 2) if both else (None if key in ("seconds", "diskMb") else out[key] or part[key])
        peaks = [p for p in (out["peakGb"], part["peakGb"]) if p is not None]
        out["peakGb"] = max(peaks) if peaks else None
        out["basis"] = "measured" if out["basis"] == part["basis"] == "measured" else "estimated"
    return out


def times(part: dict[str, Any], n: int) -> dict[str, Any]:
    """One shot's estimate for one variation, made ``n`` times: the steps, the time and the disk grow ``n`` times."""
    out = dict(part)
    for key in ("stills", "clips"):
        out[key] = part[key] * n
    for key in ("seconds", "diskMb", "stillSeconds", "clipSeconds"):
        if part[key] is not None:
            out[key] = round(part[key] * n, 2)
    return out


# ---- Discard ----
class RemoveTakes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shotId: Id
    takeIds: list[Id] = Field(min_length=1, max_length=MAX_TAKES)


def remove_takes(p: Project, folder: Path, a: RemoveTakes) -> None:
    """Take some takes out of a shot (Discard). The take the film uses is refused. The files stay in the project
    folder, so Undo brings the takes back whole; once no Undo can, the store frees them (``take_files``, B1510)."""
    from backend_service.storyboard.ops import OpError

    shot = p.shot(a.shotId)
    if shot is None:
        raise OpError(f"Unknown shot '{a.shotId}'.")
    unknown = [i for i in a.takeIds if shot.take(i) is None]
    if unknown:
        raise OpError(f"Shot {number(p, shot)} has no take '{unknown[0]}'.")
    if shot.activeTake in a.takeIds:
        raise OpError("The film uses that take. Pick another take first, then discard this one.")
    gone = set(a.takeIds)
    shot.takes = [t for t in shot.takes if t.id not in gone]


VARIATION_OPS = {"remove_takes": (RemoveTakes, remove_takes, True)}


def replay_discard(data: dict[str, Any], entry: dict[str, Any], undo: bool, project: Project | None = None) -> None:
    """Undo or Redo of ``remove_takes``, after the store's own replay. That replay never drops a take (a batch may
    have added some since) and puts a take it brings back last. So a Redo takes the same takes out again, bar the
    one now in use, and an Undo puts the takes back in the order they had. An Undo that would pass the take limit of
    a shot that filled up since is refused with that shot's own sentence (B1512); ``project`` is the project now."""
    shots = ((entry.get("before") or {}).get("shots") or {}).get("items") or {}
    after = ((entry.get("after") or {}).get("shots") or {}).get("items") or {}
    for shot in data.get("shots", []):
        was, now = shots.get(shot["id"]), after.get(shot["id"])
        if not isinstance(was, dict) or not isinstance(now, dict):
            continue
        before = [t["id"] for t in was.get("takes", [])]
        if undo:
            place = {take_id: index for index, take_id in enumerate(before)}
            shot["takes"] = sorted(shot.get("takes", []), key=lambda t: place.get(t["id"], len(before)))
            now_shot = project.shot(shot["id"]) if project is not None else None
            if now_shot is not None and len(shot["takes"]) > MAX_TAKES:
                raise StoreError(limit_text(project, now_shot))  # type: ignore[arg-type]
            continue
        gone = set(before) - {t["id"] for t in now.get("takes", [])} - {shot.get("activeTake")}
        shot["takes"] = [t for t in shot.get("takes", []) if t["id"] not in gone]
