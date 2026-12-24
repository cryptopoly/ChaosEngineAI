"""The project store: one folder per project, one writer at a time, every change revisioned and undoable.

Projects live in ``<app data>/storyboards/<project-id>/`` next to settings.json. A mutation takes the
project's process-wide lock, checks ``expected_revision`` (a stale caller gets ``RevisionConflict`` with
the current project), applies the change, bumps ``revision``, writes ``project.json`` atomically (temp
file in the same folder, then ``os.replace``) and appends one small diff file to ``history/``. Undo and
redo replay those diffs for the reversible ops, field by field: work done since by non-undoable ops
(batch picks and takes, relinked files) is kept, and a shot an undo removes keeps its takes for redo. On the first load in a
process start and on every load, work left ``queued`` / ``running`` with no live batch in this process
(a crash, a power cut) is reset by ``reconcile``: the shot goes to ``done`` if it has a take, else ``idle``;
its batch becomes ``paused`` with its unfinished steps queued for a resume (S-M1), or ``interrupted`` when none
of them can resume (their results are then ``cancelled``). On every load, a shot or audio
clip whose file is gone shows ``missing``.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import tempfile
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from backend_service.storyboard import deps, editor_colour
from backend_service.storyboard.media import MediaError, inside, read_file, replace_file
from backend_service.storyboard.models import PROJECT_ID_RE, SCHEMA_VERSION, Defaults, Project, dump, new_project_id
from backend_service.voice_clone_safety import check_film_voices

PROJECT_FILE = "project.json"
MAX_PROJECT_BYTES = 16 * 1024 * 1024
HISTORY_KEEP = 500
_TOP_KEYS = ("name", "defaults", "references", "export", "plan", "brand", "song", "board")
_LIST_KEYS = ("shots", "audio", "captions")

# schemaVersion n -> function turning an n dict into an n+1 dict. Add one entry per format change.
MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {
    # 1 -> 2: captions and the export switches for captions and stems (all default off / empty).
    1: lambda data: {**data, "captions": data.get("captions", [])},
    # 2 -> 3: a reference holds a list of pictures; its one ``image`` / ``hash`` becomes a list of one.
    2: lambda data: _refs_to_lists(data),
    # 3 -> 4: the step flow. Candidates, ``picked``, ``prompt``, the new model defaults and ``flow`` start empty (their
    # defaults); each shot's ``clipSize`` is read from what it already is (``_clip_sizes``).
    3: lambda data: _clip_sizes(data),
}


def _clip_sizes(data: dict[str, Any]) -> dict[str, Any]:
    """A shot chosen for the final pass (``kept``) or whose clip in use is a full take is "full"; the rest "draft"."""
    shots = data.get("shots")
    if not isinstance(shots, list):
        return data
    out = []
    for shot in shots:
        if isinstance(shot, dict) and "clipSize" not in shot:
            takes = shot.get("takes") if isinstance(shot.get("takes"), list) else []
            active = next((t for t in takes if isinstance(t, dict) and t.get("id") == shot.get("activeTake")), None)
            full = bool(shot.get("kept")) or (active is not None and bool(active.get("clip"))
                                             and active.get("renderPass", "final") == "final")
            shot = {**shot, "clipSize": "full" if full else "draft"}
        out.append(shot)
    return {**data, "shots": out}


def _ref_to_list(ref: Any) -> Any:
    if not isinstance(ref, dict) or "images" in ref:
        return ref
    out = {k: v for k, v in ref.items() if k not in ("image", "hash")}
    out["images"] = [{"path": ref["image"], "hash": ref.get("hash")}] if ref.get("image") else []
    return out


def _refs_to_lists(data: dict[str, Any]) -> dict[str, Any]:
    refs = data.get("references")
    if not isinstance(refs, dict):
        return data
    fixed = {key: [_ref_to_list(r) for r in value] if isinstance(value, list) else value for key, value in refs.items()}
    return {**data, "references": fixed}


def to_format_3(data: dict[str, Any]) -> dict[str, Any] | None:
    """The format 3 form of a dumped format 4 project, or None when it holds something format 3 cannot: a candidate,
    a candidate's words or pick, a music, sound or writer model, a step or a skip in ``flow``, a shot list template
    other than Automatic, or a clip size other than the one the 3 to 4 migration would read back (``_clip_sizes``). So a bundle stays readable by an older app
    whenever nothing of the step flow was used."""
    defaults = data.get("defaults") or {}
    if any(defaults.get(k) is not None for k in ("musicModel", "soundModel", "chatModel")):
        return None
    flow = {k: v for k, v in (data.get("flow") or {}).items() if v != []}  # empty writerPicks / checksKept
    if flow not in ({}, {"step": None, "styleSkipped": False, "castSkipped": False}):
        return None
    refs = data.get("references") or {}
    for group in refs.values():
        for ref in group or []:
            if ref.get("prompt") or ref.get("candidates") or ref.get("picked"):
                return None
    shots = data.get("shots") or []
    derived = _clip_sizes({"shots": [{k: v for k, v in shot.items() if k != "clipSize"} for shot in shots]})["shots"]
    if any(shot.get("clipSize", "draft") != again["clipSize"] for shot, again in zip(shots, derived)):
        return None
    plan = data.get("plan") or {}
    if plan.get("template", "auto") != "auto":  # a shot list template (B1492) is not in format 3
        return None
    out = {k: v for k, v in data.items() if k != "flow"}
    out["plan"] = {k: v for k, v in plan.items() if k != "template"}
    out["defaults"] = {k: v for k, v in defaults.items() if k not in ("musicModel", "soundModel", "chatModel")}
    out["references"] = {key: [{k: v for k, v in ref.items() if k not in ("prompt", "candidates", "picked")}
                               for ref in group or []] for key, group in refs.items()}
    out["shots"] = [{k: v for k, v in shot.items() if k != "clipSize"} for shot in shots]
    out["schemaVersion"] = 3
    return out


def refs_to_single(data: dict[str, Any]) -> dict[str, Any] | None:
    """The format 2 form of a dumped format 3 project, or None when a reference has more than one picture."""
    refs = data.get("references") or {}
    fixed: dict[str, Any] = {}
    for key, value in refs.items():
        out = []
        for ref in value:
            images = ref.get("images") or []
            if len(images) > 1:
                return None
            single = {k: v for k, v in ref.items() if k != "images"}
            single["image"] = images[0]["path"] if images else None
            single["hash"] = images[0].get("hash") if images else None
            out.append(single)
        fixed[key] = out
    return {**data, "references": fixed, "schemaVersion": 2}

_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()
LISTED_AFTER_S = 3.0  # a file saved less than this ago can be saved again at the same time, where a disk keeps whole seconds
# The rows of the last project list per storyboards folder: {project id: (the file's stamp, its row)}.
_LISTED: dict[str, dict[str, tuple[tuple[int, ...], dict[str, Any]]]] = {}
LIVE_BATCHES: set[str] = set()  # batch ids running in this process (batch.py adds and removes)


INTERRUPTED_NOTE = "Stopped before this step finished (the app closed or the computer lost power)."
CANNOT_RESUME_NOTE = "Cannot resume this step: its shot or the still it needs is gone."


def _can_resume(project: Project, batch: Any, result: Any, folder: Path | None) -> bool:
    """A step a resume can run again from scratch: its shot is there and, for a clip after a still this batch made,
    that take and its still file are still there (a still or clip is only stored when its step ends)."""
    shot = project.shot(result.shotId)
    if shot is None:
        return False
    if result.kind != "clip":
        return True
    made = next((r for r in batch.results if r.shotId == result.shotId and r.kind == "still" and r.state == "done"), None)
    if made is None or made.takeId is None:
        return True
    take = shot.take(made.takeId)
    if take is None:
        return False
    if take.still and folder is not None:
        try:
            inside(folder, take.still)
        except MediaError:
            return False
    return True


def reconcile(project: Project, dry_run: bool = False, folder: Path | None = None) -> bool:
    """Make work a dead process left ``queued`` or ``running`` honest; True when something was (or, in a dry run,
    would be) changed.

    A batch in ``LIVE_BATCHES`` runs in this process: it and its shots are never touched. A batch record that says
    ``queued`` or ``running`` becomes ``paused`` (``pauseReason`` "restart") with its running step queued again, so
    a resume continues it (S-M1); a step that cannot resume is ``cancelled`` with a note (S3), and a batch left with no
    queued step is ``interrupted``. Unfinished results of a finished batch are ``cancelled``. A shot left queued or
    running goes to ``done`` if it has a take and ``idle`` if not (the rule a finished batch uses)."""
    live = {b.id for b in project.batches if b.id in LIVE_BATCHES}
    held = {r.shotId for b in project.batches if b.id in live for r in b.results}
    changed = False
    now = time.time()
    for shot in project.shots:
        if shot.status in ("queued", "running") and shot.id not in held:
            changed = True
            if not dry_run:
                shot.status = "done" if shot.active() else "idle"
    for batch in project.batches:
        if batch.id in live:
            continue
        stale = [r for r in batch.results if r.state in ("queued", "running")]
        was_running = batch.state in ("queued", "running")
        if batch.state == "paused":
            stale = [r for r in stale if r.state == "running" or not _can_resume(project, batch, r, folder)]
        if not (was_running or stale):
            continue
        changed = True
        if dry_run:
            continue
        resumable = was_running or batch.state == "paused"
        for result in stale:
            if resumable and _can_resume(project, batch, result, folder):
                result.state, result.error = "queued", None
            else:
                result.state = "cancelled"
                result.error = CANNOT_RESUME_NOTE if resumable else INTERRUPTED_NOTE
        if was_running:
            if any(r.state == "queued" for r in batch.results):
                batch.state, batch.pausedAt, batch.pauseReason = "paused", now, "restart"
            else:
                batch.state = "interrupted"
                batch.finishedAt = batch.finishedAt or now
    return changed


class StoreError(ValueError):
    """A readable refusal (bad id, invalid or hostile project.json, newer schema)."""


class ProjectNotFound(StoreError):
    pass


class ProjectBusy(StoreError):
    """The project has a batch or render running; the caller should wait or cancel it (HTTP 409)."""


class RevisionConflict(Exception):
    def __init__(self, current: Project) -> None:
        super().__init__(f"The project changed (now revision {current.revision}). Reload and try again.")
        self.current = current


def storyboards_dir() -> Path:
    override = os.environ.get("CHAOSENGINE_STORYBOARDS_DIR")
    if override:
        return Path(override)
    from backend_service.app import SETTINGS_DIR

    return Path(SETTINGS_DIR) / "storyboards"


def migrate(data: dict[str, Any]) -> dict[str, Any]:
    version = data.get("schemaVersion")
    if not isinstance(version, int) or isinstance(version, bool) or version < 0:
        raise StoreError("project.json has no valid schemaVersion.")
    if version > SCHEMA_VERSION:
        raise StoreError(f"This project was saved by a newer ChaosEngineAI (format {version}, this app reads up to {SCHEMA_VERSION}). Update the app.")
    while version < SCHEMA_VERSION:
        step = MIGRATIONS.get(version)
        if step is None:
            raise StoreError(f"No migration from project format {version}.")
        data = step(dict(data))
        version += 1
        data["schemaVersion"] = version
    return data


def parse_project(raw: bytes) -> Project:
    """Validate untrusted project.json bytes (size, JSON, migrations, schema)."""
    if len(raw) > MAX_PROJECT_BYTES:
        raise StoreError("project.json is too large.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise StoreError("project.json is not valid JSON.") from exc
    if not isinstance(data, dict):
        raise StoreError("project.json must hold an object.")
    try:
        return Project.model_validate(migrate(data))
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first.get("loc", ()))
        raise StoreError(f"project.json refused at {where or 'top level'}: {first.get('msg')}") from exc


def atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(tmp, path)  # retried while a reader holds the file (Windows)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _encode(project: Project) -> bytes:
    return json.dumps(dump(project), indent=1, ensure_ascii=False).encode("utf-8")


def _file_stamp(path: Path) -> tuple[int, ...] | None:
    """What changes with every save of this file (its time, size and place on the disk), or None: no plain file."""
    try:
        info = os.lstat(path)
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_ctime_ns, info.st_size, info.st_ino) if stat.S_ISREG(info.st_mode) else None


def _at_rest(project: Project) -> bool:
    """No work is queued, running or paused: ``reconcile`` has nothing to change in this file, now or later."""
    return (all(shot.status not in ("queued", "running") for shot in project.shots)
            and all(batch.state not in ("queued", "running", "paused") for batch in project.batches)
            and all(r.state not in ("queued", "running") for batch in project.batches for r in batch.results))


def has_file(folder: Path, rel: str) -> bool:
    try:
        inside(folder, rel)
    except MediaError:
        return False
    return True


def check_media(project: Project, folder: Path) -> None:
    """Mark shots and clips whose active files are gone ``missing``; bring them back when the files return. A shot
    plays its clip, so a lost picture beside a clip that is there takes nothing out of the film (ST-7)."""
    for shot in project.shots:
        take = shot.active()
        shot._picture_gone = bool(take and take.still and not has_file(folder, take.still))  # noqa: SLF001
        playing = (take.clip or take.still) if take else None
        if playing and not has_file(folder, playing):
            shot.status = "missing"
        elif shot.status == "missing":
            shot.status = "done" if take else "idle"
    for clip in project.audio:
        try:
            inside(folder, clip.source.path)
            clip.status = "ok"
        except MediaError:
            clip.status = "missing"


def _diff(before: dict[str, Any], after: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    old: dict[str, Any] = {}
    new: dict[str, Any] = {}
    for key in _TOP_KEYS:
        if before.get(key) != after.get(key):
            old[key], new[key] = before.get(key), after.get(key)
    for key in _LIST_KEYS:
        b = {item["id"]: item for item in before.get(key, [])}
        a = {item["id"]: item for item in after.get(key, [])}
        changed = [i for i in dict.fromkeys([*b, *a]) if b.get(i) != a.get(i)]
        order_b, order_a = list(b), list(a)
        if changed or order_b != order_a:
            old[key] = {"items": {i: b.get(i) for i in changed}, "order": order_b}
            new[key] = {"items": {i: a.get(i) for i in changed}, "order": order_a}
    return old, new


def _merge_item(key: str, current: dict[str, Any], target: dict[str, Any], other: dict[str, Any] | None) -> dict[str, Any]:
    """Replay only the fields the history entry changed, and only where nothing else changed them since.

    ``target`` is the side being restored, ``other`` the side the entry left. A field is set back when the
    entry changed it (target != other) and it still holds what the entry left (current == other); work
    that is not undoable (a batch's pick, ``redo=False``, a relinked file) stays. Takes are never dropped:
    the current takes, with their current contents, plus any the target names that are gone.
    """
    merged = json.loads(json.dumps(current))
    for field, value in target.items():
        if field in ("takes", "status"):
            continue
        left = other.get(field) if other is not None else None
        if other is not None and value == left:
            continue  # the entry did not change this field
        if other is not None and current.get(field) != left:
            continue  # changed since by work that is not undoable; keep it
        merged[field] = json.loads(json.dumps(value))
    if key == "shots":
        _replay_notes(merged, target, other)
        known = {t["id"] for t in merged.get("takes", [])}
        merged["takes"] = merged.get("takes", []) + [json.loads(json.dumps(t)) for t in target.get("takes", []) if t["id"] not in known]
        ids = {t["id"] for t in merged["takes"]}
        if merged.get("activeTake") is not None and merged["activeTake"] not in ids:
            merged["activeTake"] = current.get("activeTake")
    return merged


def _replay_notes(merged: dict[str, Any], target: dict[str, Any], other: dict[str, Any] | None) -> None:
    """A change that kept takes fresh wrote what they and their pictures were made from anew (``deps.kept_fresh``), and
    a pick says that a picture is right (``deps.note_pick``): Undo or Redo puts that back too, or the shots would read
    as changed. What was written since stays, except on a pick: only the app's own writes come after it there."""
    was = {t["id"]: t for t in target.get("takes", [])}
    left = {t["id"]: t for t in (other or {}).get("takes", [])}
    for take in merged.get("takes", []):
        then, now = was.get(take["id"]), left.get(take["id"])
        if then is None or now is None:
            continue
        if then.get("basis") != now.get("basis") and take.get("basis") == now.get("basis"):
            take["basis"] = then.get("basis")
        then, now, notes = then.get("settings") or {}, now.get("settings") or {}, take.setdefault("settings", {})
        for key in deps.TAKE_NOTES:
            if then.get(key) != now.get(key) and (key == "stillPicked" or notes.get(key) == now.get(key)):
                notes.pop(key, None)
                notes.update({key: then[key]} if key in then else {})


def _apply_side(data: dict[str, Any], side: dict[str, Any], other: dict[str, Any] | None = None,
                stash: dict[str, Any] | None = None) -> None:
    """Replay one side of a history entry onto ``data``. ``stash`` holds shots an undo removed, as they were."""
    other = other or {}
    for key in _TOP_KEYS:
        if key not in side:
            continue
        if key == "references":
            data[key] = _keep_candidates(data.get(key), side[key], other.get(key))
        elif key in ("defaults", "export") and isinstance(data.get(key), dict) and isinstance(other.get(key), dict):
            # Setting by setting, as an item's fields: the models a start named since (ST-1) stay named, and the clip
            # editor's colour matching switched off since (``editor_colour``) stays off.
            left = other[key]
            data[key] = {**data[key], **{k: v for k, v in side[key].items() if v != left.get(k) and data[key].get(k) == left.get(k)}}
        else:
            data[key] = side[key]
    for key in _LIST_KEYS:
        if key not in side:
            continue
        current = {item["id"]: item for item in data.get(key, [])}
        others = (other.get(key) or {}).get("items", {})
        for item_id, item in side[key]["items"].items():
            if item is None:
                current.pop(item_id, None)
                continue
            if item_id in current:
                current[item_id] = _merge_item(key, current[item_id], item, others.get(item_id))
                continue
            item = json.loads(json.dumps(item))
            kept = (stash or {}).get(item_id) if key == "shots" else None
            if kept is not None:  # a redo of a shot an undo removed: bring back the takes it had then
                item = _merge_item(key, kept, item, None)
                item["activeTake"] = kept.get("activeTake")
                item["status"] = kept.get("status", item.get("status"))
            current[item_id] = item
        order = [i for i in side[key]["order"] if i in current]
        order += [i for i in current if i not in order]
        data[key] = [current[i] for i in order]
        if key == "shots":
            for index, shot in enumerate(data[key]):
                shot["order"] = index


def _keep_candidates(current: Any, target: Any, other: Any) -> Any:
    """``references`` restored by an Undo or Redo keeps the candidates made since (a candidate batch is not undoable),
    as a shot keeps its takes. Only a candidate this entry itself takes away in this direction (on ``other``, not on
    ``target``: a Redo of ``discard_candidates``) stays away."""
    if not isinstance(current, dict) or not isinstance(target, dict):
        return target

    def by_id(refs: Any) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for group in (refs or {}).values() if isinstance(refs, dict) else ():
            for ref in group if isinstance(group, list) else ():
                if isinstance(ref, dict) and isinstance(ref.get("id"), str):
                    out[ref["id"]] = ref
        return out

    now, before = by_id(current), by_id(other)
    merged = json.loads(json.dumps(target))
    for group in merged.values():
        for ref in group if isinstance(group, list) else ():
            if not isinstance(ref, dict) or ref.get("id") not in now:
                continue
            have = {c.get("id") for c in ref.get("candidates") or [] if isinstance(c, dict)}
            gone = {c.get("id") for c in (before.get(ref["id"]) or {}).get("candidates") or [] if isinstance(c, dict)} - have
            extra = [c for c in now[ref["id"]].get("candidates") or []
                     if isinstance(c, dict) and c.get("id") not in have and c.get("id") not in gone]
            if extra:
                ref["candidates"] = list(ref.get("candidates") or []) + extra
    return merged


class ProjectStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else storyboards_dir()

    # ---- paths and locks ----
    def folder(self, project_id: str) -> Path:
        if not isinstance(project_id, str) or not PROJECT_ID_RE.match(project_id):
            raise ProjectNotFound(f"Unknown project '{str(project_id)[:40]}'.")
        return self.root / project_id

    def lock(self, project_id: str) -> threading.RLock:
        key = str(self.folder(project_id).resolve())
        with _LOCKS_GUARD:
            return _LOCKS.setdefault(key, threading.RLock())

    # ---- read ----
    def list(self) -> list[dict[str, Any]]:
        """One row per project. A film is read again only when its file changed since the last list."""
        rows: list[dict[str, Any]] = []
        if not self.root.is_dir():
            return rows
        known, kept = _LISTED.get(str(self.root), {}), {}
        for entry in sorted(self.root.iterdir()):
            if not PROJECT_ID_RE.match(entry.name) or not (entry / PROJECT_FILE).is_file():
                continue
            # Before the read: a save meanwhile leaves this row with an old stamp, and the next list reads the file again.
            stamp, now = _file_stamp(entry / PROJECT_FILE), time.time()
            if stamp is not None and known.get(entry.name, (None,))[0] == stamp:
                kept[entry.name] = known[entry.name]
                rows.append(dict(kept[entry.name][1]))
                continue
            try:
                project = self.load(entry.name)
            except StoreError as exc:
                rows.append({"id": entry.name, "error": str(exc)})
                continue
            rows.append({"id": project.id, "name": project.name, "revision": project.revision,
                         "shots": len(project.shots), "createdAt": project.createdAt, "variantOf": project.variantOf})
            if stamp is not None and now - stamp[0] / 1e9 > LISTED_AFTER_S and _at_rest(project):
                kept[entry.name] = (stamp, dict(rows[-1]))
        _LISTED[str(self.root)] = kept
        return rows

    def load(self, project_id: str) -> Project:
        folder = self.folder(project_id)
        path = folder / PROJECT_FILE
        if path.is_symlink() or not path.is_file():
            raise ProjectNotFound(f"Unknown project '{project_id}'.")
        project = parse_project(read_file(path))
        if project.id != project_id:
            raise StoreError("project.json id does not match its folder.")
        if reconcile(project, dry_run=True, folder=folder):
            with self.lock(project_id):
                project = parse_project(read_file(path))
                if reconcile(project, folder=folder):
                    project.revision += 1
                    atomic_write(path, _encode(project))
        check_media(project, folder)
        deps.apply_stale(project)
        return project

    def reconcile_all(self) -> int:
        """Reset the stale work of every project on disk (the start-up pass); the number of projects changed. An older
        project of the clip editor nobody chose a colour setting in stops matching colours (``editor_colour``).
        A project that cannot be read is skipped: opening it shows the reason."""
        changed = 0
        if not self.root.is_dir():
            return changed
        for entry in sorted(self.root.iterdir()):
            if not PROJECT_ID_RE.match(entry.name) or not (entry / PROJECT_FILE).is_file():
                continue
            try:
                before = parse_project(read_file(entry / PROJECT_FILE))
                if reconcile(before, dry_run=True, folder=entry):
                    self.load(entry.name)
                    changed += 1
                if editor_colour.never_chosen(before, entry):
                    self._stop_matching(entry.name)
                    changed += 1
            except (StoreError, OSError):
                continue
        return changed

    def _stop_matching(self, project_id: str) -> None:
        path = self.folder(project_id) / PROJECT_FILE
        with self.lock(project_id):
            project = parse_project(read_file(path))
            if editor_colour.never_chosen(project, path.parent):  # asked again: an edit may have come first
                project.export.colour.match = "off"
                project.revision += 1
                atomic_write(path, _encode(project))

    # ---- write ----
    def create(self, name: str, defaults: dict[str, Any] | None = None, editor: bool = False) -> Project:
        self.root.mkdir(parents=True, exist_ok=True)
        project_id = new_project_id()
        project = Project(id=project_id, name=name, createdAt=time.time(), defaults=Defaults(**(defaults or {})),
                          editor=editor)
        if editor:
            project.export.colour.match = "off"  # a person's own clips stay as they are (D0246)
        check_film_voices({}, dump(project))
        folder = self.folder(project_id)
        for sub in ("media/audio", "cache", "history", "exports"):
            (folder / sub).mkdir(parents=True, exist_ok=True)
        atomic_write(folder / PROJECT_FILE, _encode(project))
        return project

    def delete(self, project_id: str, expected_revision: int) -> dict[str, Any]:
        """Delete the project folder. Refused while a batch or render runs. ``project.json`` goes first,
        so a file another program holds open (Windows) cannot leave a half-project; such files are
        counted in ``leftover`` and named in ``message``."""
        from backend_service.storyboard.render_adapter import RENDERS

        folder = self.folder(project_id)
        with self.lock(project_id):
            current = self.load(project_id)
            if current.revision != expected_revision:
                raise RevisionConflict(current)
            if any(b.id in LIVE_BATCHES and b.state in ("queued", "running") for b in current.batches):
                raise ProjectBusy("A batch is running for this project. Cancel it or wait, then delete.")
            job = RENDERS.status(project_id)
            if job is not None and not job.done.is_set():
                raise ProjectBusy("A render is running for this project. Cancel it or wait, then delete.")
            if folder.is_symlink() or not folder.resolve().is_relative_to(self.root.resolve()):
                raise StoreError("Refused: the project folder is not inside the storyboards folder.")
            try:
                (folder / PROJECT_FILE).unlink()
            except OSError as exc:
                raise StoreError(f"Could not delete the project: project.json is in use ({exc.strerror or exc}). "
                                 "Close what is using it and try again.") from exc
            failed: list[str] = []
            for _ in range(3):  # again when a file landed in it meanwhile (a preview copy, a waveform)
                # Count files only: their folders then fail to go too (``rmdir`` of a non-empty folder).
                shutil.rmtree(folder, onerror=lambda fn, path, info: None if getattr(fn, "__name__", "") == "rmdir"
                              else failed.append(Path(path).name))
                if failed or not folder.exists():
                    break
        result: dict[str, Any] = {"deleted": project_id, "leftover": len(failed)}
        if failed:
            result["message"] = (f"The project was deleted, but {len(failed)} file(s) could not be removed "
                                 f"(probably in use), for example {failed[0]}. They are in {folder}; remove them later.")
        return result

    def mutate(
        self,
        project_id: str,
        expected_revision: int | None,
        change: Callable[[Project, Path], Any],
        op: str,
        reversible: bool = True,
    ) -> Project:
        """Apply ``change(project, folder)`` under the lock. ``expected_revision`` None skips the check (internal use)."""
        folder = self.folder(project_id)
        with self.lock(project_id):
            project = self.load(project_id)
            if expected_revision is not None and project.revision != expected_revision:
                raise RevisionConflict(project)
            deps.note_older_stills(project)
            before = dump(project)
            clips = {shot.id: deps.clip_in_film(shot) for shot in project.shots}
            with deps.kept_fresh(project) if deps.filling_in(project_id) else nullcontext():
                change(project, folder)
            deps.note_clips_in_film(project, clips)
            for index, shot in enumerate(project.shots):
                shot.order = index
            # Re-validate the whole project: a change must not leave it in a state a load would refuse. Before the files
            # are checked, since a rebuilt shot no longer knows that its picture is gone (ST-7).
            project = Project.model_validate(dump(project))
            check_media(project, folder)
            deps.apply_stale(project)
            return self._commit(project, folder, before, op, reversible)

    def _commit(self, project: Project, folder: Path, before: dict[str, Any], op: str, reversible: bool,
                stacks: Callable[[Project], None] | None = None, extra: dict[str, Any] | None = None) -> Project:
        project.revision += 1
        now = dump(project)
        check_film_voices(before, now)  # Undo and Redo too: they can bring a cloned voice back
        old, new = _diff(before, now)
        if stacks is not None:
            stacks(project)
        elif reversible and (old or new):
            project.undoStack = (project.undoStack + [project.revision])[-200:]
            project.redoStack = []
        history = folder / "history"
        history.mkdir(exist_ok=True)
        entry = {"revision": project.revision, "op": op, "at": time.time(), "reversible": reversible, "before": old, "after": new,
                 **(extra or {})}
        atomic_write(history / f"{project.revision:08d}.json", json.dumps(entry, ensure_ascii=False).encode("utf-8"))
        encoded = _encode(project)
        atomic_write(folder / PROJECT_FILE, encoded)
        if project.revision % 50 == 0:
            self._prune_history(project, history)
            self._free_takes(project, folder, encoded)
        return project

    @staticmethod
    def _free_takes(project: Project, folder: Path, encoded: bytes) -> None:
        """B1510: free the files of discarded takes no Undo can reach any more (``take_files``); never fails a commit."""
        from backend_service.storyboard.take_files import free_unreachable

        try:
            free_unreachable(project, folder, encoded.decode("utf-8"))
        except Exception:  # noqa: BLE001 - freeing space is a tidy-up: the change itself is already saved
            pass

    @staticmethod
    def _prune_history(project: Project, history: Path) -> None:
        files = sorted(history.glob("*.json"))
        for old in files[:-HISTORY_KEEP]:
            try:
                old.unlink()
            except OSError:
                pass

    def _history_entry(self, folder: Path, revision: int) -> dict[str, Any]:
        path = folder / "history" / f"{revision:08d}.json"
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise StoreError("That change is no longer in the history.") from exc
        if not isinstance(entry, dict) or not isinstance(entry.get("before"), dict) or not isinstance(entry.get("after"), dict):
            raise StoreError("That history entry is damaged.")
        # Entries written before format 3 hold one-picture references; replay them as lists of one.
        for side in ("before", "after"):
            if "references" in entry[side]:
                entry[side] = _refs_to_lists(entry[side])
        return entry

    def stack_ops(self, project: Project) -> dict[str, str | None]:
        """The op names Undo and Redo would replay now (STUDIO-14: "Undo: remove a shot"), read from the history
        entries at the top of each stack; None when a stack is empty or its entry is gone."""
        folder = self.folder(project.id)

        def op_of(stack: list[int]) -> str | None:
            if not stack:
                return None
            try:
                entry = json.loads((folder / "history" / f"{stack[-1]:08d}.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            op = entry.get("op") if isinstance(entry, dict) else None
            return op if isinstance(op, str) else None

        return {"undo": op_of(project.undoStack), "redo": op_of(project.redoStack)}

    def remember_step(self, project_id: str, step: str) -> None:
        """Where the owner is in the step flow (``Flow.step``), so the project reopens there (review m17). Written
        without a new revision or a history entry: it is not part of Undo, and opening a step never makes an edit made
        at the same time (the lead's, another window's) a conflict."""
        path = self.folder(project_id) / PROJECT_FILE
        with self.lock(project_id):
            if path.is_symlink() or not path.is_file():
                raise ProjectNotFound(f"Unknown project '{project_id}'.")
            raw = read_file(path)
            if json.loads(raw).get("schemaVersion") != SCHEMA_VERSION:
                return  # an older file is moved to this format by its first edit, never by opening a step
            project = parse_project(raw)
            if project.flow.step == step:
                return
            project.flow.step = step  # type: ignore[assignment] - the route checked it against FlowStep
            atomic_write(path, _encode(Project.model_validate(dump(project))))

    def undo(self, project_id: str, expected_revision: int) -> Project:
        return self._replay(project_id, expected_revision, undo=True)

    def redo(self, project_id: str, expected_revision: int) -> Project:
        return self._replay(project_id, expected_revision, undo=False)

    def _replay(self, project_id: str, expected_revision: int, undo: bool) -> Project:
        folder = self.folder(project_id)
        with self.lock(project_id):
            project = self.load(project_id)
            if project.revision != expected_revision:
                raise RevisionConflict(project)
            stack = project.undoStack if undo else project.redoStack
            if not stack:
                raise StoreError("Nothing to undo." if undo else "Nothing to redo.")
            target = stack[-1]
            entry = self._history_entry(folder, target)
            deps.note_older_stills(project)
            before = dump(project)
            data = dump(project)
            side, other = (entry["before"], entry["after"]) if undo else (entry["after"], entry["before"])
            _apply_side(data, side, other, None if undo else self._removed_by_undo(folder, project.revision, target))
            if entry.get("op") == "remove_takes":
                from backend_service.storyboard.variations import replay_discard

                replay_discard(data, entry, undo, project)  # the replay above never drops a take and brings one back last
            try:
                replayed = Project.model_validate(data)
            except ValidationError as exc:
                raise StoreError(f"Cannot {'undo' if undo else 'redo'} that change: {exc.errors()[0]['msg']}") from exc
            check_media(replayed, folder)
            if not undo:
                deps.note_picks_again(replayed, project)
            deps.apply_stale(replayed)

            def stacks(p: Project) -> None:
                if undo:
                    p.undoStack = p.undoStack[:-1]
                    p.redoStack = (p.redoStack + [target])[-200:]
                else:
                    p.redoStack = p.redoStack[:-1]
                    p.undoStack = (p.undoStack + [target])[-200:]

            return self._commit(replayed, folder, before, f"{'undo' if undo else 'redo'} {entry.get('op', '')}".strip(),
                                reversible=False, stacks=stacks, extra={"undid": target} if undo else None)

    def _removed_by_undo(self, folder: Path, revision: int, target: int) -> dict[str, Any]:
        """Shots, as they were, that the latest undo of ``target`` removed (its ``before`` side keeps them whole)."""
        for rev in range(revision, target, -1):
            path = folder / "history" / f"{rev:08d}.json"
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(entry, dict) and entry.get("undid") == target:
                before = (entry.get("before") or {}).get("shots") or {}
                after = (entry.get("after") or {}).get("shots") or {}
                return {i: item for i, item in (before.get("items") or {}).items()
                        if isinstance(item, dict) and (after.get("items") or {}).get(i, "x") is None}
        return {}


_DEFAULT: dict[str, ProjectStore] = {}


def default_store() -> ProjectStore:
    root = storyboards_dir()
    key = str(root)
    if key not in _DEFAULT:
        _DEFAULT[key] = ProjectStore(root)
    return _DEFAULT[key]
