"""The picture check of finished clips (D0234, B1476) against a live backend, with nothing rendered and no model run.

A project made through the API takes a take carrying a ``look`` record (the saved format the Clips step reads). In
process, with stand-ins for the chat model and the frames: a model that cannot see pictures checks nothing, one that
sees labels a spoiled clip with its fault, and one that fails leaves the clip unchecked; a batch with fake generators
records the verdict on the take and keeps its clip when the check breaks, and hands the unchecked clip over to be
checked once the chat model is back (B1476: a still in the batch unloads the model until the batch ends); the lead's
run remakes a flagged clip once and never a second time.

Called from phase 7 of ``scripts/e2e_test_suite.py`` as ``check(suite)``; returns ``(status, reason, detail)``.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from e2e_phases.clean_up import removes_projects
from e2e_phases.rtx4090_pass import _repo_root_on_path
from e2e_phases.studio_flow import _Api

FAULT = "the coat turns blue in frames 4 to 8"


def _state(vision: bool, reply: str | None) -> Any:
    def generate(**_kwargs: Any) -> Any:
        if reply is None:
            raise RuntimeError("the chat model stopped")
        return SimpleNamespace(text=reply)

    loaded = SimpleNamespace(name="stand-in", ref="x", visionEnabled=vision)
    return SimpleNamespace(runtime=SimpleNamespace(loaded_model=loaded, generate=generate), add_log=lambda *a: None)


def _batch_records(tmp: Path) -> tuple[str, str]:
    """A two-shot batch with fake generators: the first clip checked as spoiled, the second check broken."""
    from PIL import Image

    from backend_service.storyboard.batch import Batch
    from backend_service.storyboard.models import ClipLook
    from backend_service.storyboard.ops import run_op
    from backend_service.storyboard.store import ProjectStore

    store = ProjectStore(tmp / "storyboards")
    p = store.create("e2e look check")
    for n in range(2):
        p = run_op(store, p.id, p.revision, "add_shot", {"title": f"shot {n}", "stillPrompt": f"still {n}"})
    first = p.shots[0].id
    made = iter(range(100))

    def still(shot: Any, project: Any) -> Path:
        path = tmp / f"still-{next(made)}.png"
        Image.new("RGB", (16, 16), (next(made), 10, 10)).save(path)
        return path

    def clip(shot: Any, project: Any, start: Any) -> tuple[Path, dict[str, Any]]:
        path = tmp / f"clip-{next(made)}.mp4"
        path.write_bytes(b"\x00\x00\x00\x18ftypmp42" + str(path).encode() * 32)
        return path, {"measuredSeconds": 4.0}

    def look(shot: Any, project: Any, path: Path) -> Any:
        if shot.id != first:
            raise RuntimeError("the check broke")
        return ClipLook(ok=False, score=2, fault=FAULT, model="stand-in", frames=8)

    handed: list[Any] = []
    batch = Batch(store, p.id, "both", still, clip)
    batch.look = look
    batch.look_later = lambda _store, _pid, pending: handed.extend(pending)
    batch.start(p.revision)
    batch.run()
    p = store.load(p.id)
    one, two = (s.active() for s in p.shots)
    if one is None or two is None or not one.clip or not two.clip:
        return "the batch should make both clips", ""
    if one.look is None or one.look.ok or one.look.fault != FAULT:
        return f"the first take should record the spoiled verdict: {one.look}", ""
    if two.look is not None:
        return f"a broken check should leave the take unchecked: {two.look}", ""
    if handed != [(p.shots[1].id, two.id)]:
        return f"the batch should hand over only its unchecked clip: {handed}", ""
    from backend_service.storyboard import look_check

    later = ClipLook(ok=True, score=9, model="stand-in", frames=8)
    if look_check.check_later(SimpleNamespace(), store, p.id, handed, check_one=lambda *a: later, poll_seconds=0) != 1:
        return "the handed-over clip should be checked once the chat model is back", ""
    if store.load(p.id).shots[1].active().look != later:
        return "the later check should be recorded on the take", ""

    from backend_service.keep_going import look_remake

    look_remake._SENT.discard(one.id)
    if look_remake.due(p) != [first]:
        return f"the flagged shot should get its one remake: {look_remake.due(p)}", ""
    started: list[Any] = []
    look_remake.start(None, store, p.id, [first], starter=lambda *a: started.append(a) or SimpleNamespace(id="b_e2e0001"))
    if len(started) != 1 or started[0][3:5] != ("redo-clip", [first]) or look_remake.due(p):
        return f"one redo-clip for the flagged shot, then none: {started}", ""
    look_remake._SENT.discard(one.id)
    look_remake._STARTED.pop(p.id, None)
    return "", one.id


@removes_projects
def check(suite: Any, made: list[str]):
    api = _Api(suite)
    try:
        pid = api.create("e2e picture check")
        made.append(pid)
        api.op("add_shot", {"title": "Ferry", "stillPrompt": "a ferry at dusk", "motionPrompt": "it sails out", "seconds": 4})
        code, body = api.call("GET", f"/api/storyboard/projects/{pid}")
        if code != 200:
            return "fail", f"read the project: HTTP {code}", {}

        _repo_root_on_path()
        from backend_service.storyboard import look_check
        from backend_service.storyboard.models import Project

        data = body["project"]
        data["shots"][0]["takes"] = [{"id": "t_e2e00001", "clip": None, "origin": "batch",
                                      "look": {"ok": False, "score": 2, "fault": FAULT, "model": "stand-in", "frames": 8}}]
        project = Project.model_validate(data)
        shot = project.shots[0]
        if project.shots[0].takes[0].look is None:
            return "fail", "a take should carry its look record", {}

        frames = lambda _clip: ["Zg=="] * 8  # noqa: E731 - stand-in frames
        spoiled = f'{{"usable": false, "score": 2, "fault": "{FAULT}"}}'
        if look_check.check(_state(False, spoiled), project, shot, Path("c.mp4"), frames=frames) is not None:
            return "fail", "a chat model that cannot see pictures should check nothing", {}
        label = look_check.check(_state(True, spoiled), project, shot, Path("c.mp4"), frames=frames)
        if label is None or label.ok or label.fault != FAULT:
            return "fail", f"a model that sees should label the spoiled clip with its fault: {label}", {}
        if look_check.check(_state(True, None), project, shot, Path("c.mp4"), frames=frames) is not None:
            return "fail", "a model that fails should leave the clip unchecked", {}

        with tempfile.TemporaryDirectory() as tmp:
            reason, take = _batch_records(Path(tmp))
        if reason:
            return "fail", reason, {}
        return "pass", "", {"fault": label.fault, "take": take}
    except RuntimeError as exc:
        return "fail", str(exc), {}
