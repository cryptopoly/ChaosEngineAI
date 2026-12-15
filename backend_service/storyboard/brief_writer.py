"""The writer on Overview (studio flow, WP1): "Tidy it up for me" asks the loaded chat model for a clearer brief.

Nothing is written to the project: the answer is offered as "Use this" or "Keep mine", and Use this saves it with the
ordinary ``set_plan`` op, so Undo works. One model call at a time, shared with the shot planner (``planner._BUSY``).
"""

from __future__ import annotations

import time
from typing import Any

from backend_service.storyboard import planner
from backend_service.storyboard.models import Project

BRIEF_MAX = 4000

SYSTEM = (
    "You help someone write the brief for a short film made on their own computer. The brief says what the film is "
    "about, how it should look and feel, who is in it, how it sounds and how it ends. Keep every idea and every name "
    "the person wrote; add nothing they did not ask for. Write plain sentences, no headings, no lists, no camera "
    "jargon. Answer with JSON only."
)

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"brief": {"type": "string"}},
    "required": ["brief"],
}


def prompt(project: Project, brief: str) -> str:
    lines = [f"Film name: {project.name}"]
    if project.plan.filmSeconds:
        lines.append(f"Length: about {round(project.plan.filmSeconds)} seconds.")
    lines.append(f"The brief as written:\n{brief.strip()}")
    lines.append('Tidy it up: clearer, in the same words where they work, at most about 120 words. '
                 'Answer as {"brief": "..."}.')
    return "\n\n".join(lines)


def tidy(state: Any, project: Project, brief: str | None = None) -> dict[str, Any]:
    """``{"brief", "model", "seconds"}``: the tidied brief (``brief``, else the project's own). Refuses with a
    ``PlanError`` (``no-brief``, ``no-model``, ``busy``, ``model-error``, ``bad-reply``)."""
    text = (brief if brief is not None else project.plan.brief).strip()
    if not text:
        raise planner.PlanError("Write a few words of the brief first; the writer tidies what is there.", "no-brief")
    model = planner.chat_model(state)
    if model is None:
        raise planner.PlanError("No chat model is loaded. Load one to write with it.", "no-model")
    if not planner._BUSY.acquire(blocking=False):
        raise planner.PlanError("The model is still answering the last request.", "busy")
    started = time.perf_counter()
    try:
        state.add_log("storyboard", "info", f"Tidying the brief with {model['name']} for {project.name}")
        try:
            result = state.runtime.generate(prompt=prompt(project, text), history=[], system_prompt=SYSTEM,
                                            max_tokens=1500, temperature=0.4, images=None, json_schema=SCHEMA)
        except RuntimeError as exc:
            raise planner.PlanError(f"The chat model could not answer: {exc}", "model-error") from exc
    finally:
        planner._BUSY.release()
    reply = planner.parse_reply(result.text)
    tidied = reply.get("brief") if isinstance(reply, dict) else None
    if not isinstance(tidied, str) or not tidied.strip():
        raise planner.PlanError("The model did not write a brief. Try again.", "bad-reply")
    return {"brief": tidied.strip()[:BRIEF_MAX], "model": model["name"],
            "seconds": round(time.perf_counter() - started, 1)}
