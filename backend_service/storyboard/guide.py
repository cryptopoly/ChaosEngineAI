"""The guide block every project payload carries (``routes/storyboard._payload``, ``GET .../guide``).

One place that builds, from the project and its timeline: ``quality`` (draft or final, sizes, stale for the format;
``quality.py``), ``coverage`` (lip sync per shot, None without a song; ``coverage.py``), ``failures`` (each failed
shot's latest failure as a code, sentence and action; ``failure.py``), ``readiness`` (the three export groups;
``readiness.py``), ``stages`` (the stage rail; ``stages.py``), ``cast`` (each shot's effective reference ids,
``cast.effective_references``) and ``length`` (what the export writes against the shots planned and the length
asked; ``film_length``). All read-only and model-free.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend_service.storyboard.models import Project


def failures(project: Project) -> list[dict[str, Any]]:
    """For every shot that is failed now, its latest failed step (newest batch first), in shot order."""
    from backend_service.storyboard.failure import result_failure

    failed = {s.id for s in project.shots if s.status == "failed"}
    found: dict[str, dict[str, Any]] = {}
    for record in reversed(project.batches):
        for result in record.results:
            if result.state == "failed" and result.shotId in failed and result.shotId not in found:
                found[result.shotId] = {**result_failure(result), "batchId": record.id}
    return [found[s.id] for s in project.shots if s.id in found]


def exported(folder: Path | None) -> bool:
    """A film was exported (any file in ``exports/`` besides the Mixer's preview)."""
    if folder is None:
        return False
    exports = folder / "exports"
    try:
        return any(p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".webm") and p.name != "preview.mp4"
                   for p in exports.iterdir())
    except OSError:
        return False


def film_length(project: Project) -> dict[str, Any]:
    """The film's length three ways: ``made`` is what an export writes now (the shots with a playable clip or a held
    picture, joined as the render joins them, plus the title and end cards), ``planned`` the shots' own seconds (the
    Shots step's total), ``asked`` the length on Overview (None with no length). ``leftOut`` lists the shots the
    export leaves out for want of a clip."""
    from backend_service.storyboard.timeline import compute_timeline, shot_ready

    made = compute_timeline(project, ready_only=True)
    cards = 0.0
    if made.shots:
        cards = project.export.cardSeconds * (int(project.export.titleCard) + int(project.export.endCard))
    return {"made": round(made.total + cards, 1), "planned": round(sum(float(s.seconds) for s in project.shots), 1),
            "asked": project.plan.filmSeconds, "leftOut": [s.id for s in project.shots if not shot_ready(s)]}


def build(project: Project, timeline: Any = None, folder: Path | None = None) -> dict[str, Any]:
    from backend_service.storyboard.coverage import coverage
    from backend_service.storyboard.line_fit import late
    from backend_service.storyboard.quality import quality
    from backend_service.storyboard.readiness import readiness
    from backend_service.storyboard.stages import clips_without_picture, stages
    from backend_service.storyboard.timeline import compute_timeline

    from backend_service.storyboard.cast import effective_references
    from backend_service.storyboard.clip_lines import mismatched

    timeline = timeline or compute_timeline(project)
    cov = coverage(project, timeline)
    qual = quality(project)
    ready = readiness(project, timeline, cov, qual)
    return {"quality": qual, "coverage": cov, "failures": failures(project), "readiness": ready,
            "stages": stages(project, timeline, cov, qual, ready, exported(folder)),
            # B1309: each shot's effective cast (ticked references, then the in-every-shot characters it keeps)
            "cast": {shot.id: effective_references(project, shot) for shot in project.shots},
            "length": film_length(project),
            # D0257: spoken lines that still run past their shot or past the film's end (Timeline and Export warn)
            "lines": late(project, timeline),
            # B1525 fix D: shots whose clip came from words alone while the film has a look (Export warns)
            "noPicture": clips_without_picture(project),
            # D0260: shots whose clip was heard not to say its lines, even after one remake (Clips and Export warn)
            "unheard": [shot.id for shot in sorted(project.shots, key=lambda s: s.order) if mismatched(shot)]}
