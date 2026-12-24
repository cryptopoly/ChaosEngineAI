"""The guide block every project payload carries (``routes/storyboard._payload``, ``GET .../guide``).

One place that builds, from the project and its timeline: ``quality`` (draft or final, sizes, stale for the format;
``quality.py``), ``coverage`` (lip sync per shot, None without a song; ``coverage.py``), ``failures`` (each
shot's latest failure as a code, sentence and action; ``failure.py``), ``readiness`` (the three export groups;
``readiness.py``), ``stages`` (the stage rail; ``stages.py``), ``cast`` (each shot's effective reference ids,
``cast.effective_references``) and ``length`` (what the export writes against the shots planned and the length
asked; ``film_length``) and ``titleAsk`` (the title cards with no title to show; ``title_ask``). All read-only and
model-free.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from backend_service.storyboard.models import Project


def failures(project: Project) -> list[dict[str, Any]]:
    """For every shot, its latest failed step with nothing made or being made since for that half, in shot order: also a
    failed new take of a shot that keeps an older one (``older``), which changes nothing else on it. That one is left out
    once a take came in another way, or the person took it off the shot (its ``key`` in ``Flow.checksKept``)."""
    from backend_service.storyboard.failure import result_failure

    kept, shots, found, settled = set(project.flow.checksKept), {s.id: s for s in project.shots}, {}, set()
    for record in reversed(project.batches):
        steps: dict[tuple[str, str], Any] = {}
        for result in record.results:
            half = (result.shotId, result.kind)
            waits = result.state in ("queued", "running") and record.state in ("queued", "running", "paused")
            if half not in settled and (waits or result.state in ("done", "failed")):
                steps[half] = None if waits else result if result.state == "failed" else steps.get(half)
        settled.update(steps)
        for (shot_id, kind), result in steps.items():
            shot = shots.get(shot_id)
            if result is None or shot is None or shot_id in found:
                continue
            older, key = shot.active() is not None and bool(getattr(shot.active(), kind)), f"failed:{record.id}-{shot_id}-{kind}"
            since = record.finishedAt or record.createdAt
            if not older and shot.status != "failed" or result.code == "lipsync-model" and not shot.vocalClip:
                continue  # put right since (``clear_vocals``)
            if older and (key in kept or any(getattr(t, kind) and t.createdAt > since for t in shot.takes)):
                continue
            found[shot_id] = {**result_failure(result), "batchId": record.id, **({"older": True} if older else {}),
                              **({"key": key} if older and shot.status != "failed" else {})}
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
    Shots step's total), ``asked`` the length on Overview (None with no length). ``cards`` is the cards' part of
    ``made``: the length asked is the film's own, so it is compared without them (ST-14). ``leftOut`` lists the shots
    the export leaves out for want of a clip."""
    from backend_service.storyboard.timeline import compute_timeline, shot_ready

    made = compute_timeline(project, ready_only=True)
    cards = 0.0
    if made.shots:
        cards = project.export.cardSeconds * (int(project.export.titleCard) + int(project.export.endCard))
    return {"made": round(made.total + cards, 1), "cards": round(cards, 1),
            "planned": round(sum(float(s.seconds) for s in project.shots), 1), "asked": project.plan.filmSeconds, "leftOut": [s.id for s in project.shots if not shot_ready(s)]}


def title_ask(project: Project) -> dict[str, Any] | None:
    """The cards that need a title (ST-15): the film's name only says what is being made ("A 20 second trailer"), and
    a card shows it (``on``) or the brief asks for one, which stays off until there is a title. None when no card is
    concerned, it has its own words, or the brief gives the title."""
    from backend_service.keep_going.project_state import brief_title, wants_cards
    from backend_service.storyboard.brief_name import is_title

    if is_title(project.name, project.plan.brief):
        return None
    wanted = [] if brief_title(project.plan.brief) else wants_cards(project.plan.brief)
    export = project.export
    cards = [card for card, text in (("titleCard", "titleText"), ("endCard", "endText"))
             if (getattr(export, card) or card in wanted) and not getattr(export, text).strip()]
    return {"cards": cards, "on": any(getattr(export, card) for card in cards)} if cards else None


def film_key(project: Project) -> str:
    """A short fingerprint of what an export writes (B1548): the ready shots' places and lengths, the sound and its
    levels and fades, the clip and picture each shot uses, the captions it writes, the logo, the film's size and
    frame rate, and the export settings. Prompts, plans and batches do not change it, so an export
    is called out of date only when the film it wrote would come out different."""
    import hashlib
    import json

    from backend_service.storyboard.timeline import compute_timeline

    takes = {}
    for shot in project.shots:
        take = shot.active()
        takes[shot.id] = dict(take.hashes) if take is not None else None
    export = project.export
    captions = export.captionsBurn or export.captionsSrt
    data = {"timeline": compute_timeline(project, ready_only=True).as_dict(), "takes": takes,
            "export": export.model_dump(mode="json"), "name": project.name,
            # the sound as mixed (status is left out: the timeline already drops a missing clip)
            "audio": [a.model_dump(mode="json", exclude={"status": True, "source": {"generated"}}) for a in project.audio],
            "captions": [c.model_dump(mode="json") for c in project.captions] if captions else None,
            "captionLook": project.brand.captions.model_dump(mode="json") if export.captionsBurn else None,
            "logo": [project.brand.logo.model_dump(mode="json") if project.brand.logo else None,
                     project.brand.logoCorner],
            "size": project.defaults.model_dump(mode="json", include={"exportPreset", "resolution", "width",
                                                                      "height", "fps"})}
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def build(project: Project, timeline: Any = None, folder: Path | None = None) -> dict[str, Any]:
    from backend_service.storyboard import made_here
    from backend_service.storyboard.coverage import coverage
    from backend_service.storyboard.deps import picture_unsure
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
            # ST-15: a title card is asked for and the film's name is only a description (Overview and Export ask)
            "titleAsk": title_ask(project),
            # B1548: compared with the key an export recorded, so Export says when the film changed since
            "filmKey": film_key(project),
            # VID-06: with nothing generated in the film, its export carries no AI tag (Export says so)
            "machineGenerated": made_here.in_film(project, folder) if folder else None,
            # D0257: spoken lines that still run past their shot or past the film's end (Timeline and Export warn)
            "lines": late(project, timeline),
            # B1525 fix D: shots whose clip came from words alone while the film has a look (Export warns)
            "noPicture": clips_without_picture(project),
            # shots of an older film whose picture may not match the words or the picture model (Pictures and Export say so)
            "unsurePictures": [shot.id for shot in sorted(project.shots, key=lambda s: s.order) if picture_unsure(project, shot)],
            # D0260: shots whose clip was heard not to say its lines, even after one remake (Clips and Export warn)
            "unheard": [shot.id for shot in sorted(project.shots, key=lambda s: s.order) if mismatched(shot)]}
