"""What a Storyboard project still lacks, read from the saved project (Keep going, FU-191).

The run controller asks this after every Studio turn: which shots have no still or no clip, which audio lanes
are missing, whether the final film is rendered and current. ``FilmState`` is plain data so the nudge text, the
"goal looks complete" check and the progress snapshot all read the same facts. Nothing here writes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Words in the brief that ask for a voice lane or captions. Music is always expected (an ad film has a bed).
_VOICE_WORDS = re.compile(r"\b(voice|voiceover|voice-over|narrat\w*|speech|spoken|speak\w*|dialogue|presenter)\b", re.I)
# "No music" for the FILM, not "no background music in the clips": a brief that wants a score and wants the clips
# to carry only their own sound says both (2026-12-15: "Only sound effects in the clips, so no background music
# please" read as "no score", and a film that asked for a full-minute score would have finished without one).
_NO_MUSIC_WORDS = re.compile(r"\b(?:no|without(?: any)?|zero|not? any)\s+(?:background\s+|backing\s+)?(?:music|score|soundtrack)\b"
                             r"|\b(?:music|score|soundtrack)[\s-]free\b|\bsilent (?:film|movie)\b", re.I)
_MUSIC_WORDS = re.compile(r"\b(?:music\w*|score|soundtrack|orchestral|instrumental|theme tune|anthem)\b", re.I)
# A sentence about the clips or shots is about the sound inside each clip, never about the film's score.
_IN_CLIPS = re.compile(r"\b(?:clips?|shots?|scenes?|footage|video model)\b", re.I)
_SENTENCES = re.compile(r"[^.!?;\n]+")
_CAPTION_WORDS = re.compile(r"\b(caption\w*|subtitle\w*)\b", re.I)
# A brief that asks for a subtitle file accepts captions written as an .srt instead of drawn into the picture.
_SRT_WORDS = re.compile(r"\b(srt|subtitle file|caption file)\b", re.I)
# The film's title on a card: "the title at the end", "end card", "opens with the title". Not "the title song".
_TITLE = r"title(?:s|[\s-]+card)?\b(?!\s+(?:character|role|song|track|music|theme))"
_NO_TITLE = re.compile(r"\b(?:no|without(?: an?| any| the)?) (?:(?:opening|end|closing|final) )?(?:titles?|cards?)\b", re.I)
_END_CARD = re.compile(rf"\b(?:end|closing|final)[\s-]+(?:titles?|card)\b|\b{_TITLE}[^.!?;\n]{{0,40}}\b(?:at|in|for) the (?:very )?end\b"
                       rf"|\b(?:ends?|ending|closes?|closing|finish(?:es)?) (?:on|with)\b[^.!?;,\n]{{0,25}}\b{_TITLE}", re.I)
_TITLE_CARD = re.compile(rf"\bopening[\s-]+(?:titles?|card)\b|\b{_TITLE}[^.!?;\n]{{0,40}}\b(?:at|in) the (?:very )?(?:start|beginning)\b"
                         rf"|\b(?:opens?|opening|starts?|starting|begins?|beginning) (?:on|with)\b[^.!?;,\n]{{0,25}}\b{_TITLE}", re.I)


# "2-minute film", "two minutes", "about 120 s": the length the brief asks for. Short numbers (a 4 s shot) are
# not a film length; the largest figure of 15 s or more is.
_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_LENGTH = re.compile(r"\b(\d+(?:\.\d+)?|" + "|".join(_WORD_NUMBERS) + r")\s*-?\s*(minutes?|mins?|seconds?|secs?|s)\b", re.I)
# A decade is not a length: "in the 1980s", "the '70s", "late 90s", "a 90s-style advert". Read as one, the lead was
# told the film was 1980 s long and asked for hundreds of shots.
_DECADE = re.compile(r"\b\d{4}s\b|(?:\b(?:the|early|mid|late)[\s-]+|['’])\d0s\b"
                     r"|\b\d0s[\s-]*(?:style|styled|era|inspired|themed|look|feel|vibe|aesthetic|music|fashion|nostalgia)\b", re.I)
_MIN_FILM_SECONDS = 15.0
# Generated music stops before its length is up: 0.3 to 5.5 s early over 32 tracks of 20 to 40 s. A score as long as
# the film left its last seconds silent, so it is made this much longer and fades out where the film ends.
FILM_SPARE_SECONDS = 10
SHORT_FILM_RATIO = 0.85  # a film under this share of the asked length is "too short"


def target_seconds(goal: str) -> float | None:
    """The film length the brief asks for, in seconds, or None when it names none."""
    best: float | None = None
    for number, unit in _LENGTH.findall(_DECADE.sub(" ", goal or "")):
        value = _WORD_NUMBERS.get(number.lower()) if number.lower() in _WORD_NUMBERS else float(number)
        seconds = value * 60 if unit.lower().startswith("min") else value
        if seconds >= _MIN_FILM_SECONDS and (best is None or seconds > best):
            best = float(seconds)
    return best


def says_no_music(goal: str) -> bool:
    """The brief says the film has no music: "no music", "without a score", "a silent film". Not when the words are
    about the clips ("no background music in the clips", "only sound effects in the clips, so no background music"),
    and not when another sentence asks for music ("a fantasy score that builds"): asking wins over a vague "no"."""
    film_no = asks = False
    for sentence in _SENTENCES.findall(goal or ""):
        if _NO_MUSIC_WORDS.search(sentence):
            film_no = film_no or not _IN_CLIPS.search(sentence)
        elif _MUSIC_WORDS.search(sentence):
            asks = True
    return film_no and not asks


# "no dialogue", "without any narration": the word is there, but the brief says it does not want it.
_NEGATED = re.compile(r"\b(?:no|without(?: any)?|not?(?: any)?|zero|never)\s+(?:[\w-]+\s+){0,1}$", re.I)


def _wanted(words: re.Pattern[str], text: str) -> bool:
    """True when the brief names one of ``words`` without saying "no" or "without" just before it."""
    return any(not _NEGATED.search(text[max(0, m.start() - 30):m.start()]) for m in words.finditer(text))


def wants_voice(goal: str) -> bool:
    return _wanted(_VOICE_WORDS, goal or "")


def wants_captions(goal: str) -> bool:
    return bool(_CAPTION_WORDS.search(goal or ""))


def wants_cards(goal: str) -> list[str]:
    """The cards the brief asks for, as export settings: "titleCard" (before the first shot), "endCard" (after the
    last). A bare "title card" goes first."""
    text = goal or ""
    if _NO_TITLE.search(text):
        return []
    cards = [name for name, words in (("titleCard", _TITLE_CARD), ("endCard", _END_CARD)) if words.search(text)]
    return cards or (["titleCard"] if re.search(r"\btitle[\s-]+card\b", text, re.I) else [])


_QUOTED_TITLE = re.compile(r"\btitled?\b[^\"\u201c\u201d.!?\n]{0,20}[\"\u201c]([^\"\u201c\u201d\n]{2,80})[\"\u201d]", re.I)


def brief_title(goal: str) -> str | None:
    """The film's title when the brief quotes it ('title is "The Last Light"'), else None."""
    match = _QUOTED_TITLE.search(goal or "")
    return match.group(1).strip() if match else None


@dataclass
class FilmState:
    project_id: str
    name: str
    revision: int
    shots: int
    seconds: float = 0.0  # the shots' lengths added up
    no_prompt: list[int] = field(default_factory=list)  # shots whose stillPrompt is blank (a picture from the title alone)
    needs_still: list[int] = field(default_factory=list)  # shot numbers, 1-based in film order
    needs_clip: list[int] = field(default_factory=list)
    needs_redo: list[int] = field(default_factory=list)  # stale (inputs changed) or failed
    own_footage: list[int] = field(default_factory=list)  # shots whose clip the person brings in: never made here
    missing_files: list[int] = field(default_factory=list)
    # Of those (ST-7): a picture that is gone, footage of the owner's own that is, and whether nothing made is left.
    lost_pictures: list[int] = field(default_factory=list)
    lost_footage: list[int] = field(default_factory=list)
    all_gone: bool = False
    takes: int = 0
    music: bool = False
    voice: bool = False
    captions: int = 0
    render: str = "none"  # none | running | failed | preview | stale | done
    render_error: str | None = None
    render_finished_at: float | None = None
    batch_running: bool = False
    batch_paused: str | None = None  # id of a paused batch a resume would finish
    captions_burn: bool = False  # export setting: captions drawn into the picture
    captions_srt: bool = False  # export setting: captions written as an .srt beside the film
    cards: set[str] = field(default_factory=set)  # export settings that are on: "titleCard", "endCard"
    hashes: set[str] = field(default_factory=set)  # sha256 of every still, clip and audio file in the project
    made: set[str] = field(default_factory=set)  # audio this run's chat made ("music", "voice"); set by the adapter
    shot_ids: list[str] = field(default_factory=list)  # in film order: shot number n is shot_ids[n - 1]
    no_music_model: str | None = None  # why no music can be made on this computer now; the film is then finished without

    def _ids(self, numbers: list[int]) -> str:
        """' (shot_id 7=s_ab, 8=s_cd)' for the steps that edit shots by id; '' when the ids are not known. A model
        told only "shot 7-10" sent "7-10", "shot-7" and "s7" as shot ids thirty times (2026-11-24)."""
        known = [f"{n}={self.shot_ids[n - 1]}" for n in sorted(set(numbers)) if 0 < n <= len(self.shot_ids)]
        return f" (shot_id {', '.join(known)})" if known else ""

    def captions_ok(self, goal: str) -> bool:
        """Captions that exist show in the film: burned in, or an .srt when the brief asks for a file."""
        return self.captions == 0 or self.captions_burn or (self.captions_srt and bool(_SRT_WORDS.search(goal or "")))

    def missing_cards(self, goal: str) -> list[str]:
        return [card for card in wants_cards(goal) if card not in self.cards]

    def wants_music(self, goal: str) -> bool:
        """Every film gets music unless the brief says none, or no music model can run here: a film without music is
        worth more than a run that asks for a missing model until it gives up."""
        return "music" in self.made or not (self.no_music_model or says_no_music(goal))

    def wants_voice(self, goal: str) -> bool:
        return wants_voice(goal) or "voice" in self.made

    @property
    def shots_done(self) -> bool:
        return self.shots > 0 and not (self.no_prompt or self.needs_still or self.needs_clip or self.needs_redo or self.missing_files)

    def too_short(self, goal: str) -> float | None:
        """The length the brief asks for when the shots add up to clearly less than it, else None."""
        target = target_seconds(goal)
        return target if target and self.shots and self.seconds > 0 and self.seconds < target * SHORT_FILM_RATIO else None

    def extra_shots(self, target: float) -> int:
        average = self.seconds / self.shots if self.shots else 4.0
        return max(1, round((target - self.seconds) / max(average, 0.5)))

    def files_gone(self) -> str | None:
        """Why a run stops over files that are gone (ST-7), or None: a picture the person chose and their own footage
        are never replaced by a run, and a film with none of its files left is most likely on a drive that is not
        there. A lost clip whose picture is there is made again from it."""
        if self.all_gone:
            return ("None of the film's pictures and clips can be found. If they were moved, or are on a drive that is "
                    "not connected, bring them back, then carry on. To make them again, use the Pictures and Clips steps.")
        for shots, what, way in (
                (self.lost_pictures, "picture", "or make a new picture on the Pictures step"),
                (self.lost_footage, "footage", "on the Clips step")):
            if shots:
                many = len(shots) > 1
                return (f"The {what} of shot{'s' if many else ''} {_numbers(shots)} cannot be found. Find the "
                        f"file{'s' if many else ''} {way}, then carry on.")
        return None

    def lacks(self, goal: str) -> list[str]:
        """What is still missing, as short phrases, in the order the work is done."""
        out: list[str] = []
        if self.shots == 0:
            out.append("no shots yet")
        target = self.too_short(goal)
        if target:
            out.append(f"film length ({self.seconds:.0f} s of the {target:.0f} s the brief asks for: about "
                       f"{self.extra_shots(target)} more shots)")
        if self.no_prompt:
            out.append(f"a stillPrompt for shot {_numbers(self.no_prompt)} (blank: the picture would come from the title alone)")
        if self.needs_still:
            out.append(f"still for shot {_numbers(self.needs_still)}")
        if self.needs_clip:
            out.append(f"clip for shot {_numbers(self.needs_clip)}")
        if self.needs_redo:
            out.append(f"new take for shot {_numbers(self.needs_redo)} (changed or failed)")
        if self.missing_files:
            out.append(f"files missing for shot {_numbers(self.missing_files)}")
        if self.wants_music(goal) and not self.music:
            out.append("music")
        if self.wants_voice(goal) and not self.voice:
            out.append("voice")
        if wants_captions(goal) and self.captions == 0:
            out.append("captions")
        elif not self.captions_ok(goal):
            out.append("captions burned into the picture")
        out.extend({"titleCard": "the title card at the start", "endCard": "the title card at the end"}[card]
                   for card in self.missing_cards(goal))
        if self.render != "done":
            out.append({"stale": "a new render (the film changed after the last one)",
                        "preview": "the final render (only a preview exists)",
                        "failed": "a render that works (the last one failed)",
                        "running": "the render to finish"}.get(self.render, "the final render"))
        return out

    def complete(self, goal: str) -> bool:
        """Every shot has a clip, the lanes the brief asks for are in and the final film is rendered after the
        last change, as far as the saved project can tell."""
        return self.shots_done and not self.lacks(goal)

    def next_step(self, goal: str, made: dict[str, str] | None = None) -> str:
        """One concrete next step, naming the tool and the arguments that matter. ``made`` maps "music" and
        "voice" to a file this chat already made and the project lacks: attach it rather than make it again."""
        pid = self.project_id
        made = made or {}
        if self.batch_running:
            return "A generate batch is running: call wait_for_job on its job id, then check the project again."
        if self.batch_paused:
            return (f"Resume the paused batch: storyboard_batch action resume, project_id {pid}, batch_id "
                    f"{self.batch_paused}, revision {self.revision}, then wait_for_job.")
        if self.shots == 0:
            return f"Add the shots from the brief with storyboard_shot add (project_id {pid})."
        target = self.too_short(goal)
        if target:
            return (f"The film is {self.seconds:.0f} s, the brief asks for about {target:.0f} s. Add about "
                    f"{self.extra_shots(target)} more shots with storyboard_shot add (project_id {pid}) to fill the "
                    "story, then make them.")
        if self.no_prompt:
            return (f"Write the picture for shot {_numbers(self.no_prompt)}{self._ids(self.no_prompt)}: storyboard_shot "
                    f"edit with project_id {pid}, "
                    "the shot_id and fields {stillPrompt, motionPrompt} for each shot, in the story of the brief "
                    "(motionPrompt: what moves, the camera, the sounds heard; never music). "
                    "Then generate.")
        gone = self.files_gone()
        if gone:
            return f"Tell the user, and make none of it again by yourself: {gone}"
        if self.missing_files:
            return (f"Shot {_numbers(self.missing_files)}{self._ids(self.missing_files)} lost its clip file: "
                    f"storyboard_generate with project_id {pid}, what \"clip\" and shot_ids for those "
                    "shots, then wait_for_job.")
        if self.needs_still:
            return (f"storyboard_generate with project_id {pid}, what \"still\" (shots {_numbers(self.needs_still)})"
                    f"{self._ids(self.needs_still)}, "
                    "then wait_for_job.")
        if self.needs_clip or self.needs_redo:
            shots = sorted(set(self.needs_clip) | set(self.needs_redo))
            return (f"storyboard_generate with project_id {pid}, what \"clip\" (shots {_numbers(shots)}){self._ids(shots)}, "
                    "then wait_for_job.")
        if not self.music and made.get("music"):
            return (f'storyboard_audio add with project_id {pid}, kind "music", path "{made["music"]}" (the track '
                    "this chat already made; do not make new music).")
        if self.wants_music(goal) and not self.music:
            return (f"make_music once for the whole film (instrumental true unless the brief asks for singing, seconds {min(600, round(self.seconds) + FILM_SPARE_SECONDS)}), "
                    f"wait_for_job, then storyboard_audio add kind \"music\" with the track's path (project_id {pid}).")
        if self.wants_voice(goal) and not self.voice and made.get("voice"):
            return (f'storyboard_audio add with project_id {pid}, kind "voice", path "{made["voice"]}" (the voice '
                    "line this chat already made; do not speak it again).")
        if self.wants_voice(goal) and not self.voice:
            return f"speak the voiceover, wait_for_job, then storyboard_audio add kind \"voice\" (project_id {pid})."
        if wants_captions(goal) and self.captions == 0:
            return f"storyboard_captions to make the captions (project_id {pid}), then wait_for_job."
        if not self.captions_ok(goal):
            return (f'storyboard_project edit with project_id {pid} and fields {{"export": {{"captionsBurn": true}}}} '
                    "so the captions show in the film, then render.")
        cards = self.missing_cards(goal)
        if cards:
            on = ", ".join(f'"{card}": true' for card in cards)
            words = " or ".join({"titleCard": "titleText", "endCard": "endText"}[card] for card in cards)
            return (f'storyboard_project edit with project_id {pid} and fields {{"export": {{{on}}}}}: the app draws the '
                    f"film's name on its own card (add {words} only when the brief gives other words). Then render.")
        if self.render == "running":
            return "The render is running: call wait_for_job on its job id."
        if self.render != "done":
            return f"storyboard_render with project_id {pid} and preview false, then wait_for_job."
        return (f"Everything looks done and the film is rendered ({self.seconds:.0f} s long). Do not render again. "
                "Say in one line that it is finished, with its real length.")

    def summary(self, goal: str) -> str:
        head = f'Project "{self.name}" (id {self.project_id}, revision {self.revision}): {self.shots} shots.'
        lacks = self.lacks(goal)
        text = f"{head} Still missing: {'; '.join(lacks)}." if lacks else f"{head} Nothing is missing."
        if self.no_music_model and not self.music and self.shots_done:
            text += f" No music can be made here now ({self.no_music_model}) The film goes without it: do not call make_music. The app tells the user."
        return text

    def snapshot(self) -> dict[str, Any]:
        """What counts as progress between two nudges: an edit (revision), a take, an audio clip, captions, a
        finished render."""
        return {"project": self.project_id, "revision": self.revision, "takes": self.takes,
                "music": self.music, "voice": self.voice, "captions": self.captions,
                "render": self.render_finished_at}


def _numbers(values: list[int]) -> str:
    """1, 2, 3, 5 -> '1-3, 5' (short for a 24-shot film)."""
    nums = sorted(set(values))
    parts: list[str] = []
    start = prev = None
    for n in nums:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = n
    if start is not None:
        parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(parts)


def _render_state(folder: Path, newest_change: float) -> tuple[str, str | None, float | None]:
    """The final render's state from its manifest: done only when it finished after the newest change and its
    file is there. A preview never counts as the final film."""
    work = folder / "cache" / "render"

    def read(name: str) -> dict[str, Any] | None:
        try:
            data = json.loads((work / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None

    export = read("manifest-export.json")
    if export is not None and (export.get("preview") or Path(str(export.get("out") or "")).name == "preview.mp4"):
        export = None  # a preview is never the finished film, whatever file it came from
    if export is None:
        return ("preview" if (read("manifest-preview.json") or {}).get("state") == "done" else "none"), None, None
    state = str(export.get("state") or "")
    finished = export.get("finishedAt")
    finished_at = float(finished) if isinstance(finished, (int, float)) else None
    if state == "running":
        return "running", None, finished_at
    if state != "done":
        return "failed", (str(export.get("error")) if export.get("error") else None), finished_at
    out = str(export.get("out") or "")
    if not out or not (folder / "exports" / Path(out).name).is_file():
        return "none", None, finished_at
    if finished_at is None or finished_at + 1.0 < newest_change:
        return "stale", None, finished_at
    return "done", None, finished_at


def film_state(project: Any, folder: Path) -> FilmState:
    """Read one loaded project (``storyboard.models.Project``) and its folder."""
    from backend_service.storyboard.batch_queue import superseded
    from backend_service.storyboard.deps import brought_in, picture_behind

    shots = sorted(project.shots, key=lambda s: s.order)
    state = FilmState(project_id=project.id, name=project.name, revision=project.revision, shots=len(shots),
                      seconds=sum(float(s.seconds) for s in shots), shot_ids=[s.id for s in shots])
    newest, left = 0.0, False  # ``left``: a file of something made is still there
    for number, shot in enumerate(shots, start=1):
        state.takes += len(shot.takes)
        newest = max([newest, *(t.createdAt for t in shot.takes)])
        state.hashes.update(h for t in shot.takes for h in t.hashes.values())
        take = shot.active()
        if shot.startFrom == "generate" and not shot.stillPrompt.strip():
            state.no_prompt.append(number)
        if shot.startFrom == "upload":
            state.own_footage.append(number)
        if shot.status == "missing":
            state.missing_files.append(number)
            has_picture = bool(take and take.still and not shot._picture_gone)  # noqa: SLF001
            left = left or has_picture
            if shot.startFrom == "upload" or take and brought_in(take, "clip"):
                state.lost_footage.append(number)
            elif shot.startFrom == "generate" and take and take.still and not has_picture:
                state.lost_pictures.append(number)
        elif shot.status in ("stale", "failed") or shot.redo:
            # A new picture first when the change is one of the picture, then the clip made from it.
            (state.needs_still if not shot.locked and picture_behind(project, shot) else state.needs_redo).append(number)
        elif take is None or not take.still and not take.clip:
            (state.needs_still if shot.startFrom == "generate" else state.needs_clip).append(number)
        elif not take.clip:
            state.needs_clip.append(number)
        left = left or take is not None and shot.status != "missing"
    state.all_gone = len(state.missing_files) > 1 and not left
    ok_audio = [a for a in project.audio if a.status == "ok"]
    state.music = any(a.kind == "music" for a in ok_audio) or project.song is not None
    state.voice = any(a.kind == "voice" for a in ok_audio)
    state.captions = len(project.captions)
    state.captions_burn = bool(project.export.captionsBurn)
    state.captions_srt = bool(project.export.captionsSrt)
    state.cards = {card for card in ("titleCard", "endCard") if getattr(project.export, card)}
    state.hashes.update(a.source.hash for a in project.audio if a.source.hash)
    if project.song is not None and project.song.hash:
        state.hashes.add(project.song.hash)
    for batch in project.batches:
        if batch.state in ("queued", "running"):
            state.batch_running = True
        elif batch.state == "paused" and state.batch_paused is None and not superseded(project, batch):
            state.batch_paused = batch.id  # the oldest: pictures go before the clips made from them
    try:
        newest = max(newest, (folder / "project.json").stat().st_mtime)
    except OSError:
        pass
    state.render, state.render_error, state.render_finished_at = _render_state(folder, newest)
    return state


def no_music_model() -> str | None:
    """Why ``make_music`` cannot run on this computer now, or None when it can."""
    try:
        from backend_service.mcp_bridge.models import music_model
        from backend_service.music_runtime import readiness_error, resolve_variant

        return None if music_model(None, instrumental=True) else readiness_error(resolve_variant(None))
    except Exception:  # noqa: BLE001 - unknown: the tool's own error says it
        return None


def read_film_state(project_id: str | None) -> FilmState | None:
    """The saved project's state, or None when there is no project or it cannot be read."""
    if not project_id:
        return None
    try:
        from backend_service.storyboard.store import default_store

        store = default_store()
        project = store.load(project_id)
        film = film_state(project, store.folder(project.id))
        if not film.music:
            film.no_music_model = no_music_model()
        return film
    except Exception:  # noqa: BLE001 - an unreadable project is "no project" for the nudge; the model sees the error
        return None
