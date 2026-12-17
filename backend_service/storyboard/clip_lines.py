"""Lines the clip model speaks inside the clip (D0260): a line whose speaker is in the picture is said by the clip.

A separate voice read over a clip whose mouth moves on its own was out of sync and sounded wrong (a young voice for an
old woman). So a line whose speaker is in its shot's cast (``cast.effective_references``) is written into the clip's
prompt, with the speaker's name, the exact words in quotation marks and a fixed description of their voice (age, sex,
accent, tone, pace: ``Reference.voiceDescription``, else read from their name and look), in the order the LTX
prompting guide gives for dialogue: who speaks, how they sound, then the words in quotes, then the sound of the
scene. Only a video model that makes sound with its picture (``style.makes_sound``) is asked; with any other the
lines are spoken by a voice as before (``spoken.py``). Narrator lines and lines whose speaker is off screen are always
spoken by a voice, and so is a line the owner moved to a voice (``SpokenLine.useVoice``).

Once the clip is made its sound goes through the app's own speech-to-text (``hear``, the Voice Studio's lanes) and
the words heard are compared with the lines (``word_error``: word edits over the lines' word count, punctuation and
case ignored). Over ``MAX_WORD_ERROR`` the batch makes the clip once more with a new seed and keeps the closer of the
two; a clip still wrong keeps a plain warning on its shot (``mismatched``) with "Speak it with a voice instead" and
"Remake clip". The take records what it was asked to say and what was heard (``Take.speech``); ``carried`` reads it,
so the speech job, the mix and the cards all follow the take in use. Films made before keep their spoken voice clips:
their takes carry no speech.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from backend_service.storyboard.models import ClipLine, ClipSpeech, Project, Reference, Shot, SpokenLine, Take

MAX_WORD_ERROR = 0.35  # about one word in three wrong, missing or added: the clip did not say its lines
SPEECH_AUDIO = ("Audio: {voices}, clear and close, over the quiet natural sound of the scene, recorded on location. "
                "No music, no other voices.")

# (clip path) -> {"text": str, "spans": [[start, end], ...]}, or None when no speech-to-text can run here
Hear = Callable[[Path], "dict[str, Any] | None"]

_ACCENTS = re.compile(r"\b(British|English|Scottish|Irish|Welsh|American|Southern|Texan|Canadian|Australian|"
                      r"New Zealand|South African|Indian|French|German|Italian|Spanish|Mexican|Russian|Polish|Dutch|"
                      r"Swedish|Norwegian|Danish|Greek|Turkish|Arabic|Nigerian|Jamaican|Brazilian|Portuguese|"
                      r"Japanese|Chinese|Korean|Cockney|Yorkshire|Geordie|Scouse)\b", re.I)
_CHILD = re.compile(r"\b(child|kid|boy|girl|toddler|(?:[0-9]|1[0-2])[- ]year[- ]old)\b", re.I)


def voice_description(ref: Reference) -> str:
    """The character's own voice words, else ones read from their name and look (``default_voice_description``)."""
    own = " ".join((ref.voiceDescription or "").split())
    return own or default_voice_description(ref)


def default_voice_description(ref: Reference) -> str:
    """A few plain words for how a character sounds, from who their look says they are: "an elderly woman's voice,
    soft and slightly hoarse, a Scottish accent, slow and unhurried". English words only, like ``cast_voices.guess``."""
    from backend_service.storyboard.cast_voices import guess

    want = guess(ref)
    text = f"{ref.name} {ref.description} {ref.prompt}"
    gender, age = want["gender"], want["age"]
    child = age == "young" and bool(_CHILD.search(text))
    if child:
        who = {"female": "a girl", "male": "a boy"}.get(gender or "", "a child")
    else:
        noun = {"female": "woman", "male": "man"}.get(gender or "", "person")
        who = {"old": f"an elderly {noun}", "young": f"a young {noun}"}.get(age or "", "a woman" if gender == "female"
                                                                             else "a man" if gender == "male"
                                                                             else "an adult")
    tone = {"old": "soft and slightly hoarse", "young": "bright and light"}.get(age or "", "clear and natural")
    pace = {"old": "slow and unhurried", "young": "quick and lively"}.get(age or "", "an even pace")
    found = _ACCENTS.search(text)
    accent = f", a {found.group(1).title() if found.group(1).islower() else found.group(1)} accent" if found else ""
    return f"{who}'s voice, {tone}{accent}, {pace}"


def _visible(project: Project, shot: Shot, line: SpokenLine) -> bool:
    from backend_service.storyboard.cast import effective_references

    return bool(line.speaker) and line.speaker in effective_references(project, shot) and any(
        r.id == line.speaker for r in project.references.characters)


def can_say(shot: Shot) -> bool:
    """The shot's clip is made here by a clip model (not imported, not a held picture, not lip-synced to a vocal)."""
    return shot.startFrom != "upload" and not shot.holdStill and not shot.vocalClip


def on_screen(project: Project, shot: Shot) -> list[SpokenLine]:
    """The lines whose speaker is in the picture of a clip made here, moved to a voice or not (the take's basis)."""
    return [line for line in shot.lines if _visible(project, shot, line)] if can_say(shot) else []


def planned(project: Project, shot: Shot) -> list[SpokenLine]:
    """The lines the shot's clip is asked to say: their speaker is in the picture and they are not moved to a voice."""
    if not can_say(shot):
        return []
    return [line for line in shot.lines if not line.useVoice and _visible(project, shot, line)]


def carried(shot: Shot, line: SpokenLine, take: Take | None = None) -> bool:
    """The clip in use says this line itself: its take was made to say these very words, and the line was not moved
    to a voice since."""
    take = take if take is not None else shot.active()
    if line.useVoice or take is None or not take.clip or take.speech is None:
        return False
    return any(c.id == line.id and c.text == line.text for c in take.speech.lines)


def in_clip(project: Project, shot: Shot, line: SpokenLine) -> bool:
    """The line is (or will be) said by the clip, so no voice speaks it: the clip in use carries it, or the shot's
    clip is still to be made and will be asked to say it. A clip made by a model with no sound carries nothing, so
    its lines are spoken by a voice after all."""
    if carried(shot, line):
        return True
    take = shot.active()
    return (take is None or not take.clip) and any(p.id == line.id for p in planned(project, shot))


def mismatched(shot: Shot) -> list[SpokenLine]:
    """The lines the clip in use was checked and found not to say (kept after one remake), still left to the clip."""
    take = shot.active()
    if take is None or take.speech is None or take.speech.ok is not False:
        return []
    return [line for line in shot.lines if carried(shot, line, take)]


def speech_spans(shot: Shot) -> list[tuple[float, float]]:
    """Seconds into the clip in use where its own lines are heard (for the music and ambience dip); none when the
    clip says no line now."""
    take = shot.active()
    if take is None or take.speech is None or not any(carried(shot, line, take) for line in shot.lines):
        return []
    return [(float(a), float(b)) for a, b in take.speech.spans if b > a]


def _quoted(text: str) -> str:
    return " ".join(text.replace('"', "'").replace("“", "'").replace("”", "'").split())


def with_lines(project: Project, shot: Shot, prompt: str, limit: int = 4000) -> tuple[str, list[SpokenLine]]:
    """The clip prompt with its lines spoken in it, and the lines asked for. The motion words first, then each line
    in film order: the speaker's name and voice the first time they speak, the words in quotation marks, then what is
    heard. The prompt as it is (and no line) when the shot has no line its clip can say."""
    lines = planned(project, shot)
    if not lines:
        return prompt, []
    said = prompt.strip()
    parts = [said + ("" if not said or said.endswith((".", "!", "?")) else ".")] if said else []
    heard: list[str] = []
    last: str | None = None
    for line in lines:
        ref = project.reference(line.speaker or "")
        name = (ref.name.strip() if ref is not None else "") or "The character"
        words = _quoted(line.text)
        if line.speaker == last:
            parts.append(f'{name} goes on: "{words}"')
        elif ref is not None and name not in heard:
            parts.append(f'{name} speaks in {voice_description(ref)}: "{words}"')
            heard.append(name)
        else:
            parts.append(f'{name} answers: "{words}"')
        last = line.speaker
    voices = " and ".join(f"{n}'s voice" for n in heard) or "the voice"
    parts.append(SPEECH_AUDIO.format(voices=voices))
    text = " ".join(parts)
    if len(text) > limit:  # the motion words give way, never the lines
        tail = " ".join(parts[1:] if said else parts)
        room = max(0, limit - len(tail) - 1)
        text = (f"{said[:room].rstrip()} {tail}" if room > 20 else tail)[:limit]
    return text, lines


def asked(lines: list[SpokenLine]) -> dict[str, Any]:
    """What a make_clip tells the batch it asked the clip to say (``Take.speech`` once checked)."""
    return {"lines": [{"id": line.id, "text": line.text} for line in lines]}


_WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def words(text: str) -> list[str]:
    return _WORD.findall((text or "").lower().replace("’", "'").replace("‘", "'"))


def word_error(expected: str, heard: str) -> float:
    """Word edits (wrong, missing or added words) from the expected words to the heard ones, over the expected
    count; 0 when every word was heard, 1 when none was (more when many extra words were heard)."""
    want, got = words(expected), words(heard)
    if not want:
        return 0.0 if not got else 1.0
    row = list(range(len(got) + 1))
    for i, w in enumerate(want, start=1):
        prev, row[0] = row[0], i
        for j, g in enumerate(got, start=1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (w != g))
    return round(row[-1] / len(want), 3)


def judge(speech: dict[str, Any], heard: dict[str, Any] | None, tries: int = 1) -> ClipSpeech:
    """The take's speech record from what was asked and what was heard (None: not checked here)."""
    lines = [ClipLine(id=item["id"], text=item["text"]) for item in speech.get("lines") or []]
    record = ClipSpeech(lines=lines, tries=tries)
    if heard is None:
        return record
    text = " ".join(str(heard.get("text") or "").split())[:2000]
    error = word_error(" ".join(line.text for line in lines), text)
    spans = []
    for pair in heard.get("spans") or []:
        try:
            a, b = float(pair[0]), float(pair[1])
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= a < b <= 3600:
            spans.append((round(a, 3), round(b, 3)))
    return record.model_copy(update={"heard": text, "wordError": min(error, 100.0), "ok": error <= MAX_WORD_ERROR,
                                     "spans": spans[:100]})


def better(first: ClipSpeech, second: ClipSpeech) -> bool:
    """The second clip says its lines more closely than the first (a clip not checked is never better)."""
    if second.wordError is None:
        return False
    return first.wordError is None or second.wordError < first.wordError


def said_in_clips(project: Project) -> set[str]:
    """The voice clips of the lines the clips in use now say themselves: left out of the timeline (and so of the mix,
    the preview and the captions), kept in the project so another take, or "Speak it with a voice instead", brings
    them back."""
    out: set[str] = set()
    for shot in project.shots:
        take = shot.active()
        if take is None or take.speech is None:
            continue
        out.update(line.clipId for line in shot.lines if line.clipId and carried(shot, line, take))
    return out


def _audio_of(clip: Path, out: Path) -> bool:
    from backend_service.storyboard import media
    from backend_service.storyboard.ffmpeg_bin import PROTOCOLS

    exe = media.ffmpeg_exe()
    if not exe:
        return False
    result = subprocess.run([exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-protocol_whitelist", PROTOCOLS,
                             "-i", str(clip), "-vn", "-ac", "1", "-ar", "16000", "-y", str(out)],
                            capture_output=True, timeout=300)
    return result.returncode == 0 and out.is_file() and out.stat().st_size > 1000


def studio_hear(batch_id: str, label: str) -> Hear:
    """Speech-to-text on a clip's sound with the Voice Studio's model, in the shared heavy slot tagged with the batch
    (its Cancel reaches it). None when the clip has no sound or no speech-to-text can run here."""

    def hear(clip: Path) -> dict[str, Any] | None:
        from backend_service.helpers.job_queue import HEAVY_JOBS
        from backend_service.progress import GenerationCancelled
        from backend_service.voice_runtime import transcribe_file

        handle, name = tempfile.mkstemp(prefix="chaosengine-heard-", suffix=".wav")
        os.close(handle)
        wav = Path(name)
        try:
            if not _audio_of(clip, wav):
                return None
            try:
                with HEAVY_JOBS.slot("voice", "storyboard", label, batch=batch_id):
                    reply = transcribe_file(wav, None, None)
            except GenerationCancelled:
                raise
            except Exception:  # noqa: BLE001 - no speech-to-text here (not installed, no model): the clip is kept unchecked
                return None
            spans = [[s.get("start", 0.0), s.get("end", 0.0)] for s in reply.get("segments") or []
                     if str(s.get("text") or "").strip()]
            return {"text": str(reply.get("text") or ""), "spans": spans}
        finally:
            wav.unlink(missing_ok=True)

    return hear
