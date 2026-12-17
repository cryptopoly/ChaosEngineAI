"""A clip's own sound (B1491): its level, and whether it still has music in it (D0236: no music in clips).

Measured once, right after a clip is made (``batch.put_media``) or on the sound step for an older take, and kept on
the take (``Take.sound``). The clip is read by the bundled ffmpeg as 16 kHz mono and measured with numpy:

- Level: RMS and peak in dBFS. Clips' own sound differs by up to 30 dB (-16 to -47 dB measured), so before the film
  is joined each shot's sound is moved to ``TARGET_RMS_DB`` (``level_gain``): never more than ``MAX_BOOST_DB`` up,
  so a near-silent clip does not become loud hiss, and never so far that its peak passes ``PEAK_CEILING_DB``.
- Music: held notes, the method of the 14 Dec research (narrow spectral peaks standing 9 dB over their neighbours,
  held for most of the clip and for at least a second, between 80 and 2000 Hz). A pad, strings or a drone hold the
  same pitches; speech glides between pitches and noise has no narrow peaks. In that run clips without music had 0 to
  2 held notes and clips with music 12 to 33, so ``MUSIC_MIN_NOTES`` sits between them. A clip found to have music is
  muted in the film (``native_db``) unless the shot keeps it (``Shot.keepClipMusic``); a clip the owner brought in is
  never muted for it.
- Music, second signal (B1525 run fix 8): a song with vocals and drums changes chords and melody too often to hold
  six notes (a real pop song scored 0 to 3 in 4 s windows). It is found by tones that keep moving over a beat
  (``moving_tones``): most frames carry four or more narrow peaks (``TONAL_SHARE``), most of those peaks are gone half
  a second later (``MOVED_SHARE``: a melody and chord changes, where a hum, an engine or a bee swarm holds its
  pitches), and the onsets repeat at a tempo (``BEAT_MIN``, autocorrelation between 60 and 200 BPM). Speech has
  too few tonal frames (at most 0.47 measured), steady buzzing too little movement (0.15 to 0.42) and no beat.
  Measured on 38 real clips from the Mac runs, the 17 Dec film's stems in 4 s windows (the pop song 8 of 8 windows,
  the score 9 of 9, the spoken lines, the ambience and the clips' own sound 0) and synthetic sound.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # numpy is not bundled for startup; imported where samples are handled
    import numpy as np

from backend_service.storyboard import media

if TYPE_CHECKING:  # pragma: no cover
    from backend_service.storyboard.models import Project, Shot, Take, TakeSound

RATE = 16000  # the held-note check's rate
LEVEL_RATE = 48000  # the level is read at the film's own rate: at 16 kHz a hiss reads 5 dB quiet
FFT = 4096  # 3.9 Hz bins: a held note stays in one bin, a gliding voice does not
HOP = 1024
LOW_HZ, HIGH_HZ = 80.0, 2000.0
NEIGHBOURS = 30  # bins either side the local floor is the median of
OVER_DB = 9.0  # a bin this far over its local floor is a peak in that frame
HELD_SHARE = 0.6  # ... held for this share of the clip
HELD_SECONDS = 1.0  # ... and once for at least this long without a break
MUSIC_MIN_NOTES = 6
TONE_OVER_DB = 12.0  # moving tones: a narrow peak stands this far over its local floor
TONE_PEAKS = 4  # ... and a frame with this many is tonal
TONAL_SHARE = 0.75  # music: this share of frames tonal (speech measured at most 0.47, a song 0.86 to 0.98)
MOVED_SHARE = 0.45  # ... and this share of their peaks gone half a second later (bees 0.42 at most, a song 0.48 up)
BEAT_MIN = 0.1  # ... and onsets that repeat: autocorrelation at the tempo (bees 0.03 to 0.06, a song 0.16 up)

TARGET_RMS_DB = -24.0  # 10 dB under the spoken lines (audio_level.TARGET_RMS_DB)
MAX_BOOST_DB = 12.0
MAX_CUT_DB = 24.0
PEAK_CEILING_DB = -1.0
SILENT_DB = -80.0
_TIMEOUT_SECONDS = 60
_CHUNK = 64  # frames per median pass (bounds the memory of a long clip)


def load(path: Path, seconds_cap: float = 120.0, rate: int = LEVEL_RATE) -> np.ndarray | None:
    """The file's sound as mono float32 at ``rate``, or None when ffmpeg is missing, fails or the file has no sound."""
    import numpy as np

    exe = media.ffmpeg_exe()
    if not exe:
        return None
    cmd = [exe, "-hide_banner", "-nostdin", "-v", "error", "-protocol_whitelist", media.PROTOCOLS, "-i", str(path),
           "-t", f"{seconds_cap:g}", "-map", "0:a:0?", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def level(samples: np.ndarray) -> tuple[float | None, float | None]:
    """(RMS dBFS, peak dBFS); (None, None) for silence."""
    import numpy as np

    if samples.size == 0:
        return None, None
    rms = 20 * math.log10(float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) + 1e-12)
    peak = 20 * math.log10(float(np.max(np.abs(samples))) + 1e-12)
    if rms < SILENT_DB:
        return None, None
    return round(rms, 1), round(peak, 1)


def _longest_runs(mask: np.ndarray) -> np.ndarray:
    """For a (frames, bins) bool array, the longest run of True down each column."""
    import numpy as np

    best = np.zeros(mask.shape[1], dtype=np.int32)
    run = np.zeros(mask.shape[1], dtype=np.int32)
    for row in mask:
        run = np.where(row, run + 1, 0)
        np.maximum(best, run, out=best)
    return best


def held_notes(samples: np.ndarray, rate: int = RATE) -> int:
    """How many held notes the sound has (narrow peaks held over a second between ``LOW_HZ`` and ``HIGH_HZ``)."""
    import numpy as np

    if samples.size < FFT * 2:
        return 0
    starts = range(0, samples.size - FFT, HOP)
    window = np.hanning(FFT).astype(np.float32)
    freqs = np.fft.rfftfreq(FFT, 1 / rate)
    band = np.where((freqs > LOW_HZ) & (freqs < HIGH_HZ))[0]
    lo, hi = max(0, band[0] - NEIGHBOURS), min(freqs.size, band[-1] + NEIGHBOURS + 1)
    masks, heights = [], []
    frames = list(starts)
    for i in range(0, len(frames), _CHUNK):
        block = np.stack([samples[s:s + FFT] * window for s in frames[i:i + _CHUNK]])
        db = 20 * np.log10(np.abs(np.fft.rfft(block, axis=1))[:, lo:hi] + 1e-7)
        padded = np.pad(db, ((0, 0), (NEIGHBOURS, NEIGHBOURS)), mode="edge")
        floor = np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * NEIGHBOURS + 1, axis=1), axis=-1)
        masks.append((db - floor) > OVER_DB)
        heights.append(db - floor)
    mask = np.concatenate(masks)[:, band - lo]
    share = mask.mean(axis=0)
    # Ties in the share (a strong note and the bins beside it, all held the whole clip) go to the tallest bin, so
    # one note counts once.
    score = share + np.concatenate(heights)[:, band - lo].mean(axis=0) / 1000.0
    runs = _longest_runs(mask) * HOP / rate
    count = 0
    for i in range(band.size):
        if share[i] >= HELD_SHARE and runs[i] >= HELD_SECONDS and score[i] >= score[max(0, i - 3):i + 4].max():
            count += 1
    return count


def _beat(samples: np.ndarray, rate: int = RATE) -> float:
    """How regular the onsets are: the autocorrelation of the spectral flux at its strongest lag between 0.3 and 1 s
    (60 to 200 BPM); 0 for none."""
    import numpy as np

    n, hop = 2048, 512
    if samples.size < n * 4:
        return 0.0
    window = np.hanning(n).astype(np.float32)
    frames = np.stack([samples[i:i + n] * window for i in range(0, samples.size - n, hop)])
    db = 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)) + 1e-7)
    flux = np.maximum(np.diff(db, axis=0), 0).mean(axis=1)
    flux = np.maximum(flux - np.convolve(flux, np.ones(16) / 16, "same"), 0)
    flux = flux - flux.mean()
    lo, hi = int(0.3 * rate / hop), int(1.0 * rate / hop)
    if flux.std() < 1e-6 or flux.size <= hi:
        return 0.0
    ac = np.correlate(flux, flux, "full")[flux.size - 1:]
    return float(ac[lo:hi].max() / (ac[0] + 1e-9))


def moving_tones(samples: np.ndarray, rate: int = RATE) -> tuple[float, float, float]:
    """(share of tonal frames, share of their peaks gone half a second later, beat regularity): the second music
    signal, for songs whose notes move too much to be held."""
    import numpy as np

    if samples.size < FFT * 2:
        return 0.0, 0.0, 0.0
    window = np.hanning(FFT).astype(np.float32)
    freqs = np.fft.rfftfreq(FFT, 1 / rate)
    band = np.where((freqs > 100.0) & (freqs < HIGH_HZ))[0]
    lo, hi = max(0, band[0] - NEIGHBOURS), min(freqs.size, band[-1] + NEIGHBOURS + 1)
    frames = list(range(0, samples.size - FFT, HOP))
    peaks = []
    for i in range(0, len(frames), _CHUNK):
        block = np.stack([samples[s:s + FFT] * window for s in frames[i:i + _CHUNK]])
        db = 20 * np.log10(np.abs(np.fft.rfft(block, axis=1))[:, lo:hi] + 1e-7)
        padded = np.pad(db, ((0, 0), (NEIGHBOURS, NEIGHBOURS)), mode="edge")
        floor = np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * NEIGHBOURS + 1, axis=1), axis=-1)
        b = db[:, band - lo]
        over = (b - floor[:, band - lo]) > TONE_OVER_DB
        peaks.append(over & (np.roll(b, 1, axis=1) < b) & (np.roll(b, -1, axis=1) <= b))
    peak = np.concatenate(peaks)
    tonal = peak.sum(axis=1) >= TONE_PEAKS
    near = np.zeros_like(peak)
    for shift in (-2, -1, 0, 1, 2):
        near |= np.roll(peak, shift, axis=1)
    lag = max(1, round(0.5 * rate / HOP))
    moved = [1 - (peak[t] & near[t - lag]).sum() / max(1, peak[t].sum())
             for t in range(lag, peak.shape[0]) if tonal[t] and tonal[t - lag]]
    return float(tonal.mean()), float(np.mean(moved)) if moved else 0.0, _beat(samples, rate)


def is_music(samples: np.ndarray, notes: int | None = None, rate: int = RATE) -> bool:
    """Held notes (a pad, strings, a drone), or tones that keep moving over a beat (a song with vocals and drums)."""
    if (notes if notes is not None else held_notes(samples, rate)) >= MUSIC_MIN_NOTES:
        return True
    tonal, moved, beat = moving_tones(samples, rate)
    return tonal >= TONAL_SHARE and moved >= MOVED_SHARE and beat >= BEAT_MIN


def measure(path: Path) -> "TakeSound":
    """The clip's sound measured; an unreadable or soundless clip is a ``TakeSound`` with no level and no music."""
    from backend_service.storyboard.models import TakeSound

    samples = load(path)
    if samples is None:
        return TakeSound()
    rms, peak = level(samples)
    if rms is None:
        return TakeSound()
    usable = samples.size - samples.size % (LEVEL_RATE // RATE)
    low = samples[:usable].reshape(-1, LEVEL_RATE // RATE).mean(axis=1)  # 48 to 16 kHz
    notes = held_notes(low)
    return TakeSound(rmsDb=rms, peakDb=peak, heldNotes=notes, music=is_music(low, notes))


def measure_take(folder: Path, take: "Take") -> None:
    """Measure ``take``'s clip into ``take.sound`` (a take with no clip is left as it is)."""
    if not take.clip:
        return
    take.sound = measure(media.inside(folder, take.clip))


SPEECH_TARGET_RMS_DB = -14.0  # a clip that says its own lines (D0260) sits at the spoken lines' level (audio_level)


def says_lines(shot: "Shot", take: "Take | None") -> bool:
    """The clip says at least one of the shot's lines itself (D0260): its sound is the dialogue."""
    from backend_service.storyboard.clip_lines import carried

    return take is not None and take.speech is not None and any(carried(shot, line, take) for line in shot.lines)


def level_gain(sound: "TakeSound | None", target: float = TARGET_RMS_DB) -> float:
    """The dB that brings this sound to ``target`` within the limits; 0 when it was not measured."""
    if sound is None or sound.rmsDb is None:
        return 0.0
    gain = min(max(target - sound.rmsDb, -MAX_CUT_DB), MAX_BOOST_DB)
    if sound.peakDb is not None:
        gain = min(gain, max(PEAK_CEILING_DB - sound.peakDb, -MAX_CUT_DB))
    return round(gain, 1)


def music_muted(shot: "Shot", take: "Take | None" = None) -> bool:
    """The shot's clip had music in its own sound and the shot does not keep it: the film mutes that sound. A clip
    that says its own lines is never muted (D0260): its sound is the dialogue, and speech can read as tonal."""
    take = take if take is not None else shot.active()
    return (take is not None and take.sound is not None and take.sound.music and take.origin != "upload"
            and not shot.keepClipMusic and not says_lines(shot, take))


def native_db(project: "Project", shot: "Shot") -> float:
    """The gain the render gives the shot's own sound: muted for music, else the shot's own level plus the levelling
    (a shot muted under a song, at -60 dB, stays muted)."""
    take = shot.active()
    if music_muted(shot, take):
        return -math.inf
    base = float(shot.nativeSoundDb)
    if base <= -60 or not project.export.sound.levelClips or take is None:
        return base
    target = SPEECH_TARGET_RMS_DB if says_lines(shot, take) else TARGET_RMS_DB  # its speech at the lines' level
    return round(min(max(base + level_gain(take.sound, target), -96.0), 24.0), 2)


def unmeasured(project: "Project") -> list[tuple["Shot", "Take"]]:
    """The shots whose clip in use was never measured."""
    out = []
    for shot in project.shots:
        take = shot.active()
        if take is not None and take.clip and take.sound is None:
            out.append((shot, take))
    return out
