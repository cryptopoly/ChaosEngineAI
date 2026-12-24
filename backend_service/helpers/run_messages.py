"""The line a running picture, clip or track shows, as a key and its values for the page (``runPhase`` texts).

The engines write these lines in about ten files and hand them to the tracker as plain English. A line is recognised here,
in the one place every snapshot passes, so that no engine changes and a line nobody listed is only shown in English.
``tests/test_run_messages.py`` checks that the lines of the engines are listed, and that the page has the same words.
"""

from __future__ import annotations

import re
from string import Formatter
from typing import Any

# Key -> the English line. The first that fits counts, so the lines with only a name in them stand last.
MESSAGES = {
    "cancelling": "Cancelling...",
    "starting": "Starting",
    "takeOf": "Take {n} of {total}: {rest}",
    "withTake": "{rest} (take {n} of {total})",
    "take": "Take {n} of {total}",
    "encodingPrompt": "Encoding prompt",
    "readingPrompt": "Reading the prompt",
    "encodingVocal": "Encoding the vocal clip",
    "encodingMp4": "Encoding mp4",
    "diffusingImage": "Diffusing image",
    "diffusingImages": "Diffusing {n} images",
    "diffusingFrames": "Diffusing {n} frames",
    "diffusing": "Diffusing",
    "denoising": "Denoising",
    "denoisingVocal": "Denoising against the vocal",
    "composing": "Composing",
    "upscaling": "Upscaling",
    "upscaledTwoStage": "LTX two-stage spatial upscale applied.",
    "interpolating": "Interpolating {factor}x frames",
    "decodingPixels": "Decoding pixels",
    "decodingImage": "Decoding image",
    "decodingVideo": "Decoding video",
    "decodingAudio": "Decoding audio",
    "scoringMouth": "Scoring the mouth against the vocal",
    "savingGallery": "Saving to gallery",
    "savingImage": "Saving image",
    "saving": "Saving",
    "loadingFirst": "Loading the model. The first start prepares it for this GPU, which takes 2 to 20 minutes.",
    "loadingTheModel": "Loading the model",
    "loadingModel": "Loading model",
    "loadingGguf": "Loading GGUF transformer {file}",
    "loadingNunchaku": "Loading Nunchaku SVDQuant transformer {repo}",
    "loading4bit": "Loading {name} in 4-bit (bitsandbytes)",
    "loadingNf4": "Loading NF4 transformer (bitsandbytes)",
    "quantizing": "Quantizing {repo} transformer to {format}",
    "downloading": "Downloading {file} from {repo} (first run only)",
    "reusing": "Reusing {name}",
    "preparing": "Preparing {name}",
    "running": "Running {name}",
    "loading": "Loading {name}",
}

# A name is a model ("FLUX.1-dev") or a repository: "Loading checkpoint shards" of a library stays as it is.
_VALUES = {"n": r"\d+", "total": r"\d+", "factor": r"\d+", "name": r"[A-Z0-9].*|\S+/.+", "repo": r"\S+", "format": r"\S+"}


def _pattern(line: str) -> re.Pattern[str]:
    parts = (re.escape(text) + (f"(?P<{name}>{_VALUES.get(name, '.+')})" if name else "")
             for text, name, _spec, _conversion in Formatter().parse(line))
    return re.compile("".join(parts))


_PATTERNS = {key: _pattern(line) for key, line in MESSAGES.items()}


def run_say(message: str | None) -> dict[str, Any] | None:
    """``{"key": ..., value: ...}`` of a line, or None for one that is not listed."""
    for key, pattern in _PATTERNS.items():
        if found := pattern.fullmatch(message or ""):
            say: dict[str, Any] = {"key": key}
            for name, value in found.groupdict().items():
                say[name] = int(value) if value.isdigit() else run_say(value) if name == "rest" else value
            return say if say.get("rest", True) else None
    return None
