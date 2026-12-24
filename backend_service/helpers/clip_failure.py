"""What a clip or an upscale that failed for lack of memory says: the plain sentence pictures use (``run_failure``) in
its own words, then what the engine said.
"""

from __future__ import annotations

from backend_service.helpers.run_failure import memory_failure

_PICTURE_ADVICE = "a smaller size or a smaller model"
# What ``warm_worker_client`` says when the program went away in the middle of a job; it does not know how.
_WORKER_GONE = "worker exited. See"


def with_advice(exc: BaseException, detail: str, *, upscale: bool = False) -> str:
    """``detail`` with the sentence for a memory failure in front of it; any other failure is only ``detail``."""
    sentence = memory_failure(exc)
    if sentence is None and _WORKER_GONE in str(exc):
        sentence = ("The engine stopped in the middle of the run, which often means that there was not enough memory. "
                    f"Choose {_PICTURE_ADVICE}, or close other apps, then try again.")
    if sentence is None:
        return detail
    if upscale:
        sentence = sentence.replace("make this picture", "upscale this video")
    else:
        sentence = sentence.replace("make this picture", "make this clip").replace(
            _PICTURE_ADVICE, "a smaller size, a shorter clip or a smaller model")
    return f"{sentence}\n\n{detail}"
