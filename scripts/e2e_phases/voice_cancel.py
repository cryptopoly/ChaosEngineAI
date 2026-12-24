"""E2E phase 8: Cancel ends the run it was pressed for and no other (SND-04, SND-10).

Against the running backend, with the voices and the speech-to-text model that are installed; nothing is downloaded and
nothing is saved. A long transcript runs, a speech asked for meanwhile waits behind it: its Cancel drops the speech
(499) and the transcript still ends with its text. Then the same transcript is cancelled while it runs, and the engine
is free for the next request.
"""

from __future__ import annotations

import io
import json
import threading
import time
import uuid
import wave
from typing import Any

LONG_S = 300.0  # long enough that a fast GPU still transcribes when the speech arrives
WAIT_S = 300.0


def _repeated(wav: bytes) -> bytes:
    with wave.open(io.BytesIO(wav)) as given:
        params, frames, seconds = given.getparams(), given.readframes(given.getnframes()), given.getnframes() / given.getframerate()
    out = io.BytesIO()
    with wave.open(out, "wb") as made:
        made.setparams(params)
        made.writeframes(frames * (int(LONG_S / max(seconds, 0.1)) + 1))
    return out.getvalue()


def check(suite: Any, stt_model: str | None, wav: bytes | None) -> tuple[str, str, dict[str, Any]]:
    if not stt_model:
        return "skip", "no speech-to-text model downloaded (won't pull one in a test run)", {}
    if not wav:
        return "skip", "no quick voice installed to make the speech", {}
    long, answers = _repeated(wav), {}

    def post(path: str, body: dict[str, Any], timeout: float = 30.0) -> tuple[int, dict[str, Any]]:
        code, raw = suite._voice_http("POST", path, body=json.dumps(body).encode(), content_type="application/json", timeout=timeout)
        return code, json.loads(raw.decode("utf-8"))

    def transcribe(run_id: str) -> None:
        edge = "----chaosengine-e2e-cancel"
        fields = "".join(f'--{edge}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
                         for name, value in (("runId", run_id), ("model", stt_model)))
        body = (f'{fields}--{edge}\r\nContent-Disposition: form-data; name="audio"; filename="long.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n").encode() + long + f"\r\n--{edge}--\r\n".encode()
        answers[run_id] = suite._voice_http("POST", "/api/voice/transcribe", body=body,
                                            content_type=f"multipart/form-data; boundary={edge}", timeout=900.0)

    def speak(run_id: str) -> None:
        body = json.dumps({"text": "This must not be made.", "voice": "af_heart", "runId": run_id}).encode()
        answers[run_id] = suite._voice_http("POST", "/api/voice/speak", body=body, content_type="application/json", timeout=900.0)

    def start(work: Any, name: str) -> tuple[str, threading.Thread]:
        run_id = f"e2e-{name}-{uuid.uuid4().hex}"
        thread = threading.Thread(target=work, args=(run_id,), daemon=True)
        thread.start()
        return run_id, thread

    def reached(field: str, run_id: str, ends: str) -> bool:
        """The queue shows ``run_id`` in ``field``; False when the request ``ends`` was answered first."""
        deadline = time.monotonic() + WAIT_S
        while ends not in answers and time.monotonic() < deadline:
            code, raw = suite._voice_http("GET", "/api/voice/speak/queue", timeout=20.0)
            if code == 200 and json.loads(raw.decode("utf-8")).get(field) == run_id:
                return True
            time.sleep(0.1)
        return False

    first, first_thread = start(transcribe, "file")
    if not reached("runningRunId", first, first):
        return "fail", f"the transcript did not start: {str(answers.get(first))[:160]}", {}
    speech, speech_thread = start(speak, "speech")
    if not reached("runId", speech, first):
        post("/api/voice/speak/cancel", {"runId": speech})
        return "skip", "the transcript was over before the speech could wait behind it", {}
    dropped = post("/api/voice/speak/cancel", {"runId": speech})
    speech_thread.join(WAIT_S)
    first_thread.join(900.0)
    if dropped != (200, {"cancelled": True}) or answers.get(speech, (0,))[0] != 499:
        return "fail", f"the waiting speech was not dropped: {dropped}, {str(answers.get(speech))[:160]}", {}
    if answers.get(first, (0,))[0] != 200:
        return "fail", f"the transcript ended with the speech: {str(answers.get(first))[:160]}", {}

    second, second_thread = start(transcribe, "again")
    if not reached("runningRunId", second, second):
        return "fail", f"the second transcript did not start: {str(answers.get(second))[:160]}", {}
    ended = post("/api/voice/transcribe/cancel", {"runId": second})
    second_thread.join(WAIT_S)
    if ended != (200, {"cancelled": True}) or answers.get(second, (0,))[0] != 499:
        return "fail", f"the running transcript did not end: {ended}, {str(answers.get(second))[:160]}", {}
    third, third_thread = start(speak, "after")
    third_thread.join(WAIT_S)
    if answers.get(third, (0,))[0] != 200:
        return "fail", f"the engine was not free after the cancel: {str(answers.get(third))[:160]}", {}
    return "pass", "", {"transcriptChars": len(json.loads(answers[first][1].decode("utf-8")).get("text") or "")}
