"""E2E phase 8: Voice I/O (STT, TTS, Library). ``suite`` is the suite module (helpers, result types, capability probe)."""

from __future__ import annotations

import base64
import json
import time
from typing import Any

from e2e_phases import phase_08_speech
from e2e_phases import d0150_rows as _d0150
from e2e_phases import rtx4090_pass as _rtx4090
from e2e_phases import voice_cancel as _voice_cancel


def run(cap: Any, suite: Any) -> Any:
    phase = suite.PhaseResult(phase=8, name="Voice I/O")
    if not cap.backend_reachable:
        phase.status = "skip"
        phase.checks.append(suite.CheckResult("phase 8", "skip", reason="backend not reachable"))
        return phase

    runtime_payload: dict[str, Any] = {}
    synth_result: dict[str, bytes | None] = {"wav": None}

    def _runtime():
        code, body = suite._voice_http("GET", "/api/voice/runtime", timeout=20.0)
        if code == 404:
            return "skip", "voice routes not present in this build", {}
        if code != 200:
            return "fail", f"voice runtime HTTP {code}", {}
        runtime_payload.update(json.loads(body.decode("utf-8")))
        return "pass", "", {
            "sttAvailable": runtime_payload.get("sttAvailable"),
            "ttsAvailable": runtime_payload.get("ttsAvailable"),
            "ttsModelInstalled": runtime_payload.get("ttsModelInstalled"),
        }

    def _synthesize():
        if not runtime_payload.get("ttsAvailable"):
            return "skip", "TTS backend not installed", {}
        if runtime_payload.get("ttsModelInstalled") is False:
            return "skip", "Kokoro model not downloaded (won't pull 350 MB in a test run)", {}
        payload = json.dumps(
            {"text": "End to end voice check.", "voice": "af_heart", "speed": 1.0}
        ).encode("utf-8")
        code, body = suite._voice_http(
            "POST", "/api/voice/synthesize", body=payload,
            content_type="application/json", timeout=180.0,
        )
        if code != 200:
            return "fail", f"synthesize HTTP {code}: {body[:160]!r}", {}
        if body[:4] != b"RIFF":
            return "fail", "synthesize response is not a WAV (no RIFF magic)", {}
        synth_result["wav"] = body
        return "pass", "", {"wavBytes": len(body)}

    # The mlx-audio Nemotron 3.5 ASR row belongs to the MLX lane; Windows / Linux
    # offer it only through the speech-to-text GPU add-on (transformers-asr) and
    # must not offer an id they cannot run.
    def _nemotron_asr_listed():
        models = runtime_payload.get("sttModels") or []
        row = next((m for m in models if m.get("key") == "nemotron-3.5-asr"), None)
        on_mlx_lane = any(m.get("backend") in ("parakeet-mlx", "mlx-whisper") for m in models)
        if on_mlx_lane and row is None:
            return "fail", "Nemotron 3.5 ASR missing from the MLX voice lane", {}
        if not on_mlx_lane and row is not None and row.get("backend") != "transformers-asr":
            return "fail", "Nemotron 3.5 ASR offered on a lane that cannot run it", {}
        return ("pass" if row else "skip"), ("" if row else "portable lane without the speech-to-text GPU add-on"), {}

    # Cohere Transcribe 2 and its Nano run on both lanes: mlx-audio on the Mac, Transformers on an NVIDIA GPU. The
    # listing is always checked; the Kokoro clip is transcribed with word times when one of them is downloaded.
    def _cohere_asr():
        models = runtime_payload.get("sttModels") or []
        rows = [m for m in models if str(m.get("key")).startswith("cohere-transcribe-2.0")]
        offered = any(m.get("backend") in ("parakeet-mlx", "transformers-asr") for m in models)
        if offered != (len(rows) == 2):
            return "fail", f"Cohere Transcribe 2: {len(rows)} rows listed, GPU or Mac lane: {offered}", {}
        if not offered:
            return "skip", "portable lane without the speech-to-text GPU add-on", {}
        ready = [m for m in rows if m.get("installed") and not m.get("gpuFacts")]
        wav = synth_result["wav"]
        if not ready or wav is None:
            return "skip", "listed; no Cohere model downloaded, or no Kokoro clip", {}
        boundary = "----chaosengine-e2e-cohere"
        code, resp = suite._voice_http(
            "POST", "/api/voice/transcribe", body=_multipart(boundary, wav, {"model": ready[-1]["id"], "words": "true"}),
            content_type=f"multipart/form-data; boundary={boundary}", timeout=600.0,
        )
        if code != 200:
            return "fail", f"Cohere transcribe HTTP {code}: {resp[:200]!r}", {}
        reply = json.loads(resp.decode("utf-8"))
        words = [w for s in reply.get("segments", []) for w in s.get("words", [])]
        if "voice" not in str(reply.get("text")).lower() or not words:
            return "fail", f"Cohere transcribe: {str(reply.get('text'))[:80]!r}, {len(words)} words timed", {}
        return "pass", "", {"model": ready[-1]["id"], "words": len(words)}

    # Speech-to-text on the NVIDIA GPU (stt-gpu add-on): Qwen3-ASR, Parakeet,
    # Nemotron ASR, Granite Speech and Nemotron Transcribe through Transformers
    # in the ASR worker. Transcribes the Kokoro clip with the first downloaded
    # GPU row that fits this GPU; skips with the reason when any part is absent.
    def _stt_gpu():
        if runtime_payload.get("lane") == "mlx":
            return "skip", "MLX lane: dictation runs on MLX here", {}
        addon = next((e for e in runtime_payload.get("extras") or [] if e.get("id") == "stt-gpu"), None)
        if addon is None:
            return "skip", "speech-to-text GPU add-on not offered here (no NVIDIA GPU)", {}
        if not addon.get("installed"):
            return "skip", "speech-to-text GPU add-on not installed", {}
        rows = runtime_payload.get("sttModels") or []
        gpu_rows = [m for m in rows if m.get("backend") == "transformers-asr"]
        keys = {m.get("key") for m in gpu_rows}
        missing = {"qwen3-asr-1.7b", "qwen3-asr-0.6b", "parakeet-tdt-v3", "nemotron-3.5-asr", "fluid-speech-pro",
                   "cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"} - keys
        if not gpu_rows and runtime_payload.get("updateAvailable"):
            return "skip", "speech-to-text GPU add-on is from an earlier version (Voice > Models > Update)", {}
        if missing:
            return "fail", f"GPU dictation rows missing: {sorted(missing)}", {}
        if not any(m.get("backend") == "faster-whisper" for m in rows):
            return "fail", "Whisper (faster-whisper) is no longer offered beside the GPU rows", {}
        ready = [m for m in gpu_rows if m.get("installed") and not m.get("gpuFacts")]
        if not ready:
            return "skip", "no GPU dictation model downloaded (won't pull one in a test run)", {}
        wav = synth_result["wav"]
        if wav is None:
            return "skip", "no Kokoro clip to transcribe", {}
        boundary = "----chaosengine-e2e-stt-gpu"
        started = time.time()
        code, resp = suite._voice_http(
            "POST", "/api/voice/transcribe", body=_multipart(boundary, wav, {"model": ready[0]["id"]}),
            content_type=f"multipart/form-data; boundary={boundary}", timeout=600.0,
        )
        if code != 200:
            return "fail", f"GPU transcribe HTTP {code}: {resp[:200]!r}", {}
        payload = json.loads(resp.decode("utf-8"))
        text = str(payload.get("text") or "")
        if payload.get("model") != ready[0]["id"] or "voice" not in text.lower():
            return "fail", f"GPU transcribe answered {payload.get('model')!r}: {text[:80]!r}", {}
        detail = {"model": ready[0]["id"], "transcript": text[:60], "wallS": round(time.time() - started, 1)}
        # Word timings (FU-270): the model's own (Parakeet, Nemotron ASR) or the forced aligner's (the audio LLMs, once
        # the aligner repo is downloaded); without the aligner the reply says so and still gives the text.
        code, resp = suite._voice_http(
            "POST", "/api/voice/transcribe", body=_multipart(boundary, wav, {"model": ready[0]["id"], "words": "true"}),
            content_type=f"multipart/form-data; boundary={boundary}", timeout=600.0,
        )
        if code != 200:
            return "fail", f"GPU transcribe with words HTTP {code}: {resp[:200]!r}", {}
        reply = json.loads(resp.decode("utf-8"))
        words = [w for s in reply.get("segments", []) for w in s.get("words", [])]
        if words:
            starts = [w["start"] for w in words]
            if starts != sorted(starts) or any(w["end"] < w["start"] for w in words):
                return "fail", "GPU word timings are not in order", {}
            detail["words"] = len(words)
        elif "forced aligner" not in str(reply.get("note") or ""):
            return "fail", f"GPU transcribe with words gave no words and no reason: {reply.get('note')!r}", {}
        # Speaker labels: each speaker turn is transcribed on its own.
        two = _two_voice_clip() if runtime_payload.get("speakersAvailable") else None
        if two is not None:
            code, resp = suite._voice_http(
                "POST", "/api/voice/transcribe",
                body=_multipart(boundary, two, {"model": ready[0]["id"], "speakers": "true"}),
                content_type=f"multipart/form-data; boundary={boundary}", timeout=600.0,
            )
            if code != 200:
                return "fail", f"GPU transcribe with speakers HTTP {code}: {resp[:200]!r}", {}
            labels = {s.get("speaker") for s in json.loads(resp.decode("utf-8")).get("segments", [])} - {None}
            if len(labels) != 2:
                return "fail", f"GPU transcribe with speakers: expected 2 speakers, got {sorted(labels)}", {}
            detail["speakers"] = 2
        return "pass", "", detail

    def _stt_installed() -> list[dict[str, Any]]:
        return [
            m for m in (runtime_payload.get("sttModels") or [])
            if m.get("installed") and m.get("backendInstalled") is not False and not m.get("gpuFacts")
        ]

    def _transcribe():
        if not runtime_payload.get("sttAvailable"):
            return "skip", "STT backend not installed", {}
        installed = _stt_installed()
        if not installed:
            return "skip", "no STT model downloaded (won't pull one in a test run)", {}
        wav = synth_result["wav"] or suite._silence_wav()
        boundary = "----chaosengine-e2e-voice"
        body = b"".join([
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="audio"; filename="clip.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8"),
            wav,
            (
                f"\r\n--{boundary}\r\n"
                'Content-Disposition: form-data; name="model"\r\n\r\n'
                f"{installed[0]['id']}\r\n"
                f"--{boundary}--\r\n"
            ).encode("utf-8"),
        ])
        code, resp = suite._voice_http(
            "POST", "/api/voice/transcribe", body=body,
            content_type=f"multipart/form-data; boundary={boundary}", timeout=300.0,
        )
        if code != 200:
            return "fail", f"transcribe HTTP {code}: {resp[:160]!r}", {}
        payload = json.loads(resp.decode("utf-8"))
        if "text" not in payload:
            return "fail", "transcribe response missing 'text' key", {}
        return "pass", "", {
            "transcript": str(payload["text"])[:60],
            "usedSynthesizedClip": synth_result["wav"] is not None,
        }

    def _multipart(boundary: str, wav: bytes, fields: dict[str, str]) -> bytes:
        parts = [
            (
                f"--{boundary}\r\n"
                'Content-Disposition: form-data; name="audio"; filename="clip.wav"\r\n'
                "Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8") + wav + b"\r\n"
        ]
        for key, value in fields.items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode("utf-8"))
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        return b"".join(parts)

    def _two_voice_clip() -> bytes | None:
        """Two Kokoro voices one after the other, as one WAV."""
        import io
        import wave as wave_module

        frames, rate = [], 24000
        for text, voice in (
            ("Good morning everyone, let us start the planning meeting now.", "am_adam"),
            ("Thanks Adam, I will finish the budget report by Friday afternoon.", "af_heart"),
        ):
            payload = json.dumps({"text": text, "voice": voice}).encode("utf-8")
            code, body = suite._voice_http("POST", "/api/voice/synthesize", body=payload, content_type="application/json", timeout=180.0)
            if code != 200:
                return None
            with wave_module.open(io.BytesIO(body)) as handle:
                rate = handle.getframerate()
                frames.append(handle.readframes(handle.getnframes()))
                frames.append(b"\x00\x00" * (rate // 2))
        buffer = io.BytesIO()
        with wave_module.open(buffer, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(b"".join(frames))
        return buffer.getvalue()

    def _library():
        """Transcribe two voices with speaker labels into the Library, rename a
        speaker, export MP3, then delete the item."""
        if not runtime_payload.get("sttAvailable") or not runtime_payload.get("ttsAvailable"):
            return "skip", "voice runtime not installed", {}
        speakers = bool(runtime_payload.get("speakersAvailable"))
        wav = _two_voice_clip()
        if wav is None:
            return "fail", "could not synthesize the two-voice clip", {}
        boundary = "----chaosengine-e2e-library"
        fields = {"save": "true", "words": "true"}
        # The GPU dictation rows give no word timings (segment times only): use Whisper here when it is downloaded.
        rows = runtime_payload.get("sttModels") or []
        default = next((m for m in rows if m.get("default")), {})
        whisper = next((m for m in rows if m.get("backend") == "faster-whisper" and m.get("installed")), None)
        if default.get("backend") == "transformers-asr" and whisper:
            fields["model"] = whisper["id"]
        if speakers:
            fields["speakers"] = "true"
        code, resp = suite._voice_http(
            "POST", "/api/voice/transcribe", body=_multipart(boundary, wav, fields),
            content_type=f"multipart/form-data; boundary={boundary}", timeout=600.0,
        )
        if code != 200:
            return "fail", f"transcribe HTTP {code}: {resp[:200]!r}", {}
        result = json.loads(resp.decode("utf-8"))
        item_id = result.get("libraryId")
        if not item_id:
            return "fail", "transcribe with save returned no libraryId", {}
        try:
            labels = {s.get("speaker") for s in result.get("segments", [])}
            if speakers and len(labels - {None}) != 2:
                return "fail", f"expected 2 speakers, got {sorted(labels, key=str)}", {}
            if not any(s.get("words") for s in result.get("segments", [])):
                return "fail", "no word timings in the transcript", {}
            payload = json.dumps({"speakers": {"0": "Adam"}, "title": "e2e library check"}).encode("utf-8")
            code, body = suite._voice_http("POST", f"/api/voice/library/{item_id}", body=payload, content_type="application/json", timeout=15.0)
            if code != 200 or json.loads(body.decode("utf-8")).get("speakers") != {"0": "Adam"}:
                return "fail", f"library update HTTP {code}", {}
            code, body = suite._voice_http("GET", "/api/voice/library?q=budget", timeout=15.0)
            if code != 200 or item_id not in [i.get("id") for i in json.loads(body.decode("utf-8")).get("items", [])]:
                return "fail", "saved transcript missing from a Library search", {}
            code, body = suite._voice_http("GET", f"/api/voice/library/{item_id}/audio?format=mp3", timeout=120.0)
            if code != 200 or not (body[:3] == b"ID3" or body[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2")):
                return "fail", f"MP3 export HTTP {code}", {}
            return "pass", "", {"speakers": len(labels - {None}), "segments": len(result.get("segments", [])), "mp3Bytes": len(body)}
        finally:
            suite._voice_http("DELETE", f"/api/voice/library/{item_id}", timeout=15.0)

    def _translate():
        """Spanish speech comes back in English with a model trained to translate."""
        if not runtime_payload.get("sttAvailable") or not runtime_payload.get("ttsAvailable"):
            return "skip", "voice runtime not installed", {}
        model = next(
            (m for m in runtime_payload.get("sttModels") or [] if m.get("translate") and m.get("installed")), None
        )
        if model is None:
            return "skip", "no installed model can translate (Whisper Small or Base)", {}
        payload = json.dumps({"text": "Hola, me llamo Dora. Hoy vamos a la playa con mis amigos.", "voice": "ef_dora"}).encode("utf-8")
        code, wav = suite._voice_http("POST", "/api/voice/synthesize", body=payload, content_type="application/json", timeout=180.0)
        if code != 200:
            return "fail", f"synthesize HTTP {code}", {}
        boundary = "----chaosengine-e2e-translate"
        code, resp = suite._voice_http(
            "POST", "/api/voice/transcribe", body=_multipart(boundary, wav, {"model": model["id"], "task": "translate"}),
            content_type=f"multipart/form-data; boundary={boundary}", timeout=600.0,
        )
        if code != 200:
            return "fail", f"translate HTTP {code}: {resp[:200]!r}", {}
        text = json.loads(resp.decode("utf-8")).get("text", "")
        if "Dora" not in text or any(word in text.lower() for word in ("hola", "playa", "amigos")):
            return "fail", f"not translated to English: {text!r}", {}
        return "pass", "", {"model": model["id"], "text": text[:80]}

    # FU-092 regression guard: the STT list must only offer weights this
    # host's backend can read — never MLX ids on Windows/Linux.
    def _stt_sources():
        rows = runtime_payload.get("sttModels") or []
        if not rows:
            return "skip", "no STT rows reported", {}
        plat = runtime_payload.get("platform")
        wrong = [
            r.get("id") for r in rows
            if (plat != "apple_silicon" and str(r.get("id", "")).startswith("mlx-community/"))
            or (plat == "apple_silicon" and r.get("backend") == "faster-whisper")
        ]
        if wrong:
            return "fail", f"STT rows not runnable on {plat}: {wrong}", {}
        return "pass", "", {"platform": plat, "rows": [r.get("id") for r in rows]}

    def _stt_rejects_unknown_model():
        boundary = "----chaosengine-e2e-voice-bad"
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="audio"; filename="clip.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("utf-8") + suite._silence_wav() + (
            f"\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="model"\r\n\r\n'
            "/etc/passwd\r\n"
            f"--{boundary}--\r\n"
        ).encode("utf-8")
        code, _resp = suite._voice_http(
            "POST", "/api/voice/transcribe", body=body,
            content_type=f"multipart/form-data; boundary={boundary}", timeout=30.0,
        )
        if code == 404:
            return "skip", "voice routes not present in this build", {}
        return ("pass", "", {}) if code == 400 else ("fail", f"expected 400, got {code}", {})

    def _speak_stream():
        if not runtime_payload.get("ttsAvailable"):
            return "skip", "TTS backend not installed", {}
        if runtime_payload.get("ttsModelInstalled") is False:
            return "skip", "Kokoro quick voices not installed (an optional add-on, D-75)", {}
        payload = json.dumps({"text": "First sentence. Second sentence.", "voice": "af_heart"}).encode("utf-8")
        code, body = suite._voice_http(
            "POST", "/api/voice/speak/stream", body=payload,
            content_type="application/json", timeout=180.0,
        )
        if code != 200:
            return "fail", f"speak stream HTTP {code}", {}
        events = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
        sentences = [e for e in events if "audio" in e]
        if any("error" in e for e in events):
            return "fail", f"speak stream error: {events}", {}
        if len(sentences) != 2 or events[-1] != {"done": True}:
            return "fail", f"expected 2 sentences then done, got {len(sentences)}", {}
        if base64.b64decode(sentences[0]["audio"])[:4] != b"RIFF":
            return "fail", "speak stream audio is not a WAV", {}
        return "pass", "", {"sentences": len(sentences)}

    def _chat_voice_any():
        """D-72, D-75: settings refuse an unknown chat voice; a call with a voice that cannot speak is read by the
        fallback voice (Kokoro's Heart by default, with a note first). Uses only the Kokoro voice: nothing is
        downloaded. Skipped when Kokoro is not installed or another fallback is set (``_kokoro_optional`` covers
        the no-fallback answer)."""
        if not runtime_payload.get("ttsAvailable") or runtime_payload.get("ttsModelInstalled") is False:
            return "skip", "Kokoro quick voices not installed", {}
        if (runtime_payload.get("settings") or {}).get("fallbackVoice", "af_heart") != "af_heart":
            return "skip", "another fallback voice is set (not changed by the suite)", {}
        bad = json.dumps({"callVoice": "qwen3:Nobody"}).encode("utf-8")
        code, _resp = suite._voice_http("POST", "/api/voice/settings", body=bad, content_type="application/json", timeout=30.0)
        if code != 400:
            return "fail", f"unknown call voice: expected 400, got {code}", {}
        payload = json.dumps({"text": "One sentence.", "voice": "design", "use": "call"}).encode("utf-8")
        code, body = suite._voice_http("POST", "/api/voice/speak/stream", body=payload, content_type="application/json", timeout=180.0)
        if code != 200:
            return "fail", f"speak stream HTTP {code}", {}
        events = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
        if not events or "note" not in events[0] or not any("audio" in e for e in events) or events[-1] != {"done": True}:
            return "fail", f"expected a note, Kokoro audio, then done: {events[:2]}", {}
        return "pass", "", {"note": events[0]["note"][:80]}

    def _vad_turn():
        """Conversation mode's turn detector: silence, speech, silence."""
        if not runtime_payload.get("vadAvailable"):
            return "skip", "voice runtime has no turn detector (update it from Voice > Models)", {}
        if not runtime_payload.get("ttsAvailable") or runtime_payload.get("ttsModelInstalled") is False:
            return "skip", "Kokoro quick voices not installed (used to make the speech)", {}
        payload = json.dumps({"text": "This is a voice call check.", "voice": "af_heart"}).encode("utf-8")
        code, body = suite._voice_http("POST", "/api/voice/synthesize", body=payload, content_type="application/json", timeout=180.0)
        if code != 200:
            return "fail", f"synthesize HTTP {code}", {}
        import array
        import io
        import wave as wave_module

        with wave_module.open(io.BytesIO(body)) as handle:
            rate = handle.getframerate()
            speech = array.array("h", handle.readframes(handle.getnframes()))
        # Resample to 16 kHz (nearest sample is enough for a VAD check).
        step = rate / 16000
        resampled = array.array("h", (speech[int(i * step)] for i in range(int(len(speech) / step))))
        silence = array.array("h", [0] * 16000)
        audio = silence + resampled + silence
        probs: list[float] = []
        for start in range(0, len(audio), 4096):
            chunk = audio[start:start + 4096].tobytes()
            req = json.dumps({"session": "e2e", "pcm": base64.b64encode(chunk).decode("ascii"), "reset": start == 0}).encode("utf-8")
            code, body = suite._voice_http("POST", "/api/voice/vad", body=req, content_type="application/json", timeout=60.0)
            if code != 200:
                return "fail", f"vad HTTP {code}: {body[:200]!r}", {}
            probs += json.loads(body.decode("utf-8"))["probs"]
        lead = probs[: 16000 // 512 - 2]
        speech_frames = sum(1 for p in probs if p >= 0.5)
        if max(lead, default=1.0) >= 0.5:
            return "fail", "speech detected in leading silence", {}
        if speech_frames < 10:
            return "fail", f"only {speech_frames} speech frames detected", {}
        return "pass", "", {"frames": len(probs), "speechFrames": speech_frames}

    def _kokoro_optional():
        """D-75, without changing anything: Kokoro is listed as a runtime add-on whose state matches its files, the
        Fallback voice setting refuses an unknown voice and "Describe a voice", and with Kokoro absent and the default
        fallback a read-aloud request answers 409 in plain words instead of switching voice."""
        if not runtime_payload:
            return "skip", "voice routes not present in this build", {}
        extras = {e.get("id"): e for e in runtime_payload.get("extras", [])}
        if "kokoro" not in extras:
            return "fail", "the runtime does not list the Kokoro add-on", {}
        if bool(extras["kokoro"].get("installed")) != bool(runtime_payload.get("ttsModelInstalled")):
            return "fail", "the Kokoro add-on state does not match its files", {}
        settings = runtime_payload.get("settings") or {}
        if "fallbackVoice" not in settings:
            return "fail", "settings lack fallbackVoice", {}
        for bad in ("qwen3:Nobody", "design"):
            code, _resp = suite._voice_http("POST", "/api/voice/settings", body=json.dumps({"fallbackVoice": bad}).encode("utf-8"),
                                      content_type="application/json", timeout=30.0)
            if code != 400:
                return "fail", f"fallbackVoice {bad!r}: expected 400, got {code}", {}
        detail = {"kokoroInstalled": bool(extras["kokoro"].get("installed")), "fallbackVoice": settings.get("fallbackVoice")}
        if not extras["kokoro"].get("installed") and settings.get("fallbackVoice") in ("af_heart", ""):
            payload = json.dumps({"text": "One sentence.", "voice": "af_heart"}).encode("utf-8")
            code, body = suite._voice_http("POST", "/api/voice/speak/stream", body=payload, content_type="application/json", timeout=60.0)
            if code != 409 or b"no fallback voice is set" not in body:
                return "fail", f"no Kokoro and no fallback: expected a plain 409, got {code}", {}
            detail["noFallback"] = "409"
        return "pass", "", detail

    def _settings_roundtrip():
        code, body = suite._voice_http("GET", "/api/voice/settings", timeout=15.0)
        if code != 200:
            return "fail", f"settings HTTP {code}", {}
        before = json.loads(body.decode("utf-8"))
        payload = json.dumps({"speed": before.get("speed", 1.0)}).encode("utf-8")
        code, body = suite._voice_http("POST", "/api/voice/settings", body=payload, content_type="application/json", timeout=15.0)
        if code != 200:
            return "fail", f"settings save HTTP {code}", {}
        return "pass", "", {"keys": sorted(json.loads(body.decode("utf-8")))}

    (
        _speech_model_catalog,
        _speak_each_wave2_model,
        _speak_qwen_on_the_gpu,
        _speak_and_clone_wave2_on_the_gpu,
        _clone_needs_a_permission_record,
    ) = phase_08_speech.checks(suite)


    def _delete_route_contract():
        """D-73 delete routes, without deleting anything: unknown keys are refused, every listed speech model has a
        delete plan (what goes, what another downloaded model keeps), an unknown add-on is refused, and the runtime
        payload names its parts and what is in memory."""
        code, _ = suite._voice_http("POST", "/api/voice/clone/models/delete", body=b'{"key": "not-a-model"}', content_type="application/json", timeout=20.0)
        if code == 404 and not runtime_payload:
            return "skip", "voice routes not present in this build", {}
        if code != 404:
            return "fail", f"unknown speech model delete: expected 404, got {code}", {}
        code, _ = suite._voice_http("POST", "/api/voice/stt/delete", body=b'{"key": "not-a-model"}', content_type="application/json", timeout=20.0)
        if code != 404:
            return "fail", f"unknown dictation model delete: expected 404, got {code}", {}
        code, _ = suite._voice_http("POST", "/api/voice/extras/remove", body=b'{"extra": "not-an-add-on"}', content_type="application/json", timeout=20.0)
        if code != 400:
            return "fail", f"unknown add-on removal: expected 400, got {code}", {}
        code, body = suite._voice_http("GET", "/api/voice/models", timeout=20.0)
        if code != 200:
            return "fail", f"voice models HTTP {code}", {}
        listing = json.loads(body.decode("utf-8"))
        if "kokoro" not in listing or any("fit" not in row for row in listing.get("models", [])):
            return "fail", "speech model list lacks fit or the Kokoro row", {}
        plans = 0
        for row in listing.get("models", []):
            code, body = suite._voice_http("GET", f"/api/voice/clone/models/delete-plan?key={row['key']}", timeout=60.0)
            plan = json.loads(body.decode("utf-8")) if code == 200 else {}
            if code != 200 or not {"remove", "kept", "watermark", "sizeGb"} <= set(plan):
                return "fail", f"{row['key']}: delete plan HTTP {code}", {}
            plans += 1
        if runtime_payload.get("installed") and not {"parts", "inMemory"} <= set(runtime_payload):
            return "fail", "runtime payload lacks parts or inMemory", {}
        return "pass", "", {"plans": plans}

    for name, fn in [
        ("voice-runtime", _runtime), ("voice delete routes (no delete)", _delete_route_contract), ("stt platform sources", _stt_sources),
        ("speech model catalog", _speech_model_catalog), ("speak with each wave-2 model", _speak_each_wave2_model), ("speak with Qwen3-TTS on the GPU", _speak_qwen_on_the_gpu),
        ("speak and clone with Chatterbox, VoxCPM2 and Orpheus on the GPU", _speak_and_clone_wave2_on_the_gpu),
        ("wave-2 clone needs a permission record", _clone_needs_a_permission_record),
        ("voice settings", _settings_roundtrip), ("read-aloud stream", _speak_stream),
        ("chat voice: any voice, fallback voice", _chat_voice_any),
        ("Kokoro optional add-on and fallback setting", _kokoro_optional),
        ("voice call turn detector", _vad_turn),
        ("stt rejects unknown model", _stt_rejects_unknown_model),
        ("synthesize smoke", _synthesize),
        ("Nemotron 3.5 ASR listed", _nemotron_asr_listed), ("transcribe smoke", _transcribe),
        ("Cancel ends a waiting speech or the running transcript, and nothing else (SND-04, SND-10)",
         lambda: _voice_cancel.check(suite, next((m["id"] for m in _stt_installed()), None), synth_result["wav"])),
        ("stt on the NVIDIA GPU", _stt_gpu), ("Cohere Transcribe 2", _cohere_asr), ("library with speaker labels", _library),
        ("Fluid Speech Pro word times (D0150; live when installed)",
         lambda: _d0150.fluid_dictation(suite, synth_result["wav"])),
        ("Word timings row where the GPU dictation rows are (D-101)", lambda: _rtx4090.aligner_row(suite)),
        ("speech rows carry their lanes so a PC folds the Mac-only ones (D-102 A)",
         lambda: _rtx4090.speech_rows_carry_lanes(suite)),
        ("translate to English", _translate),
    ]:
        phase.checks.append(suite._check(name, fn))
    fails = [c for c in phase.checks if c.status == "fail"]
    phase.status = "fail" if fails else (
        "skip" if all(c.status == "skip" for c in phase.checks) else "pass"
    )
    return phase
