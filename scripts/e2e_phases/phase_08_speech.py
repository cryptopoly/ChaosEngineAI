"""E2E phase 8: the speech model rows and the Wave-2 speaking and cloning checks."""

from __future__ import annotations

import base64
import json
import re
from typing import Any


def checks(suite: Any) -> tuple[Any, ...]:
    models_payload: dict[str, Any] = {}

    def _speech_model_catalog():
        """Wave-2 rows (D-70): every listed row has a pinned revision, a licence, a family, controls and companions."""
        code, body = suite._voice_http("GET", "/api/voice/models", timeout=20.0)
        if code == 404:
            return "skip", "voice routes not present in this build", {}
        if code != 200:
            return "fail", f"voice models HTTP {code}", {}
        models_payload.update(json.loads(body.decode("utf-8")))
        rows = models_payload.get("models", [])
        wave2 = [r for r in rows if r.get("family") in ("chatterbox-turbo", "voxcpm2", "chatterbox", "orpheus")]
        for row in rows:
            if not re.fullmatch(r"[0-9a-f]{40}", str(row.get("revision"))):
                return "fail", f"{row.get('key')} has no pinned revision", {}
            if not (row.get("licence") or {}).get("id") or not row.get("family") or "controls" not in row:
                return "fail", f"{row.get('key')} lacks licence, family or controls", {}
            for companion in row.get("companions", []):
                if not re.fullmatch(r"[0-9a-f]{40}", str(companion.get("revision"))) or not companion.get("files"):
                    return "fail", f"{row.get('key')} companion {companion.get('repo')} is not pinned", {}
        unmeasured = suite.unmeasured_listed_rows(rows)
        if unmeasured:
            if models_payload.get("unmeasuredListed"):
                return "skip", ("CHAOSENGINE_VOICE_UNMEASURED=1 lists unmeasured rows on purpose: "
                                + ", ".join(unmeasured)), {}
            return "fail", f"{unmeasured[0]} is listed without measured numbers", {}
        return "pass", "", {"rows": len(rows), "wave2": sorted(r["key"] for r in wave2)}

    def _speak_each_wave2_model():
        """One short line per downloaded wave-2 row; the WAV comes back at the row's sample rate."""
        rows = [r for r in models_payload.get("models", []) if r.get("family") in ("chatterbox-turbo", "voxcpm2", "chatterbox", "orpheus")]
        if not rows:
            return "skip", "no wave-2 speech rows listed in this build", {}
        installed = [r for r in rows if r.get("installed") and r.get("supported")]
        if not installed:
            # A downloaded row the lane cannot run (the speech GPU add-on missing) answers 400 by design.
            return "skip", "no wave-2 speech model downloaded and supported here (Voice Models)", {}
        voice_for = {"chatterbox-turbo": "chatterbox-turbo", "chatterbox": "chatterbox", "orpheus": "orpheus:tara", "voxcpm2": "design"}
        spoken = {}
        import io
        import wave as wave_module

        for row in installed:
            request = {"text": "A short end to end check.", "voice": voice_for[row["family"]], "model": row["key"]}
            if row["family"] == "voxcpm2":
                request["style"] = "A calm, clear adult voice."
            code, body = suite._voice_http("POST", "/api/voice/speak", body=json.dumps(request).encode("utf-8"),
                                     content_type="application/json", timeout=600.0)
            if code != 200:
                return "fail", f"{row['key']} speak HTTP {code}: {body[:200]!r}", {}
            wav = base64.b64decode(json.loads(body.decode("utf-8"))["audio"])
            with wave_module.open(io.BytesIO(wav)) as handle:
                rate = handle.getframerate()
            if rate != row.get("sampleRate"):
                return "fail", f"{row['key']} answered at {rate} Hz, expected {row.get('sampleRate')}", {}
            spoken[row["key"]] = rate
        return "pass", "", {"spoken": spoken}

    def _speak_qwen_on_the_gpu():
        """Qwen3-TTS on an NVIDIA GPU (the ``-cuda`` rows): one preset voice with a style (CustomVoice) and one voice
        from a description (VoiceDesign), each answering a real WAV at 24 kHz that is not silent. Skipped when no such
        row is downloaded and supported on this machine."""
        rows = [r for r in models_payload.get("models", [])
                if r.get("family") == "qwen3-tts" and str(r.get("key", "")).endswith("-cuda")]
        if not rows:
            return "skip", "no GPU Qwen3-TTS rows listed in this build", {}
        ready = {r["key"]: r for r in rows if r.get("installed") and r.get("supported")}
        wanted = [("qwen3-tts-custom-1.7b-cuda", "qwen3:Ryan", "Sound warm and unhurried."),
                  ("qwen3-tts-design-1.7b-cuda", "design", "A calm adult woman with a low, steady voice.")]
        wanted = [w for w in wanted if w[0] in ready]
        if not wanted:
            return "skip", "no GPU Qwen3-TTS model downloaded and supported here (Voice Models)", {}
        import array
        import io
        import wave as wave_module

        spoken = {}
        for key, voice, style in wanted:
            request = {"text": "A short end to end check of the GPU voice.", "voice": voice, "style": style, "model": key}
            code, body = suite._voice_http("POST", "/api/voice/speak", body=json.dumps(request).encode("utf-8"),
                                     content_type="application/json", timeout=600.0)
            if code != 200:
                return "fail", f"{key} speak HTTP {code}: {body[:200]!r}", {}
            wav = base64.b64decode(json.loads(body.decode("utf-8"))["audio"])
            with wave_module.open(io.BytesIO(wav)) as handle:
                rate, frames = handle.getframerate(), handle.getnframes()
                samples = array.array("h", handle.readframes(frames))
            seconds = frames / float(rate or 1)
            if rate != 24_000 or seconds < 0.8:
                return "fail", f"{key}: {rate} Hz, {seconds:.2f} s", {}
            if max((abs(v) for v in samples), default=0) < 300:
                return "fail", f"{key}: the audio is silent", {}
            spoken[key] = round(seconds, 2)
        return "pass", "", {"spoken": spoken}

    def _speak_and_clone_wave2_on_the_gpu():
        """Chatterbox-Turbo, Chatterbox Multilingual V3, VoxCPM2 and Orpheus on an NVIDIA GPU (the rows listed since
        FU-360): each downloaded and supported row speaks a line that is long enough and not silent, at its sample
        rate; each one that clones makes a voice from a Kokoro clip (synthetic, no person's voice) and speaks with it,
        then the voice is deleted. Skipped with the reason when no such row is ready here."""
        rows = [r for r in models_payload.get("models", []) if "cuda" in (r.get("lanes") or [])
                and r.get("family") in ("chatterbox-turbo", "chatterbox", "voxcpm2", "orpheus")]
        if not rows:
            return "skip", "no Chatterbox, VoxCPM2 or Orpheus GPU rows listed here (Mac, or no speech GPU add-on)", {}
        ready = [r for r in rows if r.get("installed") and r.get("supported")]
        if not ready:
            return "skip", "no Chatterbox, VoxCPM2 or Orpheus GPU model downloaded and supported here (Voice Models)", {}
        import array
        import io
        import wave as wave_module

        def wav_check(key: str, wav: bytes, rate_wanted: int) -> str | None:
            with wave_module.open(io.BytesIO(wav)) as handle:
                rate, frames = handle.getframerate(), handle.getnframes()
                samples = array.array("h", handle.readframes(frames))
            seconds = frames / float(rate or 1)
            if rate != rate_wanted or seconds < 0.8:
                return f"{key}: {rate} Hz, {seconds:.2f} s"
            if max((abs(v) for v in samples), default=0) < 300:
                return f"{key}: the audio is silent"
            return None

        def speak(request: dict) -> tuple[int, bytes]:
            return suite._voice_http("POST", "/api/voice/speak", body=json.dumps(request).encode("utf-8"),
                               content_type="application/json", timeout=900.0)

        voice_for = {"chatterbox-turbo": "chatterbox-turbo", "chatterbox": "chatterbox", "orpheus": "orpheus:tara",
                     "voxcpm2": "design"}
        spoken: dict[str, float] = {}
        cloned: list[str] = []
        sample: bytes | None = None
        sample_text = "This is a short synthetic sample for an end to end check of voice cloning on the GPU."
        for row in ready:
            request = {"text": "A short end to end check of this voice on the GPU.", "voice": voice_for[row["family"]],
                       "model": row["key"], "seed": 7}
            if row["family"] == "voxcpm2":
                request["style"] = "A calm, clear adult voice."
            code, body = speak(request)
            if code != 200:
                return "fail", f"{row['key']} speak HTTP {code}: {body[:200]!r}", {}
            problem = wav_check(row["key"], base64.b64decode(json.loads(body.decode("utf-8"))["audio"]), row.get("sampleRate"))
            if problem:
                return "fail", problem, {}
            spoken[row["key"]] = row.get("sampleRate")
            if not (row.get("capabilities") or {}).get("clone"):
                continue
            if sample is None:
                code, body = speak({"text": sample_text, "voice": "af_heart"})
                if code != 200:
                    continue  # no Kokoro here: the clone half is not checked, speaking was
                sample = base64.b64decode(json.loads(body.decode("utf-8"))["audio"])
            boundary = "----chaosengine-e2e-wave2-clone"
            fields = {"speakerName": "Kokoro Heart (synthetic)", "basis": "own", "permissionConfirmed": "true",
                      "name": f"e2e {row['key']}", "referenceText": sample_text, "model": row["key"]}
            parts = [(f"--{boundary}\r\nContent-Disposition: form-data; name=\"sample\"; filename=\"sample.wav\"\r\n"
                      "Content-Type: audio/wav\r\n\r\n").encode("utf-8") + sample + b"\r\n"]
            parts += [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8")
                      for k, v in fields.items()]
            parts.append(f"--{boundary}--\r\n".encode("utf-8"))
            code, body = suite._voice_http("POST", "/api/voice/clone/voices", body=b"".join(parts),
                                     content_type=f"multipart/form-data; boundary={boundary}", timeout=900.0)
            if code != 200:
                return "fail", f"{row['key']} clone HTTP {code}: {body[:200]!r}", {}
            voice_id = json.loads(body.decode("utf-8"))["id"]
            try:
                code, body = speak({"text": "The cloned voice reads this line.", "voice": f"clone:{voice_id}",
                                    "model": row["key"], "seed": 7})
                if code != 200:
                    return "fail", f"{row['key']} cloned speech HTTP {code}: {body[:200]!r}", {}
                problem = wav_check(f"{row['key']} (clone)", base64.b64decode(json.loads(body.decode("utf-8"))["audio"]),
                                    row.get("sampleRate"))
                if problem:
                    return "fail", problem, {}
                cloned.append(row["key"])
            finally:
                suite._voice_http("DELETE", f"/api/voice/clone/voices/{voice_id}", timeout=30.0)
        return "pass", "", {"spoken": spoken, "cloned": cloned}

    def _clone_needs_a_permission_record():
        """Every wave-2 cloning model goes through the one clone path: a voice without its permission record is
        refused (404) before any model runs. Agent refusal and the watermark are covered per model in pytest."""
        rows = [r for r in models_payload.get("models", []) if r.get("family") in ("chatterbox-turbo", "voxcpm2", "chatterbox")
                or (r.get("family") == "qwen3-tts" and r.get("capabilities", {}).get("clone") and str(r.get("key", "")).endswith("-cuda"))]
        if not rows:
            return "skip", "no wave-2 cloning rows listed in this build", {}
        for row in rows:
            payload = json.dumps({"text": "Hello.", "voice": "clone:1790000000_deadbeef", "model": row["key"]}).encode("utf-8")
            code, body = suite._voice_http("POST", "/api/voice/speak", body=payload, content_type="application/json", timeout=30.0)
            if code != 404 or b"permission record" not in body:
                return "fail", f"{row['key']}: expected 404 for a voice without a permission record, got {code}", {}
        return "pass", "", {"models": [r["key"] for r in rows]}

    return (
        _speech_model_catalog,
        _speak_each_wave2_model,
        _speak_qwen_on_the_gpu,
        _speak_and_clone_wave2_on_the_gpu,
        _clone_needs_a_permission_record,
    )
