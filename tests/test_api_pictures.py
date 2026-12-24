"""Pictures over the API: each reaches the model with its own message, and one that cannot be used is a 400 that says why
(AA-05, AA-06, AA-16). An address is never fetched."""

from __future__ import annotations

import base64
import json
import types
import unittest
from unittest import mock

from backend_service.helpers.request_guards import RequestNotUsable, llama_error
from backend_service.inference import RuntimeController
from backend_service.inference._tensorfold_wire import build_messages
from backend_service.inference.llama_cpp_engine import _apply_llama_chat_template_fixes, _chat_messages
from backend_service.inference.mlx_engine import MLXWorkerEngine
from backend_service.mlx_worker_multimodal import format_multimodal_prompt
from tests.test_chat_both_ways import PICTURE
from tests.test_chat_turn_ends import _Base

CAT, DOG = (base64.b64encode(name).decode() for name in (b"a cat", b"a dog"))
CALL = {"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{}"}}


def part(data):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def user(text, *pictures):
    return {"role": "user", "content": [*([{"type": "text", "text": text}] if text else []), *map(part, pictures)]}


ANSWER = {"role": "assistant", "content": "A cat."}


def seen_by(messages):
    """Per message: its role, its text and the pictures it carries."""
    out = []
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            out.append((message["role"], content, []))
        else:
            out.append((message["role"], "".join(p["text"] for p in content if p["type"] == "text"),
                        [p["image_url"]["url"].split(",")[1] for p in content if p["type"] == "image_url"]))
    return out


class _Pictures(_Base):
    def setUp(self):
        super().setUp()
        self.runtime.loaded_model.visionEnabled = True

    def ask(self, *messages, **fields):
        return self.client.post("/v1/chat/completions", json={"messages": list(messages), **fields})

    def given(self, *messages, **fields):
        response = self.ask(*messages, **fields)
        self.assertEqual(response.status_code, 200, response.text)
        return self.runtime.last_generate_kwargs


class PlaceTests(_Pictures):
    def assertPlaced(self, given, *expected):
        for build in (_chat_messages, build_messages):
            sent = build(given["system_prompt"], given["history"], given["prompt"], given["images"])
            self.assertEqual(seen_by(sent), list(expected), build.__module__)

    def test_each_picture_stays_with_its_own_message(self):
        """AA-06: all of them went out with the last user message."""
        for stream in (False, True):
            self.assertPlaced(self.given(user("What is this?", CAT), ANSWER, user("And this?", DOG), stream=stream),
                              ("user", "What is this?", [CAT]), ("assistant", "A cat.", []), ("user", "And this?", [DOG]))
        self.assertPlaced(self.given(user("What is this?", CAT), ANSWER, user("Write a poem.")),
                          ("user", "What is this?", [CAT]), ("assistant", "A cat.", []), ("user", "Write a poem.", []))
        self.assertPlaced(self.given(user("What is this?", CAT), ANSWER, user("", DOG)),
                          ("user", "What is this?", [CAT]), ("assistant", "A cat.", []), ("user", "", [DOG]))

    def test_a_question_with_its_pictures_is_sent_as_before(self):
        given = self.given(user("Which is larger?", CAT, DOG))
        self.assertEqual((given["prompt"], given["history"], given["images"]), ("Which is larger?", [], [CAT, DOG]))
        given = self.given(user("", CAT))
        self.assertEqual((given["prompt"], given["history"], given["images"]), ("", [], [CAT]))

    def test_after_a_tool_result_they_stay_on_the_turn_that_sent_them(self):
        ends = ({"role": "assistant", "content": None, "tool_calls": [CALL]}, {"role": "tool", "content": "a tail", "tool_call_id": "c1"})
        given = self.given(user("First?", CAT), ANSWER, user("And this?", DOG), *ends)
        self.assertPlaced(given, ("user", "First?", [CAT]), ("assistant", "A cat.", []), ("user", "And this?", [DOG]),
                          ("assistant", "", []), ("tool", "a tail", []))

    def test_a_first_message_with_a_picture_and_instructions_for_gemma(self):
        """Its template takes no system message, so that text goes into the first message: beside the picture, not in
        place of it (the whole message became one text, picture data and all)."""
        info = types.SimpleNamespace(ref="google/gemma-3-4b-it", canonicalRepo=None)
        for history, prompt, images in (([], "What is this?", [CAT]), ([{"role": "user", "text": "What is this?", "images": [CAT]},
                                                                        {"role": "assistant", "text": "A cat."}], "Sure?", None)):
            sent, _note = _apply_llama_chat_template_fixes(_chat_messages("Be brief.", history, prompt, images), info)
            self.assertEqual(seen_by(sent)[0], ("user", "Be brief.\n\nWhat is this?", [CAT]))
        sent, note = _apply_llama_chat_template_fixes(_chat_messages("Be brief.", [], "hi", None), info)
        self.assertEqual((sent, bool(note)), ([{"role": "user", "content": "Be brief.\n\nhi"}], True))

    def test_the_mlx_worker_gets_them_in_order_with_their_places(self):
        worker = mock.Mock(timeout=60, is_alive=lambda: True)
        worker.request.return_value = {"text": "ok"}
        worker.stream_request.return_value = iter([{"done": True, "result": {}}])
        engine = MLXWorkerEngine(mock.Mock())
        engine.worker, engine.loaded_model = worker, mock.Mock(runtimeNote=None)
        given = self.given(user("What is this?", CAT), ANSWER, user("And this?", DOG))
        wanted = {key: given[key] for key in ("prompt", "history", "system_prompt", "images", "max_tokens", "temperature")}
        engine.generate(**wanted)
        list(engine.stream_generate(**wanted))
        for call in (worker.request.call_args, worker.stream_request.call_args):
            asked = call.args[0]
            self.assertEqual(asked["images"], [CAT, DOG])
            self.assertEqual([m.get("pictures") for m in asked["history"]], [1, None])
            self.assertNotIn("images", asked["history"][0])
        engine.generate(**{**wanted, "history": given["history"][1:]})  # nothing of an earlier turn: as before
        self.assertEqual(worker.request.call_args.args[0]["history"], given["history"][1:])
        self.assertEqual(worker.request.call_args.args[0]["images"], [DOG])

    def test_the_mlx_prompt_has_each_place_in_its_message(self):
        def rendered(history, prompt, count):
            shown = {}

            def render(_processor, _config, messages, **fields):
                shown.update(messages=messages, **fields)
                return "prompt"

            prompt_utils = types.SimpleNamespace(apply_chat_template=render)
            with mock.patch.dict("sys.modules", {"mlx_vlm": types.SimpleNamespace(prompt_utils=prompt_utils),
                                                 "mlx_vlm.prompt_utils": prompt_utils}):
                format_multimodal_prompt(None, {}, None, {"history": history, "prompt": prompt}, count)
            return shown["messages"], shown["num_images"]

        image = {"type": "image"}
        first = {"role": "user", "text": "What is this?", "pictures": 2}
        answer = {"role": "assistant", "text": "A cat."}
        self.assertEqual(rendered([first, answer], "And this?", 3), ([
            {"role": "user", "content": [image, image, {"type": "text", "text": "What is this?"}]},
            {"role": "assistant", "content": "A cat."}, {"role": "user", "content": "And this?"}], 3))
        self.assertEqual(rendered([{**first, "pictures": None}, answer], "And this?", 1), ([
            {"role": "user", "content": "What is this?"}, {"role": "assistant", "content": "A cat."},
            {"role": "user", "content": "And this?"}], 1))
        # A picture that could not be read leaves fewer than the places: then all go with the last message, as before.
        self.assertEqual(rendered([first, answer], "And this?", 1)[0][0]["content"], "What is this?")

    def test_mlx_vlm_itself_keeps_the_places(self):
        try:
            from mlx_vlm.prompt_utils import apply_chat_template
        except Exception:  # noqa: BLE001 - not on this computer
            self.skipTest("mlx-vlm is not installed")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What is this?"}]},
                    {"role": "assistant", "content": "A cat."}, {"role": "user", "content": "And this?"}]
        for model_type in ("qwen3_vl", "gemma3", "mistral3"):
            with self.subTest(model_type):
                shown = json.dumps(apply_chat_template(None, {"model_type": model_type}, messages, num_images=2,
                                                       return_messages=True))
                first, last = shown.split("A cat.", 1)
                self.assertEqual([len([w for w in ('"image"', "<start_of_image>") if w in half]) for half in (first, last)], [1, 1])


class RefusedTests(_Pictures):
    def assertRefused(self, *messages, word, **fields):
        self.runtime.last_generate_kwargs = None
        for stream in (False, True):
            response = self.ask(*messages, stream=stream, **fields)
            self.assertEqual(response.status_code, 400, response.text)
            self.assertIn(word, response.json()["detail"])
        self.assertIsNone(self.runtime.last_generate_kwargs)
        self.assertEqual(self.state.active_requests, 0)

    def test_an_address_is_refused_and_never_fetched(self):
        with mock.patch("urllib.request.urlopen") as fetch:
            for url in ("https://example.com/cat.png", "http://127.0.0.1/cat.png", "file:///etc/hosts", "data:image/png,abc",
                        "data:image/png;base64,", "data:image/png;base64,a", ""):
                for value in ({"url": url}, url):
                    with self.subTest(value):
                        self.assertRefused({"role": "user", "content": [{"type": "image_url", "image_url": value}]}, word="data:")
        fetch.assert_not_called()
        for value in (None, 7, {}, {"url": 7}, []):
            with self.subTest(value):
                self.assertRefused({"role": "user", "content": [{"type": "image_url", "image_url": value}]}, word="data:")

    def test_a_picture_as_plain_text_is_read(self):
        """AA-16: it was a bare 500."""
        given = self.given({"role": "user", "content": [{"type": "text", "text": "hi"},
                                                        {"type": "image_url", "image_url": f"data:image/png;base64,{CAT}"}]})
        self.assertEqual(given["images"], [CAT])

    def test_a_model_without_vision_says_so(self):
        self.runtime.loaded_model.visionEnabled = False
        self.assertRefused(user("What is this?", CAT), word="cannot read images")
        self.assertRefused(user("What is this?", CAT), ANSWER, user("Sure?"), word="cannot read images")
        self.runtime.loaded_model.visionAvailable = True
        self.assertRefused(user("What is this?", CAT), word="Vision on")
        native = self.client.post("/api/chat", json={"messages": [{"role": "user", "content": "x", "images": [CAT]}]})
        self.assertEqual(native.status_code, 400)

    def test_the_model_that_answers_is_the_one_asked_about(self):
        """A warm model with vision answers beside an active one without; /v1 asked the active one."""
        active = self.runtime.loaded_model
        active.visionEnabled = False
        eyes = mock.Mock(ref="acme/eyes", engine="llama.cpp", visionEnabled=True, contextTokens=8192, runtimeNote=None)
        eyes.name = "Eyes"
        self.state._library_provider = lambda: [{"name": "acme/eyes", "path": "/tmp/eyes"}]
        self.runtime.get_engine_for_request = lambda name: (None, eyes if name == "acme/eyes" else active)
        self.assertEqual(self.given(user("What is this?", CAT), model="acme/eyes")["images"], [CAT])
        self.assertRefused(user("What is this?", CAT), word="cannot read images")

    def test_a_picture_the_engine_cannot_read(self):
        body = json.dumps({"error": {"code": 400, "message": "Failed to load image or audio file", "type": "invalid_request_error"}})
        self.assertIsInstance(llama_error(body, ""), RequestNotUsable)
        self.assertNotIsInstance(llama_error(json.dumps({"error": {"message": "slot unavailable"}}), ""), RequestNotUsable)

    def test_the_chat_page_keeps_its_note(self):
        """There a picture the model cannot see is left out and the reply says so, as before."""
        self.runtime.loaded_model.visionEnabled = False
        response = self.client.post("/api/chat/generate", json={"sessionId": self.session_id, "prompt": "hi", "images": [PICTURE]})
        self.assertEqual(response.status_code, 200)


class AnsweringModelTests(unittest.TestCase):
    """The guard looks at the model that answers. It looked at the active one."""

    def test_a_warm_model_with_vision_gets_the_picture_beside_a_text_model(self):
        controller = RuntimeController()
        engines = {}
        for name, engine_name, vision in (("text", "mlx", False), ("eyes", "llama.cpp", True)):
            info = mock.Mock(engine=engine_name, visionEnabled=vision, runtimeNote=None)
            engine = mock.Mock()
            engine.generate.return_value = mock.Mock(text="", tool_calls=None, runtimeNote=None, completionTokens=0)
            engine.stream_generate.side_effect = lambda **_: iter(())
            engines[name] = (engine, info)
        for active, warm in (("text", "eyes"), ("eyes", "text")):
            controller.engine, controller.loaded_model = engines[active]
            controller._warm_pool = {"warm": engines[warm]}
            for asked in ("text", "eyes"):
                engine = engines[asked][0]
                wanted = dict(prompt="x", history=[], system_prompt=None, max_tokens=5, temperature=0.0, images=[CAT],
                              samplers={"mirostat": 1}, engine=engine)
                controller.generate(**wanted)
                list(controller.stream_generate(**wanted))
                for call in (engine.generate.call_args, engine.stream_generate.call_args):
                    self.assertEqual(call.kwargs["images"], [CAT] if asked == "eyes" else None, (active, asked))


if __name__ == "__main__":
    unittest.main()
