"""What usual OpenAI clients send to /v1, and native ones to /api: it reaches the engine, or the answer says why not."""

from __future__ import annotations

import base64
import struct
import unittest
from unittest import mock

from tests.test_chat_turn_ends import _Base

USER = {"role": "user", "content": "hi"}


class _Api(_Base):
    def ask(self, *messages, path="/v1/chat/completions", **fields):
        return self.client.post(path, json={"messages": list(messages) or [USER], **fields})

    def given(self, *messages, **fields):
        """What the engine got for a request that is answered."""
        response = self.ask(*messages, **fields)
        self.assertEqual(response.status_code, 200, response.text)
        return self.runtime.last_generate_kwargs

    def assertRefused(self, response, *words):
        self.assertEqual(response.status_code, 400, response.text)
        for word in words:
            self.assertIn(word, response.json()["detail"])
        self.assertEqual(self.state.active_requests, 0)


class RolesTests(_Api):
    def test_developer_and_every_system_message_reach_the_engine_in_order(self):
        """AA-07: only the first ``system`` message did."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                given = self.given({"role": "system", "content": "Be brief."}, {"role": "developer", "content": "Answer in French."},
                                   USER, {"role": "assistant", "content": "Salut"},
                                   {"role": "system", "content": [{"type": "text", "text": "No jokes."}]},
                                   {"role": "user", "content": "and?"}, stream=stream)
                self.assertEqual(given["system_prompt"], "Be brief.\n\nAnswer in French.\n\nNo jokes.")
                self.assertEqual([m["role"] for m in given["history"]], ["user", "assistant"])
        self.assertEqual(self.given({"role": "developer", "content": "Answer in French."}, USER)["system_prompt"], "Answer in French.")
        self.assertEqual(self.given({"role": "system", "content": "Be brief."}, USER)["system_prompt"], "Be brief.")
        self.assertIsNone(self.given()["system_prompt"])

    def test_a_role_nobody_knows_is_said(self):
        for role in ("xyz", "function", "User"):
            self.assertRefused(self.ask({"role": role, "content": "x"}, USER), repr(role), "developer")
        self.assertRefused(self.ask({"role": "xyz", "content": "x"}, USER, path="/api/chat"), "'xyz'")


class FieldsTests(_Api):
    def test_null_means_not_given(self):
        """AA-08: some clients write every field they know, with null for those not set."""
        given = self.given(temperature=None, max_tokens=None, stream=None, tools=None, stop=None, top_p=None,
                           max_completion_tokens=None, stream_options=None, tool_choice=None, response_format=None)
        self.assertEqual((given["temperature"], given["max_tokens"], given["samplers"]), (0.7, 4096, None))

    def test_the_newer_name_of_the_limit_counts_and_a_limit_too_high_is_lowered(self):
        for fields, limit in (({"max_completion_tokens": 50}, 50), ({"max_tokens": 65536}, 32768),
                              ({"max_completion_tokens": 10**9}, 32768), ({"max_tokens": 20, "max_completion_tokens": 50}, 20),
                              ({"max_tokens": 32768}, 32768)):
            with self.subTest(fields):
                self.assertEqual(self.given(**fields)["max_tokens"], limit)
        for fields in ({"max_tokens": 0}, {"max_completion_tokens": -1}, {"max_tokens": "many"}, {"temperature": 3}):
            with self.subTest(fields):
                self.assertEqual(self.ask(**fields).status_code, 422)

    def test_a_tool_call_sent_back_without_a_content_field(self):
        call = {"id": "c1", "type": "function", "function": {"name": "now", "arguments": "{}"}}
        given = self.given(USER, {"role": "assistant", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "12:00"})
        self.assertEqual(given["history"][1], {"role": "assistant", "text": "", "tool_calls": [call]})
        self.assertEqual(self.ask({"role": "user"}).status_code, 422)


class NativeOptionsTests(_Api):
    def test_an_option_that_cannot_be_used_is_a_400(self):
        """AA-16: each of them was a bare 500."""
        for options, words in (({"temperature": "hot"}, ("temperature", "'hot'")), ({"temperature": 5}, ("temperature", "2")),
                               ({"top_k": []}, ("top_k",)), ({"top_p": 3}, ("top_p",)), ({"seed": -4}, ("seed",)),
                               ({"stop": 7}, ("stop",))):
            for path, body in (("/api/chat", {"messages": [USER]}), ("/api/generate", {"prompt": "hi"})):
                with self.subTest(options=options, path=path):
                    self.assertRefused(self.client.post(path, json={**body, "options": options}), *words)

    def test_messages_of_another_shape_are_a_400(self):
        for message in ({"role": "assistant", "tool_calls": ["now"]}, {"role": "user", "content": "x", "images": 7}):
            with self.subTest(message):
                self.assertRefused(self.ask(message, USER, path="/api/chat"), "messages")

    def test_what_worked_still_does(self):
        given = self.given(path="/api/chat", options={"temperature": "0.5", "top_k": 5.9, "num_predict": 65536, "seed": 1, "stop": "x"})
        self.assertEqual((given["temperature"], given["max_tokens"], given["samplers"]),
                         (0.5, 32768, {"top_k": 5, "seed": 1, "stop": ["x"]}))


class EmbeddingsTests(_Api):
    def setUp(self):
        super().setUp()
        client = mock.Mock(embed_batch=lambda texts: [[0.5, -1.25, float(len(text)), 0.1, 0.0, 0.0, 0.0, 1.0] for text in texts])
        patch = mock.patch("backend_service.rag.resolve_embedding_client", return_value=client)
        patch.start()
        self.addCleanup(patch.stop)

    def embed(self, **fields):
        return self.client.post("/v1/embeddings", json={"model": "m", **fields})

    def test_base64_is_the_same_vector_as_32_bit_floats(self):
        """AA-04: the official client asks for it when its caller names no format."""
        plain = self.embed(input=["hi", "there"]).json()["data"]
        packed = self.embed(input=["hi", "there"], encoding_format="base64").json()["data"]
        for a, b in zip(plain, packed, strict=True):
            raw = base64.b64decode(b["embedding"], validate=True)
            self.assertEqual((a["index"], len(raw)), (b["index"], 4 * len(a["embedding"])))
            self.assertEqual(struct.unpack("<8f", raw), struct.unpack("<8f", struct.pack("<8f", *a["embedding"])))
        for fields in ({}, {"encoding_format": None}, {"encoding_format": "float"}):
            self.assertEqual(self.embed(input="hi", **fields).json()["data"][0]["embedding"], plain[0]["embedding"])
        self.assertEqual(self.embed(input="hi", encoding_format="hex").status_code, 422)

    def test_token_numbers_are_refused_in_one_sentence(self):
        for tokens in ([1, 2, 3], [[1, 2], [3]]):
            self.assertRefused(self.embed(input=tokens), "token", "text")
        self.assertRefused(self.embed(input=[]), "non-empty")


if __name__ == "__main__":
    unittest.main()
