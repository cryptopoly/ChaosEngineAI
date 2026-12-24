"""What the documents attached to a chat give the model: their names in every request, a small one whole, of a larger one
the beginning and the passages found, and never more than fits the context. The engine of ``test_chat_overflow`` counts.
No real model."""

from __future__ import annotations

import io
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.helpers.request_guards import ContextFull
from backend_service.state._helpers import _estimate_tokens
from backend_service.state.chat_documents import _ABOUT, _BEGIN, _END, _joined, with_less_of_the_documents
from backend_service.state.replies import SentThread
from tests.test_chat_both_ways import WAYS
from tests.test_chat_overflow import CONTEXT, KNOWN, PADDED, UNKNOWN, _FullContext, texts, tokens

NOTES = "The harbour closes at nine. The keeper is called Ilse. " * 4
BOOK = "".join(f"Chapter {n}. {KNOWN * 8}\n\n" for n in range(1, 200)) + "The lighthouse was sold for eleven crowns."
# Longer than six pages, shorter than two thirds of a context of 32K.
REPORT = "".join(f"Section {n}. {KNOWN * 12}\n\n" for n in range(1, 41)) + "This document ends with the sale of the lighthouse."
# Four passages have more words of the question than the one with the answer. The five take more than half of the room
# that the documents have in a context of 8K.
COUNCIL = "".join(
    f"Item {n}, 14 March 2024, file 2024/0314-1250. "
    f"{'The council talked about the old lighthouse. ' * 2 if n in (6, 18, 27, 36) else ''}"
    f"{'The lighthouse goes to Ilse. ' if n == 31 else ''}{KNOWN * 30}"
    "Paid on 14 March 2024: 1,250 and 3,475 crowns.\n\n" for n in range(1, 46))
DECIDED = "What was decided about the old lighthouse?"


class _Attached(_FullContext):
    def setUp(self):
        super().setUp()
        documents = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(documents.cleanup)
        self.documents = Path(documents.name)
        folder = mock.patch("backend_service.app.DOCUMENTS_DIR", self.documents)
        folder.start()
        self.addCleanup(folder.stop)

    def attach(self, chat, **files):
        for name, text in files.items():
            answer = self.client.post(f"/api/chat/sessions/{chat}/documents",
                                      files={"file": (f"{name}.txt", text.encode(), "text/plain")})
            self.assertEqual(answer.status_code, 200, answer.text)

    def given(self, way, prompt, **files):
        """The system prompt and the reply for ``prompt`` in a new chat with these files."""
        chat = self.new_chat()
        self.attach(chat, **files)
        reply, why = self.ask(way, prompt, chat)
        self.assertTrue(reply, why)
        return self.asked[-1]["system_prompt"], reply


class GivenTests(_Attached):
    def test_a_small_document_goes_along_whole_whatever_is_asked(self):
        for way in WAYS:
            for prompt in ("Summarise the attached document", "Fasse das bitte zusammen", "要約して", "Who is the keeper?"):
                with self.subTest(way, prompt=prompt):
                    system_prompt, reply = self.given(way, prompt, notes=NOTES)
                    self.assertEqual(system_prompt.count(NOTES.strip()), 1)
                    self.assertIn('attached these files to this chat: "notes.txt"', system_prompt)
                    self.assertEqual({c["docName"] for c in reply["citations"]}, {"notes.txt"})

    def test_one_that_fits_goes_along_whole_also_when_it_has_a_word_of_the_question(self):
        self.context = self.runtime.loaded_model.contextTokens = 32768
        for way in WAYS:
            for prompt in ("Summarise the attached document", "Summarise this", "List the sections"):
                with self.subTest(way, prompt=prompt):
                    system_prompt, reply = self.given(way, prompt, report=REPORT)
                    self.assertEqual([system_prompt.count(f"Section {n}.") for n in range(1, 41)], [1] * 40)
                    self.assertIn("sale of the lighthouse", system_prompt)
                    self.assertNotIn("only its beginning", system_prompt)
                    self.assertNotIn("documentsCut", reply["metrics"])

    def test_of_a_large_one_the_beginning_goes_along_when_the_search_finds_nothing(self):
        for way in WAYS:
            for prompt in ("Summarise this", "Fasse das bitte zusammen"):
                with self.subTest(way, prompt=prompt):
                    system_prompt, reply = self.given(way, prompt, book=BOOK)
                    self.assertIn("Chapter 1.", system_prompt)
                    self.assertIn("only its beginning", system_prompt)
                    self.assertNotIn("eleven crowns", system_prompt)
                    self.assertGreater(_estimate_tokens(system_prompt), self.context // 2)
                    self.assertLessEqual(_estimate_tokens(system_prompt), self.context * 3 // 4)
                    self.assertEqual([c["docName"] for c in reply["citations"]], ["book.txt"])
                    self.assertTrue(reply["metrics"]["documentsCut"])
                    self.assertEqual(len(self.asked), 1)

    def test_of_a_large_one_the_beginning_and_the_passages_go_along_when_it_finds_some(self):
        for way in WAYS:
            for context in (CONTEXT, 32768):
                with self.subTest(way, context=context):
                    self.context = self.runtime.loaded_model.contextTokens = context
                    system_prompt, reply = self.given(way, "What was the lighthouse sold for?", book=BOOK)
                    self.assertIn("Chapter 1.", system_prompt)
                    self.assertIn("eleven crowns", system_prompt)
                    # As much of it as when nothing is found: "document" in the text says nothing about the question.
                    self.assertGreater(_estimate_tokens(system_prompt), context // 2)
                    self.assertLessEqual(_estimate_tokens(system_prompt), context * 3 // 4)
                    self.assertGreater(reply["citations"][0]["chunkIndex"], 0)
                    self.assertTrue(reply["metrics"]["documentsCut"])

    def test_the_last_of_the_passages_found_goes_along_beside_the_beginning(self):
        for way in WAYS:
            for context in (6144, 8192):
                with self.subTest(way, context=context):
                    self.context = self.runtime.loaded_model.contextTokens = context
                    chat = self.new_chat()
                    self.attach(chat, council=COUNCIL)
                    self.assertNotIn("goes to Ilse", self.state._retrieve_session_context(chat, DECIDED, 4)[0])
                    reply, why = self.ask(way, DECIDED, chat)
                    self.assertTrue(reply, why)
                    system_prompt = self.asked[-1]["system_prompt"]
                    self.assertIn("The lighthouse goes to Ilse.", system_prompt)
                    self.assertIn("rest does not fit:\nItem 1,", system_prompt)
                    self.assertEqual(len(reply["citations"]), 5)
                    self.assertLessEqual(_estimate_tokens(system_prompt), context * 3 // 4)

    def test_fewer_passages_go_along_when_they_would_fill_the_context(self):
        """And the search runs once whatever their number: a semantic one runs a model for every passage of the files."""
        search = self.state._retrieve_session_context
        for way in WAYS:
            for context, passages in ((1024, 1), (2048, 1), (4096, 3), (8192, 5)):
                with self.subTest(way, context=context), \
                        mock.patch.object(self.state, "_retrieve_session_context", side_effect=search) as searched:
                    self.context = self.runtime.loaded_model.contextTokens = context
                    system_prompt, reply = self.given(way, DECIDED, council=COUNCIL)
                    self.assertEqual((searched.call_count, len(reply["citations"]), len(self.asked)), (1, passages, 1))
                    self.assertIn("talked about the old lighthouse", system_prompt)

    def test_files_that_do_not_fit_at_all_are_told_to_the_model_and_the_reply_says_so(self):
        for way in WAYS:
            for files in ({f"notes{n}": NOTES for n in range(40)}, {"notes": NOTES, **{f"book{n}": BOOK for n in range(40)}}):
                with self.subTest(way, files=len(files)):
                    self.context = self.runtime.loaded_model.contextTokens = 2048
                    system_prompt, reply = self.given(way, "Fasse das zusammen", **files)
                    self.assertIn("you cannot read them", system_prompt)
                    self.assertTrue(reply["metrics"]["documentsCut"])

    def test_several_files_are_all_named_and_share_the_room(self):
        for way in WAYS:
            with self.subTest(way):
                system_prompt, reply = self.given(way, "Compare them", book=BOOK, second=BOOK, notes=NOTES)
                self.assertIn('"book.txt", "second.txt", "notes.txt"', system_prompt)
                self.assertIn(NOTES.strip(), system_prompt)
                self.assertEqual(system_prompt.count("Chapter 1."), 2)
                self.assertEqual([c["docName"] for c in reply["citations"]], ["book.txt", "second.txt", "notes.txt"])

    def test_one_without_text_from_before_such_files_were_refused_is_named(self):
        chat = self.new_chat()
        self.attach(chat, scan=NOTES)
        next((self.documents / chat).glob("*.chunks.json")).write_text("[]", encoding="utf-8")
        for way in WAYS:
            with self.subTest(way):
                reply, why = self.ask(way, "Summarise this", chat)
                self.assertTrue(reply, why)
                self.assertIn('"scan.txt" (no text could be read from it)', self.asked[-1]["system_prompt"])
                self.assertNotIn("DOCUMENT CONTEXT", self.asked[-1]["system_prompt"])

    def test_the_thread_goes_along_beside_them(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.chat("My name is Ada.", "Hello Ada!")
                self.attach(chat, book=BOOK)
                self.ask(way, "Summarise this", chat)
                self.assertEqual([m["text"] for m in self.asked[-1]["history"]], ["My name is Ada.", "Hello Ada!"])

    def test_a_document_in_another_script_is_sent_again_shorter_when_the_engine_refuses_it(self):
        fits = UNKNOWN * 100  # as the estimate sees it
        self.assertLess(_estimate_tokens(fits), CONTEXT // 2)
        for way in WAYS:
            for tools, novel in ((False, UNKNOWN * 400), (True, UNKNOWN * 400), (False, fits)):
                with self.subTest(way, tools=tools, length=len(novel)):
                    chat = self.new_chat()
                    self.attach(chat, novel=novel)
                    reply, why = self.ask(way, "Summarise this", chat, enableTools=tools, availableTools=["calculator"])
                    self.assertTrue(reply, why)
                    self.assertEqual(len(self.asked), 2)
                    self.assertGreater(self.asked[1]["system_prompt"].count(UNKNOWN.strip()), 5)
                    self.assertIn("The rest did not fit.", self.asked[1]["system_prompt"])
                    self.assertTrue(reply["metrics"]["documentsCut"])

    def test_a_long_message_is_never_refused_for_the_documents_beside_it(self):
        self.context = self.runtime.loaded_model.contextTokens = 8192
        for way in WAYS:
            for system, share in (("", 0.6), ("", 0.9), ("Be kind. " * 110, 0.5), ("Be kind. " * 660, 0.35), ("Be kind. " * 660, 0.7)):
                with self.subTest(way, system=len(system), share=share):
                    message = (KNOWN * int(8192 * share * 4 / len(KNOWN))).strip()
                    chat = self.new_chat()
                    self.attach(chat, book=BOOK)
                    reply, why = self.ask(way, message, chat, systemPrompt=system)
                    self.assertTrue(reply, why)
                    self.assertEqual(self.asked[-1]["prompt"], message)
                    self.assertIn('attached these files to this chat: "book.txt"', self.asked[-1]["system_prompt"])
                    self.assertTrue(reply["metrics"]["documentsCut"])

    def test_a_reply_that_got_only_their_names_says_so_and_names_no_source(self):
        self.context = self.runtime.loaded_model.contextTokens = 8192
        for way in WAYS:
            with self.subTest(way):
                system_prompt, reply = self.given(way, (KNOWN * 670).strip(), book=BOOK)
                self.assertNotIn("DOCUMENT CONTEXT", system_prompt)
                self.assertNotIn("what you can read of them", system_prompt)
                self.assertIn('"book.txt". Files whose text is not given to you do not fit', system_prompt)
                self.assertEqual((reply["metrics"]["documentsCut"], reply.get("citations")), ("all", None))

    def test_long_answers_of_the_tools_take_the_place_of_the_documents(self):
        self.context = self.runtime.loaded_model.contextTokens = 8192
        call = [{"id": "c1", "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'}}]
        for way in WAYS:
            with self.subTest(way), mock.patch.object(self.runtime, "generate", self.runtime.generate), mock.patch(
                    "backend_service.tools.calculator.CalculatorTool.execute", return_value=KNOWN * 170):
                self.tool_calls([("", call)] * 3 + [("Four.", None)])
                chat = self.new_chat()
                self.attach(chat, book=BOOK)
                reply, why = self.ask(way, "What is 2+2?", chat, enableTools=True, availableTools=["calculator"])
                self.assertTrue(reply, why)
                self.assertEqual((reply["text"], len(reply["toolCalls"])), ("Four.", 3))
                self.assertEqual([m["text"] for m in self.asked[-1]["history"] if m["role"] == "tool"], [KNOWN * 170] * 3)
                self.assertTrue(reply["metrics"]["documentsCut"])

    def test_nothing_is_asked_twice_when_no_document_is_left_to_shorten(self):
        nothing = with_less_of_the_documents("Names\n--- DOCUMENT CONTEXT ---\ntext\n--- END CONTEXT ---", 0)
        self.assertIsNone(with_less_of_the_documents(nothing, 0))

    def test_a_document_of_the_workspace_goes_along_too(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, \
                mock.patch("backend_service.app.WORKSPACES_DIR", Path(folder)), \
                mock.patch("backend_service.app.WORKSPACES_PATH", Path(folder) / "workspaces.json"):
            workspace = self.client.post("/api/workspaces", json={"title": "Harbour"}).json()
            workspace_id = (workspace.get("workspace") or workspace)["id"]
            answer = self.client.post(f"/api/workspaces/{workspace_id}/documents",
                                      files={"file": ("notes.txt", NOTES.encode(), "text/plain")})
            self.assertEqual(answer.status_code, 200, answer.text)
            chat = self.new_chat()
            self.client.patch(f"/api/chat/sessions/{chat}", json={"workspaceId": workspace_id})
            for way in WAYS:
                with self.subTest(way):
                    self.ask(way, "Fasse das zusammen", chat)
                    self.assertIn(NOTES.strip(), self.asked[-1]["system_prompt"])


class RoomTests(unittest.TestCase):
    """How much of the documents goes along when the engine counts more than the estimate, whatever the texts are."""

    SCRIPTS = (KNOWN, UNKNOWN, PADDED)  # two and a half times from the least to the most a token is taken for, and more

    def sent(self, context, message, document, system, earlier=()):
        """The requests an engine got for them (as ``test_chat_overflow`` counts), or None when it answered none."""
        prompt = f'Files: "a.txt". {_ABOUT}\n{_BEGIN}{document}{_END}\n\n{system}' if document else system
        thread = SentThread([{"role": role, "text": text} for role, text in earlier], message, context_tokens=context,
                            max_tokens=200, system_prompt=prompt)
        requests = []

        def generate(**ask):
            requests.append(ask)
            size = sum(map(tokens, texts(ask)))
            if size >= context:
                raise ContextFull("too long", size - context)
            return ask

        try:
            thread.asking(generate)(prompt=thread.prompt, history=thread.history, system_prompt=prompt)
        except ContextFull:
            return None
        return requests

    def test_what_fits_alone_is_answered_with_any_document_beside_it(self):
        for context in (4096, 8192, 32768):
            for script, other, file in itertools.product(self.SCRIPTS, repeat=3):
                room = context * 2 // 3
                document = file * (room // _estimate_tokens(file))
                for size, prompts in itertools.product(range(1, 20), (0, 1, 3)):
                    message = script * max(1, context * size // 20 // tokens(script))
                    system = other * (context * prompts // 16 // tokens(other))
                    if tokens(message) + tokens(system) + 60 >= context:
                        continue  # too long alone
                    with self.subTest(context=context, message=size / 20, system=prompts / 16, scripts=(script, other, file)):
                        requests = self.sent(context, message, document, system)
                        self.assertIsNotNone(requests)
                        self.assertLessEqual(len(requests), 5)

    def test_a_document_in_a_dense_script_keeps_its_share_beside_a_message(self):
        context = 8192
        for share in (0.1, 0.2, 0.3, 0.4):
            message = KNOWN * int(context * share / tokens(KNOWN))
            document = UNKNOWN * (context * 2 // 3 // _estimate_tokens(UNKNOWN))
            with self.subTest(share=share):
                last = self.sent(context, message, document, "")[-1]
                self.assertGreater(tokens(last["system_prompt"]), context // 4)


class NoTextTests(_Attached):
    def test_a_document_without_text_is_refused_and_leaves_nothing(self):
        from pypdf import PdfWriter

        scan = io.BytesIO()
        pages = PdfWriter()
        pages.add_blank_page(width=200, height=200)
        pages.write(scan)
        chat = self.new_chat()
        for name, data in (("scan.pdf", scan.getvalue()), ("empty.txt", b""), ("blank.md", b" \n\t\n")):
            with self.subTest(name):
                answer = self.client.post(f"/api/chat/sessions/{chat}/documents", files={"file": (name, data)})
                self.assertEqual((answer.status_code, answer.json()["detail"]["code"]), (400, "noText"))
                self.assertIn(f"{name} has no text", answer.json()["detail"]["message"])
                self.assertEqual(self.client.get(f"/api/chat/sessions/{chat}/documents").json()["documents"], [])
                self.assertEqual(list((self.documents / chat).iterdir()), [])


class TextTests(_Attached):
    def test_a_text_put_together_from_its_pieces_is_the_text(self):
        from backend_service.helpers.document_text import _chunk_text

        self.assertEqual(_joined([c if isinstance(c, str) else c["text"] for c in _chunk_text(BOOK)]).split(), BOOK.split())

    def test_less_of_the_documents_leaves_the_rest_of_the_prompt(self):
        prompt = "Names\n--- DOCUMENT CONTEXT ---\n" + KNOWN * 100 + "\n--- END CONTEXT ---\n\nBe brief."
        less = with_less_of_the_documents(prompt, 200)
        self.assertTrue(less.startswith("Names\n--- DOCUMENT CONTEXT ---\nThe boats"))
        self.assertTrue(less.endswith("--- END CONTEXT ---\n\nBe brief."))
        self.assertLess(_estimate_tokens(less), 260)
        self.assertIsNone(with_less_of_the_documents(less, 220))
        self.assertIsNone(with_less_of_the_documents("Be brief.", 1))
        self.assertIsNone(with_less_of_the_documents(None, 1))
