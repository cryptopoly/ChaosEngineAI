"""CHAT-01: a picture sent in a chat is kept beside it, shown again by its name, and sent again by a Retry. The engine
is a stand-in that notes what it gets."""

from __future__ import annotations

import base64
import io
import json
import os
from unittest import mock

from PIL import Image

from backend_service.helpers.request_guards import ContextFull
from backend_service.state.chat_pictures import MAX_BYTES
from tests.test_chat_both_ways import WAYS
from tests.test_chat_documents import NOTES, _Attached


def picture(colour="red", size=(8, 6), kind="PNG", **options) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, colour).save(out, format=kind, **options)
    return out.getvalue()


def picture_of(pixels: bytes, size) -> bytes:
    out = io.BytesIO()
    Image.frombytes("RGB", size, pixels).save(out, format="PNG")
    return out.getvalue()


def text(data: bytes) -> str:
    return base64.b64encode(data).decode()


def opened(sent: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(sent)))


RED, BLUE = text(picture()), text(picture("blue"))
_LYING = Image.Exif()
_LYING[0x0112] = 6  # as a phone held upright saves it
PHOTO = text(picture(size=(3000, 2000), kind="JPEG", exif=_LYING))
DAMAGED = text(picture_of(os.urandom(12_288), (64, 64))[:5000])  # it begins as a picture and ends in the middle


class _Pictures(_Attached):
    def setUp(self):
        super().setUp()
        self.runtime.loaded_model.visionEnabled = True
        self.sent = []  # the pictures of each request to the engine
        answer, stream = self.runtime.generate, self.runtime.stream_generate

        def generate(**ask):
            self.sent.append(ask.get("images"))
            return answer(**ask)

        def stream_generate(**ask):
            self.sent.append(ask.get("images"))
            yield from stream(**ask)

        self.runtime.generate, self.runtime.stream_generate = generate, stream_generate

    def files(self, chat):
        folder = self.documents / chat
        return sorted(f.name for f in folder.iterdir() if f.is_file()) if folder.exists() else []

    def get(self, chat, name, **query):
        return self.client.get(f"/api/chat/sessions/{chat}/images/{name}", params=query)


class KeptTests(_Pictures):
    def test_it_is_kept_in_the_chats_folder_and_the_message_has_its_name(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.new_chat()
                self.ask(way, "What is this?", chat, images=[RED, text(picture("green", kind="JPEG"))])
                question, reply = self.thread(chat)
                self.assertEqual(sorted(question["images"]), self.files(chat))
                self.assertEqual([name.rpartition(".")[2] for name in question["images"]], ["png", "jpg"])
                self.assertNotIn("images", reply)
                saved = next(s for s in json.loads(self.sessions_path.read_text("utf-8")) if s["id"] == chat)
                self.assertEqual(saved["messages"][0]["images"], question["images"])
                self.assertNotIn(RED[:60], self.sessions_path.read_text("utf-8"))
                whole = self.get(chat, question["images"][0])
                self.assertEqual((whole.content, whole.headers["content-type"]), (base64.b64decode(RED), "image/png"))

    def test_all_kinds_the_page_takes(self):
        kinds = {"PNG": "png", "JPEG": "jpg", "GIF": "gif", "WEBP": "webp", "BMP": "bmp"}
        chat = self.new_chat()
        self.ask("streamed", "What are these?", chat, images=[text(picture(kind=kind)) for kind in kinds])
        names = self.thread(chat)[0]["images"]
        self.assertEqual([name.rpartition(".")[2] for name in names], list(kinds.values()))
        for name in names:
            with self.subTest(name):
                self.assertEqual(self.get(chat, name, size=640).status_code, 200)

    def test_the_thread_gets_a_small_copy_the_right_way_up(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[PHOTO])
        small = self.get(chat, self.thread(chat)[0]["images"][0], size=640)
        self.assertEqual(Image.open(io.BytesIO(small.content)).size, (427, 640))

    def test_what_is_no_picture_or_too_large_is_refused_and_leaves_nothing(self):
        large = base64.b64encode(picture()[:8] + bytes(MAX_BYTES)).decode()
        for path in ("/api/chat/generate/stream", "/api/chat/generate"):
            for bad in ("aGk=", "not base64!", text(b"<svg onload=alert(1)>"), large):
                with self.subTest(path, bad=bad[:12]):
                    chat = self.new_chat()
                    answer = self.client.post(path, json={
                        "sessionId": chat, "prompt": "What is this?", "images": [RED, bad]})
                    self.assertEqual((answer.status_code, answer.json()["detail"]["code"]), (400, "badPicture"))
                    self.assertEqual((self.thread(chat), self.files(chat), self.sent), ([], [], []))

    def test_only_a_picture_of_this_chat_is_given(self):
        chat, other = self.new_chat(), self.new_chat()
        self.attach(chat, notes=NOTES)
        self.ask("streamed", "What is this?", other, images=[RED])
        theirs = self.thread(other)[0]["images"][0]
        document = self.files(chat)[0]
        (self.documents / "picture-outside.png").write_bytes(picture())
        for name in (theirs, document, f"..%2F{other}%2F{theirs}", "..%2Fpicture-outside.png", "picture-0.png"):
            with self.subTest(name):
                self.assertEqual(self.get(chat, name).status_code, 404)
        self.assertEqual(self.get(other, theirs, size=99999).status_code, 400)

    def test_a_link_in_the_chats_folder_leads_nowhere(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[RED])
        outside, link = self.documents / "outside.png", f"picture-{'a' * 32}.png"
        outside.write_bytes(picture())
        try:
            os.symlink(outside, self.documents / chat / link)
        except OSError:
            self.skipTest("this account may not make links")
        self.assertEqual(self.get(chat, link).status_code, 404)

    def test_a_disk_that_takes_no_more_does_not_end_the_reply(self):
        chat = self.new_chat()
        with mock.patch("pathlib.Path.write_bytes", side_effect=OSError(28, "No space left on device")):
            reply, why = self.ask("streamed", "What is this?", chat, images=[RED])
        self.assertTrue(reply, why)
        self.assertEqual((self.sent, self.files(chat)), ([[RED]], []))
        self.assertNotIn("images", self.thread(chat)[0])
        self.assertTrue(any("could not be kept" in entry["message"] for entry in self.state.logs))

    def test_a_question_that_does_not_get_into_the_chat_leaves_no_picture(self):
        chat = self.chat("hi", "hello")
        self.runtime.fail_at = 0
        self.ask("in one piece", "What is this?", chat, images=[RED])
        self.assertEqual((len(self.thread(chat)), self.files(chat)), (2, []))


class SentAgainTests(_Pictures):
    def test_a_retry_sends_it_again_and_keeps_it(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.new_chat()
                self.ask(way, "What is this?", chat, images=[RED, BLUE])
                question, reply = self.thread(chat)
                names = question["images"]
                self.sent.clear()
                self.ask(way, "What is this?", chat, replaces=[question["id"], reply["id"]])
                self.assertEqual(self.sent, [[RED, BLUE]])
                self.assertEqual((len(self.thread(chat)), self.thread(chat)[0]["images"]), (2, names))
                self.assertEqual(self.files(chat), sorted(names))

    def test_one_that_failed_is_sent_again_and_goes_with_the_next_message(self):
        chat = self.chat("hi", "hello")
        self.runtime.fail_at = 0
        self.ask("streamed", "What is this?", chat, images=[RED])
        failed = self.thread(chat)[-1]
        self.assertEqual(self.files(chat), failed["images"])
        self.runtime.fail_at = None
        self.sent.clear()
        self.ask("streamed", "And its size?", chat, images=[BLUE])
        self.assertEqual((self.sent, self.asked[-1]["prompt"]), ([[RED, BLUE]], "What is this?\n\nAnd its size?"))
        self.runtime.loaded_model.visionEnabled = False
        self.sent.clear()
        del self.thread(chat)[-2:]
        self.ask("streamed", "And its size?", chat)
        self.assertEqual(self.sent, [None])

    def test_the_same_picture_attached_again_after_a_failure_is_sent_once(self):
        chat = self.new_chat()
        self.runtime.fail_at = 0
        self.ask("streamed", "What is this?", chat, images=[PHOTO])
        self.runtime.fail_at = None
        self.sent.clear()
        self.ask("streamed", "What is this?", chat, images=[PHOTO])
        self.assertEqual(self.sent, [[PHOTO]])

    def test_one_whose_file_is_gone_is_left_out_and_the_log_says_so(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[RED])
        question = self.thread(chat)[0]
        (self.documents / chat / question["images"][0]).unlink()
        self.sent.clear()
        reply, why = self.ask("streamed", "What is this?", chat, replaces=[question["id"]])
        self.assertTrue(reply, why)
        self.assertEqual(self.sent, [[]])
        self.assertTrue(any("was not sent to the model" in entry["message"] for entry in self.state.logs))

    def test_a_second_model_and_a_critique_get_it_and_the_documents(self):
        chat = self.new_chat()
        self.attach(chat, notes=NOTES)
        self.ask("streamed", "What is this?", chat, images=[RED])
        loaded = self.runtime.loaded_model
        self.sent.clear()
        answer = self.client.post(f"/api/chat/sessions/{chat}/variants", json={
            "messageIndex": 1, "modelRef": loaded.ref, "modelName": "Second", "source": "catalog", "backend": "mock"})
        self.assertEqual(answer.status_code, 200, answer.text)
        self.assertIn(NOTES.strip(), self.asked[-1]["system_prompt"])
        self.assertEqual(self.client.post(f"/api/chat/sessions/{chat}/delve/1").status_code, 200)
        self.assertIn(NOTES.strip(), self.asked[-1]["system_prompt"])
        self.assertIn("careful reviewer", self.asked[-1]["system_prompt"])
        self.assertEqual(self.sent, [[RED], [RED]])


class LaterQuestionTests(_Pictures):
    """The history of a request has a picture in ``images`` of its own message, as the engines take it."""

    def pictures_of_history(self):
        return [m.get("images") for m in self.asked[-1]["history"]]

    def test_a_later_question_goes_with_the_last_pictures_in_their_own_message(self):
        for way in WAYS:
            for more in ({}, {"enableTools": True, "availableTools": ["calculator"]}):
                with self.subTest(way, **more):
                    chat = self.new_chat()
                    self.ask(way, "What is this?", chat, images=[RED])
                    self.ask(way, "And these?", chat, images=[BLUE, RED])
                    self.assertEqual(self.pictures_of_history(), [None, None])  # the new ones are all it gets
                    self.sent.clear()
                    self.ask(way, "Which one is larger?", chat, **more)
                    self.assertEqual(self.pictures_of_history(), [None, None, [BLUE, RED], None])
                    self.assertFalse(self.sent[0])
                    self.assertNotIn(RED, json.dumps(self.thread(chat)))
                    self.runtime.loaded_model.visionEnabled = False
                    self.ask(way, "And now?", chat, **more)
                    self.assertEqual(self.pictures_of_history(), [None] * 6)
                    self.runtime.loaded_model.visionEnabled = True

    def test_a_large_one_goes_with_it_as_a_smaller_copy_the_right_way_up(self):
        """At its full size a photo is more than 10,000 tokens for some models, and each question reads it again."""
        for way in WAYS:
            for more in ({}, {"enableTools": True, "availableTools": ["calculator"]}):
                with self.subTest(way, **more):
                    chat = self.new_chat()
                    self.sent.clear()
                    self.ask(way, "What is this?", chat, images=[PHOTO])
                    self.assertEqual(self.sent, [[PHOTO]])  # the question's own is as it was attached
                    self.ask(way, "And its size?", chat, **more)
                    [again] = self.pictures_of_history()[0]
                    self.assertEqual((opened(again).size, opened(again).format), ((683, 1024), "JPEG"))
                    self.sent.clear()
                    question, reply = self.thread(chat)[:2]
                    self.ask(way, "What is this?", chat, replaces=[question["id"], reply["id"]])
                    self.assertEqual(self.sent, [[PHOTO]])

    def test_the_smaller_copy_of_one_of_any_kind_shows_the_same(self):
        clear = Image.new("RGBA", (2048, 1024), (250, 250, 250, 0))  # an engine sees a light ground there, not a black one
        for name, image, kind in (("clear", clear, "PNG"), ("colours by number", clear.convert("RGB").quantize(), "GIF"),
                                  ("grey", clear.convert("L"), "WEBP"), ("printed", clear.convert("RGB").convert("CMYK"), "JPEG")):
            with self.subTest(name):
                out = io.BytesIO()
                image.save(out, format=kind)
                chat = self.new_chat()
                self.ask("streamed", "What is this?", chat, images=[text(out.getvalue())])
                self.ask("streamed", "And its size?", chat)
                again = opened(self.pictures_of_history()[0][0])
                self.assertEqual((again.size, again.format), ((1024, 512), "JPEG"))
                self.assertGreater(min(again.getpixel((5, 5))), 240)

    def test_one_that_got_no_answer_goes_with_the_next_message_as_a_smaller_copy(self):
        chat = self.new_chat()
        self.runtime.fail_at = 0
        self.ask("streamed", "What is this?", chat, images=[PHOTO])
        self.runtime.fail_at = None
        self.sent.clear()
        reply, _why = self.ask("streamed", "And its size?", chat)
        [[again]] = self.sent
        self.assertEqual(opened(again).size, (683, 1024))
        self.assertNotIn("leftOutPictures", reply["metrics"])

    def test_one_that_cannot_be_read_is_left_out_and_the_reply_says_so(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[DAMAGED, RED])
        reply, why = self.ask("streamed", "And its size?", chat)
        self.assertTrue(reply, why)
        self.assertEqual(self.pictures_of_history(), [[RED], None])
        self.assertEqual(reply["metrics"]["leftOutPictures"], 1)
        self.assertTrue(any("was not sent to the model" in entry["message"] for entry in self.state.logs))

    def test_it_is_left_out_when_it_does_not_fit_and_its_message_is_not(self):
        for way in WAYS:
            with self.subTest(way):
                chat = self.new_chat()
                self.context = self.runtime.loaded_model.contextTokens = 8192
                self.ask(way, "What is this?", chat, images=[RED])
                self.context = self.runtime.loaded_model.contextTokens = 1500
                reply, _why = self.ask(way, "And its size?", chat)
                self.assertEqual([m["text"] for m in self.asked[-1]["history"]][0], "What is this?")
                self.assertEqual(self.pictures_of_history(), [None, None])
                self.assertEqual(reply["metrics"]["leftOutPictures"], 1)
                self.context = self.runtime.loaded_model.contextTokens = 8192
                reply, _why = self.ask(way, "And its colour?", chat)
                self.assertEqual(self.pictures_of_history(), [[RED], None, None, None])
                self.assertNotIn("leftOutPictures", reply["metrics"])

    def test_the_reply_of_a_model_that_cannot_see_says_that_it_did_not_get_them(self):
        for way in WAYS:
            with self.subTest(way):
                self.runtime.loaded_model.visionEnabled = True
                chat = self.new_chat()
                self.ask(way, "What are these?", chat, images=[RED, BLUE])
                self.runtime.loaded_model.visionEnabled = False
                reply, _why = self.ask(way, "Which is larger?", chat)
                self.assertEqual(reply["metrics"]["leftOutPictures"], 2)
                reply, _why = self.ask(way, "And this?", chat, images=[RED])  # the engine's note is about this one
                self.assertNotIn("leftOutPictures", reply["metrics"])

    def test_a_second_model_that_cannot_see_is_asked_with_them_so_that_its_answer_has_the_engines_note(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[RED])
        self.runtime.loaded_model.visionEnabled = False
        self.sent.clear()
        self.client.post(f"/api/chat/sessions/{chat}/variants", json={
            "messageIndex": 1, "modelRef": self.runtime.loaded_model.ref, "modelName": "Second", "source": "catalog",
            "backend": "mock"})
        self.client.post(f"/api/chat/sessions/{chat}/delve/1")
        self.assertEqual(self.sent, [[RED], [RED]])

    def test_it_is_left_out_when_the_engine_finds_the_request_too_long(self):
        self.context = self.runtime.loaded_model.contextTokens = 8192  # a third of it has room for the picture
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[RED])
        stream = self.runtime.stream_generate

        def takes_no_pictures(**ask):
            if any(m.get("images") for m in ask["history"]):
                raise ContextFull("too long", 50)
            yield from stream(**ask)

        self.runtime.stream_generate = takes_no_pictures
        reply, why = self.ask("streamed", "And its size?", chat)
        self.assertTrue(reply, why)
        self.assertEqual(self.pictures_of_history(), [None, None])
        self.assertEqual(reply["metrics"]["leftOutPictures"], 1)

    def test_a_second_model_gets_it_too(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[RED])
        self.ask("streamed", "And its size?", chat)
        self.assertEqual(self.client.post(f"/api/chat/sessions/{chat}/variants", json={
            "messageIndex": 3, "modelRef": self.runtime.loaded_model.ref, "modelName": "Second", "source": "catalog",
            "backend": "mock"}).status_code, 200)
        self.assertEqual(self.pictures_of_history(), [[RED], None])


class ChatAndPictureTests(_Pictures):
    def test_it_goes_with_the_chat_and_a_fork_has_its_own(self):
        chat = self.new_chat()
        noise = picture_of(os.urandom(120_000), (200, 200))
        self.ask("streamed", "What is this?", chat, images=[text(noise)])
        self.ask("streamed", "And this?", chat, images=[BLUE])
        first, second = self.thread(chat)[0]["images"][0], self.thread(chat)[2]["images"][0]
        fork = self.client.post(f"/api/chat/sessions/{chat}/fork", json={"forkAtMessageIndex": 1}).json()["session"]
        self.assertEqual((self.files(fork["id"]), fork["messages"][0]["images"]), ([first], [first]))
        rows = {row["id"]: row["bytes"] for row in self.client.get("/api/cleanup/items").json()["threads"]}
        self.assertGreater(rows[chat], len(noise))
        self.assertGreater(len(noise), 100_000)
        self.assertLess(len(json.dumps(self.thread(chat))), 50_000)
        self.assertEqual(self.client.delete(f"/api/chat/sessions/{chat}").status_code, 200)
        self.assertEqual(self.files(chat), [])
        self.assertEqual(self.get(chat, second).status_code, 404)
        self.assertEqual(self.get(fork["id"], first).status_code, 200)

    def test_a_fork_does_not_name_one_that_is_gone(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[RED])
        for file in (self.documents / chat).iterdir():
            file.unlink()
        fork = self.client.post(f"/api/chat/sessions/{chat}/fork", json={"forkAtMessageIndex": 1}).json()["session"]
        self.assertEqual(fork["messages"][0]["images"], [])
        self.assertFalse((self.documents / fork["id"]).exists())

    def test_undo_of_a_deleted_message_puts_back_its_names_and_never_the_picture_itself(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[RED])
        question = dict(self.thread(chat)[0])
        for sent, kept in ((question["images"], question["images"]),
                           ([f"data:image/png;base64,{RED}", *question["images"], "picture-0.png", 7], question["images"]),
                           ([f"data:image/png;base64,{RED}"], None)):
            with self.subTest(sent=str(sent)[:60]):
                self.client.patch(f"/api/chat/sessions/{chat}", json={"deleteMessage": question["id"]})
                answer = self.client.patch(f"/api/chat/sessions/{chat}", json={
                    "restoreMessage": {"message": {**question, "images": sent}, "before": []}})
                self.assertEqual(answer.status_code, 200, answer.text)
                self.assertEqual(self.thread(chat)[0].get("images"), kept)
                self.assertNotIn(RED[:60], self.sessions_path.read_text("utf-8"))

    def test_the_poll_and_the_list_do_not_carry_it(self):
        chat = self.new_chat()
        self.ask("streamed", "What is this?", chat, images=[RED])
        for path in ("/api/workspace", f"/api/chat/sessions/{chat}"):
            with self.subTest(path):
                self.assertNotIn(RED[:60], self.client.get(path).text)
