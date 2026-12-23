"""PF-5: what a poll of the app's window carries, and that nothing a chat's messages are read for is lost by it."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from backend_service.app import ChaosEngineState
from tests.test_backend_service import FakeRuntime, fake_library, fake_system_snapshot, make_test_client


def _message(chat: int, n: int) -> dict:
    return {"id": f"c{chat}m{n}", "role": "assistant" if n % 2 else "user", "text": f"Chat {chat}, words {n}. " + "word " * 300,
            "metrics": None}


def _chat(n: int, messages: int = 12) -> dict:
    return {"id": f"session-{n}", "title": f"Chat {n}", "updatedAt": "2026-12-05 10:00:00", "pinned": False, "model": "Mock",
            "modelRef": "mock/model", "messages": [_message(n, m) for m in range(messages)]}


class PageAnswerTests(unittest.TestCase):
    chats = 3

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.path = root / "chats.json"
        self.path.write_text(json.dumps([_chat(n) for n in range(self.chats)]), encoding="utf-8")
        self.state = ChaosEngineState(
            system_snapshot_provider=fake_system_snapshot, library_provider=fake_library, settings_path=root / "settings.json",
            benchmarks_path=root / "benchmarks.json", chat_sessions_path=self.path,
        )
        self.state.runtime = FakeRuntime()
        self.client = make_test_client(self.state)

    def poll(self, known: str = "new") -> dict:
        response = self.client.get("/api/workspace", headers={"Accept": f"application/json;page={known}"})
        self.assertEqual(response.status_code, 200)
        self.size = len(response.content)
        return response.json()

    def chat(self, chat_id: str) -> dict:
        return self.client.get(f"/api/chat/sessions/{chat_id}").json()["session"]

    def test_any_other_client_gets_everything(self) -> None:
        for accept in ("*/*", "application/json", "application/json, text/plain;q=0.5"):
            answer = self.client.get("/api/workspace", headers={"Accept": accept}).json()
            self.assertEqual([len(chat["messages"]) for chat in answer["chatSessions"]], [12] * 3)
            self.assertTrue(answer["featuredModels"])
            self.assertFalse({"known", "chatRows", "chatIds"} & set(answer))

    def test_the_first_answer_has_every_chat_without_its_messages(self) -> None:
        answer = self.poll()
        self.assertNotIn("chatSessions", answer)
        self.assertEqual(answer["chatIds"], ["session-0", "session-1", "session-2"])
        self.assertEqual([row["title"] for row in answer["chatRows"]], ["Chat 0", "Chat 1", "Chat 2"])
        full = self.client.get("/api/workspace").json()
        for row, chat in zip(answer["chatRows"], full["chatSessions"], strict=True):
            self.assertEqual({**row, "messages": chat["messages"]}, {**chat, "messageCount": 12, "rev": row["rev"]})
        self.assertEqual({k: answer[k] for k in ("featuredModels", "library", "benchmarks")},
                         {k: full[k] for k in ("featuredModels", "library", "benchmarks")})

    def test_what_did_not_change_is_not_sent_again(self) -> None:
        first = self.poll()
        again = self.poll(first["known"])
        self.assertEqual((again["chatRows"], again["known"]), ([], first["known"]))
        self.assertFalse({"chatIds", "featuredModels", "library", "benchmarks"} & set(again))
        self.assertTrue({"system", "runtime", "server", "settings", "logs", "activity"} <= set(again))

    def test_a_changed_chat_is_sent_alone_with_the_new_order(self) -> None:
        first = self.poll()
        self.client.patch("/api/chat/sessions/session-2", json={"title": "Renamed"})
        # The other chats too, once: nothing had been saved yet, so there was no saved copy to go by.
        after = self.poll(first["known"])
        self.assertEqual(after["chatIds"], ["session-2", "session-0", "session-1"])
        self.client.patch("/api/chat/sessions/session-2", json={"pinned": True})
        last = self.poll(after["known"])
        self.assertEqual([(row["id"], row["title"], row["pinned"]) for row in last["chatRows"]], [("session-2", "Renamed", True)])
        self.assertNotIn("chatIds", last)

    def test_every_change_of_the_messages_moves_the_rev(self) -> None:
        self.client.patch("/api/chat/sessions/session-0", json={"pinned": True})
        known, rev = "new", {}

        def moved(what: str) -> None:
            nonlocal known
            answer = self.poll(known)
            known = answer["known"]
            rows = {row["id"]: row["rev"] for row in answer["chatRows"]}
            self.assertIn("session-1", rows, what)
            self.assertNotEqual(rows["session-1"], rev.get("session-1"), what)
            self.assertEqual(self.chat("session-1")["rev"], rows["session-1"], what)
            rev.update(rows)

        moved("the first answer")
        with mock.patch.object(self.state, "_time_label", return_value="2026-12-05 10:00:00"):  # all in one second
            self.client.patch("/api/chat/sessions/session-1", json={"deleteMessage": "c1m11"})
            moved("a message was deleted")
            chat = next(s for s in self.state.chat_sessions if s["id"] == "session-1")
            chat["messages"].append(_message(1, 11))
            self.state._persist_sessions()
            moved("a message was put back")
            chat["messages"][3]["variants"] = [{"modelRef": "other", "text": "A second answer"}]
            self.state._persist_sessions()
            moved("a reply got a variant: the same number of messages")
            chat["messages"].append(_message(1, 12))
            moved("a message that is not saved yet")
        self.assertEqual(self.poll(known)["chatRows"], [])

    def test_a_deleted_chat_leaves_the_list(self) -> None:
        known = self.poll()["known"]
        self.client.delete("/api/chat/sessions/session-1")
        self.assertEqual(self.poll(known)["chatIds"], ["session-0", "session-2"])
        self.assertEqual(self.client.get("/api/chat/sessions/session-1").status_code, 404)

    def test_a_number_of_another_run_or_none_at_all_gets_everything(self) -> None:
        known = self.poll()["known"]
        for other in ("new", "0", f"{known.split('-')[0]}-", f"ffffffff-{known.split('-')[1]}"):
            self.assertEqual(len(self.poll(other)["chatRows"]), 3, other)

    def test_a_lost_answer_does_no_harm(self) -> None:
        first = self.poll()
        self.client.patch("/api/chat/sessions/session-1", json={"title": "Renamed"})
        lost = self.poll(first["known"])
        again = self.poll(first["known"])
        self.assertEqual((again["chatRows"], again["chatIds"]), (lost["chatRows"], lost["chatIds"]))

    def test_one_chat_comes_with_all_its_messages(self) -> None:
        saved = json.loads(self.path.read_text(encoding="utf-8"))[1]
        chat = self.chat("session-1")
        self.assertEqual(chat["messages"], saved["messages"])
        self.assertEqual(chat["messageCount"], 12)
        self.assertNotIn("rev", next(s for s in self.state.chat_sessions if s["id"] == "session-1"), "never saved")

    def test_search_reads_titles_messages_and_reasoning(self) -> None:
        self.state.chat_sessions[0]["messages"][1]["reasoning"] = "Perhaps a LIGHTHOUSE"

        def search(words: str) -> list[str]:
            return self.client.post("/api/chat/search", json={"words": words}).json()["ids"]

        self.assertEqual(search("chat 1, WORDS 4"), ["session-1"])
        self.assertEqual(search("lighthouse"), ["session-0"])
        self.assertEqual(search("chat 2"), ["session-2"])
        self.assertEqual(search("nowhere"), [])
        self.assertEqual(search("  "), [])

    def test_a_film_leads_thread_is_in_none_of_them(self) -> None:
        self.state.chat_sessions.append({**_chat(9), "id": "lead-film"})
        self.assertNotIn("lead-film", self.poll()["chatIds"])
        self.assertEqual(self.client.get("/api/chat/sessions/lead-film").status_code, 404)
        self.assertEqual(self.client.post("/api/chat/search", json={"words": "chat 9"}).json()["ids"], [])


class ManyChatsTests(unittest.TestCase):
    """The sizes, with 2,000 chats: 36 MB of messages."""

    chats = 2000
    setUp, poll = PageAnswerTests.setUp, PageAnswerTests.poll

    def test_the_size_of_a_poll(self) -> None:
        self.client.patch("/api/chat/sessions/session-1", json={"pinned": True})
        known = self.poll()["known"]
        self.assertLess(self.size, 1_500_000)
        self.poll(known)
        self.assertLess(self.size, 50_000)
        self.client.patch("/api/chat/sessions/session-2", json={"title": "Renamed"})
        answer = self.poll(known)
        self.assertEqual([row["title"] for row in answer["chatRows"]], ["Renamed"])
        self.assertEqual((answer["chatIds"][0], len(answer["chatIds"])), ("session-2", 2000))
        self.assertLess(self.size, 100_000)


if __name__ == "__main__":
    unittest.main()
