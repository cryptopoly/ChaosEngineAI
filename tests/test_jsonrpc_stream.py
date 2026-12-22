"""The MLX worker pipe stays in step when a stream is abandoned early."""
from __future__ import annotations

import gc
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

from backend_service.inference._reply_stop import ReplyStopped, stoppable
from backend_service.inference.jsonrpc import JsonRpcProcess

# Streams five chunks then ``done``; any other request gets a result payload. None of the fakes here looks at a cancel:
# the pipe stays right with a worker that takes its time. tests/test_mlx_stop.py has the ones that do.
_FAKE_WORKER = textwrap.dedent(
    """
    import json, sys
    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "cancel":
            continue
        if request.get("op") == "stream_generate":
            for i in range(5):
                print(json.dumps({"ok": True, "chunk": {"text": str(i)}}), flush=True)
            print(json.dumps({"ok": True, "done": True, "result": {"tokS": 1.0}}), flush=True)
        else:
            print(json.dumps({"ok": True, "result": {"echo": request.get("op")}}), flush=True)
    """
)


class AbandonedStreamTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        script = Path(self._tmp.name) / "fake_worker.py"
        script.write_text(_FAKE_WORKER, encoding="utf-8")
        self.worker = JsonRpcProcess([sys.executable, str(script)], timeout=10)

    def tearDown(self) -> None:
        self.worker.close(force=True)
        self._tmp.cleanup()

    def test_request_after_an_abandoned_stream_gets_its_own_answer(self) -> None:
        stream = self.worker.stream_request({"op": "stream_generate"})
        self.assertEqual(next(stream)["chunk"]["text"], "0")
        stream.close()  # what a runaway guard or a dropped client does

        self.assertEqual(self.worker.request({"op": "update_profile"}), {"echo": "update_profile"})

    def test_a_finished_stream_leaves_nothing_behind(self) -> None:
        chunks = list(self.worker.stream_request({"op": "stream_generate"}))
        self.assertTrue(chunks[-1]["done"])
        self.assertEqual(self.worker.request({"op": "unload_model"}), {"echo": "unload_model"})


# ``stream`` writes ``n`` lines named after the request, ``pause`` seconds apart, then ``done``; ``echo`` answers with its
# own name and the worker's process id. ``log`` gets the name of every request the worker reads.
_SLOW_WORKER = textwrap.dedent(
    """
    import json, os, sys, time
    log = open(sys.argv[1], "a")
    for line in sys.stdin:
        request = json.loads(line)
        if request["op"] == "cancel":
            continue
        print(request["name"], file=log, flush=True)
        if request["op"] == "stream":
            time.sleep(request.get("read", 0))
            for i in range(request["n"]):
                print(json.dumps({"ok": True, "chunk": {"text": f"{request['name']}{i}"}}), flush=True)
                time.sleep(request["pause"])
            print(json.dumps({"ok": True, "done": True, "result": {"name": request["name"]}}), flush=True)
        else:
            time.sleep(request.get("pause", 0))
            print(json.dumps({"ok": True, "result": {"name": request["name"], "pid": os.getpid()}}), flush=True)
    """
)


class OneTurnAtATimeTests(unittest.TestCase):
    """Two readers of one worker each got part of the other's reply; nobody may wait for ever either."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        script = Path(self._tmp.name) / "slow_worker.py"
        script.write_text(_SLOW_WORKER, encoding="utf-8")
        self.log = Path(self._tmp.name) / "log.txt"
        self.worker = JsonRpcProcess([sys.executable, str(script), str(self.log)], timeout=10)
        self.addCleanup(lambda: self.worker.close(force=True))

    def stream(self, name: str, n: int = 5, pause: float = 0.02):
        return self.worker.stream_request({"op": "stream", "name": name, "n": n, "pause": pause})

    def echo(self, name: str, **fields):
        return self.worker.request({"op": "echo", "name": name, **fields})

    @staticmethod
    def text(responses) -> list[str]:
        return [r["chunk"]["text"] for r in responses if r.get("chunk")]

    def in_thread(self, call):
        """Run ``call`` on a thread; the returned function waits for its answer or the error it raised."""
        outcome: list = []

        def run() -> None:
            try:
                outcome.append(call())
            except Exception as exc:  # noqa: BLE001 - handed to the test
                outcome.append(exc)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def result(within: float = 8.0):
            thread.join(within)
            self.assertFalse(thread.is_alive(), "still waiting")
            return outcome[0]

        return result

    def test_two_replies_at_once_each_get_their_own_lines(self) -> None:
        results = [self.in_thread(lambda name=name: self.text(self.stream(name))) for name in "abc"]
        for name, result in zip("abc", results):
            self.assertEqual(result(), [f"{name}{i}" for i in range(5)])

    def test_a_stream_closed_on_another_thread_or_never_read_leaves_the_worker_free(self) -> None:
        never_read = self.stream("never")
        never_read.close()
        del never_read
        gc.collect()
        closed_elsewhere = self.stream("closed")
        next(closed_elsewhere)
        self.assertIsNone(self.in_thread(closed_elsewhere.close)(within=1.0))  # does not wait for the rest of the reply
        dropped = self.stream("dropped")
        next(dropped)
        del dropped
        gc.collect()
        self.assertEqual(self.echo("next")["name"], "next")
        self.assertEqual(self.text(self.stream("last")), [f"last{i}" for i in range(5)])
        self.assertEqual(self.log.read_text().split(), ["closed", "dropped", "next", "last"])

    def test_a_request_that_cannot_be_written_frees_its_turn(self) -> None:
        self.echo("start")
        self.worker.process.stdin.close()  # the pipe breaks while the worker still runs, or has just seen that
        with self.assertRaisesRegex(RuntimeError, "stdin failed|exited unexpectedly"):
            next(self.stream("broken"))
        self.assertEqual(self.echo("after")["name"], "after")  # a new worker

    def test_a_reader_may_ask_the_worker_something_else_in_the_middle(self) -> None:
        """A tool turn, a title, a delve: on this thread or on one the reader waits for."""
        def turn():
            stream = self.stream("reply")
            read = [next(stream)]
            here = self.echo("here")["name"]
            there = self.in_thread(lambda: self.echo("there")["name"])()
            return self.text(read + list(stream)), here, there

        self.assertEqual(self.in_thread(turn)(), ([f"reply{i}" for i in range(5)], "here", "there"))

    def test_after_the_last_line_the_worker_is_free_even_if_the_reader_stops_there(self) -> None:
        stream = self.stream("reply", n=1)
        while not next(stream).get("done"):
            pass
        self.assertEqual(self.in_thread(lambda: self.echo("next"))()["name"], "next")

    def test_unload_ends_the_reader_and_whoever_waits(self) -> None:
        for force in (True, False):
            with self.subTest(force=force):
                self.log.write_text("")
                old = self.echo("old")["pid"]
                stream = self.stream("reply", n=500)
                next(stream)
                reader = self.in_thread(lambda: list(stream))
                waiting = self.in_thread(lambda: self.echo("waiting"))
                time.sleep(0.3)
                started = time.monotonic()
                self.worker.close(force=force)
                # The next model's worker is up before the old one's callers have noticed.
                new = self.echo("new")["pid"]
                for result in (reader, waiting):
                    self.assertRegex(str(result(within=2.0)), "model was unloaded")
                self.assertLess(time.monotonic() - started, 3.0)
                self.assertNotEqual(old, new)
                self.assertEqual(self.log.read_text().split(), ["old", "reply", "new"])
                self.assertEqual(self.echo("still")["pid"], new)  # nothing of the old worker closed the new one

    def test_a_worker_that_dies_ends_the_reader_and_whoever_waits(self) -> None:
        stream = self.stream("reply", n=500)
        next(stream)
        reader = self.in_thread(lambda: list(stream))
        waiting = self.in_thread(lambda: self.echo("waiting"))
        time.sleep(0.3)
        self.worker.process.kill()
        for result in (reader, waiting):
            self.assertRegex(str(result()), "exited unexpectedly")
        self.assertFalse(self.worker.is_alive())

    def test_waiting_does_not_count_as_silence(self) -> None:
        self.worker.timeout = 1.0
        first = self.in_thread(lambda: self.text(self.stream("first", n=8, pause=0.3)))
        time.sleep(0.3)
        self.assertEqual(self.echo("second")["name"], "second")  # waited longer than its own limit
        self.assertEqual(len(first()), 8)

    def test_a_long_prompt_is_not_silence_but_a_reply_that_stops_is(self) -> None:
        """BC-03: the worker says nothing while it reads the prompt; the limit counts from its first line."""
        self.worker.timeout = 0.6
        reply = self.worker.stream_request({"op": "stream", "name": "long", "n": 2, "pause": 0, "read": 1.5})
        waiting = self.in_thread(lambda: self.echo("behind it"))  # nor does it make one that waits give up
        self.assertEqual(self.text(reply), ["long0", "long1"])
        self.assertEqual(waiting()["name"], "behind it")
        with self.assertRaisesRegex(RuntimeError, "Timed out"):
            list(self.stream("stops", n=2, pause=60))

    def test_a_silent_worker_nobody_reads_is_given_up(self) -> None:
        self.worker.timeout = 1.0
        stream = self.stream("reply", n=2, pause=60)
        next(stream)
        stream.close()
        self.assertRegex(str(self.in_thread(lambda: self.echo("next"))()), "Timed out")
        self.assertEqual(self.echo("after")["name"], "after")

    def test_a_request_that_waits_can_be_stopped_and_is_never_sent(self) -> None:
        stop = threading.Event()
        stream = self.stream("reply", n=30)
        next(stream)

        def stopped_turn():
            with stoppable(stop.is_set):
                return next(self.stream("stopped"))

        waiting = self.in_thread(stopped_turn)
        time.sleep(0.3)
        stop.set()
        self.assertIsInstance(waiting(within=1.0), ReplyStopped)
        self.assertEqual(len(self.text(stream)), 29)
        self.echo("next")
        self.assertEqual(self.log.read_text().split(), ["reply", "next"])


# Prints ``kb`` KB to stderr before it answers; ``die`` ends the worker instead.
_CHATTY_WORKER = textwrap.dedent(
    """
    import json, sys
    for line in sys.stdin:
        request = json.loads(line)
        for _ in range(request["kb"]):
            sys.stderr.buffer.write(b"\\r" + b"\\xff" * 1023)
        if request.get("die"):
            sys.stderr.write("the real reason")
            sys.exit(3)
        sys.stderr.flush()
        print(json.dumps({"ok": True, "result": {"kb": request["kb"]}}), flush=True)
    """
)


class ChattyWorkerTests(unittest.TestCase):
    """B1458: progress bars filled the unread stderr pipe and the worker stopped in the middle of a load."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        script = Path(self._tmp.name) / "chatty_worker.py"
        script.write_text(_CHATTY_WORKER, encoding="utf-8")
        self.worker = JsonRpcProcess([sys.executable, str(script)], timeout=10)

    def tearDown(self) -> None:
        self.worker.close(force=True)
        self._tmp.cleanup()

    def test_more_stderr_than_the_pipe_holds_does_not_block_the_worker(self) -> None:
        self.assertEqual(self.worker.request({"kb": 512}), {"kb": 512})
        self.assertEqual(self.worker.request({"kb": 512}), {"kb": 512})

    def test_the_end_of_stderr_still_explains_a_worker_that_died(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "the real reason"):
            self.worker.request({"kb": 512, "die": True})


if __name__ == "__main__":
    unittest.main()
