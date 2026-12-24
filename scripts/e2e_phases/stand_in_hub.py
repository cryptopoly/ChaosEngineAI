"""A Hugging Face Hub of our own on 127.0.0.1, for checks of downloads: no request leaves the computer.

It answers what the app and ``huggingface_hub`` ask for a download: the record of a repository, its file tree and the
files, with ranges. ``cut()`` drops every connection as a lost line does, ``restore()`` brings it back. ``app_env()``
points the download processes at it; ``reads()`` does so for the requests this process makes itself.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator
from unittest import mock

HUB = "https://huggingface.co"
_CHUNK = 64 * 1024


class StandInHub:
    """``repos`` maps ``owner/name`` to ``{path: bytes, or a size in bytes for a file that is only listed}``."""

    def __init__(self, repos: dict[str, dict[str, bytes | int]]):
        self.repos = repos
        self.extra: dict[str, dict[str, Any]] = {}  # more fields of a repository's record (tags, pipeline_tag, ...)
        self.refuse: dict[str, int] = {}  # HTTP status for every request about a repository
        self.offline = threading.Event()
        self.hold_after: int | None = None  # a file stops arriving after this many bytes until ``release()``
        self._released = threading.Event()
        self.served: list[tuple[str, int]] = []  # (file, first byte) of every file request
        self.requests = 0
        hub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args: Any) -> None:
                pass

            def do_HEAD(self) -> None:
                hub._answer(self, body=False)

            def do_GET(self) -> None:
                hub._answer(self, body=True)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request: Any, client_address: Any) -> None:
                pass  # a download process that was stopped drops its connections

        self._server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True, name="stand-in-hub").start()

    def close(self) -> None:
        self.offline.set()
        self._released.set()
        self._server.shutdown()
        self._server.server_close()

    def cut(self) -> None:
        self.offline.set()

    def restore(self) -> None:
        self.hold_after = None
        self._released.set()
        self.offline.clear()

    def app_env(self) -> dict[str, str]:
        return {"HF_ENDPOINT": self.url, "HF_HUB_DISABLE_TELEMETRY": "1"}

    @contextlib.contextmanager
    def reads(self) -> Iterator[None]:
        """Send this process's own requests to the Hub here, and fail any other one."""
        real = urllib.request.urlopen

        def urlopen(request: Any, *args: Any, **kwargs: Any) -> Any:
            url = request.full_url if isinstance(request, urllib.request.Request) else str(request)
            if not url.startswith(HUB):
                if url.startswith("http://127.0.0.1"):
                    return real(request, *args, **kwargs)
                raise OSError(f"no request to {url} in this check")
            kwargs.pop("context", None)
            return real(self.url + url[len(HUB):], *args, **kwargs)

        with mock.patch("urllib.request.urlopen", urlopen):
            yield

    # -- answers -------------------------------------------------------------------------------------------------

    def sha(self, repo: str) -> str:
        return hashlib.sha1(repo.encode()).hexdigest()

    @staticmethod
    def _size(content: bytes | int) -> int:
        return content if isinstance(content, int) else len(content)

    @staticmethod
    def _etag(path: str, content: bytes | int) -> str:
        return hashlib.sha256(path.encode() if isinstance(content, int) else content).hexdigest()

    def record(self, repo: str) -> dict[str, Any]:
        files = self.repos[repo]
        return {
            "id": repo, "modelId": repo, "sha": self.sha(repo), "private": False, "gated": False, "disabled": False,
            "downloads": 10, "likes": 1, "tags": [], "createdAt": "2026-01-01T00:00:00.000Z",
            "lastModified": "2026-01-01T00:00:00.000Z",
            "siblings": [
                {"rfilename": path, "size": self._size(content),
                 "lfs": {"sha256": self._etag(path, content), "size": self._size(content), "pointerSize": 134}}
                for path, content in files.items()
            ],
            **self.extra.get(repo, {}),
        }

    def _search(self, query: dict[str, list[str]]) -> list[dict[str, Any]]:
        """As the Hub: repositories whose name holds the words typed, wherever in the name."""
        words = " ".join(query.get("search") or []).lower().split()
        return [self.record(repo) for repo in self.repos if all(word in repo.lower() for word in words)]

    def _answer(self, handler: BaseHTTPRequestHandler, *, body: bool) -> None:
        self.requests += 1
        if self.offline.is_set():
            handler.close_connection = True
            return
        parsed = urllib.parse.urlparse(handler.path)
        path = urllib.parse.unquote(parsed.path)
        if path == "/api/models":
            return self._json(handler, self._search(urllib.parse.parse_qs(parsed.query)), body)
        found = re.fullmatch(r"/api/models/([^/]+/[^/]+)(?:/(revision|tree)/([^/]+))?(?:/.*)?", path)
        if found and found.group(1) in self.repos:
            repo = found.group(1)
            if self._refused(handler, repo):
                return None
            if found.group(2) == "tree":
                return self._json(handler, [
                    {"type": "file", "path": name, "size": self._size(content), "oid": self._etag(name, content)[:40],
                     "lfs": {"oid": self._etag(name, content), "size": self._size(content), "pointerSize": 134}}
                    for name, content in self.repos[repo].items()
                ], body)
            return self._json(handler, self.record(repo), body)
        found = re.fullmatch(r"/([^/]+/[^/]+)/resolve/[^/]+/(.+)", path)
        if found and found.group(2) in self.repos.get(found.group(1), {}):
            if self._refused(handler, found.group(1)):
                return None
            return self._file(handler, found.group(1), found.group(2), body)
        return self._error(handler, 404, "RepoNotFound")

    def _refused(self, handler: BaseHTTPRequestHandler, repo: str) -> bool:
        status = self.refuse.get(repo)
        if status:
            self._error(handler, status, {401: "RepoNotFound", 403: "GatedRepo", 404: "RepoNotFound"}.get(status, ""))
        return bool(status)

    @staticmethod
    def _error(handler: BaseHTTPRequestHandler, status: int, code: str) -> None:
        handler.send_response(status)
        if code:
            handler.send_header("X-Error-Code", code)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    @staticmethod
    def _json(handler: BaseHTTPRequestHandler, data: Any, body: bool) -> None:
        raw = json.dumps(data).encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(raw)))
        handler.end_headers()
        if body:
            handler.wfile.write(raw)

    def _file(self, handler: BaseHTTPRequestHandler, repo: str, name: str, body: bool) -> None:
        content = self.repos[repo][name]
        size = self._size(content)
        wanted = re.fullmatch(r"bytes=(\d+)-.*", handler.headers.get("Range") or "")
        first = int(wanted.group(1)) if wanted else 0
        handler.send_response(206 if wanted else 200)
        handler.send_header("ETag", f'"{self._etag(name, content)}"')
        handler.send_header("X-Repo-Commit", self.sha(repo))
        handler.send_header("Accept-Ranges", "bytes")
        handler.send_header("Content-Type", "application/octet-stream")
        if wanted:
            handler.send_header("Content-Range", f"bytes {first}-{size - 1}/{size}")
        handler.send_header("Content-Length", str(size - first))
        handler.end_headers()
        if not body:
            return
        self.served.append((name, first))
        for start in range(first, size, _CHUNK):
            if self.hold_after is not None and start - first >= self.hold_after:
                handler.wfile.flush()
                self._released.wait(120)
            if self.offline.is_set():
                handler.close_connection = True
                return
            end = min(size, start + _CHUNK)
            handler.wfile.write(bytes(end - start) if isinstance(content, int) else content[start:end])


def partial_bytes(cache: Path) -> int:
    """The size of the largest unfinished file in a model cache. The Hub library's own files come and go meanwhile."""
    try:
        return max((path.stat().st_size for path in cache.glob("models--*/blobs/*.incomplete")), default=0)
    except OSError:
        return 0


def wait_for(condition: Any, seconds: float = 60.0) -> bool:
    """True once ``condition()`` holds; False when it does not within ``seconds``."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if condition():
            return True
        time.sleep(0.05)
    return bool(condition())
