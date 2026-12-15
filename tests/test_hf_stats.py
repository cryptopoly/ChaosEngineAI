"""Hugging Face likes and downloads behind the "Most popular" pick: file cache, refresh rules, offline behaviour."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend_service.helpers import hf_stats
from backend_service.helpers.chat_picks import chat_picks
from tests.test_chat_picks import CARD_24, _family, _variant


class StatsFileTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "hf-stats.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_missing_or_broken_file_is_empty_not_an_error(self):
        self.assertEqual(hf_stats.load_stats(self.path), {"fetchedAt": None, "repos": {}})
        self.path.write_text("{not json", encoding="utf-8")
        self.assertEqual(hf_stats.load_stats(self.path)["repos"], {})

    def test_refresh_merges_and_dates_the_file(self):
        now = datetime(2026, 11, 23, tzinfo=timezone.utc)
        ok = hf_stats.refresh_stats(
            ["org/a", "org/b"], self.path,
            fetch=lambda repo: {"likes": 5, "downloads": 100, "downloadsAllTime": 900} if repo == "org/a" else None,
            now=now,
        )
        self.assertTrue(ok)
        stats = hf_stats.load_stats(self.path)
        self.assertEqual(stats["fetchedAt"], now.isoformat())
        self.assertEqual(list(stats["repos"]), ["org/a"])

    def test_offline_refresh_changes_nothing(self):
        self.path.write_text(json.dumps({"fetchedAt": "x", "repos": {"org/a": {"downloads": 1}}}), encoding="utf-8")
        self.assertFalse(hf_stats.refresh_stats(["org/a"], self.path, fetch=lambda repo: None))
        self.assertEqual(hf_stats.load_stats(self.path)["repos"], {"org/a": {"downloads": 1}})

    def test_fresh_file_with_every_repo_is_not_refreshed(self):
        now = datetime.now(timezone.utc)
        stats = {"fetchedAt": now.isoformat(), "repos": {"org/a": {}}}
        self.assertTrue(hf_stats._is_fresh(stats, ["org/a"], now))
        self.assertFalse(hf_stats._is_fresh(stats, ["org/a", "org/new"], now))
        self.assertFalse(hf_stats._is_fresh(stats, ["org/a"], now + timedelta(days=2)))
        self.assertFalse(hf_stats._is_fresh({"fetchedAt": None, "repos": {}}, ["org/a"], now))

    def test_background_refresh_never_starts_under_test_or_offline(self):
        self.assertFalse(hf_stats.refresh_in_background(["org/a"], self.path))


class FetchAndRefreshTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "hf-stats.json"

    def tearDown(self):
        self.dir.cleanup()

    def test_fetch_reads_release_date_likes_and_both_download_counts_through_the_hub_client(self):
        from unittest import mock

        body = json.dumps({"likes": 7, "downloads": 30, "downloadsAllTime": 900,
                           "createdAt": "2025-03-04T05:06:07.000Z"}).encode()
        with mock.patch("backend_service.helpers.hub_api.hub_get", return_value=(body, "")) as get:
            stats = hf_stats.fetch_repo_stats("org/a")
        self.assertEqual(stats, {"likes": 7, "downloads": 30, "downloadsAllTime": 900,
                                 "createdAt": "2025-03-04T05:06:07.000Z"})
        url = get.call_args.args[0]
        self.assertIn("expand[]=createdAt", url)
        self.assertIn("expand[]=downloadsAllTime", url)

    def test_a_hub_error_is_no_stats(self):
        from unittest import mock

        from backend_service.helpers.hub_api import HubError

        with mock.patch("backend_service.helpers.hub_api.hub_get", side_effect=HubError("offline", "x")):
            self.assertIsNone(hf_stats.fetch_repo_stats("org/a"))

    def test_refresh_stops_after_three_failures_in_a_row(self):
        calls = []

        def fetch(repo):
            calls.append(repo)
            return None

        repos = [f"o/r{i}" for i in range(10)]
        self.assertFalse(hf_stats.refresh_stats(repos, self.path, fetch=fetch))
        self.assertEqual(len(calls), 3)

    def test_refresh_stops_while_the_hub_asks_for_a_pause(self):
        from unittest import mock

        calls = []

        def fetch(repo):
            calls.append(repo)
            return {"likes": 1, "downloads": 1, "downloadsAllTime": 1}

        with mock.patch("backend_service.helpers.hub_api.blocked_seconds", return_value=30.0):
            self.assertFalse(hf_stats.refresh_stats(["o/a", "o/b"], self.path, fetch=fetch))
        self.assertEqual(calls, [])

    def test_catalogue_repos_cover_every_area_once(self):
        repos = hf_stats.catalog_repos()
        self.assertEqual(len(repos), len(set(repos)))
        self.assertIn("ACE-Music/ACE-Music-V1-Flash", repos)
        self.assertTrue(all("/" in repo for repo in repos))


class RouteTests(unittest.TestCase):
    def test_route_returns_the_cached_numbers_without_waiting_on_the_hub(self):
        from unittest import mock

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from backend_service.routes.model_hub import router

        app = FastAPI()
        app.include_router(router)
        cached = {"fetchedAt": "2026-12-14T00:00:00+00:00", "repos": {"o/a": {"likes": 3}}, "unavailable": []}
        with mock.patch.object(hf_stats, "load_stats", return_value=cached), \
             mock.patch.object(hf_stats, "refresh_in_background", return_value=False) as refresh:
            body = TestClient(app).get("/api/hf-stats").json()
        self.assertEqual(body, {"fetchedAt": cached["fetchedAt"], "repos": cached["repos"]})
        refresh.assert_called_once()


class PicksCarryStatsTests(unittest.TestCase):
    families = [_family("a", _variant("a"), best="a"), _family("b", _variant("b"), best="b")]

    def test_rows_carry_counters_when_known_and_none_offline(self):
        stats = {"fetchedAt": "2026-11-23T00:00:00+00:00", "repos": {"org/a": {"likes": 12, "downloads": 3400}}}
        rows = {r["variantId"]: r for r in chat_picks(self.families, CARD_24, bandwidth_gbps=lambda: 1000.0, hf_stats=stats)}
        self.assertEqual((rows["a"]["likes"], rows["a"]["downloads"]), (12, 3400))
        self.assertEqual(rows["a"]["statsAsOf"], "2026-11-23T00:00:00+00:00")
        self.assertEqual((rows["b"]["likes"], rows["b"]["downloads"], rows["b"]["statsAsOf"]), (None, None, None))
        offline = chat_picks(self.families, CARD_24, bandwidth_gbps=lambda: 1000.0)
        self.assertTrue(all(r["downloads"] is None and r["statsAsOf"] is None for r in offline))


if __name__ == "__main__":
    unittest.main()
