"""D0284: a song with lyrics and no model named defaults to ACE Music V1 Flash when it can run; ACE-Step 1.5 turbo
stays the default otherwise and for instrumentals (B0335: turbo sang none of the lyrics in 6 of 6 tries)."""

from __future__ import annotations

import unittest
from unittest import mock

from backend_service import music_runtime
from backend_service.helpers.music import LYRIC_SONG_VARIANT_ID, default_music_variant

TURBO_ID = "ACE-Step/Ace-Step1.5"


def _ready(ready_ids: set[str]):
    return lambda variant: None if variant["id"] in ready_ids else "not ready"


class LyricDefaultTests(unittest.TestCase):
    def test_the_lyric_default_is_a_catalog_row(self):
        self.assertEqual(music_runtime.resolve_variant(LYRIC_SONG_VARIANT_ID)["engine"], "acemusic")
        self.assertEqual(default_music_variant()["id"], TURBO_ID)

    def test_a_song_with_lyrics_gets_ace_music_when_it_can_run(self):
        with mock.patch.object(music_runtime, "readiness_error", side_effect=_ready({LYRIC_SONG_VARIANT_ID})):
            self.assertEqual(music_runtime.resolve_variant(None, sung_lyrics=True)["id"], LYRIC_SONG_VARIANT_ID)
            self.assertEqual(music_runtime.resolve_variant(None)["id"], TURBO_ID)  # an instrumental

    def test_without_ace_music_a_song_keeps_turbo(self):
        with mock.patch.object(music_runtime, "readiness_error", side_effect=_ready(set())):
            self.assertEqual(music_runtime.resolve_variant(None, sung_lyrics=True)["id"], TURBO_ID)

    def test_a_named_model_is_kept(self):
        with mock.patch.object(music_runtime, "readiness_error", side_effect=_ready({LYRIC_SONG_VARIANT_ID})):
            self.assertEqual(music_runtime.resolve_variant(TURBO_ID, sung_lyrics=True)["id"], TURBO_ID)

    def test_the_generate_route_passes_whether_lyrics_are_sung(self):
        import backend_service.app  # noqa: F401 - loads the routes package
        from backend_service.routes import music as music_routes

        seen: list[bool] = []

        def variant_or_400(model_id, *, sung_lyrics=False):
            seen.append(sung_lyrics)
            raise music_routes.HTTPException(status_code=400, detail="stop")

        request = mock.MagicMock()
        for body, expected in (
            (music_routes.MusicGenerateRequest(caption="pop", lyrics="[verse] hi"), True),
            (music_routes.MusicGenerateRequest(caption="pop", instrumental=True, lyrics="[verse] hi"), False),
        ):
            with mock.patch.object(music_routes, "_variant_or_400", side_effect=variant_or_400), \
                    self.assertRaises(music_routes.HTTPException):
                music_routes.generate_music_locked(request, body)
            self.assertEqual(seen[-1], expected)


if __name__ == "__main__":
    unittest.main()
