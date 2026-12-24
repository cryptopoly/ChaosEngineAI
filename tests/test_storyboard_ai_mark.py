"""The mark "machine generated" on an export (VID-06): left out when nothing in the film was generated, whatever kind it
is; a cloned voice still forces it, and the Export step hears the same answer from the guide."""

import json
import struct
import unittest

from backend_service.helpers.audio_metadata import embed_flac_tags
from backend_service.helpers.output_metadata import embed_png_settings
from backend_service.storyboard import guide, made_here
from backend_service.storyboard.models import Anchor, AudioClip, AudioSource, Project
from backend_service.storyboard.timeline import build_render_plan
from tests.storyboard_fixtures import StoreCase, fake_mp4, fake_wav, png


def flac(path):
    """The smallest FLAC the tag writer takes."""
    info = b"\x10\x00\x10\x00" + bytes(6) + b"\x0a\xc4\x42\xf0" + bytes(4) + bytes(16)
    path.write_bytes(b"fLaC" + bytes([0x80]) + struct.pack(">I", len(info))[1:] + info + path.name.encode() * 40)
    return path


class AiMarkTests(StoreCase):
    def mine(self, *files, editor=True):
        """A film of these files, put in the way the editor does it."""
        project = self.store.create("Holiday", editor=editor)
        return self.op(project, "add_media", paths=[str(f) for f in files]) if files else project

    def marked(self, project):
        """What the exported file and the Export step say; the two always agree."""
        folder = self.folder(project)
        meta = build_render_plan(project, preview=False, folder=folder)["metadata"]
        said = guide.build(project, folder=folder)["machineGenerated"]
        self.assertEqual(said, meta.get("machineGenerated") == "true", meta)
        self.assertTrue(said or meta == {}, meta)
        return said

    def own(self):
        return fake_mp4(self.src / "beach.mp4"), png(self.src / "sunset.png"), fake_wav(self.src / "song.wav")

    def test_a_film_of_your_own_files_has_no_mark(self):
        self.assertFalse(self.marked(self.mine(*self.own())))
        self.assertFalse(self.marked(self.mine(*self.own(), editor=False)))

    def test_a_generated_clip_counts(self):
        clip = fake_mp4(self.src / "made.mp4")
        clip.write_bytes(clip.read_bytes() + b"\x00\x00\x00\x40udta" + b'chaosengine:{"modelId":"Lightricks/LTX-2.3"}')
        self.assertTrue(self.marked(self.mine(*self.own(), clip)))

    def test_a_generated_picture_counts(self):
        picture = png(self.src / "made.png")
        picture.write_bytes(embed_png_settings(picture.read_bytes(), {"modelId": "x"}))
        self.assertTrue(self.marked(self.mine(*self.own(), picture)))

    def test_generated_music_counts(self):
        song = flac(self.src / "made.flac")
        self.assertTrue(embed_flac_tags(song, {"model": "x"}, "ChaosEngineAI"))
        self.assertTrue(self.marked(self.mine(*self.own(), song)))

    def test_a_file_from_a_library_counts_without_a_mark_of_its_own(self):
        """Music with its AI tag switched off, and ordinary speech, carry no mark: the record beside the file tells."""
        for kind in ("track", "sound", "speech", "clone"):
            with self.subTest(kind=kind):
                made = fake_wav(self.src / f"1766500000_{kind}.wav")
                made.with_suffix(".json").write_text(json.dumps({"id": made.stem, "kind": kind}), encoding="utf-8")
                project = self.op(self.mine(*self.own()), "add_audio", kind="sfx", path=str(made))
                self.assertTrue(self.marked(project))

    def test_a_recording_of_your_own_does_not_count(self):
        """The Voice page keeps a recording beside its transcript; an unrelated .json beside a file says nothing."""
        recording = fake_wav(self.src / "1766500000_0a1b2c3d.wav")
        recording.with_suffix(".json").write_text(json.dumps({"id": recording.stem, "kind": "transcript"}), encoding="utf-8")
        other = fake_wav(self.src / "walk.wav")
        other.with_suffix(".json").write_text("[1, 2]", encoding="utf-8")
        project = self.mine(*self.own())
        for path in (recording, other):
            project = self.op(project, "add_audio", kind="voice", path=str(path), start=0.0)
        self.assertFalse(self.marked(project))

    def test_what_the_app_makes_for_the_film_counts(self):
        for name, clip in {
            "a spoken line": AudioClip(id="a1", kind="voice", source=AudioSource(path="media/audio/v.wav", measuredSeconds=1), start=0),
            "a scene's ambience": AudioClip(id="a1", kind="sfx", role="ambience", loop=True, anchor=Anchor(shotId="s"),
                                            source=AudioSource(path="media/audio/v.wav", measuredSeconds=1)),
        }.items():
            with self.subTest(name):
                project = self.mine(*self.own())
                fake_wav(self.folder(project) / "media/audio/v.wav")
                if clip.anchor:
                    clip.anchor.shotId = project.shots[0].id
                project = self.store.mutate(project.id, None, lambda p, folder, c=clip: p.audio.append(c), "test")
                self.assertTrue(self.marked(project))

    def test_a_generated_shot_counts_and_only_what_is_in_the_film(self):
        project = self.mine(*self.own())
        made = fake_mp4(self.src / "made.mp4")
        made.write_bytes(made.read_bytes() + b'chaosengine:{"modelId":"x"}')
        project = self.op(project, "import_take", shotId=project.shots[0].id, clip=str(made))
        self.assertTrue(self.marked(project))
        project = self.op(project, "pick_take", shotId=project.shots[0].id, takeId=project.shots[0].takes[0].id)
        self.assertFalse(self.marked(project))  # the generated take is no longer the one the film shows

    def test_a_film_with_no_shot_ready_says_nothing_yet(self):
        project = self.op(self.mine(editor=False), "add_shot")
        self.assertIsNone(guide.build(project, folder=self.folder(project))["machineGenerated"])

    def test_a_cloned_voice_still_forces_the_mark(self):
        project = self.mine(*self.own())
        project = self.op(project, "add_audio", kind="voice", path=str(fake_wav(self.src / "v.wav")), clonedVoice=True)
        project = self.op(project, "edit_project", export={"aiLabel": {"embedTag": False}})
        self.assertTrue(self.marked(project))

    def test_relink_looks_at_the_new_file(self):
        project = self.mine(*self.own())
        made = png(self.src / "made.png", (1, 2, 3))
        made.write_bytes(embed_png_settings(made.read_bytes(), {"modelId": "x"}))
        self.assertTrue(self.marked(self.op(project, "relink", id=project.shots[1].id, path=str(made))))

    def test_an_older_project_is_read_from_its_files(self):
        """Files put in before this was noted: the mark is looked for in the project's own copy."""
        made = fake_mp4(self.src / "made.mp4")
        made.write_bytes(made.read_bytes() + b'chaosengine:{"modelId":"x"}')
        for files, expected in ((self.own(), False), ((*self.own(), made), True)):
            project = self.mine(*files)
            path = self.folder(project) / "project.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            for shot in data["shots"]:
                del shot["takes"][0]["generated"]
            for clip in data["audio"]:
                del clip["source"]["generated"]
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(self.marked(self.store.load(project.id)), expected)

    def test_the_note_does_not_make_an_earlier_export_look_out_of_date(self):
        project = self.mine(*self.own())
        data = project.model_dump(mode="json")
        data["audio"][0]["source"]["generated"] = None
        self.assertEqual(guide.film_key(Project.model_validate(data)), guide.film_key(project))

    def test_a_long_file_is_only_read_at_its_ends(self):
        big = self.src / "big.mov"
        with big.open("wb") as out:
            out.seek(3 * made_here.EDGE)
            out.write(b'chaosengine:{"modelId":"x"}')
        self.assertTrue(made_here.carries_mark(big))
        self.assertFalse(made_here.carries_mark(self.src / "gone.mov"))


if __name__ == "__main__":
    unittest.main()
