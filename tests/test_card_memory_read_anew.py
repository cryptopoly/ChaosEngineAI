"""Whoever starts or stops work on the free memory of a graphics card reads it at that moment.

The figure a status poll reads is kept for two seconds, and a model that was unloaded or started in them made it wrong:
a render refused although the card had just been freed, or one let on a card that had just been filled. The card here is
a stand-in behind the real reading and its real two seconds.
"""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import HTTPException

from backend_service.helpers import gpu, memory_gate


class ReadAnewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.used = 0.0
        gpu.reset_vram_total_cache()
        self.addCleanup(gpu.reset_vram_total_cache)
        for target, value in (
            ("backend_service.helpers.hardware_class.host_hardware_class", lambda: SimpleNamespace(kind="cuda", unified=False, usable_gb=24.0)),
            ("backend_service.helpers.gpu._monitor", SimpleNamespace(snapshot=lambda: {"vram_total_gb": 24.0, "vram_used_gb": self.used})),
        ):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _poll_then_use(self, used: float) -> None:
        """A status poll reads the empty card, and right after it a model takes ``used`` GB of it."""
        self.used = 0.0
        self.assertEqual(gpu.get_device_vram_free_gb(fresh=True), 24.0)
        self.used = used
        self.assertEqual(memory_gate.cuda_free_vram_gb(), 24.0)  # what the next poll would still show

    def test_the_swap_around_a_render(self) -> None:
        from backend_service.keep_going.gpu_swap import AppSwap

        self._poll_then_use(20.0)
        self.assertEqual(AppSwap(SimpleNamespace(runtime=None)).free_gb(), 4.0)

    def test_the_wait_until_an_unloaded_model_has_left_the_card(self) -> None:
        """It ended after two seconds without a change, and a kept figure does not change for two seconds."""
        from backend_service.helpers.chat_room import ChatRoom
        from backend_service.keep_going.gpu_swap import AppSwap

        self.used = 20.0
        state = SimpleNamespace(runtime=SimpleNamespace(loaded_model=SimpleNamespace(ref="m")), _lock=threading.RLock(),
                                unload_model=lambda reason: setattr(self, "used", 0.0))
        room = ChatRoom(state)
        room.held_gb = lambda: 20.0
        seen: list[float] = []
        with mock.patch("backend_service.keep_going.gpu_swap.launch_fields", return_value={"modelRef": "m"}), \
                mock.patch("backend_service.helpers.chat_room.for_state", return_value=room), \
                mock.patch("backend_service.helpers.chat_room.settle", lambda before, share, read: seen.extend([before, read()]) or read()):
            AppSwap(state).unload()
        self.assertEqual(seen, [4.0, 24.0])

    def test_how_many_experts_a_load_keeps_off_the_card(self) -> None:
        from backend_service.helpers.moe_offload import GPU_MARGIN_GB
        from backend_service.inference.llama_cpp_engine import _auto_cpu_moe_layers

        self._poll_then_use(20.0)
        with mock.patch("backend_service.helpers.gguf_layout.gguf_layout"), \
                mock.patch("backend_service.helpers.moe_offload.is_moe", return_value=True), \
                mock.patch("backend_service.helpers.model_arch.read_kv_architecture", return_value=None), \
                mock.patch("backend_service.helpers.moe_offload.auto_cpu_layers", return_value=3) as count:
            self.assertEqual(_auto_cpu_moe_layers("m.gguf", 8192, []), 3)
        self.assertEqual(count.call_args.args[2], 4.0 - GPU_MARGIN_GB)

    def test_whether_a_lip_sync_may_start(self) -> None:
        from backend_service.routes.video_lipsync import _cuda_gate

        self._poll_then_use(20.0)
        request = mock.MagicMock()
        with mock.patch("backend_service.helpers.gpu.get_device_vram_total_gb", return_value=24.0), \
                mock.patch.object(memory_gate, "snapshot_memory_signals", return_value=(60.0, 10.0)), \
                self.assertRaisesRegex(HTTPException, "4.0 GB is free"):
            _cuda_gate(request, {"repo": "a/lip-sync-model"})

    def test_whether_a_picture_or_a_clip_may_start(self) -> None:
        import backend_service.app  # noqa: F401, PLC0415 - the route modules can only be imported after it
        from backend_service.models import ImageGenerationRequest
        from backend_service.routes.images import _generate_image_locked
        from backend_service.routes.video import _video_memory_gate

        refusal = {"code": "no_room", "message": "No room.", "say": {}}
        repo = "a/model"
        row = {"id": repo, "repo": repo, "name": "Model"}
        request = mock.MagicMock()
        request.app.state.chaosengine.image_runtime.loaded_repo = None
        request.app.state.chaosengine.video_runtime.capabilities.return_value = {}
        starts = {
            "gate_image_generation": lambda: _generate_image_locked(request, ImageGenerationRequest(modelId=repo, prompt="p")),
            "gate_video_generation": lambda: _video_memory_gate(request, row, "video generation"),
        }
        for gate, start in starts.items():
            with self.subTest(gate):
                self._poll_then_use(20.0)
                with mock.patch.object(memory_gate, gate, return_value=refusal) as asked, \
                        mock.patch("backend_service.routes.images._find_image_variant", return_value=row), \
                        mock.patch("backend_service.helpers.chat_room.make_room", return_value=False), \
                        self.assertRaises(HTTPException):
                    start()
                self.assertEqual(asked.call_args.kwargs["size_available_gb"], 4.0)

    def test_the_card_that_asks_before_a_render(self) -> None:
        """Its figure stays on the screen until the user has decided."""
        from backend_service.tools.studio_gate import memory_note

        self._poll_then_use(20.0)
        self.assertEqual(memory_note([{"kind": "video", "peakGb": 18.0}], None)["gpuFreeGb"], 4.0)


if __name__ == "__main__":
    unittest.main()
