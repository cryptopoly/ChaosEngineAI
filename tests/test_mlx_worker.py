import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import Mock, patch

from backend_service.mlx_worker import (
    RunawayGuard,
    ThinkingTokenFilter,
    TranscriptLoopFilter,
    WorkerState,
    _build_prompt_text,
    _should_retry_cache_failure,
    _strip_thinking_tokens,
    _trim_transcript_continuation,
)
from backend_service.mlx_worker_multimodal import decode_images_to_paths, vlm_generate_kwargs


class _MissingTemplateTokenizer:
    def apply_chat_template(self, *args, **kwargs):
        raise ValueError(
            "Cannot use chat template functions because tokenizer.chat_template is not set "
            "and no template argument was passed!"
        )


class _WorkingTemplateTokenizer:
    def apply_chat_template(self, *args, **kwargs):
        return "<templated>"


class MlxWorkerPromptTests(unittest.TestCase):
    def test_uses_chat_template_when_available(self):
        prompt, note = _build_prompt_text(
            _WorkingTemplateTokenizer(),
            history=[],
            prompt="Hello",
            system_prompt="Be concise.",
        )

        self.assertEqual(prompt, "<templated>")
        self.assertIsNone(note)

    def test_falls_back_when_chat_template_is_missing(self):
        prompt, note = _build_prompt_text(
            _MissingTemplateTokenizer(),
            history=[{"role": "assistant", "text": "Earlier reply"}],
            prompt="Hello",
            system_prompt="Be concise.",
        )

        self.assertIn("SYSTEM: Be concise.", prompt)
        self.assertIn("ASSISTANT: Earlier reply", prompt)
        self.assertIn("USER: Hello", prompt)
        self.assertTrue(prompt.endswith("ASSISTANT:"))
        self.assertIsNotNone(note)
        self.assertIn("chat template was unavailable", note.lower())

    def test_trim_transcript_continuation_keeps_first_answer(self):
        trimmed, stopped = _trim_transcript_continuation(
            "Hello!\n\nUSER: Can you check the repo?\n\nASSISTANT: Hello!"
        )

        self.assertTrue(stopped)
        self.assertEqual(trimmed, "Hello!")

    def test_trim_transcript_continuation_strips_leading_assistant_label(self):
        trimmed, stopped = _trim_transcript_continuation(
            "ASSISTANT: Hello!\n\nUSER: Can you check the repo?"
        )

        self.assertTrue(stopped)
        self.assertEqual(trimmed, "Hello!")

    def test_transcript_loop_filter_handles_split_stream_chunks(self):
        filter_ = TranscriptLoopFilter()

        first = filter_.feed("Hello!\n\nUSE")
        second = filter_.feed("R: Can you check the repo?\n\nASSISTANT: Hello!")
        flushed = filter_.flush()

        self.assertEqual(first, "Hello!\n")
        self.assertEqual(second, "")
        self.assertEqual(flushed, "")
        self.assertTrue(filter_.stopped)


class RunawayGuardTests(unittest.TestCase):
    def test_allows_normal_output(self):
        guard = RunawayGuard()
        guard.feed("Hello! How can I help you today?\n")
        guard.feed("I'm an AI assistant.\n")
        guard.flush()  # Should not raise

    def test_detects_repeated_lines(self):
        guard = RunawayGuard(min_line_length=20, max_repeats=3)
        with self.assertRaises(RuntimeError) as ctx:
            for _ in range(5):
                guard.feed("Wait, I will write 'Qwen3.5'. Let me try again.\n")
        self.assertIn("repeating itself", str(ctx.exception))

    def test_ignores_short_repeated_lines(self):
        guard = RunawayGuard(min_line_length=30, max_repeats=3)
        for _ in range(10):
            guard.feed("OK.\n")
        guard.flush()  # Should not raise — lines are too short

    def test_resets_on_different_line(self):
        guard = RunawayGuard(min_line_length=20, max_repeats=3)
        guard.feed("Wait, I will write 'Qwen3.5'. Let me try again.\n")
        guard.feed("Wait, I will write 'Qwen3.5'. Let me try again.\n")
        guard.feed("Actually, here is a completely different line of text.\n")
        guard.feed("Wait, I will write 'Qwen3.5'. Let me try again.\n")
        guard.flush()  # Should not raise — count reset on different line

    def test_detects_reasoning_loop(self):
        guard = RunawayGuard(max_reasoning_lines=10)
        with self.assertRaises(RuntimeError) as ctx:
            guard.feed("Wait, I should check the constraint again and verify.\n")
            guard.feed("Okay, I will just say 'Hello! How can I help?'\n")
            guard.feed("Actually, looking closer at the instruction again.\n")
            guard.feed("Wait, I need to check if I should explain more.\n")
            guard.feed("Let me re-read the constraint one more time now.\n")
            guard.feed("Wait, I should check the constraint once more time.\n")
        self.assertIn("reasoning loop", str(ctx.exception))

    def test_detects_alternating_reasoning_with_calculations(self):
        """Catches 'Wait, I need to confirm' / '31536000 seconds' loops."""
        guard = RunawayGuard(max_reasoning_lines=20)
        with self.assertRaises(RuntimeError):
            for _ in range(25):
                guard.feed("Wait, I need to confirm the calculation result.\n")
                guard.feed("31536000 seconds.\n")


class CacheProfileTests(unittest.TestCase):
    def test_native_profile_zeros_quantized_knobs(self):
        worker = WorkerState()

        note = worker._apply_cache_profile(
            cache_strategy="native",
            cache_bits=4,
            fp16_layers=8,
            fused_attention=False,
        )

        self.assertIsNone(note)
        self.assertEqual(worker.cache_strategy, "native")
        self.assertEqual(worker.cache_bits, 0)
        self.assertEqual(worker.fp16_layers, 0)

    def test_retryable_cache_failures_include_swapaxes_attribute_errors(self):
        self.assertTrue(_should_retry_cache_failure(AttributeError("'tuple' object has no attribute 'swapaxes'")))
        self.assertTrue(_should_retry_cache_failure(RuntimeError("[broadcast_shapes] Shapes (1,1,117,48) and (1,1,117,51) cannot be broadcast.")))
        self.assertFalse(_should_retry_cache_failure(RuntimeError("Tokenizer chat template missing.")))


class TriAttentionCacheProfileTests(unittest.TestCase):
    """B0094: TriAttention has no MLX path; a request for it runs on the native cache."""

    def test_triattention_falls_back_to_native(self):
        from backend_service.mlx_worker import WorkerState

        worker = WorkerState()

        note = worker._apply_cache_profile(
            cache_strategy="triattention",
            cache_bits=3,
            fp16_layers=4,
            fused_attention=False,
        )

        self.assertEqual(worker.cache_strategy, "native")
        self.assertEqual(worker.cache_bits, 0)
        self.assertIn("does not run on MLX", note)



class _FakeTokenizer:
    eos_token_id = 99

    def encode(self, text):
        return [1, 2, 3]

    def decode(self, tokens):
        return "decoded output"


class DFlashCompatibilityTests(unittest.TestCase):
    @staticmethod
    def _target_ops(family: str):
        return SimpleNamespace(
            family=Mock(return_value=family),
            install_speculative_hooks=Mock(),
            capabilities_for=Mock(return_value=SimpleNamespace(supports_verify_linear=False)),
        )

    @staticmethod
    def _fake_dflash_modules(fake_model, fake_tokenizer, target_ops):
        # FU-057: dflash-mlx 0.1.10 splits the surface the worker uses across
        # ``engine.target_ops`` (adapter + draft binding), ``runtime.loading``
        # (draft loader) and ``draft_backend``. The fakes mirror that layout.
        fake_ops_module = SimpleNamespace(
            resolve_target_ops=Mock(return_value=target_ops),
            bind_draft_to_target=Mock(),
        )
        fake_loading = SimpleNamespace(
            load_draft_bundle=Mock(return_value=("draft_bundle", {"config": True})),
        )
        fake_backend_module = SimpleNamespace(EagerDraftBackend=Mock(return_value="eager_backend"))
        fake_runtime = SimpleNamespace(
            resolve_target_ops=fake_ops_module.resolve_target_ops,
            bind_draft_to_target=fake_ops_module.bind_draft_to_target,
            load_draft_bundle=fake_loading.load_draft_bundle,
        )
        fake_mlx_lm = SimpleNamespace(
            load=lambda *args, **kwargs: (fake_model, fake_tokenizer, {"num_hidden_layers": 2, "num_attention_heads": 2, "hidden_size": 8}),
        )
        modules = {
            "mlx_lm": fake_mlx_lm,
            "dflash_mlx": SimpleNamespace(),
            "dflash_mlx.engine": SimpleNamespace(),
            "dflash_mlx.engine.target_ops": fake_ops_module,
            "dflash_mlx.runtime": SimpleNamespace(),
            "dflash_mlx.runtime.loading": fake_loading,
            "dflash_mlx.runtime.registry": SimpleNamespace(MODEL_SUPPORT_SPECS=(
                SimpleNamespace(draft_ref="z-lab/Qwen3.6-27B-DFlash",
                                defaults=SimpleNamespace(draft_quant="w4")),
            )),
            "dflash_mlx.draft_backend": fake_backend_module,
            # The worker lifts the newer drafter config layout into DFlashDraftModelArgs (dflash_compat).
            "dflash_mlx.model": SimpleNamespace(DFlashDraftModelArgs=type(
                "DFlashDraftModelArgs", (), {"from_dict": classmethod(lambda cls, params: params)})),
        }
        return fake_runtime, modules

    def test_load_model_leaves_out_a_draft_that_wants_code_of_its_own(self):
        fake_model = SimpleNamespace(layers=[object(), object()])
        fake_runtime, modules = self._fake_dflash_modules(fake_model, _FakeTokenizer(), self._target_ops("pure_attention"))
        fake_runtime.load_draft_bundle.side_effect = ValueError("The model at /tmp/draft ... Pass trust_remote_code=True")
        with patch.dict("sys.modules", modules):
            result = WorkerState().load_model({"target": "/tmp/model", "speculativeDecoding": True,
                                               "dflashDraftModel": "z-lab/Qwen3.5-35B-A3B-DFlash"})
        self.assertFalse(result["speculativeDecoding"])
        self.assertIn("the draft model needs program code from its own folder", result["note"])
        self.assertNotIn("trust_remote_code", result["note"])
        self.assertNotIn("/tmp/draft", result["note"])

    def test_load_model_uses_dflash_runtime_bundle_api(self):
        # Pure-attention target: hooks installed on the already loaded model, the draft
        # loads (no default quant for this drafter), is bound to the target, and DFlash engages.
        worker = WorkerState()
        fake_model = SimpleNamespace(layers=[object(), object()])
        fake_tokenizer = _FakeTokenizer()
        target_ops = self._target_ops("pure_attention")
        fake_runtime, modules = self._fake_dflash_modules(fake_model, fake_tokenizer, target_ops)

        with patch.dict("sys.modules", modules):
            result = worker.load_model(
                {
                    "target": "/tmp/model",
                    "speculativeDecoding": True,
                    "dflashDraftModel": "z-lab/Qwen3.5-35B-A3B-DFlash",
                    "treeBudget": 64,
                }
            )

        self.assertTrue(result["speculativeDecoding"])
        # This fake target cannot be tree-verified (no KV cache factory), so
        # the tree budget is dropped and linear DFlash runs, with a note.
        self.assertEqual(result["treeBudget"], 0)
        self.assertIn("DDTree", result.get("note") or "")
        self.assertEqual(result["dflashDraftModel"], "z-lab/Qwen3.5-35B-A3B-DFlash")
        self.assertIs(worker._dflash_target, fake_model)
        self.assertEqual(worker._dflash_generator, "draft_bundle")
        self.assertIs(worker._dflash_target_ops, target_ops)
        self.assertEqual(worker._dflash_draft_backend, "eager_backend")
        self.assertIsNone(worker._ddtree_draft)
        fake_runtime.resolve_target_ops.assert_called_once_with(fake_model)
        target_ops.install_speculative_hooks.assert_called_once_with(fake_model)
        fake_runtime.load_draft_bundle.assert_called_once_with(
            "z-lab/Qwen3.5-35B-A3B-DFlash", lazy=True, draft_quant=None,
        )
        fake_runtime.bind_draft_to_target.assert_called_once_with(
            "draft_bundle", fake_model, target_ops=target_ops,
        )

    def test_load_model_keeps_tree_budget_when_target_supports_tree_verify(self):
        worker = WorkerState()
        fake_model = SimpleNamespace(layers=[object(), object()])
        target_ops = self._target_ops("pure_attention")
        fake_runtime, modules = self._fake_dflash_modules(fake_model, _FakeTokenizer(), target_ops)

        with patch.dict("sys.modules", modules), patch(
            "backend_service.ddtree.ddtree_unsupported_reason", return_value=None,
        ) as probe:
            result = worker.load_model(
                {
                    "target": "/tmp/model",
                    "speculativeDecoding": True,
                    "dflashDraftModel": "z-lab/Qwen3-4B-DFlash-b16",
                    "treeBudget": 16,
                }
            )

        probe.assert_called_once_with(fake_model, target_ops)
        self.assertEqual(result["treeBudget"], 16)
        self.assertIn("DDTree speculative decoding active (budget=16", result.get("note") or "")
        self.assertIs(worker._ddtree_target, fake_model)
        self.assertEqual(worker._ddtree_draft, "draft_bundle")

    def _hybrid_load(self, mismatch=None):
        worker = WorkerState()
        fake_model = SimpleNamespace(layers=[object(), object()])
        target_ops = self._target_ops("hybrid_gdn")
        fake_runtime, modules = self._fake_dflash_modules(fake_model, _FakeTokenizer(), target_ops)
        with patch.dict("sys.modules", modules), patch(
            "backend_service.dflash_compat.self_check", return_value=mismatch
        ):
            result = worker.load_model(
                {
                    "target": "/tmp/model",
                    "speculativeDecoding": True,
                    "dflashDraftModel": "z-lab/Qwen3.6-27B-DFlash",
                    "treeBudget": 8,
                }
            )
        return worker, result, fake_model, target_ops, fake_runtime

    def test_load_model_prepares_a_hybrid_gdn_target(self):
        # hybrid_gdn target (Qwen3.5 / 3.6 / Next): the speculative hooks go on the loaded model
        # with dflash-mlx's default w4 drafter quant, and DFlash engages. dflash-mlx 0.1.10 removed
        # the full-attention split switch.
        worker, result, fake_model, target_ops, fake_runtime = self._hybrid_load()

        self.assertTrue(result["speculativeDecoding"])
        target_ops.install_speculative_hooks.assert_called_once_with(fake_model)
        fake_runtime.load_draft_bundle.assert_called_once_with(
            "z-lab/Qwen3.6-27B-DFlash", lazy=True, draft_quant="w4",
        )

    def test_load_model_refuses_dflash_when_the_self_check_finds_a_mismatch(self):
        # FU-135: when the draft runtime and the model disagree the lane stays off and says why,
        # instead of replying with garbage at 8 tok/s.
        worker, result, _model, _ops, fake_runtime = self._hybrid_load(
            mismatch="the draft runtime picks a different next token than the model does"
        )

        self.assertFalse(result["speculativeDecoding"])
        self.assertEqual(result["treeBudget"], 0)
        self.assertIn("DFLASH is off for this model", result.get("note") or "")
        self.assertIn("different next token", result.get("note") or "")
        self.assertIsNone(worker._dflash_generator)
        fake_runtime.load_draft_bundle.assert_not_called()

    @staticmethod
    def _stream_modules(stream_fn, context_fn=lambda **kw: ("ctx", kw)):
        """Fakes for the dflash-mlx 0.1.10 stream surface: frozen event dataclasses."""
        from dataclasses import asdict, dataclass, field

        @dataclass(frozen=True)
        class TokenEvent:
            token_id: int
            generated_tokens: int
            acceptance_ratio: float = 0.0
            cycles_completed: int = 0

        @dataclass(frozen=True)
        class SummaryEvent:
            elapsed_us: float
            prompt_token_count: int
            generated_token_ids: tuple
            generation_tokens: int
            accepted_from_draft: int = 0
            acceptance_ratio: float = 0.0
            cycles_completed: int = 0
            phase_timings_us: dict = field(default_factory=dict)
            peak_memory_gb: float | None = None
            fallback_ar: bool = False
            fallback_reason: str | None = None

            def to_payload(self):
                return asdict(self)

        events = SimpleNamespace(TokenEvent=TokenEvent, SummaryEvent=SummaryEvent)
        runtime = SimpleNamespace(stream_dflash_generate=lambda **kw: stream_fn(events, **kw))
        modules = {
            "dflash_mlx": SimpleNamespace(),
            "dflash_mlx.engine": SimpleNamespace(),
            "dflash_mlx.engine.events": events,
            "dflash_mlx.runtime": runtime,
            "dflash_mlx.runtime.context": SimpleNamespace(build_offline_runtime_context=context_fn),
        }
        return modules

    def test_generate_dflash_uses_runtime_summary_shape(self):
        worker = WorkerState()
        worker.model = "standard_target"
        worker.tokenizer = _FakeTokenizer()
        worker._dflash_target = "dflash_target"
        worker._dflash_generator = "draft_bundle"

        def _fake_stream(events, **_kwargs):
            # Per-token events, an event the worker ignores, then the summary (dflash-mlx 0.1.10).
            yield events.TokenEvent(token_id=10, generated_tokens=1)
            yield events.TokenEvent(token_id=11, generated_tokens=2)
            yield object()
            yield events.TokenEvent(token_id=12, generated_tokens=3)
            yield events.SummaryEvent(
                generated_token_ids=(10, 11, 12),
                generation_tokens=3,
                prompt_token_count=3,
                elapsed_us=2_000_000,
                accepted_from_draft=8,
                cycles_completed=4,
                phase_timings_us={"prefill": 500_000},
                peak_memory_gb=12.34,
            )

        with patch.dict("sys.modules", self._stream_modules(_fake_stream)):
            result = worker._generate_dflash({"prompt": "hello", "maxTokens": 16})

        self.assertEqual(result["text"], "decoded output")
        self.assertEqual(result["promptTokens"], 3)
        self.assertEqual(result["completionTokens"], 3)
        self.assertEqual(result["totalTokens"], 6)
        self.assertEqual(result["dflashAcceptanceRate"], 2.0)
        self.assertEqual(result["peakMemoryGb"], 12.34)
        self.assertGreater(result["tokS"], 0)
        self.assertIn("DFLASH speculative decoding", result["runtimeNote"])
        self.assertNotIn("without the draft", result["runtimeNote"])

    def test_dflash_and_ddtree_say_that_the_temperature_had_no_effect(self):
        worker = WorkerState()
        worker.model = "standard_target"
        worker.tokenizer = _FakeTokenizer()
        worker._dflash_generator = worker._ddtree_draft = "draft_bundle"

        def _stream(events, **_kwargs):
            yield events.SummaryEvent(
                generated_token_ids=(10,), generation_tokens=1, prompt_token_count=3, elapsed_us=1_000_000,
            )

        tree = {"generated_tokens": [10], "output_tokens": 1, "elapsed_seconds": 1.0, "avg_acceptance_length": 1.0,
                "tree_budget": 8}
        # ddtree first: it imports mlx, which must stay imported when the fake modules go.
        with patch("backend_service.ddtree.generate_ddtree_mlx", return_value=tree), \
                patch.dict("sys.modules", self._stream_modules(_stream)):
            for run in (worker._generate_dflash, worker._generate_ddtree):
                for temperature, said in ((0.7, True), (0.0, False), (None, False)):
                    note = run({"prompt": "hello", "maxTokens": 16, "temperature": temperature})["runtimeNote"]
                    self.assertEqual("The temperature had no effect" in note, said, (run, temperature))

    def test_generate_dflash_says_when_upstream_fell_back_to_plain_decoding(self):
        worker = WorkerState()
        worker.model = "standard_target"
        worker.tokenizer = _FakeTokenizer()
        worker._dflash_generator = "draft_bundle"

        def _fallback_stream(events, **_kwargs):
            yield events.SummaryEvent(
                generated_token_ids=(10,), generation_tokens=1, prompt_token_count=3,
                elapsed_us=1_000_000, fallback_ar=True, fallback_reason="projected_ctx too long",
            )

        with patch.dict("sys.modules", self._stream_modules(_fallback_stream)):
            result = worker._generate_dflash({"prompt": "hello", "maxTokens": 16})

        self.assertIn("without the draft (projected_ctx too long)", result["runtimeNote"])

    def test_generate_dflash_passes_the_required_runtime_objects(self):
        """dflash-mlx 0.1.10 raises without ``runtime_context`` / ``target_ops`` /
        ``draft_backend``; a fake that accepted any kwargs hid that every DFlash
        reply fell back (FU-112)."""
        worker = WorkerState()
        worker.model = "standard_target"
        worker.tokenizer = _FakeTokenizer()
        worker._dflash_generator = "draft_bundle"
        worker._dflash_target_ops = "target_ops"
        worker._dflash_draft_backend = "draft_backend"
        seen: dict = {}

        def _strict_stream(events, **kwargs):
            for name in ("runtime_context", "target_ops", "draft_backend"):
                if kwargs.get(name) is None:
                    raise ValueError(f"{name} is required")
            seen.update(kwargs)
            yield events.SummaryEvent(generated_token_ids=(10,), generation_tokens=1,
                                      prompt_token_count=3, elapsed_us=1_000_000, cycles_completed=1)

        with patch.dict("sys.modules", self._stream_modules(_strict_stream)):
            worker._generate_dflash({"prompt": "hello", "maxTokens": 16})

        self.assertEqual(seen["runtime_context"], ("ctx", {"target_fa_window": 0}))
        self.assertEqual(seen["target_ops"], "target_ops")
        self.assertEqual(seen["draft_backend"], "draft_backend")
        self.assertEqual(seen["block_tokens"], 8)

    def test_generate_dflash_supplies_every_required_argument_of_the_installed_release(self):
        try:
            from dflash_mlx.engine.spec_epoch import stream_dflash_generate_impl
        except ImportError:
            self.skipTest("dflash-mlx not installed")
        import inspect

        required = {
            name for name, param in inspect.signature(stream_dflash_generate_impl).parameters.items()
            if param.default is inspect.Parameter.empty
        }
        passed = {"target_model", "target_ops", "tokenizer", "draft_model", "draft_backend", "prompt",
                  "max_new_tokens", "use_chat_template", "block_tokens", "stop_token_ids",
                  "prompt_tokens_override", "runtime_context"}
        self.assertIn("block_tokens", inspect.signature(stream_dflash_generate_impl).parameters)
        self.assertLessEqual(required, passed, "dflash-mlx needs arguments the worker does not pass (FU-057)")

    def _generate_with_reply(self, reply: str, **request) -> str:
        worker = WorkerState()
        worker.model = object()
        worker.tokenizer = _WorkingTemplateTokenizer()
        fake_response = SimpleNamespace(
            text=reply, finish_reason="stop", prompt_tokens=3, generation_tokens=2,
            generation_tps=11.0, prompt_tps=0.0, peak_memory=1.0,
        )
        fake_mlx_lm = SimpleNamespace(stream_generate=lambda *args, **kwargs: [fake_response])
        fake_sample_utils = SimpleNamespace(make_sampler=lambda **kwargs: object())
        with patch.dict("sys.modules", {"mlx_lm": fake_mlx_lm, "mlx_lm.sample_utils": fake_sample_utils}):
            return worker.generate({"prompt": "hello", "maxTokens": 8, **request})["text"]

    def test_generate_hides_reasoning_that_ends_in_an_unopened_close_tag(self):
        # LFM3 after a tool result: the prompt closed an empty <think></think>,
        # but the model reasons anyway and ends the reasoning with </think>.
        text = self._generate_with_reply("The tool says 645498, so I report it.</think>It is 645,498.")
        self.assertEqual(text, "It is 645,498.")

    def test_generate_keeps_a_reply_without_reasoning_tags(self):
        self.assertEqual(self._generate_with_reply("It is 645,498."), "It is 645,498.")
        # With Thinking on, a list reads like reasoning; when nothing else came, it is the answer.
        self.assertEqual(self._generate_with_reply("- one\n- two\n", thinkingMode="auto"), "- one\n- two")

    def test_usage_counts_the_whole_prompt_when_the_cache_fed_only_a_suffix(self):
        # B0230: a prompt-cache hit (or a hybrid model's checkpoint) hands mlx-lm only the last
        # prompt token, so its prompt_tokens said 1 for a long prompt.
        from backend_service import mlx_worker_prompt_cache as prompt_cache

        worker = WorkerState()
        worker.model = object()
        worker.tokenizer = _WorkingTemplateTokenizer()
        fake_response = SimpleNamespace(
            text="hi", finish_reason="stop", prompt_tokens=1, generation_tokens=2,
            generation_tps=11.0, prompt_tps=0.0, peak_memory=1.0,
        )
        fake_mlx_lm = SimpleNamespace(stream_generate=lambda *args, **kwargs: [fake_response])
        fake_sample_utils = SimpleNamespace(make_sampler=lambda **kwargs: object())
        acquired = prompt_cache.Acquired(None, [7], None, list(range(1, 41)), None, False)
        emitted: list[dict[str, object]] = []
        with (
            patch.object(prompt_cache, "acquire", return_value=acquired),
            patch("backend_service.mlx_worker_generate._emit", side_effect=emitted.append),
            patch.dict("sys.modules", {"mlx_lm": fake_mlx_lm, "mlx_lm.sample_utils": fake_sample_utils}),
        ):
            result = worker.generate({"prompt": "hello", "maxTokens": 8})
            worker.stream_generate({"prompt": "hello", "maxTokens": 8})
        streamed = next(payload for payload in emitted if payload.get("done"))["result"]
        for usage in (result, streamed):
            self.assertEqual(usage["promptTokens"], 40)
            self.assertEqual(usage["completionTokens"], 2)
            self.assertEqual(usage["totalTokens"], 42)

    def test_usage_keeps_mlx_lm_count_without_a_managed_cache(self):
        from backend_service import mlx_worker_prompt_cache as prompt_cache

        worker = WorkerState()
        worker.model = object()
        worker.tokenizer = _WorkingTemplateTokenizer()
        fake_response = SimpleNamespace(
            text="hi", finish_reason="stop", prompt_tokens=12, generation_tokens=2,
            generation_tps=11.0, prompt_tps=0.0, peak_memory=1.0,
        )
        fake_mlx_lm = SimpleNamespace(stream_generate=lambda *args, **kwargs: [fake_response])
        fake_sample_utils = SimpleNamespace(make_sampler=lambda **kwargs: object())
        acquired = prompt_cache.Acquired(None, "prompt text", None, None, None, False)
        with (
            patch.object(prompt_cache, "acquire", return_value=acquired),
            patch.dict("sys.modules", {"mlx_lm": fake_mlx_lm, "mlx_lm.sample_utils": fake_sample_utils}),
        ):
            result = worker.generate({"prompt": "hello", "maxTokens": 8})
        self.assertEqual(result["promptTokens"], 12)
        self.assertEqual(result["totalTokens"], 14)

    def test_stream_generate_notes_speculative_fallback_when_dflash_stream_path_fails(self):
        worker = WorkerState()
        worker.model = object()
        worker.tokenizer = _WorkingTemplateTokenizer()
        worker.speculative_decoding = True
        worker._dflash_generator = object()

        fake_response = SimpleNamespace(
            text="fallback answer",
            finish_reason="stop",
            prompt_tokens=3,
            generation_tokens=2,
            generation_tps=11.0,
            prompt_tps=0.0,
            peak_memory=1.25,
        )
        fake_mlx_lm = SimpleNamespace(
            stream_generate=lambda *args, **kwargs: [fake_response],
        )
        fake_sample_utils = SimpleNamespace(
            make_sampler=lambda **kwargs: object(),
        )
        emitted: list[dict[str, object]] = []

        with (
            patch.object(worker, "_generate_dflash", side_effect=RuntimeError("draft verifier failed")),
            patch("backend_service.mlx_worker_generate._emit", side_effect=emitted.append),
            patch.dict("sys.modules", {"mlx_lm": fake_mlx_lm, "mlx_lm.sample_utils": fake_sample_utils}),
        ):
            worker.stream_generate({"prompt": "hello", "maxTokens": 8})

        done_payload = next(payload for payload in emitted if payload.get("done"))
        result = done_payload["result"]
        self.assertEqual(result["finishReason"], "stop")
        self.assertEqual(result["speculativeDecoding"], False)
        self.assertEqual(result["treeBudget"], 0)
        self.assertIn("Speculative decoding stream path failed", result["runtimeNote"])
        self.assertIn("Fell back to standard generation.", result["runtimeNote"])


class ThinkingTokenFilterTests(unittest.TestCase):
    @staticmethod
    def _collect(*parts):
        text = "".join(part.text for part in parts)
        reasoning = "".join(part.reasoning for part in parts)
        reasoning_done = any(part.reasoning_done for part in parts)
        return text, reasoning, reasoning_done

    def test_strips_xml_think_tags_streaming(self):
        f = ThinkingTokenFilter()
        out1 = f.feed("Hello <think>internal")
        out2 = f.feed(" reasoning</think> world")
        out3 = f.flush()
        text, reasoning, reasoning_done = self._collect(out1, out2, out3)
        self.assertEqual(text, "Hello  world")
        self.assertEqual(reasoning, "internal reasoning")
        self.assertTrue(reasoning_done)

    def test_suppresses_raw_thinking_heading(self):
        f = ThinkingTokenFilter()
        out1 = f.feed("Thinking Process:\n")
        out2 = f.feed("1. Analyze the request\n")
        out3 = f.feed("Wait, I should check constraints\n")
        # Now feed actual content
        out4 = f.feed("Hello! I'm here to help.\n")
        out5 = f.flush()
        text, reasoning, reasoning_done = self._collect(out1, out2, out3, out4, out5)
        self.assertNotIn("Thinking Process", text)
        self.assertNotIn("Analyze", text)
        self.assertIn("Thinking Process", reasoning)
        self.assertIn("Analyze", reasoning)
        self.assertIn("Hello", text)
        self.assertTrue(reasoning_done)

    def test_passes_normal_text_through(self):
        f = ThinkingTokenFilter()
        out = f.feed("Hello! How can I help you today?")
        flushed = f.flush()
        text, reasoning, reasoning_done = self._collect(out, flushed)
        self.assertIn("Hello", text)
        self.assertEqual(reasoning, "")
        self.assertFalse(reasoning_done)

    def test_suppresses_token_by_token_thinking_heading(self):
        """Simulate real streaming where tokens arrive character-by-character."""
        f = ThinkingTokenFilter()
        # Model outputs "Thinking Process:\n..." one token at a time
        raw = "Thinking Process:\nAnalyze the request\nWait, I should check\nHello! I'm here to help.\n"
        parts = []
        for char in raw:
            parts.append(f.feed(char))
        parts.append(f.flush())
        combined, reasoning, reasoning_done = self._collect(*parts)
        # Should suppress thinking and only show the actual answer
        self.assertNotIn("Thinking Process", combined)
        self.assertNotIn("Analyze", combined)
        self.assertIn("Thinking Process", reasoning)
        self.assertIn("Hello", combined)
        self.assertTrue(reasoning_done)

    def test_releases_normal_text_after_first_line(self):
        """Normal text should stream through after the first line proves safe."""
        f = ThinkingTokenFilter()
        parts = []
        for char in "Hello! I'm here to help.\nHow can I assist?":
            parts.append(f.feed(char))
        parts.append(f.flush())
        combined, reasoning, reasoning_done = self._collect(*parts)
        self.assertIn("Hello", combined)
        self.assertIn("assist", combined)
        self.assertEqual(reasoning, "")
        self.assertFalse(reasoning_done)

    def test_handles_unclosed_xml_think(self):
        f = ThinkingTokenFilter()
        out = f.feed("<think>reasoning that never closes")
        flushed = f.flush()
        text, reasoning, reasoning_done = self._collect(out, flushed)
        self.assertEqual(text, "")
        self.assertEqual(reasoning, "reasoning that never closes")
        self.assertTrue(reasoning_done)

    def test_keeps_bullets_and_meta_sections_in_reasoning(self):
        f = ThinkingTokenFilter()
        parts = [
            f.feed("Thinking Process:\n"),
            f.feed("- Check constraints\n"),
            f.feed("  - Verify cache mode\n"),
            f.feed("Confidence Score: 0.78\n"),
            f.feed("Hello! Final answer.\n"),
            f.flush(),
        ]
        text, reasoning, reasoning_done = self._collect(*parts)
        self.assertEqual(text, "Hello! Final answer.\n")
        self.assertIn("- Check constraints", reasoning)
        self.assertIn("Confidence Score: 0.78", reasoning)
        self.assertTrue(reasoning_done)

    def test_flushes_reasoning_only_when_no_final_answer_arrives(self):
        f = ThinkingTokenFilter()
        parts = [
            f.feed("Thinking Process:\n"),
            f.feed("1. Check the requirements\n"),
            f.feed("- Verify the constraint\n"),
            f.feed("Mental Sandbox: compare two options"),
            f.flush(),
        ]
        text, reasoning, reasoning_done = self._collect(*parts)
        self.assertEqual(text, "")
        self.assertIn("1. Check the requirements", reasoning)
        self.assertIn("Mental Sandbox", reasoning)
        self.assertTrue(reasoning_done)

    def test_custom_open_close_tags_split_reasoning(self):
        f = ThinkingTokenFilter(
            open_tag="<analysis>",
            close_tag="</analysis>",
            detect_raw_reasoning=False,
        )
        parts = [
            f.feed("<analysis>weighing the options</analysis>"),
            f.feed("Final answer: 42."),
            f.flush(),
        ]
        text, reasoning, reasoning_done = self._collect(*parts)
        self.assertEqual(text, "Final answer: 42.")
        self.assertEqual(reasoning, "weighing the options")
        self.assertTrue(reasoning_done)

    def test_custom_tags_ignore_default_think_tags(self):
        f = ThinkingTokenFilter(
            open_tag="<r>",
            close_tag="</r>",
            detect_raw_reasoning=False,
        )
        # `<think>` isn't the configured delimiter — should pass through as text
        parts = [f.feed("<think>not reasoning</think>visible"), f.flush()]
        text, reasoning, _ = self._collect(*parts)
        self.assertIn("<think>not reasoning</think>visible", text)
        self.assertEqual(reasoning, "")

    def test_constructor_rejects_empty_tags(self):
        with self.assertRaises(ValueError):
            ThinkingTokenFilter(open_tag="", close_tag="</think>")
        with self.assertRaises(ValueError):
            ThinkingTokenFilter(open_tag="<think>", close_tag="")

    def test_reasoning_budget_cap_force_closes_runaway_thinking(self):
        # Phase 2.0.5-E: when reasoning exceeds the cap without a close tag,
        # the filter must force-close the block and emit reasoning_done so
        # the assistant turn can finalise.
        f = ThinkingTokenFilter(
            detect_raw_reasoning=False,
            max_reasoning_chars=20,
        )
        # Open tag, then 50 chars of reasoning with no close in sight.
        parts = [
            f.feed("<think>"),
            f.feed("a" * 50),
            f.flush(),
        ]
        text, reasoning, reasoning_done = self._collect(*parts)
        self.assertEqual(len(reasoning), 20)
        self.assertTrue(reasoning_done)
        # Surplus bytes after the cap should land in text since they came
        # after the forced close, so the assistant turn isn't empty.
        self.assertIn("a", text)

    def test_reasoning_budget_cap_disabled_when_none(self):
        f = ThinkingTokenFilter(
            detect_raw_reasoning=False,
            max_reasoning_chars=None,
        )
        # 200 chars of reasoning without a close — should accept all
        # reasoning when the cap is disabled.
        parts = [f.feed("<think>"), f.feed("x" * 200), f.flush()]
        text, reasoning, reasoning_done = self._collect(*parts)
        self.assertEqual(len(reasoning), 200)
        # Flush emits reasoning_done as part of the flush path.
        self.assertTrue(reasoning_done)
        self.assertEqual(text, "")

    def test_reasoning_budget_cap_rejects_non_positive(self):
        with self.assertRaises(ValueError):
            ThinkingTokenFilter(max_reasoning_chars=0)
        with self.assertRaises(ValueError):
            ThinkingTokenFilter(max_reasoning_chars=-5)

    def test_reasoning_budget_cap_does_not_trip_when_close_tag_arrives(self):
        # A normal-sized reasoning block followed by close should not be
        # affected by the cap.
        f = ThinkingTokenFilter(
            detect_raw_reasoning=False,
            max_reasoning_chars=100,
        )
        parts = [f.feed("<think>short reasoning</think>visible"), f.flush()]
        text, reasoning, reasoning_done = self._collect(*parts)
        self.assertEqual(reasoning, "short reasoning")
        self.assertTrue(reasoning_done)
        self.assertEqual(text, "visible")

    def test_keeps_draft_and_verification_sections_inside_reasoning(self):
        f = ThinkingTokenFilter()
        parts = [
            f.feed("Thinking Process:\n"),
            f.feed("An LLM works by predicting the next word in a sequence.\n"),
            f.feed("4. Refining for Constraints: Ensure no internal reasoning tags.\n"),
            f.feed("*Current Draft:*\n"),
            f.feed("An LLM works by predicting the next word in a sequence.\n"),
            f.feed("*Word Count:* 168 words.\n"),
            f.feed("6. Final Verification:\n"),
            f.feed("- Under 200 words? Yes.\n"),
            f.flush(),
        ]
        text, reasoning, reasoning_done = self._collect(*parts)
        self.assertEqual(text, "")
        self.assertIn("An LLM works by predicting the next word", reasoning)
        self.assertIn("Current Draft", reasoning)
        self.assertIn("Word Count", reasoning)
        self.assertIn("Final Verification", reasoning)
        self.assertTrue(reasoning_done)


class StripThinkingTokensTests(unittest.TestCase):
    def test_strips_xml_think_tags(self):
        text = "<think>internal reasoning here</think>Hello!"
        self.assertEqual(_strip_thinking_tokens(text), "Hello!")

    def test_strips_unclosed_think_tag(self):
        text = "<think>reasoning that never closes"
        self.assertEqual(_strip_thinking_tokens(text), "")

    def test_strips_raw_thinking_heading(self):
        text = "Thinking Process:\nStep 1: analyze\nStep 2: decide\nFinal Check:\nHello!"
        result = _strip_thinking_tokens(text)
        self.assertEqual(result, "Hello!")

    def test_preserves_normal_text(self):
        text = "Hello! I'm an AI assistant."
        self.assertEqual(_strip_thinking_tokens(text), text)


class MultimodalGenerationTests(unittest.TestCase):
    """Bug 1: vision-capable models route through mlx_vlm.

    These tests cover the helper plumbing in ``mlx_worker_multimodal`` and ``WorkerState``:
    - ``decode_images_to_paths`` materialises base64 images to temp files
    - ``vlm_generate_kwargs`` forwards temperature + top_p
    - ``_generate_multimodal`` calls ``mlx_vlm.stream_generate`` with image paths
    - ``_stream_generate_multimodal`` emits chunks via ``_emit``

    The actual mlx_vlm.stream_generate calls are mocked so the
    tests run without loading a real VLM (they're 5-15 GB on disk).
    """

    def setUp(self):
        from backend_service.mlx_worker import WorkerState
        self.WorkerState = WorkerState

    def _make_worker_with_multimodal(self):
        worker = self.WorkerState()
        worker.model = object()
        worker.tokenizer = SimpleNamespace(decode=lambda toks: "")
        worker.processor = SimpleNamespace(tokenizer=worker.tokenizer)
        worker.is_multimodal = True
        worker._loaded_model_ref = "google/gemma-4-26B-A4B-it"
        worker.config = {}
        return worker

    def test_a_picture_model_without_mlx_vlm_says_that_pictures_are_ignored(self):
        fake_mlx_lm = SimpleNamespace(load=lambda *args, **kwargs: (object(), object(), {}))
        worker = self.WorkerState()
        with patch.dict("sys.modules", {"mlx_lm": fake_mlx_lm, "mlx_vlm": None}), \
                patch("backend_service.mlx_worker_lifecycle.resolve_local_snapshot", return_value="/tmp/model"):
            result = worker.load_model({"target": "mlx-community/gemma-4-E4B-it-4bit"})
        self.assertIn("mlx-vlm could not be loaded", result["note"])
        self.assertIn("pictures are ignored", result["note"])
        self.assertFalse(result["multimodal"])
        self.assertFalse(worker.is_multimodal)

    def test_a_model_without_pictures_that_comes_through_mlx_vlm_has_its_tokenizer(self):
        """MiniCPM5 MoE and Flint: mlx-vlm gives the tokenizer itself where others give a processor that holds it."""
        tokenizer, order = SimpleNamespace(chat_template=None, decode=str), []

        def load(*args, **kwargs):
            order.append("load")
            self.assertIs(kwargs["trust_remote_code"], False)
            return object(), tokenizer

        worker = self.WorkerState()
        with patch.dict("sys.modules", {"mlx_lm": SimpleNamespace(load=None), "mlx_vlm": SimpleNamespace(load=load)}), \
                patch("backend_service.own_code.refuse", side_effect=lambda: order.append("refuse")), \
                patch("backend_service.mlx_worker_lifecycle.needs_vlm_runtime", return_value=True), \
                patch("backend_service.mlx_worker_lifecycle.resolve_local_snapshot", return_value="/tmp/model"):
            worker.load_model({"target": "openbmb/MiniCPM5-15B-A2.5B-MLX"})
        self.assertIs(worker.tokenizer, tokenizer)
        self.assertEqual(order, ["refuse", "load"])  # no code from the model's folder, whatever a processor says

    def test_decode_images_to_paths_writes_files(self):
        import base64
        import tempfile
        from pathlib import Path

        # Two valid base64 blobs — content doesn't matter for the test;
        # the helper just decodes and writes bytes.
        blobs = [
            base64.b64encode(b"image-1-bytes").decode("ascii"),
            base64.b64encode(b"image-2-bytes").decode("ascii"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = decode_images_to_paths(blobs, tmpdir)
            self.assertEqual(len(paths), 2)
            for path in paths:
                self.assertTrue(Path(path).exists())
            # Filenames are deterministic.
            self.assertTrue(paths[0].endswith("img_000.png"))
            self.assertTrue(paths[1].endswith("img_001.png"))

    def test_decode_images_to_paths_skips_malformed(self):
        import base64
        import tempfile

        blobs = [
            base64.b64encode(b"valid").decode("ascii"),
            "!!!not-base64!!!",  # malformed
            "",  # empty
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = decode_images_to_paths(blobs, tmpdir)
            # Note: `validate=False` silently accepts invalid b64 and returns
            # zero or partial bytes, but empty string and explicit failures
            # short-circuit. At minimum the valid blob lands on disk.
            self.assertGreaterEqual(len(paths), 1)
            self.assertLessEqual(len(paths), 2)

    def test_decode_images_to_paths_handles_empty_list(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(decode_images_to_paths([], tmpdir), [])
            self.assertEqual(decode_images_to_paths(None, tmpdir), [])

    def test_vlm_generate_kwargs_includes_temperature_and_top_p(self):
        kwargs = vlm_generate_kwargs(
            {"maxTokens": 128, "temperature": 0.5, "topP": 0.9}
        )
        self.assertEqual(kwargs["max_tokens"], 128)
        self.assertEqual(kwargs["temperature"], 0.5)
        self.assertEqual(kwargs["top_p"], 0.9)

    def test_vlm_generate_kwargs_omits_unset_fields(self):
        kwargs = vlm_generate_kwargs({})
        self.assertEqual(kwargs["max_tokens"], 256)
        self.assertNotIn("temperature", kwargs)
        self.assertNotIn("top_p", kwargs)

    def test_generate_multimodal_passes_image_paths_to_mlx_vlm(self):
        import base64
        import sys

        worker = self._make_worker_with_multimodal()

        # Stub mlx_vlm.stream_generate to capture invocation.
        captured = {}

        def _fake_stream(model, processor, prompt, image=None, **kwargs):
            captured["model"] = model
            captured["processor"] = processor
            captured["prompt"] = prompt
            captured["image"] = image
            captured["kwargs"] = kwargs
            yield SimpleNamespace(text="Final answer ", finish_reason=None)
            yield SimpleNamespace(text="a block still being denoised", is_draft=True)
            yield SimpleNamespace(
                text="about the cat.",
                finish_reason="stop",
                prompt_tokens=10,
                generation_tokens=8,
                generation_tps=42.0,
                prompt_tps=120.0,
                peak_memory=12.3,
            )

        # Stub mlx_vlm module hierarchy. Falls back to existing if installed.
        fake_mlx_vlm = SimpleNamespace(stream_generate=_fake_stream)
        fake_prompt_utils = SimpleNamespace(
            apply_chat_template=lambda processor, config, messages, **kw: "RENDERED"
        )

        modules_patch = {
            "mlx_vlm": fake_mlx_vlm,
            "mlx_vlm.prompt_utils": fake_prompt_utils,
        }
        with mock.patch.dict("sys.modules", modules_patch, clear=False):
            blobs = [base64.b64encode(b"img-bytes").decode("ascii")]
            response = worker._generate_multimodal({
                "prompt": "describe this",
                "history": [],
                "images": blobs,
                "maxTokens": 64,
            })

        self.assertEqual(response["text"], "Final answer about the cat.")
        self.assertEqual(response["finishReason"], "stop")
        self.assertEqual(response["promptTokens"], 10)
        self.assertEqual(response["completionTokens"], 8)
        self.assertEqual(response["totalTokens"], 18)
        self.assertEqual(response["cacheStrategy"], "native")
        self.assertIsNotNone(response["runtimeNote"])
        self.assertIn("mlx-vlm", response["runtimeNote"])
        # Image path should have been passed through.
        self.assertIsNotNone(captured["image"])
        self.assertEqual(len(captured["image"]), 1)
        self.assertTrue(captured["image"][0].endswith("img_000.png"))
        self.assertEqual(captured["prompt"], "RENDERED")
        self.assertEqual(captured["kwargs"]["max_tokens"], 64)

    def test_generate_multimodal_text_only_when_no_images(self):
        worker = self._make_worker_with_multimodal()

        captured = {}

        def _fake_stream(model, processor, prompt, image=None, **kwargs):
            captured["image"] = image
            yield SimpleNamespace(text="Hi.")

        fake_mlx_vlm = SimpleNamespace(stream_generate=_fake_stream)
        fake_prompt_utils = SimpleNamespace(
            apply_chat_template=lambda *args, **kw: "PROMPT"
        )

        with mock.patch.dict(
            "sys.modules",
            {"mlx_vlm": fake_mlx_vlm, "mlx_vlm.prompt_utils": fake_prompt_utils},
            clear=False,
        ):
            response = worker._generate_multimodal({
                "prompt": "hi",
                "history": [],
                "images": [],
            })

        # No images → image kwarg falls through to default (None).
        self.assertIsNone(captured.get("image"))
        self.assertEqual(response["text"], "Hi.")

    def test_generate_multimodal_raises_when_mlx_vlm_missing(self):
        worker = self._make_worker_with_multimodal()
        with mock.patch.dict("sys.modules", {"mlx_vlm": None}):
            with self.assertRaises(RuntimeError) as ctx:
                worker._generate_multimodal({"prompt": "hi", "images": []})
        self.assertIn("mlx-vlm is not installed", str(ctx.exception))

    def test_generate_routes_to_multimodal_when_is_multimodal(self):
        worker = self._make_worker_with_multimodal()
        with mock.patch.object(
            worker, "_generate_multimodal", return_value={"text": "done"}
        ) as mock_mm:
            result = worker.generate({"prompt": "hi", "images": []})
        mock_mm.assert_called_once()
        self.assertEqual(result["text"], "done")

    def test_generate_routes_to_standard_when_not_multimodal(self):
        worker = self.WorkerState()
        worker.model = object()
        worker.tokenizer = SimpleNamespace()
        worker.is_multimodal = False
        with mock.patch.object(
            worker, "_generate_standard", return_value={"text": "txt"}
        ) as mock_std:
            result = worker.generate({"prompt": "hi"})
        mock_std.assert_called_once()
        self.assertEqual(result["text"], "txt")


class LoadedModelRefDelimitersTests(unittest.TestCase):
    """Bug 2 wiring: ThinkingTokenFilter sites must read delimiters from
    the loaded model ref so Gemma 4's Harmony format is recognised."""

    def test_loaded_model_ref_default_is_none(self):
        from backend_service.mlx_worker import WorkerState
        worker = WorkerState()
        self.assertIsNone(worker._loaded_model_ref)

    def test_unload_clears_loaded_model_ref(self):
        from backend_service.mlx_worker import WorkerState
        worker = WorkerState()
        worker._loaded_model_ref = "google/gemma-4-26B-A4B-it"
        worker.unload_model()
        self.assertIsNone(worker._loaded_model_ref)

    def test_unload_clears_multimodal_state(self):
        from backend_service.mlx_worker import WorkerState
        worker = WorkerState()
        worker.processor = object()
        worker.is_multimodal = True
        worker.unload_model()
        self.assertIsNone(worker.processor)
        self.assertFalse(worker.is_multimodal)


class MlxLogitsProcessorTests(unittest.TestCase):
    """_build_mlx_logits_processors wires repeat_penalty (mlx-lm applies it
    via logits_processors, not the sampler — it was being dropped)."""

    def setUp(self):
        from backend_service.mlx_worker_request import _build_mlx_logits_processors

        self._build = _build_mlx_logits_processors

    def test_none_when_no_samplers(self):
        self.assertIsNone(self._build({}))
        self.assertIsNone(self._build({"samplers": None}))

    def test_none_when_penalty_absent_or_neutral(self):
        self.assertIsNone(self._build({"samplers": {"top_p": 0.9}}))
        self.assertIsNone(self._build({"samplers": {"repeat_penalty": 1.0}}))

    def test_none_when_penalty_non_numeric(self):
        self.assertIsNone(self._build({"samplers": {"repeat_penalty": "oops"}}))

    @unittest.skipUnless(
        __import__("importlib").util.find_spec("mlx_lm") is not None,
        "mlx-lm not installed",
    )
    def test_builds_processors_for_real_penalty(self):
        result = self._build({"samplers": {"repeat_penalty": 1.3}})
        self.assertIsNotNone(result)
        self.assertTrue(len(result) >= 1)

    def test_accepts_repetition_penalty_alias_without_raising(self):
        try:
            self._build({"samplers": {"repetition_penalty": 1.2}})
        except Exception as exc:  # noqa: BLE001
            self.fail(f"alias parse raised: {exc}")


if __name__ == "__main__":
    unittest.main()


class SpeculativeStopTokenTests(unittest.TestCase):
    def test_the_stop_token_a_speculative_run_keeps_is_not_shown(self):
        from backend_service.mlx_worker_speculative import _without_trailing_stop

        self.assertEqual(_without_trailing_stop([5, 6, 7, 99], [99, 100]), [5, 6, 7])
        self.assertEqual(_without_trailing_stop([5, 99, 6], [99]), [5, 99, 6])
        self.assertEqual(_without_trailing_stop([99, 99], [99]), [])
        self.assertEqual(_without_trailing_stop([1, 2], None), [1, 2])
