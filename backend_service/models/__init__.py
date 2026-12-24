from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend_service.helpers.generation_limits import HARD_MAX_SIDE


class LoadModelRequest(BaseModel):
    modelRef: str = Field(min_length=1)
    modelName: str | None = None
    canonicalRepo: str | None = None
    source: str = "catalog"
    backend: str = "auto"
    path: str | None = None
    cacheStrategy: str = "native"
    cacheBits: int = Field(default=0, ge=0, le=8)
    fp16Layers: int = Field(default=0, ge=0, le=16)
    fusedAttention: bool = False
    fitModelInMemory: bool = True
    contextTokens: int = Field(default=32768, ge=256, le=2097152)
    speculativeDecoding: bool = False
    treeBudget: int = Field(default=0, ge=0, le=64)
    adapterPath: str | None = None
    # llama.cpp only: pass the GGUF's vision projector (--mmproj) so the model reads images. Off by default: the
    # projector takes GPU memory and slowed text decode 10 to 30 % on an RTX 4090 (Qwen4-35B-A3B).
    vision: bool = False
    # llama.cpp only (FU-550): leading layers whose mixture-of-experts weights stay in system RAM; None = automatic.
    moeCpuLayers: int | None = Field(default=None, ge=0, le=512)


class ModelDirectoryRequest(BaseModel):
    id: str | None = None
    label: str = Field(min_length=1, max_length=80)
    path: str = Field(min_length=1, max_length=4096)
    enabled: bool = True
    source: str = "user"


class LaunchPreferencesRequest(BaseModel):
    contextTokens: int = Field(default=32768, ge=256, le=2097152)
    maxTokens: int = Field(default=4096, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    cacheStrategy: str = "native"
    cacheBits: int = Field(default=0, ge=0, le=8)
    fp16Layers: int = Field(default=0, ge=0, le=16)
    fusedAttention: bool = False
    fitModelInMemory: bool = True
    speculativeDecoding: bool = False
    treeBudget: int = Field(default=0, ge=0, le=64)
    vision: bool = False


class CreateSessionRequest(BaseModel):
    title: str | None = None


class AddVariantRequest(BaseModel):
    """Phase 2.5: generate a sibling variant of an assistant message.

    The frontend calls this after the user picks an alternate model
    from the assistant-message hover action. The chosen model must
    already be the loaded runtime (call /api/models/load first if
    needed). Backend runs a non-streaming generation using messages
    truncated to the prior user prompt, then attaches the result as
    a new entry on `messages[messageIndex].variants`.
    """

    messageIndex: int = Field(ge=0)
    # The message's id. It goes before the position, which is wrong when the caller has not seen the whole thread.
    messageId: str | None = None
    modelRef: str = Field(min_length=1)
    modelName: str = Field(min_length=1)
    canonicalRepo: str | None = None
    source: str = "catalog"
    path: str | None = None
    backend: str = "auto"
    maxTokens: int = Field(default=2048, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class DelveMessageRequest(BaseModel):
    """The message's id, which goes before the position in the path (see ``AddVariantRequest``)."""

    messageId: str | None = None


class ForkSessionRequest(BaseModel):
    """Phase 2.4: fork a thread at a specific assistant message.

    `forkAtMessageIndex` is the 0-based index of the last message to
    include in the fork — typically the assistant turn the user
    wants to branch from. The fork keeps every message up to and
    including this index, then becomes a fresh thread for divergent
    continuation.
    """

    forkAtMessageIndex: int = Field(ge=0)
    messageId: str | None = None  # goes before the index, see ``AddVariantRequest``
    title: str | None = Field(default=None, max_length=200)


class RestoreMessage(BaseModel):
    message: dict[str, Any]
    before: list[str]

    @field_validator("message")
    @classmethod
    def _has_an_id(cls, value: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(value.get("id"), str) or not value["id"]:
            raise ValueError("message needs an id")
        return value


class UpdateSessionRequest(BaseModel):
    title: str | None = None
    model: str | None = None
    modelRef: str | None = None
    canonicalRepo: str | None = None
    modelSource: str | None = None
    modelPath: str | None = None
    modelBackend: str | None = None
    thinkingMode: Literal["off", "auto"] | None = None
    reasoningEffort: Literal["low", "medium", "high"] | None = None
    pinned: bool | None = None
    cacheStrategy: str | None = None
    cacheBits: int | None = None
    fp16Layers: int | None = None
    fusedAttention: bool | None = None
    fitModelInMemory: bool | None = None
    contextTokens: int | None = None
    speculativeDecoding: bool | None = None
    treeBudget: int | None = None
    dflashDraftModel: str | None = None
    # The whole thread, in place of what is saved. To remove one message name it in ``deleteMessage`` (its id): the
    # thread may have messages the caller has not seen.
    messages: list[dict[str, Any]] | None = None
    deleteMessage: str | None = None
    # Undo of deleteMessage: the message as it was, and the ids of those before it, in order.
    restoreMessage: RestoreMessage | None = None
    # Phase 3.7: assign / unassign a session to a workspace.
    # Pass empty string to clear; None leaves the value untouched.
    workspaceId: str | None = None


class GenerateRequest(BaseModel):
    sessionId: str | None = None
    title: str | None = None
    prompt: str = Field(min_length=1)
    # The new message's id, chosen by the client so that it knows it at once; the reply gets the same with "-reply".
    messageId: str | None = Field(default=None, min_length=1, max_length=64)
    # Retry: the id of the message this one is sent instead of, then those of the messages after it that go with it.
    # They go when the new reply is there to take their place, and stay when it never comes.
    replaces: list[str] | None = None
    images: list[str] | None = None  # base64-encoded images
    modelRef: str | None = None
    modelName: str | None = None
    canonicalRepo: str | None = None
    source: str = "catalog"
    path: str | None = None
    backend: str = "auto"
    thinkingMode: Literal["off", "auto"] | None = None
    # Phase 1.12: reasoning effort hint forwarded to OpenAI-compat
    # `reasoning_effort` chat-completion parameter on backends that respect it
    # (recent llama-server builds + several reasoning models). Backends that
    # ignore it remain unaffected. Null means no override.
    reasoningEffort: Literal["low", "medium", "high"] | None = None
    systemPrompt: str | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    maxTokens: int = Field(default=4096, ge=1, le=32768)
    # Optional per-message sampler overrides. None means "let backend default
    # apply" (llama.cpp / mlx-lm defaults). Phase 2.2 closes the Phase 1.10
    # deferral and exposes the full sampler chain end-to-end. Each backend
    # forwards what it supports and silently ignores the rest:
    #   - llama-server: all of these (native /v1/chat/completions params)
    #   - mlx-lm: temperature, topP, topK, minP, repeatPenalty, seed
    # DRY / XTC are intentionally deferred — DRY ships in llama-server but
    # is sensitive to context-length growth; XTC is too new to expose
    # broadly. Free-form GBNF grammars are skipped in favour of the safer
    # JSON-schema response format which covers most practical use cases.
    topP: float | None = Field(default=None, ge=0.0, le=1.0)
    topK: int | None = Field(default=None, ge=0, le=200)
    minP: float | None = Field(default=None, ge=0.0, le=1.0)
    repeatPenalty: float | None = Field(default=None, ge=0.0, le=2.0)
    # Mirostat: mode 0 = off, 1 = mirostat v1, 2 = mirostat v2. tau is the
    # target entropy; eta the learning rate. Pass None to use llama-server
    # defaults; pass mode=0 to explicitly disable on a model whose template
    # leaves it on.
    mirostatMode: Literal[0, 1, 2] | None = None
    mirostatTau: float | None = Field(default=None, ge=0.0, le=10.0)
    mirostatEta: float | None = Field(default=None, ge=0.0, le=1.0)
    # Modern samplers (tier 2). XTC drops top tokens for variety; DRY
    # penalises repeated multi-token sequences. llama-server applies all;
    # mlx-lm applies XTC via make_sampler and ignores DRY (llama-only).
    xtcProbability: float | None = Field(default=None, ge=0.0, le=1.0)
    xtcThreshold: float | None = Field(default=None, ge=0.0, le=1.0)
    dryMultiplier: float | None = Field(default=None, ge=0.0, le=4.0)
    dryBase: float | None = Field(default=None, ge=0.0, le=8.0)
    dryAllowedLength: int | None = Field(default=None, ge=0, le=64)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    # Constrained decoding: when set, llama-server enforces a JSON schema
    # via its `response_format: {type: "json_schema", json_schema: {...}}`
    # parameter. The shape mirrors the OpenAI structured-outputs spec.
    jsonSchema: dict[str, Any] | None = None
    # Phase 3.3: when set, ask llama-server to return top-k logprobs per
    # token. Gated behind an advanced-mode setting on the frontend so the
    # bandwidth + render cost is only paid when explicitly requested.
    # Pass None to omit (default — no logprobs returned).
    logprobs: int | None = Field(default=None, ge=1, le=20)
    cacheStrategy: str | None = None
    cacheBits: int | None = Field(default=None, ge=0, le=8)
    fp16Layers: int | None = Field(default=None, ge=0, le=16)
    fusedAttention: bool | None = None
    fitModelInMemory: bool | None = None
    contextTokens: int | None = Field(default=None, ge=256, le=2097152)
    speculativeDecoding: bool | None = None
    treeBudget: int | None = Field(default=None, ge=0, le=64)
    vision: bool | None = None
    # Agent tool-use
    enableTools: bool = False
    availableTools: list[str] | None = None  # None = all registered tools
    # D-62: offer the enabled skills (name and description in the prompt, load_skill / read_skill_file
    # tools for the full text). Streaming chat only; read-only, no approval card.
    skills: bool = False
    # Phase 2.12: when True, the modelRef / canonicalRepo / source / etc.
    # in this request are treated as a one-turn override — the model
    # loads (or stays) for this turn, but the session's stored
    # `modelRef` / `model` / `canonicalRepo` / `modelSource` /
    # `modelPath` / `modelBackend` fields are NOT updated. The session
    # default sticks so the next plain message goes back to the
    # original model. Default False preserves the existing behaviour
    # where sending with a different model permanently switches the
    # thread.
    oneTurnOverride: bool = False
    # Sent from a voice call: its Thinking Off is not saved to the thread.
    voiceTurn: bool = False


class RemoteProviderRequest(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=120)
    apiBase: str = Field(min_length=8, max_length=512)
    apiKey: str = Field(default="", max_length=512)
    model: str = Field(min_length=1, max_length=200)
    providerType: str = "openai"


class ModelDirectoryChange(BaseModel):
    """One change to the list of model folders: ``add`` takes a path and a label, ``update`` and ``remove`` an id."""
    action: Literal["add", "update", "remove"]
    id: str = Field(default="", max_length=200)
    label: str = Field(default="", max_length=80)
    path: str | None = Field(default=None, max_length=4096)
    enabled: bool | None = None


class UpdateSettingsRequest(BaseModel):
    modelDirectories: list[ModelDirectoryRequest] | None = None
    modelDirectoryChange: ModelDirectoryChange | None = None
    preferredServerPort: int | None = Field(default=None, ge=1024, le=65535)
    allowRemoteConnections: bool | None = None
    requireApiAuth: bool | None = None
    autoStartServer: bool | None = None
    launchPreferences: LaunchPreferencesRequest | None = None
    remoteProviders: list[RemoteProviderRequest] | None = None
    huggingFaceToken: str | None = Field(default=None, max_length=512)
    dataDirectory: str | None = Field(default=None, max_length=4096)
    # Per-modality output overrides. Empty string clears the override and
    # restores the default (data-dir/images/outputs or data-dir/videos/outputs).
    imageOutputsDirectory: str | None = Field(default=None, max_length=4096)
    videoOutputsDirectory: str | None = Field(default=None, max_length=4096)
    # HF_HOME override — redirects every snapshot_download to a different
    # drive. Applied by the Tauri shell at backend spawn; requires restart
    # to take effect. Empty string clears the override.
    hfCachePath: str | None = Field(default=None, max_length=4096)
    # Phase 3.3: when true, the chat composer adds `logprobs: 5` to
    # every send so llama-server returns top-k per-token confidence
    # info. Off by default.
    advancedLogprobs: bool | None = None
    # FU-052 follow-up: list of canonical model refs the user has
    # starred from Chat > Models. ``None`` means "leave the
    # current list alone"; an empty list clears all favourites.
    favoriteModelRefs: list[str] | None = None
    # D-34: the machine-generated tag in music files (on by default).
    musicEmbedTag: bool | None = None
    # Accessibility: stronger borders on fields and buttons (on by default).
    strongControlBorders: bool | None = None
    # Appearance: the colour theme (D0269). "dark" unless the user picks another.
    theme: Literal["system", "dark", "light"] | None = None
    # First-run terms of use: the version the user accepted. The server stamps the time itself.
    termsAcceptedVersion: int | None = Field(default=None, ge=1, le=10_000)
    # FU-042 / D-69: UI locale ("system" or a BCP-47 tag) and clock format.
    # Without these the Settings → Language pick was never written to
    # settings.json, so it did not survive a restart.
    locale: str | None = Field(default=None, max_length=32)
    clockFormat: str | None = Field(default=None, max_length=8)


class OpenAIMessage(BaseModel):
    role: str
    content: Any
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _call_without_content(cls, data: Any) -> Any:
        """A client that sends a tool call back leaves out its empty ``content``."""
        return {"content": None, **data} if isinstance(data, dict) and data.get("tool_calls") else data


# The longest reply the API asks an engine for. A higher limit is lowered to it, not refused (AA-08).
_MAX_REPLY_TOKENS = 32768


class OpenAIChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[OpenAIMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=4096, ge=1)
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    stream_options: Any = None
    # Phase 2.13: standard OpenAI sampler parameters. llama-server
    # supports them natively; mlx-lm consumes top_p / top_k / seed and
    # silently ignores the rest. Pass None to use the runtime default.
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=0, le=200)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    stop: list[str] | str | None = None
    # Non-standard but widely-accepted local-server sampler fields. Mapped
    # into the runtime sampler dict in state/openai_compat.py for parity with
    # the native chat route (llama-server takes these natively; the MLX worker
    # consumes min_p + repeat_penalty).
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    repeat_penalty: float | None = Field(default=None, ge=0.0, le=2.0)
    mirostat: int | None = Field(default=None, ge=0, le=2)
    mirostat_tau: float | None = Field(default=None, ge=0.0)
    mirostat_eta: float | None = Field(default=None, ge=0.0)
    response_format: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _null_is_not_given(cls, data: Any) -> Any:
        """Some clients write every field, with null for those not set; ``max_completion_tokens`` is the newer name
        of ``max_tokens`` (AA-08)."""
        if not isinstance(data, dict):
            return data
        data = {key: value for key, value in data.items() if value is not None}
        if "max_completion_tokens" in data:
            data.setdefault("max_tokens", data["max_completion_tokens"])
        return data

    @field_validator("max_tokens")
    @classmethod
    def _at_most(cls, value: int) -> int:
        return min(value, _MAX_REPLY_TOKENS)

    @field_validator("tools")
    @classmethod
    def _functions_are_objects(cls, value: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
        if any(not isinstance(tool.get("function", {}), dict) for tool in value or []):
            raise ValueError("`function` of each tool must be an object")
        return value

    @field_validator("response_format")
    @classmethod
    def _schema_is_an_object(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance((value or {}).get("json_schema") or {}, dict):
            raise ValueError("`json_schema` must be an object")
        return value


class OpenAIEmbeddingsRequest(BaseModel):
    """Phase 2.13: OpenAI-shaped embeddings input.

    `input` accepts a single string or a list of strings, mirroring
    the OpenAI spec; lists of token numbers are taken here only to be
    refused with a reason. The `model` field is informational — we use the
    bundled embedding GGUF regardless.
    """
    model: str | None = None
    input: str | list[str] | list[int] | list[list[int]]
    encoding_format: Literal["float", "base64"] | None = "float"
    dimensions: int | None = Field(default=None, ge=8, le=8192)
    user: str | None = None


class ConvertModelRequest(BaseModel):
    modelRef: str | None = None
    path: str | None = None
    hfRepo: str | None = None
    outputPath: str | None = None
    quantize: bool = True
    qBits: int = Field(default=4, ge=2, le=8)
    qGroupSize: int = Field(default=64, ge=32, le=128)
    dtype: Literal["float16", "bfloat16", "float32"] = "float16"
    # After converting, load the converted model and the source once each and compare their
    # perplexity on a short text sample. Skipped (with the reason) when it cannot be done.
    measureQuality: bool = False


class BenchmarkRunRequest(BaseModel):
    mode: Literal["throughput", "perplexity", "task_accuracy"] = "throughput"
    modelRef: str | None = None
    modelName: str | None = None
    source: str = "catalog"
    backend: str = "auto"
    path: str | None = None
    label: str | None = None
    prompt: str | None = None
    cacheStrategy: str = "native"
    cacheBits: int = Field(default=0, ge=0, le=8)
    fp16Layers: int = Field(default=0, ge=0, le=16)
    fusedAttention: bool = False
    fitModelInMemory: bool = True
    contextTokens: int = Field(default=32768, ge=256, le=2097152)
    speculativeDecoding: bool = False
    treeBudget: int = Field(default=0, ge=0, le=64)
    # Expert layers in system RAM, and the model the count was chosen for: another model loads with automatic.
    moeCpuLayers: int | None = Field(default=None, ge=0, le=512)
    moeCpuLayersFor: str | None = None
    vision: bool = False
    maxTokens: int = Field(default=512, ge=32, le=32768)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    # Perplexity mode
    perplexityDataset: str = "wikitext-2"
    perplexityNumSamples: int = Field(default=64, ge=8, le=1024)
    perplexitySeqLength: int = Field(default=512, ge=128, le=4096)
    perplexityBatchSize: int = Field(default=4, ge=1, le=32)
    # Task accuracy mode
    taskName: str = "mmlu"
    taskLimit: int = Field(default=100, ge=10, le=5000)
    taskNumShots: int = Field(default=5, ge=0, le=10)


class RevealPathRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class DeleteModelRequest(BaseModel):
    path: str = Field(min_length=1, max_length=4096)


class DownloadModelRequest(BaseModel):
    repo: str = Field(min_length=3, max_length=256)
    modelId: str | None = Field(default=None, min_length=1, max_length=256)
    # One quant of a GGUF repo, named by its (first) file as the repo lists it.
    file: str | None = Field(default=None, min_length=1, max_length=512)


class DeleteMediaDownloadRequest(DownloadModelRequest):
    # Cancel download and Delete download: a model that was here before the download stays. Delete model leaves it out.
    downloadOnly: bool = False


class DeleteDownloadRequest(DownloadModelRequest):
    # The copy to delete, when the repo lies in several model folders.
    path: str | None = Field(default=None, min_length=1, max_length=4096)


# The id a Studio page gives to a run it starts. Cancel with the same id stops that run and no other, and the progress
# answers name the run that is being made and the one that waits (``helpers.job_queue``).
RunId = Annotated[str, Field(min_length=1, max_length=64)]


class RunCancelRequest(BaseModel):
    """The body of the Studios' cancel calls. Without an id the run of that Studio that is being made stops, or when
    there is none the ones that wait."""

    runId: RunId | None = None


class ImageGenerationRequest(BaseModel):
    modelId: str = Field(min_length=1, max_length=256)
    prompt: str = Field(min_length=1, max_length=4000)
    negativePrompt: str | None = Field(default=None, max_length=4000)
    # Hard ceiling only; the model's own maxSide / maxPixels are applied by helpers/generation_limits.
    width: int = Field(default=1024, ge=256, le=HARD_MAX_SIDE)
    height: int = Field(default=1024, ge=256, le=HARD_MAX_SIDE)
    steps: int = Field(default=24, ge=1, le=100)
    guidance: float = Field(default=5.5, ge=1.0, le=20.0)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    batchSize: int = Field(default=1, ge=1, le=4)
    # Reference images (absolute paths on this machine). Only some mflux models take
    # them; the route refuses the rest. ``imageStrength`` applies to single-image
    # start images (FLUX.1, FLUX.2 Klein, Qwen); higher stays closer to the image.
    referenceImagePaths: list[str] | None = Field(default=None, max_length=4)
    imageStrength: float | None = Field(default=None, ge=0.05, le=1.0)
    qualityPreset: str | None = Field(default=None, max_length=32)
    draftMode: bool = Field(default=False)
    sampler: str | None = Field(default=None, max_length=32)
    # FU-015 / FBCache: optional diffusion cache strategy id
    # ("fbcache" | "teacache" | "native"). Default ``None`` keeps the
    # stock pipeline. See ``cache_compression`` registry for available
    # ids; the runtime ignores ids that don't apply to image pipelines.
    cacheStrategy: str | None = Field(default=None, max_length=32)
    # Threshold for caching strategies. ``None`` uses the strategy
    # default (FBCache: 0.12, TeaCache: 0.4). Lower = stricter (more
    # blocks recomputed, less cached, less speedup, less quality drift).
    cacheRelL1Thresh: float | None = Field(default=None, ge=0.0, le=16.0)
    # FU-021: CFG decay schedule for flow-match image models. Mirrors
    # the video runtime knob. Default off; opt-in.
    cfgDecay: bool = Field(default=False)
    # FU-018: TAESD preview-decode VAE swap. Preview-only quality knob —
    # toggling on swaps ``pipeline.vae`` for the matching tiny VAE for
    # the duration of the run. Final output goes through the fast VAE
    # so the user trades fidelity for wall-time. Default off; opt-in.
    previewVae: bool = Field(default=False)
    # FU-023 Nunchaku / SVDQuant: 4-bit weight quantization on CUDA.
    # Catalog variants pin ``nunchakuRepo`` (e.g.
    # ``mit-han-lab/svdq-int4-flux.1-dev``) and optionally
    # ``nunchakuFile``. CUDA only — runtime falls back to NF4 / int8wo /
    # bf16 when nunchaku isn't installed or the device isn't CUDA.
    nunchakuRepo: str | None = Field(default=None, min_length=1, max_length=200)
    nunchakuFile: str | None = Field(default=None, min_length=1, max_length=200)
    # FU-024 FP8 layerwise casting. Halves transformer VRAM by storing
    # weights in fp8 + promoting to bf16 inside the matmul. CUDA SM 8.9+
    # only (Ada / Hopper / Blackwell). Family-correct fp8 dtype picked
    # by the runtime: E5M2 for HunyuanVideo, E4M3 elsewhere.
    fp8LayerwiseCasting: bool = Field(default=False)
    # The person's "Run anyway" for this one run: the memory gate then lets it start although its estimate is above the
    # free memory (``helpers.memory_gate``). It lifts no other check.
    runAnyway: bool = Field(default=False)
    runId: RunId | None = None


class ImageRuntimePreloadRequest(BaseModel):
    modelId: str = Field(min_length=1, max_length=256)


class ImageRuntimeUnloadRequest(BaseModel):
    modelId: str | None = Field(default=None, min_length=1, max_length=256)


class VideoRuntimePreloadRequest(BaseModel):
    modelId: str = Field(min_length=1, max_length=256)


class VideoRuntimeUnloadRequest(BaseModel):
    modelId: str | None = Field(default=None, min_length=1, max_length=256)


class VideoGenerationRequest(BaseModel):
    """Shape accepted by POST /api/video/generate.

    Defaults are intentionally conservative — num_frames and steps in particular
    dominate generation time on consumer hardware, so we err on the side of a
    short, fast clip and let the user dial up quality from the Studio UI.
    """
    modelId: str = Field(min_length=1, max_length=256)
    prompt: str = Field(min_length=1, max_length=4000)
    negativePrompt: str | None = Field(default=None, max_length=4000)
    width: int = Field(default=768, ge=256, le=HARD_MAX_SIDE)
    height: int = Field(default=512, ge=256, le=HARD_MAX_SIDE)
    numFrames: int = Field(default=97, ge=8, le=257)
    fps: int = Field(default=24, ge=1, le=60)
    steps: int = Field(default=50, ge=1, le=100)
    guidance: float = Field(default=3.0, ge=1.0, le=20.0)
    seed: int | None = Field(default=None, ge=0, le=2147483647)
    # Diffusion cache strategy id ("fbcache", "teacache", "taylorseer", "magcache",
    # "pab", "fastercache"); ``None`` or "none" runs the stock pipeline. The
    # threshold is a rel-L1 value below 1 for fbcache / teacache and a whole-step
    # interval (2 to 16) for taylorseer / pab / fastercache; ``None`` = strategy default.
    cacheStrategy: str | None = Field(default=None, max_length=32)
    cacheRelL1Thresh: float | None = Field(default=None, ge=0.0, le=16.0)
    # Smoothness post-processing. 1 = generated frames only; 2 or 4
    # inserts blended intermediates to raise the effective fps.
    interpolationFactor: int = Field(default=1, ge=1, le=4)
    # Diffusers scheduler override. ``"auto"`` (default) lets the runtime
    # pick the upstream-recommended scheduler for the chosen model
    # (Uni-PC for Wan, Euler for LTX, etc.). Explicit values short-circuit
    # the auto-pick. Recognised ids: ``unipc``, ``euler``, ``dpm++``,
    # ``ddim``. Anything else logs a warning and keeps the pipeline
    # default. See ``_VIDEO_PIPELINE_DEFAULTS`` in video_runtime for the
    # auto-pick table.
    scheduler: Literal["auto", "unipc", "euler", "flow-euler", "dpm++", "ddim"] | None = Field(default="auto")
    # bitsandbytes NF4 4-bit quantization for the video DiT transformer.
    # CUDA-only; ignored on MPS / CPU. Wan 2.1 14B drops from ~28 GB bf16
    # to ~7 GB on the RTX 4090 with negligible quality loss.
    useNf4: bool = Field(default=False)
    # LTX-Video two-stage spatial upscale via LTXLatentUpsamplePipeline.
    # Frame budget grows ~1.5×; runtimeNote surfaces the substitution.
    enableLtxRefiner: bool = Field(default=False)
    # Phase E2: CFG decay schedule. Flow-match video models (LTX-Video,
    # Wan, HunyuanVideo) benefit from higher CFG early in sampling
    # (locks semantic structure) and lower CFG late (preserves fine
    # detail, reduces oversaturation). When True, the engine decays
    # ``guidance_scale`` linearly from the user's setting at step 0
    # to 1.0 at the final step. Default-on for flow-match pipelines.
    cfgDecay: bool = Field(default=True)
    # Spatial-Temporal Guidance scale for the mlx-video LTX-2 path.
    # mlx-video implements STG by running an extra "perturbed" forward
    # pass per sampler step alongside the cond/uncond CFG passes — the
    # perturbed branch skips final transformer blocks to reduce object
    # breakup and chroma drift on long motion. ``1.0`` matches Blaizzy's
    # upstream README quality recommendation; ``0.0`` disables STG and
    # frees ~33 % wall time per step at a mild quality cost. Distilled
    # pipelines ignore the value (they run a fixed sampler), and other
    # video runtimes (diffusers MPS) do not consume it.
    stgScale: float = Field(default=1.0, ge=0.0, le=3.0)
    # FU-018: TAESD / TAEHV preview-decode VAE swap. Preview-only quality
    # knob — when True the engine swaps ``pipeline.vae`` for the matching
    # tiny VAE for the duration of the run. Default off — video users
    # typically want full fidelity.
    previewVae: bool = Field(default=False)
    # FU-023 Nunchaku / SVDQuant — same shape as the image-side knob.
    # When the catalog variant pins a Nunchaku snapshot, the runtime
    # loads via the matching Nunchaku transformer subclass on CUDA.
    nunchakuRepo: str | None = Field(default=None, min_length=1, max_length=200)
    nunchakuFile: str | None = Field(default=None, min_length=1, max_length=200)
    # FU-024 FP8 layerwise casting (CUDA SM 8.9+ Ada/Hopper/Blackwell).
    fp8LayerwiseCasting: bool = Field(default=False)
    # The person's "Run anyway" for this one run, as for images.
    runAnyway: bool = Field(default=False)
    # Image-to-video (LTX-2 only): a local image file the clip starts on, and
    # optionally one it ends on. ``imageStrength`` 1.0 follows the image
    # closely, lower lets the model move away from it.
    startImagePath: str | None = Field(default=None, max_length=1024)
    endImagePath: str | None = Field(default=None, max_length=1024)
    imageStrength: float = Field(default=1.0, ge=0.1, le=1.0)
    # Lip sync (D-103): a vocal clip (WAV or FLAC path or ``upload:`` handle) the clip's mouth follows, read from
    # ``audioStartSeconds`` for the clip's length. LTX-2.3 rows only, 3 to 8 s, with a start still; it is the clip's sound.
    audioPath: str | None = Field(default=None, min_length=1, max_length=1024)
    audioStartSeconds: float = Field(default=0.0, ge=0.0, le=3600.0)
    # The vocal is sung: the runtime appends singing wording to the prompt (``lipsync_runtime.singing_prompt``,
    # measured to stop takes that listen with a shut mouth). Off for speech.
    lipSyncSinging: bool = False
    # Takes of a lip-sync shot, each with its own seed; the sync score keeps one (D-110). None: 3 for a sung vocal,
    # 1 for speech; 4 is the best-quality setting.
    lipSyncTakes: int | None = Field(default=None, ge=1, le=4)
    runId: RunId | None = None
    # Seconds at the clip's end the film cuts off again (a Storyboard shot's room after its phrase, FU-609): made and
    # scored for sync, never counted against a take's mouth or head. 0: the runtime adds its own room when the vocal
    # ends on a syllable (`lipsync_room`) and cuts it off the finished clip.
    lipSyncTailSeconds: float = Field(default=0.0, ge=0.0, le=8.0)
