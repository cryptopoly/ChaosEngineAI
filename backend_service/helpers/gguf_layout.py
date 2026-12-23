"""Where a GGUF's weights live once llama.cpp loads it on a discrete GPU, read from the file's tensor table.

llama.cpp keeps the input embedding tables in system memory (one row is read per token): ``token_embd`` and, for
Gemma 3n / Gemma 4 style models such as Nemotron 3.5 Bolt, the large ``per_layer_token_embd``. A model with a tied
output head gets a second copy of ``token_embd`` on the GPU for the output projection. So the GPU holds
``file - input embeddings (+ token_embd when tied)``. Measured on an RTX 4090 (b11981): Nemotron 3.5 Bolt E4B
Q4_K_M, a 5.74 GiB file, put 3536 MiB in system memory and 3023 MiB on the card; Qwen3-0.6B Q8_0 158 / 604 MiB.
Both match this split to the MiB. The compute buffer is dominated by the output logits for one micro-batch
(``n_vocab x 512 x 4`` bytes): 299 MiB for Qwen3's 152K vocabulary, 582 MiB for Bolt's 262K.

Only the header is read (no tensor data); sizes come from the gaps between tensor offsets, so no table of
quantisation block sizes is needed. Split files (``-00001-of-0000N``) are summed.

A mixture-of-experts file also gets the size of its routed expert tensors per block (``expert_bytes_by_layer``),
named the way llama.cpp's ``--n-cpu-moe`` matches them (``blk.N.ffn_{up,down,gate,gate_up}_{,ch}exps``); shared
experts (``_shexp``) and the router stay on the GPU. ``helpers.moe_offload`` uses it (FU-550).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from backend_service.helpers.gguf_header import read_gguf_header

# Tensors llama.cpp places on the CPU for every model (the input layer).
_INPUT_TENSORS = ("token_embd.weight", "per_layer_token_embd.weight")
_UBATCH = 512
_LOGIT_BYTES = 4
# Measured compute buffers were 1.0x and 1.1x the logits size; the rest is the attention scratch.
_COMPUTE_MARGIN = 1.1
# A vision projector adds its file and a compute buffer of its own on the card: 0.14 to 0.22 GiB beyond the file
# (RTX 4090, b12969, CUDA: Gemma 4 12B / 26B / 31B +0.31 / +1.25 / +1.28 GiB for 0.16 / 1.11 / 1.12 GiB files,
# Qwen4-35B-A3B +1.06 for 0.84, Ternary Bonsai 2 27B +0.81 for 0.59). The largest is counted.
_PROJECTOR_COMPUTE_BYTES = 224 * 1024 ** 2
# A drafter adds what its file puts on the card plus a compute buffer and a small cache: Qwen3.6-35B-A3B's MTP
# sidecar took 0.86 GB at 8K (728 MiB of weights, 104 MiB compute, 16 MiB cache; RTX 4090, b12969).
_DRAFT_EXTRA_BYTES = 160 * 1024 ** 2
_SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
# llama.cpp's own pattern for the tensors ``--n-cpu-moe`` / ``--cpu-moe`` keep in system memory.
_EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:up|down|gate|gate_up)_(?:ch)?exps\.")


@dataclass(frozen=True)
class GgufLayout:
    total_bytes: int
    gpu_bytes: int
    host_bytes: int
    vocab: int
    tied_output: bool
    # Routed expert bytes per block index (0 for a dense block); empty for a dense model.
    expert_bytes_by_layer: tuple[int, ...] = ()
    # The vision projector llama-server loads beside the model (``--mmproj``) with its compute buffer; 0 without one.
    projector_bytes: int = 0
    # The speculative drafter (an ``mtp-`` / ``dflash-`` sidecar) on the card when speculative decoding is on.
    draft_bytes: int = 0
    # A hybrid model's recurrent state (f32, one sequence, whatever the context): 63 MiB for Qwen3.6 / Qwen4-35B-A3B,
    # 48 for Nemotron 3.5 Lightning, 150 for Ternary Bonsai 2 27B (llama.cpp b12969).
    recurrent_bytes: int = 0
    # Built-in MTP layers (``nextn_predict_layers``), left out of ``gpu_bytes``: llama.cpp loads them only to draft
    # with them (``--spec-type draft-mtp``). Nemotron 3.5 Lightning 30B: 0.7 GiB, 16.86 GiB on the card without
    # drafting and 17.56 with it (b12969).
    mtp_bytes: int = 0

    @property
    def expert_bytes(self) -> int:
        return sum(self.expert_bytes_by_layer)

    def compute_buffer_bytes(self) -> int:
        """llama.cpp's GPU compute buffer, about the logits of one 512-token micro-batch."""
        return int(self.vocab * _UBATCH * _LOGIT_BYTES * _COMPUTE_MARGIN)


def _recurrent_state_bytes(path: Path, dims: dict[str, list[int]]) -> int:
    """llama.cpp's recurrent state for one sequence: per layer with an ``ssm_conv1d`` the state (inner size x state
    size) and the convolution's last ``kernel - 1`` inputs, all f32. 0 for a model without recurrent layers."""
    header = read_gguf_header(path)
    if header is None:
        return 0
    arch = header.metadata.get("general.architecture")
    inner = header.metadata.get(f"{arch}.ssm.inner_size")
    state = header.metadata.get(f"{arch}.ssm.state_size")
    if not isinstance(inner, int) or not isinstance(state, int):
        return 0
    total = 0
    for name, shape in dims.items():
        if name.endswith(".ssm_conv1d.weight") and len(shape) >= 2:
            total += (inner * state + (int(shape[0]) - 1) * int(shape[1])) * 4
    return total


def _first_mtp_block(path: Path) -> int | None:
    """Index of the first built-in MTP block (the last ``nextn_predict_layers`` of ``block_count``), or None."""
    header = read_gguf_header(path)
    if header is None:
        return None
    arch = header.metadata.get("general.architecture")
    blocks = header.metadata.get(f"{arch}.block_count")
    nextn = header.metadata.get(f"{arch}.nextn_predict_layers")
    if not isinstance(blocks, int) or not isinstance(nextn, int) or not 0 < nextn < blocks:
        return None
    return blocks - nextn


def _block_of(name: str) -> int:
    """The block index of a ``blk.N.`` tensor, -1 for any other."""
    if not name.startswith("blk."):
        return -1
    index = name[4:].split(".", 1)[0]
    return int(index) if index.isdigit() else -1


def _tensor_table(path: Path) -> tuple[dict[str, int], dict[str, list[int]]] | None:
    """``({name: bytes}, {name: dims})`` for one GGUF file, from the shared header cache."""
    header = read_gguf_header(path)
    if header is None:
        return None
    return (
        {name: size for name, _dims, size in header.tensors},
        {name: list(dims) for name, dims, _size in header.tensors},
    )


def _shards(path: Path) -> list[Path]:
    match = _SPLIT_RE.search(path.name)
    if not match:
        return [path]
    count = int(match.group(2))
    stem = path.name[: match.start()]
    shards = [path.with_name(f"{stem}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
    if all(s.is_file() for s in shards[:-1]) and not shards[-1].is_file():
        from backend_service.helpers.text_gguf import shared_table_for

        table = shared_table_for(path)
        if table is not None:
            return [*shards[:-1], table]
    return shards if all(s.is_file() for s in shards) else [path]


@lru_cache(maxsize=64)
def _layout_cached(path_str: str, _mtime: float) -> GgufLayout | None:
    sizes: dict[str, int] = {}
    dims: dict[str, list[int]] = {}
    for shard in _shards(Path(path_str)):
        table = _tensor_table(shard)
        if table is None:
            return None
        sizes.update(table[0])
        dims.update(table[1])
    if not sizes:
        return None
    total = sum(sizes.values())
    host = sum(sizes.get(name, 0) for name in _INPUT_TENSORS)
    tied = "output.weight" not in sizes
    first_mtp = _first_mtp_block(Path(path_str))
    mtp = sum(size for name, size in sizes.items() if first_mtp is not None and _block_of(name) >= first_mtp)
    gpu = total - host - mtp + (sizes.get("token_embd.weight", 0) if tied else 0)
    embd_dims = dims.get("token_embd.weight") or []
    vocab = int(embd_dims[1]) if len(embd_dims) >= 2 else 0
    experts: dict[int, int] = {}
    for name, size in sizes.items():
        match = _EXPERT_TENSOR_RE.match(name)
        if match and (first_mtp is None or int(match.group(1)) < first_mtp):
            block = int(match.group(1))
            experts[block] = experts.get(block, 0) + size
    by_layer = tuple(experts.get(i, 0) for i in range(max(experts) + 1)) if experts else ()
    return GgufLayout(
        total_bytes=total, gpu_bytes=gpu, host_bytes=host, vocab=vocab, tied_output=tied, expert_bytes_by_layer=by_layer,
        recurrent_bytes=_recurrent_state_bytes(Path(path_str), dims), mtp_bytes=mtp,
    )


def draft_gpu_bytes(sidecar: str | Path) -> int:
    """Bytes a speculative drafter sidecar holds on the card (its own embeddings stay in system RAM), 0 when the
    file cannot be read."""
    target = Path(sidecar).expanduser().absolute()
    try:
        layout = _layout_cached(str(target), target.stat().st_mtime) if target.is_file() else None
    except OSError:
        layout = None
    # A sidecar's own MTP block is the drafter, so it counts here (``mtp_bytes``).
    return layout.gpu_bytes + layout.mtp_bytes + _DRAFT_EXTRA_BYTES if layout is not None else 0


def spec_draft_bytes(gguf: str | Path, repo: str | None = None) -> int:
    """Card bytes of the drafter the loader adds with speculative decoding on, in the engine's order: the pinned
    drafter when it is on disk or a block drafter beside the GGUF, else the model's own MTP layers, else any other
    sidecar; 0 without any."""
    from backend_service.helpers.text_gguf import BLOCK_DRAFT_TYPES, resolve_pinned_drafter, resolve_spec_sidecar

    sidecar = resolve_pinned_drafter(repo, str(gguf)) or resolve_spec_sidecar(str(gguf))
    if sidecar is None or sidecar[0] not in BLOCK_DRAFT_TYPES:
        # A model with built-in MTP layers drafts with them, so they load (``mtp_bytes``).
        layout = gguf_layout(gguf)
        if layout is not None and layout.mtp_bytes:
            return layout.mtp_bytes + _DRAFT_EXTRA_BYTES
    return draft_gpu_bytes(sidecar[1]) if sidecar is not None else 0


def gguf_param_count(path: str | Path) -> int | None:
    """Parameters in a ``.gguf`` (all shards), the product of each tensor's dimensions from the header; None when
    the file cannot be read. Never raises."""
    target = Path(path).expanduser().absolute()
    try:
        if target.suffix.lower() != ".gguf" or not target.is_file():
            return None
        total = 0
        for shard in _shards(target):
            table = _tensor_table(shard)
            if table is None:
                return None
            for dims in table[1].values():
                count = 1
                for dim in dims:
                    count *= int(dim)
                total += count
        return total or None
    except (OSError, ValueError):
        return None


def gguf_layout(path: str | Path, *, vision: bool = False) -> GgufLayout | None:
    """The GPU / system-memory split of a ``.gguf`` file, or None when it cannot be read. Never raises.

    With ``vision`` (the launch setting that passes ``--mmproj``) the projector beside it (``text_gguf.mmproj_for``)
    is counted in ``projector_bytes``: without it Gemma 4 31B read 1.3 GB under what llama.cpp put on the card.
    Vision off loads no projector, so it costs nothing."""
    from dataclasses import replace

    from backend_service.helpers.text_gguf import mmproj_for

    target = Path(path).expanduser().absolute()
    try:
        if target.suffix.lower() != ".gguf" or not target.is_file():
            return None
        layout = _layout_cached(str(target), target.stat().st_mtime)
        if layout is None:
            return None
        projector = mmproj_for(str(target)) if vision else None
        if projector:
            layout = replace(layout, projector_bytes=Path(projector).stat().st_size + _PROJECTOR_COMPUTE_BYTES)
        return layout
    except OSError:
        return None
