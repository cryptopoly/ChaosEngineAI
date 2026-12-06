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

    @property
    def expert_bytes(self) -> int:
        return sum(self.expert_bytes_by_layer)

    def compute_buffer_bytes(self) -> int:
        """llama.cpp's GPU compute buffer, about the logits of one 512-token micro-batch."""
        return int(self.vocab * _UBATCH * _LOGIT_BYTES * _COMPUTE_MARGIN)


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
    gpu = total - host + (sizes.get("token_embd.weight", 0) if tied else 0)
    embd_dims = dims.get("token_embd.weight") or []
    vocab = int(embd_dims[1]) if len(embd_dims) >= 2 else 0
    experts: dict[int, int] = {}
    for name, size in sizes.items():
        match = _EXPERT_TENSOR_RE.match(name)
        if match:
            block = int(match.group(1))
            experts[block] = experts.get(block, 0) + size
    by_layer = tuple(experts.get(i, 0) for i in range(max(experts) + 1)) if experts else ()
    return GgufLayout(
        total_bytes=total, gpu_bytes=gpu, host_bytes=host, vocab=vocab, tied_output=tied, expert_bytes_by_layer=by_layer,
    )


def gguf_layout(path: str | Path) -> GgufLayout | None:
    """The GPU / system-memory split of a ``.gguf`` file, or None when it cannot be read. Never raises."""
    target = Path(path).expanduser().absolute()
    try:
        if target.suffix.lower() != ".gguf" or not target.is_file():
            return None
        return _layout_cached(str(target), target.stat().st_mtime)
    except OSError:
        return None
