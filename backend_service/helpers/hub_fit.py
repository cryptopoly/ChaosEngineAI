"""How each size of a Hugging Face repo fits this machine: the app's own chat fit rule, fed per quant.

A size that is on disk is judged from its tensor table, and a size that is a catalogue row is judged exactly as that
row is. For the rest the weights are the file size, less the embedding tables llama.cpp keeps in system memory when
they are known to be large (Qwen4's per-layer n-gram table), so a repo and its catalogue row do not disagree.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from backend_service.helpers.fit import variant_fit

_GB = 1e9


def _base_name(name: str) -> str:
    """``Qwen/Qwen4-35B-A3B``, ``ggml-org/Qwen4-35B-A3B-GGUF`` and ``Qwen_Qwen4-35B-A3B-GGUF`` name one model."""
    leaf = name.rsplit("/", 1)[-1].lower()
    leaf = re.sub(r"[-_.](gguf|mlx)([-_.].*)?$", "", leaf)
    leaf = re.sub(r"^[a-z0-9-]+?_(?=[a-z])", "", leaf)
    return re.sub(r"[^a-z0-9]+", "", leaf)


# A catalogue row's size is rounded to 0.1 GB, so "the same size" is within this share of the file's bytes.
_SAME_SIZE_SHARE = 0.01


def _measured_sibling(rows: list[dict[str, Any]], size_bytes: int) -> float | None:
    """The GPU memory measured for a catalogue row of the same repo whose file is the same size (B1446).

    Q4_K and Q4_K_M of one model are the same bytes with the same layout, so one run covers both; a size that
    differs is never judged by it.
    """
    if size_bytes <= 0:
        return None
    for row in rows:
        measured = row.get("measuredGpuGb")
        size_gb = row.get("sizeGb")
        if not isinstance(measured, (int, float)) or measured <= 0 or not isinstance(size_gb, (int, float)) or size_gb <= 0:
            continue
        if abs(size_bytes - size_gb * _GB) <= size_gb * _GB * _SAME_SIZE_SHARE:
            return float(measured)
    return None


def _catalog_variants() -> list[dict[str, Any]]:
    from backend_service.catalog.text_models import MODEL_FAMILIES

    return [variant for family in MODEL_FAMILIES for variant in family["variants"]]


def _snapshot(repo: str) -> Path | None:
    from backend_service.helpers.hf_cache_paths import _hf_repo_snapshot_dir

    try:
        found = _hf_repo_snapshot_dir(repo)
    except Exception:  # noqa: BLE001 - an unreadable cache is "not on disk"
        return None
    return Path(found) if found else None


def _mlx_loads(model_type: str) -> bool:
    """Whether the Mac engine knows this architecture: from mlx-lm, one of ours, or one it loads through mlx-vlm."""
    from backend_service import mlx_models
    from backend_service.helpers.module_files import module_spec

    if module_spec("mlx_lm") is None:  # not there to be asked: as the catalogue, which says a Mac runs its rows
        return True
    utils = module_spec("mlx_lm.utils")
    names = {}
    try:
        # mlx-lm loads some under the name of another ("mistral" as "llama"); the table is read, not imported.
        source = Path(str(utils.origin)).read_text(encoding="utf-8") if utils else ""
        found = re.search(r"^MODEL_REMAPPING = (\{.*?^\})", source, re.MULTILINE | re.DOTALL)
        names = ast.literal_eval(found.group(1)) if found else {}
    except (OSError, SyntaxError, ValueError):
        pass
    name = str(names.get(model_type, model_type))
    return bool(model_type) and (
        mlx_models._mlx_lm_ships(name)
        or model_type in mlx_models._VENDORED
        or (model_type in mlx_models._VLM_ONLY_MODEL_TYPES and mlx_models._mlx_vlm_ships(model_type))
    )


class _Model:
    """What is known about the model a repo holds, shared by all its sizes."""

    def __init__(self, repo: str, info: dict[str, Any] | None):
        info = info or {}
        self.repo = repo
        self.base = _base_name(str(info.get("baseModel") or repo))
        catalog = _catalog_variants()
        self.rows = [row for row in catalog if str(row.get("repo") or "") == repo]
        kin = self.rows or [row for row in catalog if _base_name(str(row.get("repo") or "")) == self.base]
        known = kin[0] if kin else {}
        self.params_b = known.get("paramsB") or info.get("paramsB")
        self.active_params_b = known.get("activeParamsB")
        self.max_context = known.get("maxContext") or info.get("contextLength")
        self.host_gb = max((float(row.get("hostEmbeddingGb") or 0) for row in kin), default=0.0)
        self.kin_repos = [str(row.get("repo") or "") for row in kin]
        self.model_type = str(info.get("modelType") or "")
        self.quant_method = info.get("quantMethod")

    def transformers_engine(self, hardware: Any, files: list[str]) -> str:
        """The engine for a repo in Transformers format. A Mac loads one through mlx-lm when that knows the model, reads
        the weight files (``model*.safetensors``, no ``.bin``) and they are not packed for NVIDIA (FP8, AWQ) (MS-07)."""
        readable = any(re.fullmatch(r"model[^/]*\.safetensors", name) for name in files)
        packed = bool(self.quant_method) or "hf_quant_config.json" in files
        return "mlx" if hardware.kind == "apple" and readable and not packed and _mlx_loads(self.model_type) else "vllm"

    def variant(
        self, file_format: str, label: str, size_bytes: int, file: str | None, engine: str | None = None,
    ) -> dict[str, Any]:
        row = {
            "id": f"{self.repo}:{file or label}",
            "repo": self.repo,
            "name": self.repo.split("/", 1)[-1],
            "format": file_format,
            # The engine that would run it, which is what says whether this machine can.
            "backend": engine or {"GGUF": "llama.cpp", "MLX": "mlx"}.get(file_format),
            "quantization": label,
            "sizeGb": size_bytes / _GB,
            "paramsB": self.params_b,
            "activeParamsB": self.active_params_b,
            "maxContext": self.max_context,
        }
        if file:
            row["ggufFile"] = file
        return row

    def host_bytes(self) -> int:
        """The system-memory tensors of a downloaded size of the same model, else the catalogue's figure."""
        from backend_service.helpers.chat_memory import local_variant_layout

        for repo in dict.fromkeys([self.repo, *self.kin_repos]):
            layout = local_variant_layout(repo, None)
            if layout is not None:
                return layout.host_bytes
        return int(self.host_gb * _GB)


def quant_fits(
    repo: str, quants: list[dict[str, Any]], info: dict[str, Any] | None, hardware: Any,
) -> list[dict[str, Any]]:
    """``fit`` per quant, in order (the same dict a catalogue row carries)."""
    from backend_service.helpers.chat_memory import local_variant_layout
    from backend_service.helpers.fit import local_kv_architecture

    model = _Model(repo, info)
    discrete = hardware.kind == "cuda" and not hardware.unified
    try:
        arch = local_kv_architecture(repo)
    except Exception:  # noqa: BLE001
        arch = None
    host = model.host_bytes() if discrete else 0
    snapshot = _snapshot(repo)
    fits: list[dict[str, Any]] = []
    for quant in quants:
        row = next((item for item in model.rows if item.get("ggufFile") == quant["file"]), None)
        layout = None
        if discrete and snapshot is not None and (snapshot / quant["file"]).is_file():
            layout = local_variant_layout(repo, quant["file"])
        if row is not None:
            fit = variant_fit(
                row, "chat", hardware, arch=arch, layout=layout,
                explicit_memory_gb=row.get("estimatedMemoryGb"),
            )
        else:
            # A table kept in system memory is never more than about half of a file, unless it is a file of its own.
            table = quant["table"]["bytes"] if discrete and quant.get("table") else 0
            kept = table or min(host, quant["bytes"] // 2)
            on_card = quant["bytes"] - kept if layout is None else quant["bytes"]
            variant = model.variant("GGUF", quant["label"], on_card, quant["file"])
            measured = _measured_sibling(model.rows, quant["bytes"])
            if measured is not None:
                variant["measuredGpuGb"] = measured
            fit = variant_fit(variant, "chat", hardware, arch=arch, layout=layout)
        fits.append(fit)
    return fits


def whole_repo_fit(
    repo: str, file_format: str, size_bytes: int, info: dict[str, Any] | None, hardware: Any, files: list[str],
) -> dict[str, Any]:
    """Fit of a repo that is downloaded as a whole (MLX, safetensors); ``files`` are the names in it."""
    from backend_service.helpers.fit import local_kv_architecture

    model = _Model(repo, info)
    row = next((item for item in model.rows if item.get("format") != "GGUF"), None)
    if row is not None:
        # As the catalogue: a repo may hold its weights twice, and only one copy is loaded (Mistral Nemo).
        if row.get("format") == "Transformers" and hardware.kind != "apple":
            row = {**row, "backend": "vllm"}  # the row names the engine of a Mac; elsewhere vLLM loads these files
        return variant_fit(
            row, "chat", hardware, arch=local_kv_architecture(repo), explicit_memory_gb=row.get("estimatedMemoryGb"),
        )
    label = "4-bit" if re.search(r"4.?bit", repo, re.IGNORECASE) else "8-bit" if re.search(r"8.?bit", repo, re.IGNORECASE) else ""
    engine = model.transformers_engine(hardware, files) if file_format == "Transformers" else None
    return variant_fit(model.variant(file_format, label, size_bytes, None, engine), "chat", hardware)


def best_quant(quants: list[dict[str, Any]], fits: list[dict[str, Any]]) -> str | None:
    """The size to offer first: the largest that fits the card whole (comfortably or tightly), else the smallest
    that runs with experts in system memory, else the smallest."""
    pairs = [(quant, fit) for quant, fit in zip(quants, fits) if quant["complete"]]
    whole = [quant for quant, fit in pairs if fit.get("status") in ("fits", "tight") and not fit.get("offload")]
    if whole:
        return max(whole, key=lambda quant: quant["bytes"])["file"]
    offloaded = [quant for quant, fit in pairs if fit.get("offload")]
    chosen = offloaded or [quant for quant, _fit in pairs]
    return min(chosen, key=lambda quant: quant["bytes"])["file"] if chosen else None
