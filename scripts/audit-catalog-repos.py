#!/usr/bin/env python3
"""Check that every Hugging Face repo and file the model catalogs point at exists.

A dead pin (a repo that was renamed or never existed, a quant file name the repo
does not have, a revision that was deleted) only shows up when someone presses
Download. This walks the text, image, video, music and speech catalogs, asks the
Hub for each repo's file list (at the pinned revision when the row pins one), and
reports

  * repos (or pinned revisions) that cannot be reached, and
  * pinned files (GGUF quants, LoRAs, distill weights, sd.cpp companion files,
    speech-model companion files) that are not in their repo, and
  * video upscale weights (GitHub release assets) that have no SHA-256 pin.

No token is ever sent (``token=False``): every repo here must be readable
without a login, and the owner's token must never be read by this script.

Usage (needs network; only metadata is fetched, no weights):

    .venv/bin/python scripts/audit-catalog-repos.py

Exits 1 when anything is dead, so it can gate a release by hand. It always
imports the catalogs from this checkout, never from a copy installed in the
environment.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]


class Ref(NamedTuple):
    catalog: str
    variant: str
    repo: str
    filename: str | None
    role: str
    revision: str | None = None

    @property
    def target(self) -> tuple[str, str | None]:
        return self.repo, self.revision


def collect_refs(catalogs: dict[str, list[dict[str, Any]]]) -> list[Ref]:
    """Every (repo, file) a catalog variant depends on."""
    refs: list[Ref] = []

    def add(catalog: str, variant: str, repo: Any, filename: Any, role: str) -> None:
        if repo:
            refs.append(Ref(catalog, variant, str(repo), str(filename) if filename else None, role))

    for catalog, families in catalogs.items():
        for family in families:
            for variant in family.get("variants", []):
                vid = str(variant.get("id"))
                if catalog == "text":
                    # Text rows pin a GGUF file inside their own repo.
                    add(catalog, vid, variant.get("repo"), variant.get("ggufFile"), "repo")
                    continue
                add(catalog, vid, variant.get("repo"), None, "repo")
                add(catalog, vid, variant.get("ggufRepo"), variant.get("ggufFile"), "gguf")
                add(catalog, vid, variant.get("loraRepo"), variant.get("loraFile"), "lora")
                add(catalog, vid, variant.get("nunchakuRepo"), variant.get("nunchakuFile"), "nunchaku")
                add(catalog, vid, variant.get("textEncoderRepo"), None, "textEncoder")
                distill = variant.get("distillTransformerRepo")
                add(catalog, vid, distill, variant.get("distillTransformerHighNoiseFile"), "distill-high")
                add(catalog, vid, distill, variant.get("distillTransformerLowNoiseFile"), "distill-low")
                for flag, source in (variant.get("sdcppAux") or {}).items():
                    add(catalog, vid, source.get("repo"), source.get("file"), f"sdcppAux {flag}")
                # Rows that name every sd.cpp input (MiniMax H3, D-76), hidden or not.
                for flag, source in (variant.get("sdcppFiles") or {}).items():
                    add(catalog, vid, source.get("repo"), source.get("file"), f"sdcppFiles {flag}")
    return refs


def collect_pinned_refs(catalog: str, rows: list[dict[str, Any]]) -> list[Ref]:
    """Rows that pin a full revision (music variants, speech models) and their companion repos' files."""
    refs: list[Ref] = []
    for row in rows:
        vid = str(row.get("key") or row.get("id"))
        if row.get("repo"):
            refs.append(Ref(catalog, vid, str(row["repo"]), None, "repo", row.get("revision")))
        for companion in row.get("companions", []):
            for name in companion["files"]:
                refs.append(Ref(catalog, vid, companion["repo"], name, f"companion {companion.get('role', '')}".strip(),
                                companion["revision"]))
    return refs


def find_problems(
    refs: list[Ref], listings: dict[Any, set[str] | None]
) -> tuple[dict[str, list[Ref]], list[Ref]]:
    """Split ``refs`` into unreachable repos (with who points at them) and missing files.

    ``listings`` maps ``(repo, revision)`` (or a bare repo id for unpinned refs) to its file names, or None when
    it could not be fetched.
    """
    dead: dict[str, list[Ref]] = {}
    missing: list[Ref] = []
    for ref in refs:
        files = listings.get(ref.target, listings.get(ref.repo)) if ref.revision is None else listings.get(ref.target)
        if files is None:
            label = f"{ref.repo}@{ref.revision[:8]}" if ref.revision else ref.repo
            dead.setdefault(label, []).append(ref)
        elif ref.filename and ref.filename not in files:
            missing.append(ref)
    return dead, missing


def find_unpinned_files(rows: list[dict[str, Any]]) -> list[str]:
    """Rows that download a file from outside the Hub (a GitHub release asset) without a SHA-256 pin. Offline."""
    return [f"{row.get('id')}: {row.get('url')}" for row in rows if row.get("url") and not row.get("sha256")]


_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


def call_with_retry(call, *, attempts: int = 4, sleep=time.sleep):
    """Run ``call``, retrying a rate limit or a server error: a second run soon after the first read 98 live repos
    as dead because every 429 counted as a missing repo."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status not in _RETRY_STATUSES or attempt == attempts - 1:
                raise
            sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def fetch_listings(targets: list[tuple[str, str | None]]) -> dict[tuple[str, str | None], set[str] | None]:
    from huggingface_hub import HfApi

    api = HfApi()

    def fetch(target: tuple[str, str | None]) -> tuple[tuple[str, str | None], set[str] | None]:
        repo, revision = target
        try:
            info = call_with_retry(lambda: api.model_info(repo, revision=revision, token=False))
            return target, {sibling.rfilename for sibling in info.siblings}
        except Exception:  # noqa: BLE001 — a missing, private or renamed repo all count as dead
            return target, None

    with ThreadPoolExecutor(8) as pool:
        return dict(pool.map(fetch, targets))


def main() -> int:
    sys.path.insert(0, str(REPO_ROOT))
    from backend_service.catalog.image_models import IMAGE_MODEL_FAMILIES
    from backend_service.catalog.image_upscale_models import upscale_variants
    from backend_service.catalog.music_models import MUSIC_MODEL_FAMILIES
    from backend_service.catalog.text_models import MODEL_FAMILIES
    from backend_service.catalog.video_models import VIDEO_MODEL_FAMILIES
    from backend_service.catalog.video_upscale_models import VIDEO_UPSCALE_MODELS, VIDEO_UPSCALE_QUALITY_MODELS
    from backend_service.catalog.voice_models import VOICE_MODELS

    refs = collect_refs({"text": MODEL_FAMILIES, "image": IMAGE_MODEL_FAMILIES, "video": VIDEO_MODEL_FAMILIES})
    refs += collect_pinned_refs("music", [v for family in MUSIC_MODEL_FAMILIES for v in family["variants"]])
    refs += collect_pinned_refs("voice", VOICE_MODELS)
    refs += [Ref("image-upscale", row["id"], row["repo"], name, "weights") for row in upscale_variants()
             for name in row["downloadFiles"]]
    # The upscaler's quality tier pins its weights by revision; each file must exist there (the SHA-256 is the installer's).
    refs += [Ref("upscale-quality", row["id"], row["repo"], entry["path"], "weights", row["revision"])
             for row in VIDEO_UPSCALE_QUALITY_MODELS for entry in row["files"]]
    # SeedVR2 (a Mac row of the fast list) is pinned by revision too: both of its files must exist there.
    refs += [Ref("upscale-seedvr2", row["id"], row["repo"], Path(entry["url"]).name, "weights", row["revision"])
             for row in VIDEO_UPSCALE_MODELS if row.get("revision") for entry in [row, *row.get("extraFiles", [])]]
    targets = sorted({ref.target for ref in refs}, key=lambda t: (t[0], t[1] or ""))
    print(f"Checking {len(targets)} repos ({len(refs)} references) against the Hub ...")
    dead, missing = find_problems(refs, fetch_listings(targets))

    for repo, users in sorted(dead.items()):
        print(f"DEAD REPO  {repo}")
        for ref in users:
            print(f"    <- [{ref.catalog}] {ref.variant} ({ref.role})")
    for ref in missing:
        print(f"MISSING FILE  [{ref.catalog}] {ref.variant}: {ref.repo} / {ref.filename} ({ref.role})")
    unpinned = find_unpinned_files(VIDEO_UPSCALE_MODELS)
    for line in unpinned:
        print(f"UNPINNED FILE  [video-upscale] {line} (no sha256)")
    if not dead and not missing and not unpinned:
        print("All catalog repos and pinned files exist.")
        return 0
    print(f"{len(dead)} dead repos, {len(missing)} missing files, {len(unpinned)} unpinned files.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
