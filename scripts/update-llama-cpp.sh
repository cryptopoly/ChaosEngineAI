#!/usr/bin/env bash
# Update the local llama.cpp checkout to the latest commit and rebuild
# llama-server. Required whenever llama.cpp adds support for a new
# model architecture your current build doesn't recognise (e.g. gemma4).
#
# Usage:  ./scripts/update-llama-cpp.sh
#
# Override the source dir with LLAMA_CPP_DIR if your checkout lives
# somewhere other than ../llama.cpp.
#
# Builds a pinned release tag (LLAMA_CPP_REF) rather than whatever the
# branch HEAD happens to be, so two installs ship the same binary (the
# FU-065 drift lesson). b12649 carries DFlash + DFlash 2
# (--spec-type draft-dflash), EAGLE-3, DSpark, the draft-free ngram-mod
# mode, drafter sidecar discovery and the Metal-4 M5 prefill path, plus the kolibri1 (2026-10-17), flint (2026-10-21) and lfm3 (2026-10-27) architectures, then LFM3 audio / omni and video input (2026-10-28), graniteswitch and gemma4 (Nemotron 3.5 Bolt).
# LLAMA_CPP_REF=master tracks upstream HEAD instead.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib/cuda-toolkit.sh
source "$SCRIPT_DIR/lib/cuda-toolkit.sh"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LLAMA_DIR="${LLAMA_CPP_DIR:-$(cd "$REPO_ROOT/.." && pwd)/llama.cpp}"

if [[ ! -d "$LLAMA_DIR/.git" ]] || ! git -C "$LLAMA_DIR" rev-parse --git-dir > /dev/null 2>&1; then
  echo "error: $LLAMA_DIR is not a usable git checkout of llama.cpp" >&2
  echo "Set LLAMA_CPP_DIR to the correct path and re-run." >&2
  exit 1
fi

echo "Updating llama.cpp at $LLAMA_DIR"
cd "$LLAMA_DIR"

echo "==> git fetch"
git fetch --all --tags --prune

LLAMA_CPP_REF="${LLAMA_CPP_REF:-b13099}"

# Warn loudly if there are uncommitted changes — then refuse unless FORCE=1.
if [[ -n "$(git status --porcelain)" ]]; then
  if [[ "${FORCE:-0}" != "1" ]]; then
    echo "error: uncommitted changes in $LLAMA_DIR. Commit/stash them or re-run with FORCE=1." >&2
    git status --short >&2
    exit 1
  fi
  echo "warning: uncommitted changes detected but FORCE=1, proceeding."
fi

if [[ "$LLAMA_CPP_REF" == "master" ]]; then
  echo "==> checking out origin/master (unpinned)"
  git checkout --detach origin/master
else
  if ! git rev-parse --verify "refs/tags/$LLAMA_CPP_REF" >/dev/null 2>&1; then
    echo "error: tag $LLAMA_CPP_REF not found after fetch." >&2
    exit 1
  fi
  echo "==> checking out pinned tag $LLAMA_CPP_REF"
  git checkout --detach "refs/tags/$LLAMA_CPP_REF"
fi

CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release)
if [[ "$(uname -s)" == "Darwin" ]]; then
  echo "==> configure (Metal ON)"
  CMAKE_ARGS+=(-DGGML_METAL=ON)
else
  chaosengine_pick_cuda
  if [[ "$CHAOSENGINE_CUDA" == "1" ]]; then
    echo "==> configure (CUDA ON)"
    CMAKE_ARGS+=(-DGGML_CUDA=ON)
  else
    echo "==> configure (CPU only)"
  fi
fi
cmake -B build "${CMAKE_ARGS[@]}"

echo "==> build llama-server + llama-cli"
cmake --build build --config Release -j --target llama-server llama-cli

echo
echo "==> build complete"
"$LLAMA_DIR/build/bin/llama-server" --version 2>&1 | head -5

echo
echo "Restart ChaosEngineAI (Ctrl-C and re-run npm run tauri:dev) to pick"
echo "up the new llama-server binary."
