#!/usr/bin/env bash
# Build the ``sd`` binary from leejet/stable-diffusion.cpp (FU-008).
#
# Cross-platform diffusion runtime: SD 1.x/2.x/XL, FLUX.1/2, Wan 2.1 / 2.2
# video, Qwen Image, Z-Image. Wired into ChaosEngineAI as a subprocess
# engine via ``backend_service/sdcpp_video_runtime.py``. Mirrors the
# llama-server-turbo build script pattern so the desktop installer can
# trigger it the same way.
#
# Usage:
#   ./scripts/build-sdcpp.sh
#
# Environment variables:
#   SDCPP_DIR            Source checkout dir  (default: /tmp/stable-diffusion.cpp)
#   CHAOSENGINE_BIN_DIR  Install destination  (default: ~/.chaosengine/bin)
#   SDCPP_REF            Commit to build      (default: the pinned SDCPP_REF below)
#   SDCPP_JOBS           Parallel build jobs  (default: $(nproc) or sysctl)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib/cuda-toolkit.sh
source "$SCRIPT_DIR/lib/cuda-toolkit.sh"
SDCPP_REPO="https://github.com/leejet/stable-diffusion.cpp.git"
# Pinned commit (no longer floating ``master``). 400a530 (build 1352, 2026-12-30) moved from f5917dd: Kandinsky ImageSR
# levels, --dry-run and --segmented-compute (which replaces --disable-segmented-compute, a flag the app never passed);
# Qwen-Image 2.1 on an NVIDIA card within 0.52/255 of the old build on average.
# f5917dd (build 1278, 2026-12-20) moved from 999f489: 35 commits,
# Pika H3 Flex LoRA templates and an FP16 overflow guard in H3, no flag added or removed; Qwen-Image 2.1 on the Mac
# within 0.09/255 of the old build at the same speed. 999f489 (2026-12-14) moved from 4e1f8e1 (2026-12-09): Ideogram 4.6
# and a smaller-tile retry when the VAE runs out of memory. Since 3b12781 the CLI runs through upstream's Diffusion Graph Language
# (DGL) and the image builder passes --disable-image-metadata so PNGs carry no DGL script with local model
# paths. Moving the pin means rerunning the sd.cpp
# tests plus one real Qwen-Image 2.1 sd.cpp image on the old and the new build; bump it with
# scripts/update-sdcpp.sh and the sd.cpp row in scripts/check-upstreams.py.
SDCPP_REF="${SDCPP_REF:-400a53052b71177602590abfb33f8a39829d7d0a}"
SDCPP_DIR="${SDCPP_DIR:-/tmp/stable-diffusion.cpp}"
INSTALL_DIR="${CHAOSENGINE_BIN_DIR:-$HOME/.chaosengine/bin}"

# Detect parallel jobs (matches build-llama-turbo.sh)
if command -v nproc &>/dev/null; then
  JOBS="${SDCPP_JOBS:-$(nproc)}"
elif command -v sysctl &>/dev/null; then
  JOBS="${SDCPP_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
else
  JOBS="${SDCPP_JOBS:-4}"
fi

echo "==> stable-diffusion.cpp builder"
echo "    repo:     $SDCPP_REPO"
echo "    commit:   $SDCPP_REF"
echo "    source:   $SDCPP_DIR"
echo "    install:  $INSTALL_DIR"
echo "    jobs:     $JOBS"
echo

# Clone or update the source checkout — sd.cpp uses git submodules for
# ggml, so always pass --recurse-submodules / --recursive.
#
# Belt-and-braces check: a bare ``.git/`` directory can survive when /tmp
# is partially cleaned (macOS only wipes regular files older than 3 days
# under /tmp/com.apple.launchd.*, not subdirs). The ``rev-parse`` probe
# rejects the empty stub so we re-clone instead of failing on git fetch.
if [[ -d "$SDCPP_DIR/.git" ]] && git -C "$SDCPP_DIR" rev-parse --git-dir > /dev/null 2>&1; then
  echo "==> updating existing checkout"
  cd "$SDCPP_DIR"
  git fetch --all --prune
  git checkout --detach "$SDCPP_REF"
  git submodule update --init --recursive
else
  if [[ -e "$SDCPP_DIR" ]]; then
    echo "==> stale checkout at $SDCPP_DIR — removing before clone"
    rm -rf "$SDCPP_DIR"
  fi
  echo "==> cloning $SDCPP_REPO (commit: $SDCPP_REF)"
  git clone "$SDCPP_REPO" "$SDCPP_DIR"
  cd "$SDCPP_DIR"
  git checkout --detach "$SDCPP_REF"
  git submodule update --init --recursive
fi

# Platform-specific CMake flags
# -DBUILD_SHARED_LIBS=OFF — match build-llama-turbo.sh: produce a
# self-contained binary so dyld doesn't need rpath-resolved .dylibs.
# -DSD_OPENSSL=OFF — the app never asks sd to download (--autodl), and a
# Homebrew OpenSSL would otherwise be linked in as a dylib users lack.
CMAKE_FLAGS=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DSD_OPENSSL=OFF)
case "$(uname -s)" in
  Darwin)
    CMAKE_FLAGS+=(-DSD_METAL=ON)
    ;;
  Linux)
    chaosengine_pick_cuda
    if [[ "$CHAOSENGINE_CUDA" == "1" ]]; then
      CMAKE_FLAGS+=(-DSD_CUDA=ON)
    fi
    ;;
esac

echo "==> cmake configure"
cmake -B build "${CMAKE_FLAGS[@]}"

echo "==> building sd-cli binary"
# Upstream renamed the CLI target ``sd`` → ``sd-cli`` around master-590
# (2026-04). Build the new target; install with the legacy ``sd`` name
# so the runtime resolver in ``sdcpp_video_runtime.py`` and
# ``scripts/stage-runtime.mjs`` keep working without a path rename.
cmake --build build --config Release -j "$JOBS" --target sd-cli

echo "==> installing to $INSTALL_DIR"
mkdir -p "$INSTALL_DIR"
cp build/bin/sd-cli "$INSTALL_DIR/sd"
chmod +x "$INSTALL_DIR/sd"

# Version tracking — mirrors build-llama-turbo.sh shape so the same
# update detection logic applies.
VERSION_FILE="$INSTALL_DIR/sd.version"
{
  git rev-parse HEAD
  echo "pinned"
  date -u +"%Y-%m-%dT%H:%M:%SZ"
} > "$VERSION_FILE"
echo "==> version tracked in $VERSION_FILE"

echo
echo "==> build complete"
echo "sd installed to $INSTALL_DIR/sd"
echo "ChaosEngineAI will auto-detect it on next video generate request."
echo "Restart the app if it is currently running."
