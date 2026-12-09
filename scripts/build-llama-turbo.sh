#!/usr/bin/env bash
# Build llama-server-turbo from the johndpope/llama-cpp-turboquant fork.
#
# This fork extends standard llama-server with additional KV cache
# quantisation types (iso3/4, planar3/4, turbo2/3/4) required by the
# RotorQuant and TurboQuant cache strategies, while remaining fully
# compatible with all standard cache types.
#
# The binary is installed as ``llama-server-turbo`` (alongside the
# standard ``llama-server``) into ~/.chaosengine/bin/ so that
# ChaosEngineAI can discover and use it automatically at runtime.
#
# Usage:
#   ./scripts/build-llama-turbo.sh
#
# Environment variables:
#   LLAMA_TURBO_DIR      Source checkout dir  (default: /tmp/llama-cpp-turboquant)
#   CHAOSENGINE_BIN_DIR  Install destination  (default: ~/.chaosengine/bin)
#   LLAMA_TURBO_BRANCH   Git branch to build  (default: planarquant-kv-cache)
#   LLAMA_TURBO_JOBS     Parallel build jobs  (default: $(nproc) or sysctl)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=lib/cuda-toolkit.sh
source "$SCRIPT_DIR/lib/cuda-toolkit.sh"
TURBO_REPO="https://github.com/TheTom/llama-cpp-turboquant.git"
TURBO_BRANCH="${LLAMA_TURBO_BRANCH:-feature/turboquant-kv-cache}"
TURBO_DIR="${LLAMA_TURBO_DIR:-/tmp/llama-cpp-turboquant}"
INSTALL_DIR="${CHAOSENGINE_BIN_DIR:-$HOME/.chaosengine/bin}"

# Detect parallel jobs
if command -v nproc &>/dev/null; then
  JOBS="${LLAMA_TURBO_JOBS:-$(nproc)}"
elif command -v sysctl &>/dev/null; then
  JOBS="${LLAMA_TURBO_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
else
  JOBS="${LLAMA_TURBO_JOBS:-4}"
fi

echo "==> llama-server-turbo builder"
echo "    repo:     $TURBO_REPO"
echo "    branch:   $TURBO_BRANCH"
echo "    source:   $TURBO_DIR"
echo "    install:  $INSTALL_DIR"
echo "    jobs:     $JOBS"
echo

chaosengine_require_build_tools git cmake c++

# Decide CUDA before the long clone, so the first lines say what will be built.
CHAOSENGINE_CUDA=0
if [[ "$(uname -s)" == "Linux" ]]; then
  chaosengine_pick_cuda
fi

# Clone or update the source checkout. Bare ``.git/`` stubs can survive
# partial /tmp cleanups; ``rev-parse --git-dir`` rejects them so we
# re-clone instead of hitting ``fatal: not a git repository`` on fetch.
if [[ -d "$TURBO_DIR/.git" ]] && git -C "$TURBO_DIR" rev-parse --git-dir > /dev/null 2>&1; then
  echo "==> updating existing checkout"
  cd "$TURBO_DIR"
  git fetch --all --prune
  git checkout "$TURBO_BRANCH"
  git reset --hard "origin/$TURBO_BRANCH"
else
  if [[ -e "$TURBO_DIR" ]]; then
    echo "==> stale checkout at $TURBO_DIR — removing before clone"
    rm -rf "$TURBO_DIR"
  fi
  echo "==> cloning $TURBO_REPO (branch: $TURBO_BRANCH)"
  git clone --branch "$TURBO_BRANCH" "$TURBO_REPO" "$TURBO_DIR"
  cd "$TURBO_DIR"
fi

# Platform-specific CMake flags
# -DBUILD_SHARED_LIBS=OFF produces a self-contained static binary that
# doesn't depend on .dylib/.so files at a build-time rpath. Without this
# the installed binary crashes on dyld load because the shared libraries
# are left behind in the build directory.
CMAKE_FLAGS=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF)
case "$(uname -s)" in
  Darwin)
    CMAKE_FLAGS+=(-DGGML_METAL=ON)
    ;;
  Linux)
    if [[ "$CHAOSENGINE_CUDA" == "1" ]]; then
      CMAKE_FLAGS+=(-DGGML_CUDA=ON)
      # Built on this machine for this machine: only its own GPU's architecture (every architecture took far
      # longer to compile). LLAMA_TURBO_CUDA_ARCHS overrides it, e.g. "89;120".
      if [[ -n "${LLAMA_TURBO_CUDA_ARCHS:-}" ]]; then
        CMAKE_FLAGS+=("-DCMAKE_CUDA_ARCHITECTURES=$LLAMA_TURBO_CUDA_ARCHS")
      elif chaosengine_has_nvidia_gpu; then
        CMAKE_FLAGS+=(-DCMAKE_CUDA_ARCHITECTURES=native)
      fi
    fi
    ;;
esac

echo "==> cmake configure (${CMAKE_FLAGS[*]})"
# A build folder configured the other way keeps its GGML_CUDA in the cache (an earlier build without CUDA left
# OFF there): start that one again.
WANT_CUDA=OFF
[[ "$CHAOSENGINE_CUDA" == "1" ]] && WANT_CUDA=ON
if [[ -f build/CMakeCache.txt ]] && ! grep -q "^GGML_CUDA:BOOL=$WANT_CUDA\$" build/CMakeCache.txt \
    && { [[ "$WANT_CUDA" == "ON" ]] || grep -q "^GGML_CUDA:BOOL=ON\$" build/CMakeCache.txt; }; then
  echo "==> the previous build folder was configured with a different CUDA setting; starting it again"
  rm -rf build
fi
cmake -B build "${CMAKE_FLAGS[@]}"

if [[ "$CHAOSENGINE_CUDA" == "1" ]]; then
  echo "==> building llama-server + llama-cli with CUDA (10 to 30 minutes; the lines below show progress)"
else
  echo "==> building llama-server + llama-cli"
fi
cmake --build build --config Release -j "$JOBS" --target llama-server llama-cli

# Install into the ChaosEngineAI-managed bin directory
echo "==> installing to $INSTALL_DIR"
mkdir -p "$INSTALL_DIR"
cp build/bin/llama-server "$INSTALL_DIR/llama-server-turbo"
cp build/bin/llama-cli "$INSTALL_DIR/llama-cli-turbo"
chmod +x "$INSTALL_DIR/llama-server-turbo" "$INSTALL_DIR/llama-cli-turbo"

# Write version tracking file so ChaosEngineAI can detect updates.
# Line 1: commit hash of the built revision
# Line 2: branch name used for the build
VERSION_FILE="$INSTALL_DIR/llama-server-turbo.version"
{
  git rev-parse HEAD
  echo "$TURBO_BRANCH"
  date -u +"%Y-%m-%dT%H:%M:%SZ"
} > "$VERSION_FILE"
echo "==> version tracked in $VERSION_FILE"

echo
echo "==> build complete"
echo "llama-server-turbo installed to $INSTALL_DIR/llama-server-turbo"
echo "ChaosEngineAI will auto-detect it on next model load."
echo "Restart the app if it is currently running."
