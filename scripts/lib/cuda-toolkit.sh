# Shared by the Linux build scripts (build-llama-turbo.sh, build-sdcpp.sh, update-sdcpp.sh, update-llama-cpp.sh).
# Source it; it defines functions only.
#
# A desktop-launched app does not have /usr/local/cuda-*/bin on PATH (that comes from a shell profile), so
# ``command -v nvcc`` alone made the app's builds CPU-only on an NVIDIA machine without saying so.

# Find nvcc: PATH, then $CUDA_HOME, $CUDA_PATH, /usr/local/cuda, /usr/local/cuda-* (newest first), /opt/cuda.
# On success prints its path, puts its folder on PATH (cmake's CUDA detection runs nvcc by name) and exports
# CUDACXX; returns 1 when there is none.
chaosengine_find_nvcc() {
  local candidate dir
  local -a dirs=()
  if candidate="$(command -v nvcc 2>/dev/null)" && [[ -n "$candidate" ]]; then
    export CUDACXX="${CUDACXX:-$candidate}"
    echo "$candidate"
    return 0
  fi
  [[ -n "${CUDA_HOME:-}" ]] && dirs+=("$CUDA_HOME/bin")
  [[ -n "${CUDA_PATH:-}" ]] && dirs+=("$CUDA_PATH/bin")
  dirs+=("/usr/local/cuda/bin")
  # /usr/local/cuda-13.5 before /usr/local/cuda-12.4 (version sort, newest first)
  while IFS= read -r dir; do
    [[ -n "$dir" ]] && dirs+=("$dir/bin")
  done < <(ls -d /usr/local/cuda-* 2>/dev/null | sort -rV)
  dirs+=("/opt/cuda/bin")
  for dir in "${dirs[@]}"; do
    if [[ -x "$dir/nvcc" ]]; then
      export PATH="$dir:$PATH"
      export CUDACXX="$dir/nvcc"
      echo "$dir/nvcc"
      return 0
    fi
  done
  return 1
}

# The CUDA release of an nvcc ("13.5"), or empty.
chaosengine_nvcc_version() {
  "$1" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1
}

# Whether this machine has an NVIDIA GPU the driver sees.
chaosengine_has_nvidia_gpu() {
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1
}

# Fail early, with one install line, when a build tool is missing (git, cmake, a C++ compiler).
chaosengine_require_build_tools() {
  local missing=() tool
  for tool in "$@"; do
    if [[ "$tool" == "c++" ]]; then
      command -v c++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1 || command -v clang++ >/dev/null 2>&1 \
        || missing+=("a C++ compiler")
    else
      command -v "$tool" >/dev/null 2>&1 || missing+=("$tool")
    fi
  done
  if (( ${#missing[@]} )); then
    echo "ERROR: missing build tools: ${missing[*]}." >&2
    if [[ "$(uname -s)" == "Darwin" ]]; then
      echo "Install them with: xcode-select --install && brew install cmake git" >&2
    elif command -v apt-get >/dev/null 2>&1; then
      echo "Install them with: sudo apt install build-essential cmake git" >&2
    elif command -v dnf >/dev/null 2>&1; then
      echo "Install them with: sudo dnf install gcc-c++ make cmake git" >&2
    elif command -v pacman >/dev/null 2>&1; then
      echo "Install them with: sudo pacman -S base-devel cmake git" >&2
    else
      echo "Install a C++ compiler, cmake and git with your package manager." >&2
    fi
    return 1
  fi
}

# Decide CUDA for a Linux build and say so before the long step. Sets CHAOSENGINE_CUDA=1 or 0.
chaosengine_pick_cuda() {
  local nvcc version
  CHAOSENGINE_CUDA=0
  if [[ "${CHAOSENGINE_NO_CUDA:-}" == "1" ]]; then
    echo "==> CUDA: off (CHAOSENGINE_NO_CUDA=1); building for the CPU"
    return 0
  fi
  if nvcc="$(chaosengine_find_nvcc)"; then
    # the function ran in a subshell: repeat its PATH and CUDACXX change here
    export PATH="$(dirname "$nvcc"):$PATH"
    export CUDACXX="$nvcc"
    version="$(chaosengine_nvcc_version "$nvcc")"
    echo "==> CUDA: on, toolkit ${version:-of unknown version} at $nvcc"
    CHAOSENGINE_CUDA=1
  elif chaosengine_has_nvidia_gpu; then
    echo "==> CUDA: off. This machine has an NVIDIA GPU but no CUDA toolkit (nvcc) was found on PATH, in"
    echo "    CUDA_HOME, CUDA_PATH or /usr/local/cuda*, so the build is CPU-only and slow. Install the CUDA toolkit"
    echo "    (https://developer.nvidia.com/cuda-downloads, or: sudo apt install nvidia-cuda-toolkit) and run it again."
  else
    echo "==> CUDA: off (no NVIDIA GPU or CUDA toolkit found); building for the CPU"
  fi
}
