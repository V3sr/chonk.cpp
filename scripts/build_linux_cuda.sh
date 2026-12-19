#!/usr/bin/env bash
set -euo pipefail

# Build chonk.cpp on Linux from source.
#
# Fetches llama.cpp at the pinned base commit, applies release_bundle/chonk-v1.1.patch
# (and optionally patches/chonk-v2-broadening.patch), then builds llama-server,
# llama-cli and llama-perplexity with CUDA (or Vulkan).
#
# Usage:
#   ./scripts/build_linux_cuda.sh [--src DIR] [--build-dir DIR] [--cuda-archs ARCHS]
#                                 [--v2] [--no-fetch] [--vulkan] [--bundle-cuda-libs]
#                                 [-j N] [--dry-run]
#
# --cuda-archs defaults to the compute capability reported by nvidia-smi (e.g. 86 on
# an RTX 3090). Pass --cuda-archs all for the release set (Turing through Blackwell).

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

LLAMA_CPP_REPO="${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_CPP_BASE_SHA="${LLAMA_CPP_BASE_SHA:-80ca635e13fe0baadbb82861e5937b0400ce7ba2}"
V1_PATCH="${ROOT_DIR}/release_bundle/chonk-v1.1.patch"
V2_PATCH="${ROOT_DIR}/patches/chonk-v2-broadening.patch"

SRC_DIR="${ROOT_DIR}/llama_src"
BUILD_DIR=""
# Note: Blackwell FP4 Tensor Core MMA requires 120a-real (never bare 120) when CUDA >= 12.8.
RELEASE_CUDA_ARCHS="75;86;89;120a-real"
CUDA_ARCHS="${CMAKE_CUDA_ARCHITECTURES:-auto}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 8)}"
USE_VULKAN=0
APPLY_V2=0
FETCH=1
DRY_RUN=0
BUNDLE_CUDA_LIBS=0

usage() {
  cat <<'EOF'
Usage: build_linux_cuda.sh [options]

Options:
  --src DIR            llama.cpp source dir (default: ./llama_src, created if missing)
  --build-dir DIR      CMake build dir (default: <src>/build)
  --cuda-archs ARCHS   auto (default, from nvidia-smi), all, native, or a CMake list like "86;89"
  --build-type TYPE    CMake build type (default: Release)
  --v2                 Also apply patches/chonk-v2-broadening.patch on top of v1.1
  --no-fetch           Use --src as-is: no clone, no SHA check, no patching
  --vulkan             Build the Vulkan backend instead of CUDA
  --bundle-cuda-libs   Copy the CUDA runtime libs (cudart, cuBLAS, NCCL) next to the
                       binaries, so the bin dir runs on a host with only the driver
  -j, --jobs N         Parallel build jobs (default: nproc)
  --dry-run            Print the steps without running them
  -h, --help           Show help

Environment:
  LLAMA_CPP_BASE_SHA   Base commit to fetch (default: the pinned release base)
  LLAMA_CPP_REPO       llama.cpp git URL
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src) SRC_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --cuda-archs) CUDA_ARCHS="$2"; shift 2 ;;
    --build-type) BUILD_TYPE="$2"; shift 2 ;;
    -j|--jobs) JOBS="$2"; shift 2 ;;
    --v2) APPLY_V2=1; shift ;;
    --no-fetch) FETCH=0; shift ;;
    --vulkan) USE_VULKAN=1; shift ;;
    --bundle-cuda-libs) BUNDLE_CUDA_LIBS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

BUILD_DIR="${BUILD_DIR:-${SRC_DIR}/build}"

run() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "+ $*"
  else
    "$@"
  fi
}

need() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: '$1' not found. $2" >&2
    exit 1
  fi
}

resolve_cuda_archs() {
  case "${CUDA_ARCHS}" in
    all) CUDA_ARCHS="${RELEASE_CUDA_ARCHS}" ;;
    auto)
      local caps=""
      if command -v nvidia-smi >/dev/null 2>&1; then
        caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
          | tr -d ' .' | grep -E '^[0-9]+$' | sort -u \
          | sed -E 's/^(12[0-9])$/\1a-real/' | paste -sd ';' || true)"
      fi
      if [[ -n "${caps}" ]]; then
        # Blackwell consumer/workstation parts (12.x) get the arch-specific target for FP4 MMA.
        CUDA_ARCHS="${caps}"
        echo "Detected CUDA compute capability: ${CUDA_ARCHS}"
      else
        CUDA_ARCHS="${RELEASE_CUDA_ARCHS}"
        echo "nvidia-smi unavailable; building for the release arch set: ${CUDA_ARCHS}"
      fi
      ;;
  esac
}

# Apply a patch unless it is already applied (lets the script be re-run safely).
apply_patch() {
  local patch="$1" ws="$2"
  if [[ ! -f "${patch}" ]]; then
    echo "error: patch not found: ${patch}" >&2
    exit 1
  fi
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "+ git -C ${SRC_DIR} apply --whitespace=${ws} ${patch}"
    return 0
  fi
  if git -C "${SRC_DIR}" apply --reverse --check "${patch}" >/dev/null 2>&1; then
    echo "Already applied: $(basename -- "${patch}")"
    return 0
  fi
  git -C "${SRC_DIR}" apply --whitespace="${ws}" --check "${patch}"
  git -C "${SRC_DIR}" apply --whitespace="${ws}" "${patch}"
  echo "Applied: $(basename -- "${patch}")"
}

prepare_source() {
  need git "Install git to fetch llama.cpp."
  if [[ ! -d "${SRC_DIR}/.git" ]]; then
    if [[ -e "${SRC_DIR}" && -n "$(ls -A -- "${SRC_DIR}" 2>/dev/null)" ]]; then
      echo "error: ${SRC_DIR} exists but is not a git checkout; remove it or pass --no-fetch" >&2
      exit 1
    fi
    echo "Fetching llama.cpp ${LLAMA_CPP_BASE_SHA} into ${SRC_DIR}..."
    run git init -q "${SRC_DIR}"
    run git -C "${SRC_DIR}" remote add origin "${LLAMA_CPP_REPO}"
    run git -C "${SRC_DIR}" fetch -q --depth 1 origin "${LLAMA_CPP_BASE_SHA}"
    run git -C "${SRC_DIR}" checkout -q --detach FETCH_HEAD
  fi

  if [[ "${DRY_RUN}" -eq 0 ]]; then
    local head
    head="$(git -C "${SRC_DIR}" rev-parse HEAD)"
    if [[ "${head}" != "${LLAMA_CPP_BASE_SHA}" ]]; then
      echo "error: ${SRC_DIR} is at ${head}, expected ${LLAMA_CPP_BASE_SHA}." >&2
      echo "       Remove it to re-fetch, or pass --no-fetch to build it as-is." >&2
      exit 1
    fi
  fi

  apply_patch "${V1_PATCH}" nowarn
  if [[ "${APPLY_V2}" -eq 1 ]]; then
    apply_patch "${V2_PATCH}" error
  fi
}

CMAKE_ARGS=(
  "-S" "${SRC_DIR}"
  "-B" "${BUILD_DIR}"
  "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
  "-DLLAMA_CURL=OFF"
  # Same as the release workflow: binaries look for libllama/libggml next to
  # themselves, so the bin dir can be copied or moved anywhere.
  "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"
  '-DCMAKE_INSTALL_RPATH=$ORIGIN'
)

if [[ "${USE_VULKAN}" -eq 1 ]]; then
  CMAKE_ARGS+=("-DGGML_VULKAN=ON" "-DGGML_CUDA=OFF")
else
  resolve_cuda_archs
  CMAKE_ARGS+=(
    "-DGGML_CUDA=ON"
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"
    "-DGGML_CUDA_FA_QUANTS=all"
  )
  # Without an NVIDIA driver (containers, CI) only the toolkit's libcuda.so stub exists,
  # so linking executables against libggml-cuda.so fails on its libcuda.so.1 symbols.
  # Defer those to runtime, same as llama.cpp's own CUDA container build.
  if ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1 '; then
    echo "No libcuda.so.1 on this host; linking with -Wl,--allow-shlib-undefined"
    CMAKE_ARGS+=("-DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined")
  fi
fi

if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=("-G" "Ninja")
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  need cmake "Install CMake 3.21 or newer."
  if [[ "${USE_VULKAN}" -eq 0 ]] && ! command -v nvcc >/dev/null 2>&1; then
    if [[ -x /usr/local/cuda/bin/nvcc ]]; then
      export PATH="/usr/local/cuda/bin:${PATH}"
    else
      echo "error: nvcc not found. Install the CUDA toolkit (12.4+; 12.8+ for Blackwell) or add it to PATH." >&2
      exit 1
    fi
  fi
fi

if [[ "${FETCH}" -eq 1 ]]; then
  prepare_source
fi

run cmake "${CMAKE_ARGS[@]}"
run cmake --build "${BUILD_DIR}" --target llama-server llama-cli llama-perplexity -j "${JOBS}"

# Copy the toolkit libraries libggml-cuda.so links against into the bin dir. The
# $ORIGIN RPATH then finds them there, the same layout as the release tarballs.
bundle_cuda_libs() {
  local bin_dir="${BUILD_DIR}/bin"
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "+ copy libcudart, libcublas, libcublasLt, libnccl used by ${bin_dir}/libggml-cuda.so into ${bin_dir}"
    return 0
  fi
  local name path copied=0
  while read -r name path; do
    cp -L -- "${path}" "${bin_dir}/${name}"
    echo "Bundled ${name} from ${path}"
    copied=$((copied + 1))
  done < <(ldd "${bin_dir}/libggml-cuda.so" \
    | awk '$1 ~ /^lib(cudart|cublas|cublasLt|nccl)\.so/ && $3 ~ /^\// { print $1, $3 }')
  if [[ "${copied}" -eq 0 ]]; then
    echo "error: no CUDA runtime libraries found for ${bin_dir}/libggml-cuda.so" >&2
    exit 1
  fi
}

if [[ "${BUNDLE_CUDA_LIBS}" -eq 1 && "${USE_VULKAN}" -eq 0 ]]; then
  bundle_cuda_libs
fi

if [[ "${DRY_RUN}" -eq 0 ]]; then
  echo ""
  echo "Built binaries in ${BUILD_DIR}/bin"
  echo "Run: ./scripts/run_chonk.sh --bin-dir ${BUILD_DIR}/bin --model /path/to/model.gguf --draft /path/to/mtp.gguf"
fi
