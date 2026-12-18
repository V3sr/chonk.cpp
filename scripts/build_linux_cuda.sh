#!/usr/bin/env bash
set -euo pipefail

# Build chonk.cpp v2 on Linux with multi-arch CUDA support (Turing sm_75 through Blackwell sm_120a-real).
# Usage:
#   ./scripts/build_linux_cuda.sh [--src DIR] [--build-dir DIR] [--cuda-archs "75;86;89;120a-real"] [--jobs N]

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

SRC_DIR="${ROOT_DIR}/llama_src"
BUILD_DIR="${SRC_DIR}/build"
# Note: Blackwell FP4 Tensor Core MMA requires 120a-real (never bare 120) when CUDA >= 12.8.
CUDA_ARCHS="${CMAKE_CUDA_ARCHITECTURES:-75;86;89;120a-real}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 8)}"
USE_VULKAN=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --src) SRC_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --cuda-archs) CUDA_ARCHS="$2"; shift 2 ;;
    --build-type) BUILD_TYPE="$2"; shift 2 ;;
    -j|--jobs) JOBS="$2"; shift 2 ;;
    --vulkan) USE_VULKAN=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: build_linux_cuda.sh [--src DIR] [--build-dir DIR] [--cuda-archs ARCHS] [--vulkan] [-j N] [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

CMAKE_ARGS=(
  "-S" "${SRC_DIR}"
  "-B" "${BUILD_DIR}"
  "-DCMAKE_BUILD_TYPE=${BUILD_TYPE}"
  "-DLLAMA_CURL=OFF"
)

if [[ "${USE_VULKAN}" -eq 1 ]]; then
  CMAKE_ARGS+=("-DGGML_VULKAN=ON" "-DGGML_CUDA=OFF")
else
  CMAKE_ARGS+=(
    "-DGGML_CUDA=ON"
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"
    "-DGGML_CUDA_FA_ALL_QUANTS=ON"
  )
fi

if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=("-G" "Ninja")
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "cmake ${CMAKE_ARGS[*]}"
  echo "cmake --build ${BUILD_DIR} --target llama-server llama-cli llama-perplexity -j ${JOBS}"
  exit 0
fi

cmake "${CMAKE_ARGS[@]}"
cmake --build "${BUILD_DIR}" --target llama-server llama-cli llama-perplexity -j "${JOBS}"
