#!/usr/bin/env bash
set -euo pipefail

# Build chonk.cpp on Linux from source.
#
# Fetches llama.cpp at the pinned base commit, applies the selected release patches
# (v1.1, the optional v1.2 stack, or consolidated v2.0 + NemoChonk sparse attention),
# then builds llama-server, llama-cli and llama-perplexity with CUDA (or Vulkan).
#
# Usage:
#   ./scripts/build_linux_cuda.sh [--src DIR] [--build-dir DIR] [--cuda-archs ARCHS]
#                                 [--v2] [--no-fetch] [--vulkan] [--portable]
#                                 [--bundle-cuda-libs] [-j N] [--dry-run]
#
# --cuda-archs defaults to the compute capability reported by nvidia-smi (e.g. 86 on
# an RTX 3090). Pass --cuda-archs all for the release set (Turing through Blackwell).

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

LLAMA_CPP_REPO="${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_CPP_BASE_SHA="${LLAMA_CPP_BASE_SHA:-80ca635e13fe0baadbb82861e5937b0400ce7ba2}"
CHONK_ENGINE_COMMIT="${CHONK_ENGINE_COMMIT:-2f2ac13f27b785c79689b4f5bd628d173b51230e}"
V1_PATCH="${ROOT_DIR}/release_bundle/chonk-v1.1.patch"
V2_PATCH="${ROOT_DIR}/patches/chonk-v2-broadening.patch"
V2_SNIPER_PATCH="${ROOT_DIR}/patches/chonk-v2-sniper-strikes.patch"
V2_0_PATCH="${ROOT_DIR}/patches/chonk-v2.0.patch"
NEMOCHONK_SPARSE_PATCH="${ROOT_DIR}/patches/nemochonk-sparse-fattn.patch"

SRC_DIR="${ROOT_DIR}/llama_src"
BUILD_DIR=""
# Note: Blackwell FP4 Tensor Core MMA requires 120a-real (never bare 120) when CUDA >= 12.8.
RELEASE_CUDA_ARCHS="75;86;89;120a-real"
CUDA_ARCHS="${CMAKE_CUDA_ARCHITECTURES:-auto}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 8)}"
USE_VULKAN=0
PORTABLE=0
APPLY_V2=0
APPLY_V2_0=0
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
  --v1.2, --v2         Also apply patches/chonk-v2-broadening.patch and patches/chonk-v2-sniper-strikes.patch on top of v1.1
  --v2.0               Apply consolidated patches/chonk-v2.0.patch (engine 2f2ac13) and
                       patches/nemochonk-sparse-fattn.patch directly onto pinned base
  --no-fetch           Use --src as-is: no clone, no SHA check, no patching
  --vulkan             Build the Vulkan backend instead of CUDA
  --portable           Build a portable x86-64 AVX2/FMA CPU backend (-DGGML_NATIVE=OFF,
                       no host-only GFNI/AVX-512/AVX-VNNI/AMX instructions)
  --bundle-cuda-libs   Copy the CUDA runtime libs (cudart, cuBLAS, NCCL) next to the
                       binaries, so the bin dir runs on a host with only the driver
  --cmake-arg ARG      Append one CMake configure argument (repeatable)
  -j, --jobs N         Parallel build jobs (default: nproc)
  --dry-run            Print the steps without running them
  -h, --help           Show help

Environment:
  LLAMA_CPP_BASE_SHA   Base commit to fetch (default: the pinned release base)
  LLAMA_CPP_REPO       llama.cpp git URL
  CUDA_FA_QUANTS       CUDA attention quantization pairs (default: all)
EOF
}

EXTRA_CMAKE_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cmake-arg)
      EXTRA_CMAKE_ARGS+=("${2:?--cmake-arg requires a value}")
      shift 2 ;;
    --src) SRC_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --cuda-archs) CUDA_ARCHS="$2"; shift 2 ;;
    --build-type) BUILD_TYPE="$2"; shift 2 ;;
    -j|--jobs) JOBS="$2"; shift 2 ;;
    --v1.2|--v2) APPLY_V2=1; shift ;;
    --v2.0) APPLY_V2_0=1; shift ;;
    --no-fetch) FETCH=0; shift ;;
    --vulkan) USE_VULKAN=1; shift ;;
    --portable) PORTABLE=1; shift ;;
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

# A native build tunes ggml-cpu for this host. If this CPU has GFNI, AVX-512,
# AVX-VNNI or AMX, those instructions can be baked into libggml-cpu.so and the
# binaries will SIGILL on machines without them (issue #6: the v1.2.0 Linux
# prebuilt crashed exactly this way on a GFNI-less Xeon). Warn loudly unless
# the caller asked for the portable baseline, directly or via --cmake-arg.
warn_if_native_build() {
  if [[ "${PORTABLE}" -eq 1 ]]; then
    return 0
  fi
  local arg
  for arg in "${EXTRA_CMAKE_ARGS[@]}"; do
    if [[ "${arg}" == "-DGGML_NATIVE=OFF" ]]; then
      return 0
    fi
  done
  local host_isa=""
  if [[ -r /proc/cpuinfo ]]; then
    local flags
    flags="$(grep -m1 '^flags' /proc/cpuinfo || true)"
    local flag
    for flag in gfni avx512f avx_vnni amx_tile; do
      if [[ " ${flags} " == *" ${flag} "* ]]; then
        host_isa="${host_isa} ${flag}"
      fi
    done
  fi
  echo "warning: native CPU build (no --portable): ggml-cpu will be tuned for this host" >&2
  if [[ -n "${host_isa}" ]]; then
    echo "warning: this CPU advertises${host_isa}; instructions from those ISAs may be" >&2
    echo "warning: baked into libggml-cpu.so and SIGILL on machines without them (issue #6)." >&2
  fi
  echo "warning: pass --portable for a redistributable AVX2/FMA-baseline build." >&2
}
warn_if_native_build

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

# Verify both chonk-v2.0.patch and nemochonk-sparse-fattn.patch are applied.
# The sparse patch modifies hunks inside files also touched by chonk-v2.0.patch,
# so a direct reverse-check of chonk-v2.0.patch fails on the combined tree.
# Reverse the sparse patch in a temp copy of only its files, then verify
# chonk-v2.0.patch in full across the temp copy and SRC_DIR without mutating SRC_DIR.
is_v2_0_and_sparse_applied() {
  local sparse_files=()
  local sparse_file
  while IFS= read -r sparse_file; do
    [[ -n "${sparse_file}" ]] && sparse_files+=("${sparse_file}")
  done < <(sed -n 's|^diff --git a/\(.*\) b/.*|\1|p' "${NEMOCHONK_SPARSE_PATCH}")

  if [[ "${#sparse_files[@]}" -eq 0 ]]; then
    return 1
  fi

  local exclude_args=()
  local include_args=()
  local check_tmp=""
  check_tmp="$(mktemp -d)"

  local rc=1
  if git init -q "${check_tmp}"; then
    local f
    local copy_ok=1
    for f in "${sparse_files[@]}"; do
      if [[ ! -f "${SRC_DIR}/${f}" ]]; then
        copy_ok=0
        break
      fi
      exclude_args+=("--exclude=${f}")
      include_args+=("--include=${f}")
      mkdir -p -- "${check_tmp}/$(dirname -- "${f}")"
      cp -- "${SRC_DIR}/${f}" "${check_tmp}/${f}"
    done
    if [[ "${copy_ok}" -eq 1 ]] \
      && git -C "${check_tmp}" apply --reverse "${NEMOCHONK_SPARSE_PATCH}" >/dev/null 2>&1 \
      && git -C "${check_tmp}" apply --reverse --check "${include_args[@]}" "${V2_0_PATCH}" >/dev/null 2>&1 \
      && git -C "${SRC_DIR}" apply --reverse --check "${exclude_args[@]}" "${V2_0_PATCH}" >/dev/null 2>&1; then
      rc=0
    fi
  fi

  rm -rf -- "${check_tmp}"
  return "${rc}"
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

  if [[ "${APPLY_V2_0}" -eq 1 && "${DRY_RUN}" -eq 0 ]] && git -C "${SRC_DIR}" apply --reverse --check "${NEMOCHONK_SPARSE_PATCH}" >/dev/null 2>&1; then
    if [[ ! -f "${V2_0_PATCH}" ]]; then
      echo "error: patch not found: ${V2_0_PATCH}" >&2
      exit 1
    fi
    if is_v2_0_and_sparse_applied; then
      echo "Already applied: $(basename -- "${V2_0_PATCH}") + $(basename -- "${NEMOCHONK_SPARSE_PATCH}")"
      return 0
    fi
    echo "error: $(basename -- "${NEMOCHONK_SPARSE_PATCH}") appears applied in ${SRC_DIR}, but $(basename -- "${V2_0_PATCH}") is not completely applied." >&2
    echo "       Reset or remove ${SRC_DIR} and re-run --v2.0 from the clean pinned base." >&2
    exit 1
  fi

  if [[ "${APPLY_V2_0}" -eq 1 ]]; then
    apply_patch "${V2_0_PATCH}" nowarn
    apply_patch "${NEMOCHONK_SPARSE_PATCH}" error
    return 0
  fi

  if [[ "${APPLY_V2}" -eq 1 && "${DRY_RUN}" -eq 0 ]] && git -C "${SRC_DIR}" apply --reverse --check "${V2_SNIPER_PATCH}" >/dev/null 2>&1; then
    echo "Already applied: $(basename -- "${V1_PATCH}") + $(basename -- "${V2_PATCH}") + $(basename -- "${V2_SNIPER_PATCH}")"
    return 0
  fi

  if [[ "${APPLY_V2}" -eq 1 && "${DRY_RUN}" -eq 0 ]] && git -C "${SRC_DIR}" apply --reverse --check "${V2_PATCH}" >/dev/null 2>&1; then
    echo "Already applied: $(basename -- "${V1_PATCH}") + $(basename -- "${V2_PATCH}")"
    apply_patch "${V2_SNIPER_PATCH}" error
    return 0
  fi

  apply_patch "${V1_PATCH}" nowarn
  if [[ "${APPLY_V2}" -eq 1 ]]; then
    apply_patch "${V2_PATCH}" error
    apply_patch "${V2_SNIPER_PATCH}" error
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

if [[ "${PORTABLE}" -eq 1 ]]; then
  CMAKE_ARGS+=(
    "-DGGML_NATIVE=OFF"
    "-DGGML_SSE42=ON"
    "-DGGML_AVX=ON"
    "-DGGML_AVX2=ON"
    "-DGGML_FMA=ON"
    "-DGGML_F16C=ON"
    "-DGGML_BMI2=ON"
    "-DGGML_AVX_VNNI=OFF"
    "-DGGML_AVX512=OFF"
    "-DGGML_AVX512_VBMI=OFF"
    "-DGGML_AVX512_VNNI=OFF"
    "-DGGML_AVX512_BF16=OFF"
    "-DGGML_AMX_TILE=OFF"
    "-DGGML_AMX_INT8=OFF"
    "-DGGML_AMX_BF16=OFF"
  )
fi

if [[ "${APPLY_V2_0}" -eq 1 ]]; then
  CMAKE_ARGS+=("-DLLAMA_BUILD_COMMIT=${CHONK_ENGINE_COMMIT}")
fi

if [[ "${USE_VULKAN}" -eq 1 ]]; then
  CMAKE_ARGS+=("-DGGML_VULKAN=ON" "-DGGML_CUDA=OFF")
else
  resolve_cuda_archs
  CMAKE_ARGS+=(
    "-DGGML_CUDA=ON"
    "-DGGML_VULKAN=OFF"
    "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"
    "-DGGML_CUDA_FA_QUANTS=${CUDA_FA_QUANTS:-all}"
  )
  if [[ "${APPLY_V2_0}" -eq 1 ]]; then
    CMAKE_ARGS+=(
      "-DCMAKE_DISABLE_FIND_PACKAGE_NCCL=ON"
      "-DCMAKE_CUDA_FLAGS=--threads 0"
    )
    if [[ ";${CUDA_ARCHS};" == *";120a-real;"* && ";${CUDA_ARCHS};" != *";120;"* ]]; then
      CMAKE_ARGS+=("-DCHONK_SM120A_MXFP4_TC=ON")
    fi
  fi
  # Without an NVIDIA driver (containers, CI) only the toolkit's libcuda.so stub exists,
  # so linking executables against libggml-cuda.so fails on its libcuda.so.1 symbols.
  # Defer those to runtime, same as llama.cpp's own CUDA container build.
  LDCONFIG_BIN="ldconfig"
  if ! command -v ldconfig >/dev/null 2>&1 && [[ -x /sbin/ldconfig ]]; then
    LDCONFIG_BIN="/sbin/ldconfig"
  fi
  LDCONFIG_OUT="$("${LDCONFIG_BIN}" -p 2>/dev/null || true)"
  if ! printf '%s\n' "${LDCONFIG_OUT}" | grep -E 'libcuda\.so\.1 ' >/dev/null; then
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

run cmake "${CMAKE_ARGS[@]}" "${EXTRA_CMAKE_ARGS[@]}"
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
    if [[ "${path}" -ef "${bin_dir}/${name}" ]]; then
      copied=$((copied + 1))
      continue
    fi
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
