#!/usr/bin/env bash
set -euo pipefail

# Build chonk.cpp on Linux from source.
#
# Fetches llama.cpp at the pinned base commit, applies the selected release patches
# (v1.1, the optional v1.2 stack, or consolidated v2.0 + v2.0.1 fixes, sparse attention,
# and --mmproj-on-demand), then builds llama-server, llama-cli and llama-perplexity
# with CUDA (or Vulkan).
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
V2_0_FIXES_PATCH="${ROOT_DIR}/patches/chonk-v2.0.1-fixes.patch"
NEMOCHONK_SPARSE_PATCH="${ROOT_DIR}/patches/nemochonk-sparse-fattn.patch"
V2_0_MMPROJ_PATCH="${ROOT_DIR}/patches/chonk-v2.0-mmproj-on-demand.patch"
V2_0_2_FIXES_PATCH="${ROOT_DIR}/patches/chonk-v2.0.2-fixes.patch"
V2_1_PATCH="${ROOT_DIR}/patches/chonk-v2.1.patch"
V2_0_STACK=(
  "${V2_0_PATCH}"
  "${V2_0_FIXES_PATCH}"
  "${NEMOCHONK_SPARSE_PATCH}"
  "${V2_0_MMPROJ_PATCH}"
  "${V2_0_2_FIXES_PATCH}"
  "${V2_1_PATCH}"
)

SRC_DIR="${ROOT_DIR}/llama_src"
BUILD_DIR=""
# Note: Blackwell FP4 Tensor Core MMA requires 120a-real (never bare 120) when CUDA >= 12.8.
RELEASE_CUDA_ARCHS="75;80;86;89;120a-real"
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
  --v2.0, --v2.1       Apply consolidated patches/chonk-v2.0.patch (engine 2f2ac13) plus
                       v2.0.1/v2.0.2 fixes, sparse attention (#35176), --mmproj-on-demand,
                       and patches/chonk-v2.1.patch
  --low-ram            Compatibility alias for --v2.1 (low-RAM engine support is included)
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
    --v2.0|--v2.1|--low-ram) APPLY_V2_0=1; shift ;;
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

# Prints how many leading patches of V2_0_STACK are cleanly applied in SRC_DIR;
# returns non-zero if SRC_DIR is in a partially patched or corrupted state.
v2_0_stack_depth() {
  local n="${#V2_0_STACK[@]}"
  local k i f ok
  for ((k = n; k >= 2; k--)); do
    local upper_files=()
    while IFS= read -r f; do
      [[ -n "${f}" ]] && upper_files+=("${f}")
    done < <(sed -n 's|^diff --git a/.* b/\(.*\)$|\1|p' "${V2_0_STACK[@]:1:k-1}" | sort -u)
    if [[ "${#upper_files[@]}" -eq 0 ]]; then
      continue
    fi
    local tmp=""
    tmp="$(mktemp -d)"
    local exclude_args=()
    local include_args=()
    ok=1
    if git init -q "${tmp}"; then
      for f in "${upper_files[@]}"; do
        if [[ ! -f "${SRC_DIR}/${f}" ]]; then
          ok=0
          break
        fi
        exclude_args+=("--exclude=${f}")
        include_args+=("--include=${f}")
        mkdir -p -- "${tmp}/$(dirname -- "${f}")"
        cp -- "${SRC_DIR}/${f}" "${tmp}/${f}"
      done
      if [[ "${ok}" -eq 1 ]]; then
        for ((i = k - 1; i >= 1; i--)); do
          if ! git -C "${tmp}" apply --reverse "${V2_0_STACK[i]}" >/dev/null 2>&1; then
            ok=0
            break
          fi
        done
      fi
      if [[ "${ok}" -eq 1 ]]; then
        if ! git -C "${tmp}" apply --reverse --check "${include_args[@]}" "${V2_0_STACK[0]}" >/dev/null 2>&1 \
          || ! git -C "${SRC_DIR}" apply --reverse --check "${exclude_args[@]}" "${V2_0_STACK[0]}" >/dev/null 2>&1; then
          ok=0
        fi
      fi
    else
      ok=0
    fi
    rm -rf -- "${tmp}"
    if [[ "${ok}" -eq 1 ]]; then
      echo "${k}"
      return 0
    fi
  done

  if git -C "${SRC_DIR}" apply --reverse --check "${V2_0_STACK[0]}" >/dev/null 2>&1; then
    echo 1
    return 0
  fi
  if git -C "${SRC_DIR}" apply --check "${V2_0_STACK[0]}" >/dev/null 2>&1; then
    echo 0
    return 0
  fi
  return 1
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

  if [[ "${APPLY_V2_0}" -eq 1 ]]; then
    local n="${#V2_0_STACK[@]}"
    local i ws
    if [[ "${DRY_RUN}" -eq 1 ]]; then
      for ((i = 0; i < n; i++)); do
        ws="error"
        [[ "${i}" -eq 0 ]] && ws="nowarn"
        apply_patch "${V2_0_STACK[i]}" "${ws}"
      done
      return 0
    fi

    for ((i = 0; i < n; i++)); do
      if [[ ! -f "${V2_0_STACK[i]}" ]]; then
        echo "error: patch not found: ${V2_0_STACK[i]}" >&2
        exit 1
      fi
    done

    local depth=""
    if ! depth="$(v2_0_stack_depth)"; then
      echo "error: ${SRC_DIR} appears partially patched (chonk-v2.0.patch stack is not completely applied)." >&2
      echo "       Reset or remove ${SRC_DIR} and re-run --v2.0 from the clean pinned base." >&2
      exit 1
    fi
    if [[ "${depth}" -eq "${n}" ]]; then
      local names=()
      for ((i = 0; i < n; i++)); do
        names+=("$(basename -- "${V2_0_STACK[i]}")")
      done
      local joined="${names[0]}"
      for ((i = 1; i < n; i++)); do
        joined+=" + ${names[i]}"
      done
      echo "Already applied: ${joined}"
      return 0
    fi
    if [[ "${depth}" -gt 0 ]]; then
      local applied_names=()
      for ((i = 0; i < depth; i++)); do
        applied_names+=("$(basename -- "${V2_0_STACK[i]}")")
      done
      local applied_joined="${applied_names[0]}"
      for ((i = 1; i < depth; i++)); do
        applied_joined+=" + ${applied_names[i]}"
      done
      echo "Already applied: ${applied_joined}"
    fi
    for ((i = depth; i < n; i++)); do
      ws="error"
      [[ "${i}" -eq 0 ]] && ws="nowarn"
      apply_patch "${V2_0_STACK[i]}" "${ws}"
    done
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
