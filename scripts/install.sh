#!/usr/bin/env bash
set -euo pipefail

# 1-line public installer for chonk.cpp prebuilt Linux binaries (CUDA or Vulkan).
# Example:
#   curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | bash

REPO="${CHONK_REPO:-V3sr/chonk.cpp}"
VERSION="${CHONK_VERSION:-latest}"
BACKEND="${CHONK_BACKEND:-auto}"
INSTALL_DIR="${CHONK_INSTALL_DIR:-${HOME}/.local/share/chonk}"
BIN_LINK_DIR="${CHONK_BIN_DIR:-${HOME}/.local/bin}"
VRAM_GIB="${CHONK_VRAM_GIB:-}"
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: install.sh [options]

Options:
  --backend auto|cuda|vulkan   Force backend or auto-detect GPU (default: auto)
  --version TAG                Release tag or 'latest' (default: latest)
  --install-dir PATH           Install root (default: ~/.local/share/chonk)
  --bin-dir PATH               CLI shim directory (default: ~/.local/bin)
  --repo OWNER/REPO            GitHub repository (default: V3sr/chonk.cpp)
  --vram-gib GIB               Optional VRAM override in GiB for display/hints
  --dry-run                    Show resolved URLs, backend, and commands without downloading
  -h, --help                   Show help
EOF
}

INSTALL_MARKER=".chonk-install"

# The install dir gets `rm -rf`'d on (re)install, so refuse anything that isn't
# clearly ours: empty, /, $HOME or one of its parents, a non-directory, or a
# non-empty directory without our marker file. Installs made before the marker
# existed are recognised by chonk_launch.py + bin/llama-server.
check_install_dir() {
  local dir="$1"
  if [[ -z "${dir}" ]]; then
    echo "error: install dir is empty" >&2
    return 1
  fi
  local resolved home_resolved
  resolved="$(realpath -m -- "${dir}" 2>/dev/null || printf '%s' "${dir}")"
  home_resolved="$(realpath -m -- "${HOME:-/}" 2>/dev/null || printf '%s' "${HOME:-/}")"
  if [[ "${resolved}" == "/" || "${resolved}" == "${home_resolved}" || "${home_resolved}/" == "${resolved}/"* ]]; then
    echo "error: refusing to use '${dir}' (${resolved}) as install dir: it is / or your home directory (or a parent of it)" >&2
    return 1
  fi
  if [[ -e "${resolved}" && ! -d "${resolved}" ]]; then
    echo "error: install dir '${dir}' exists and is not a directory" >&2
    return 1
  fi
  if [[ -d "${resolved}" && -n "$(ls -A -- "${resolved}" 2>/dev/null)" ]]; then
    if [[ ! -f "${resolved}/${INSTALL_MARKER}" ]] \
      && ! [[ -f "${resolved}/chonk_launch.py" && -e "${resolved}/bin/llama-server" ]]; then
      echo "error: install dir '${dir}' is not empty and doesn't look like a chonk install; refusing to delete it. Pick another --install-dir or remove it yourself." >&2
      return 1
    fi
  fi
  return 0
}

# Sourcing the script (tests) only defines the helpers above. `return` only
# succeeds when sourced, so `curl ... | bash` and `bash install.sh` run as before.
if (return 0 2>/dev/null); then
  return 0
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backend)
      [[ $# -ge 2 ]] || { echo "error: --backend requires a value" >&2; exit 2; }
      BACKEND="$2"; shift 2 ;;
    --version)
      [[ $# -ge 2 ]] || { echo "error: --version requires a value" >&2; exit 2; }
      VERSION="$2"; shift 2 ;;
    --install-dir)
      [[ $# -ge 2 ]] || { echo "error: --install-dir requires a value" >&2; exit 2; }
      INSTALL_DIR="$2"; shift 2 ;;
    --bin-dir)
      [[ $# -ge 2 ]] || { echo "error: --bin-dir requires a value" >&2; exit 2; }
      BIN_LINK_DIR="$2"; shift 2 ;;
    --repo)
      [[ $# -ge 2 ]] || { echo "error: --repo requires a value" >&2; exit 2; }
      REPO="$2"; shift 2 ;;
    --vram-gib)
      [[ $# -ge 2 ]] || { echo "error: --vram-gib requires a value" >&2; exit 2; }
      VRAM_GIB="$2"; shift 2 ;;
    --dry-run)
      DRY_RUN=1; shift ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "error: unknown option '$1'" >&2
      usage >&2
      exit 2 ;;
  esac
done

case "${BACKEND}" in
  auto|cuda|vulkan) ;;
  *)
    echo "error: invalid --backend '${BACKEND}'; expected auto|cuda|vulkan" >&2
    exit 2 ;;
esac

check_install_dir "${INSTALL_DIR}" || exit 2

OS_ARCH="$(uname -m)"
if [[ "${OS_ARCH}" != "x86_64" && "${OS_ARCH}" != "amd64" ]]; then
  echo "error: prebuilt Linux binaries require x86_64 (detected '${OS_ARCH}')" >&2
  exit 1
fi

GPU_NAME="unknown"
GPU_VRAM_GIB="${VRAM_GIB}"
EFF_BACKEND="${BACKEND}"

detect_hardware() {
  if [[ "${EFF_BACKEND}" == "vulkan" ]]; then
    GPU_NAME="Vulkan GPU"
    return 0
  fi

  if [[ "${DRY_RUN}" -eq 1 ]]; then
    if [[ "${EFF_BACKEND}" == "auto" ]]; then
      EFF_BACKEND="cuda"
    fi
    GPU_NAME="DryRun-GPU (${EFF_BACKEND})"
    return 0
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    local smi_out
    if smi_out="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1)"; then
      if [[ -n "${smi_out}" ]]; then
        GPU_NAME="${smi_out%%,*}"
        local mib="${smi_out##*,}"
        mib="${mib//[[:space:]]/}"
        if [[ -z "${GPU_VRAM_GIB}" && "${mib}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
          GPU_VRAM_GIB="$(awk -v m="${mib}" 'BEGIN { printf "%.1f", m / 1024.0 }')"
        fi
        EFF_BACKEND="cuda"
        return 0
      fi
    fi
  fi

  if [[ "${EFF_BACKEND}" == "cuda" ]]; then
    GPU_NAME="NVIDIA CUDA (forced)"
    echo "warning: nvidia-smi is missing or found no GPU, so the CUDA build is installed without checking your GPU." >&2
    echo "warning: chonk needs nvidia-smi to size a launch. Fix the NVIDIA driver, or pass --vram-gib to chonk." >&2
    return 0
  fi

  if command -v vulkaninfo >/dev/null 2>&1 || ls /dev/dri/renderD* >/dev/null 2>&1; then
    EFF_BACKEND="vulkan"
    GPU_NAME="AMD/Intel Vulkan GPU"
    return 0
  fi

  echo "error: could not detect NVIDIA CUDA (nvidia-smi) or Vulkan GPU. Re-run with --backend cuda or --backend vulkan." >&2
  exit 1
}

detect_hardware

if [[ "${VERSION}" == "latest" ]]; then
  DOWNLOAD_BASE="https://github.com/${REPO}/releases/latest/download"
else
  DOWNLOAD_BASE="https://github.com/${REPO}/releases/download/${VERSION}"
fi

SUMS_URL="${DOWNLOAD_BASE}/SHA256SUMS.txt"
TARGET_SUFFIX="linux-x64-${EFF_BACKEND}.tar.gz"
SHIM_PATH="${BIN_LINK_DIR}/chonk"

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "[dry-run] repo=${REPO} version=${VERSION}"
  echo "[dry-run] backend=${EFF_BACKEND} gpu='${GPU_NAME}' vram_gib=${GPU_VRAM_GIB:-unknown}"
  echo "[dry-run] sha256sums_url=${SUMS_URL}"
  echo "[dry-run] asset_pattern=chonk-*-${TARGET_SUFFIX}"
  echo "[dry-run] install_dir=${INSTALL_DIR}"
  echo "[dry-run] shim_path=${SHIM_PATH}"
  echo "chonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --preset auto"
  exit 0
fi

fetch_file() {
  local url="$1"
  local out="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "${out}" "${url}"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "${out}" "${url}"
  else
    echo "error: curl or wget is required" >&2
    exit 1
  fi
}

compute_sha256() {
  local file="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${file}" | awk '{ print tolower($1) }'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${file}" | awk '{ print tolower($1) }'
  else
    echo "error: sha256sum or shasum is required for verification" >&2
    exit 1
  fi
}

PY_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PY_BIN}" >/dev/null 2>&1; then
  if command -v python >/dev/null 2>&1; then
    PY_BIN="python"
  else
    echo "error: python3 is required to run chonk_launch.py" >&2
    exit 1
  fi
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf -- "${TMP_DIR}"' EXIT

SUMS_FILE="${TMP_DIR}/SHA256SUMS.txt"
echo "Fetching checksum manifest from ${SUMS_URL}..."
fetch_file "${SUMS_URL}" "${SUMS_FILE}"

TARGET_SUFFIX_ESC="${TARGET_SUFFIX//./\\.}"
MATCH_LINES="$(grep -E "^[0-9a-fA-F]{64}[[:space:]]+\*?chonk-[A-Za-z0-9._-]+-${TARGET_SUFFIX_ESC}$" "${SUMS_FILE}" || true)"
MATCH_COUNT="$(printf '%s\n' "${MATCH_LINES}" | sed '/^$/d' | wc -l | tr -d '[:space:]')"
if [[ "${MATCH_COUNT}" -ne 1 ]]; then
  echo "error: expected exactly 1 entry matching '*${TARGET_SUFFIX}' in ${SUMS_URL}, found ${MATCH_COUNT}" >&2
  exit 1
fi
MATCH_LINE="$(printf '%s\n' "${MATCH_LINES}" | head -n 1)"

EXPECTED_SHA="$(awk '{ print tolower($1) }' <<<"${MATCH_LINE}")"
ASSET_NAME="$(awk '{ sub(/^\*/, "", $2); print $2 }' <<<"${MATCH_LINE}")"
if [[ "${ASSET_NAME}" == *".."* || "${ASSET_NAME}" == *"/"* || "${ASSET_NAME}" == *"\\"* ]]; then
  echo "error: unsafe asset filename in manifest: ${ASSET_NAME}" >&2
  exit 1
fi
ASSET_URL="${DOWNLOAD_BASE}/${ASSET_NAME}"
ARCHIVE_PATH="${TMP_DIR}/${ASSET_NAME}"

echo "Downloading ${ASSET_URL}..."
fetch_file "${ASSET_URL}" "${ARCHIVE_PATH}"

ACTUAL_SHA="$(compute_sha256 "${ARCHIVE_PATH}")"
if [[ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]]; then
  echo "error: SHA256 mismatch for ${ASSET_NAME}! expected=${EXPECTED_SHA} actual=${ACTUAL_SHA}" >&2
  exit 1
fi
echo "SHA256 verified: ${ACTUAL_SHA}"

EXTRACT_DIR="${TMP_DIR}/extract"
mkdir -p "${EXTRACT_DIR}"
tar -xzf "${ARCHIVE_PATH}" -C "${EXTRACT_DIR}"

BUNDLE_ROOT="$(find "${EXTRACT_DIR}" -mindepth 1 -maxdepth 2 -name "chonk_launch.py" -printf '%h\n' | head -n 1 || true)"
if [[ -z "${BUNDLE_ROOT}" || ! -x "${BUNDLE_ROOT}/bin/llama-server" ]]; then
  echo "error: unexpected archive structure in ${ASSET_NAME}" >&2
  exit 1
fi

# Re-check right before atomic staged upgrade: the download can take a while.
check_install_dir "${INSTALL_DIR}" || exit 2
INSTALL_PARENT="$(dirname -- "${INSTALL_DIR}")"
mkdir -p "${INSTALL_PARENT}" "${BIN_LINK_DIR}"
STAGE_DIR="${INSTALL_DIR}.stage.$$"
BACKUP_DIR="${INSTALL_DIR}.bak.$$"
SHIM_TMP="${SHIM_PATH}.tmp.$$"
rm -rf -- "${STAGE_DIR}" "${BACKUP_DIR}" "${SHIM_TMP}"

rollback_install() {
  rm -rf -- "${STAGE_DIR}" "${SHIM_TMP}"
  if [[ -d "${BACKUP_DIR}" ]]; then
    rm -rf -- "${INSTALL_DIR}"
    mv "${BACKUP_DIR}" "${INSTALL_DIR}" || true
  fi
}

cp -a "${BUNDLE_ROOT}" "${STAGE_DIR}"
printf 'chonk.cpp %s %s\n' "${VERSION}" "${EFF_BACKEND}" > "${STAGE_DIR}/${INSTALL_MARKER}"
if [[ ! -x "${STAGE_DIR}/bin/llama-server" || ! -f "${STAGE_DIR}/chonk_launch.py" ]]; then
  rm -rf -- "${STAGE_DIR}"
  echo "error: staged bundle verification failed" >&2
  exit 1
fi

cat > "${SHIM_TMP}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
INSTALL_DIR="${INSTALL_DIR}"
DEFAULT_BACKEND="${EFF_BACKEND}"
export LD_LIBRARY_PATH="\${INSTALL_DIR}/bin\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
HAS_BACKEND=0
for arg in "\$@"; do
  if [[ "\${arg}" == "--backend" || "\${arg}" == --backend=* ]]; then
    HAS_BACKEND=1
    break
  fi
done
EXTRA_BACKEND=()
if [[ "\${HAS_BACKEND}" -eq 0 ]]; then
  EXTRA_BACKEND=("--backend" "\${DEFAULT_BACKEND}")
  if [[ "\${DEFAULT_BACKEND}" == "vulkan" ]]; then
    export LLAMA_NEMOCHONK_GDP3=0
  fi
fi
exec "${PY_BIN}" -B "\${INSTALL_DIR}/chonk_launch.py" --bin-dir "\${INSTALL_DIR}/bin" "\${EXTRA_BACKEND[@]}" "\$@"
EOF
chmod +x "${SHIM_TMP}"

if [[ -e "${INSTALL_DIR}" ]]; then
  mv "${INSTALL_DIR}" "${BACKUP_DIR}" || { rm -rf -- "${STAGE_DIR}" "${SHIM_TMP}"; exit 1; }
fi
if ! mv "${STAGE_DIR}" "${INSTALL_DIR}" || ! mv -f "${SHIM_TMP}" "${SHIM_PATH}"; then
  rollback_install
  echo "error: install promotion failed; previous installation restored" >&2
  exit 1
fi
rm -rf -- "${BACKUP_DIR}"

echo ""
echo "Installed chonk.cpp (${EFF_BACKEND}, GPU: ${GPU_NAME}, ${GPU_VRAM_GIB:-unknown} GiB) to ${INSTALL_DIR}"
echo "CLI shim installed at ${SHIM_PATH}"
if [[ ":${PATH}:" != *":${BIN_LINK_DIR}:"* ]]; then
  echo "Add ${BIN_LINK_DIR} to PATH if needed:"
  echo "  export PATH=\"${BIN_LINK_DIR}:\$PATH\""
fi
echo ""
echo "Run with 1 line:"
echo "chonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --preset auto"
