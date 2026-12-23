#!/bin/sh
# 1-line public installer for chonk.cpp prebuilt Linux binaries (CUDA or Vulkan). Plain POSIX sh.
# Example:
#   curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/V3sr/chonk.cpp/main/scripts/install.sh | sh -s -- --check-only
set -eu

REPO="${CHONK_REPO:-V3sr/chonk.cpp}"
VERSION="${CHONK_VERSION:-latest}"
BACKEND="${CHONK_BACKEND:-auto}"
INSTALL_DIR="${CHONK_INSTALL_DIR:-${HOME}/.local/share/chonk}"
BIN_LINK_DIR="${CHONK_BIN_DIR:-${HOME}/.local/bin}"
GPU_VRAM_GIB="${CHONK_VRAM_GIB:-}"
GPU_NAME="unknown"
PY_BIN="${PYTHON_BIN:-python3}"
DRY_RUN=0
CHECK_ONLY=0
INSTALL_MARKER=".chonk-install"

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
  --check-only                 Check this machine (OS, tools, Python, GPU) without downloading
  -h, --help                   Show help
EOF
}

fail() {
  echo "error: $1" >&2
  exit "${2:-1}"
}

# The install dir gets `rm -rf`'d on (re)install, so refuse anything that isn't
# clearly ours: empty, /, $HOME or one of its parents, a non-directory, or a
# non-empty directory without our marker file. Installs made before the marker
# existed are recognised by chonk_launch.py + bin/llama-server.
check_install_dir() {
  if [ -z "$1" ]; then
    echo "error: install dir is empty" >&2
    return 1
  fi
  resolved="$(realpath -m -- "$1" 2>/dev/null || printf '%s' "$1")"
  home_resolved="$(realpath -m -- "${HOME:-/}" 2>/dev/null || printf '%s' "${HOME:-/}")"
  case "${home_resolved}/" in
    "${resolved%/}"/*)
      echo "error: refusing to use '$1' (${resolved}) as install dir: it is / or your home directory (or a parent of it)" >&2
      return 1 ;;
  esac
  if [ -e "${resolved}" ] && [ ! -d "${resolved}" ]; then
    echo "error: install dir '$1' exists and is not a directory" >&2
    return 1
  fi
  if [ -d "${resolved}" ] && [ -n "$(ls -A -- "${resolved}" 2>/dev/null)" ] \
    && [ ! -f "${resolved}/${INSTALL_MARKER}" ] \
    && { [ ! -f "${resolved}/chonk_launch.py" ] || [ ! -e "${resolved}/bin/llama-server" ]; }; then
    echo "error: install dir '$1' is not empty and doesn't look like a chonk install; refusing to delete it. Pick another --install-dir or remove it yourself." >&2
    return 1
  fi
  return 0
}

detect_hardware() {
  if [ "${BACKEND}" = "vulkan" ]; then
    GPU_NAME="Vulkan GPU"
    return 0
  fi

  if [ "${DRY_RUN}" -eq 1 ]; then
    BACKEND="cuda"
    GPU_NAME="DryRun-GPU (${BACKEND})"
    return 0
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    smi_out="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits 2>/dev/null)" || smi_out=""
    if [ -n "${smi_out}" ]; then
      smi_out="$(printf '%s\n' "${smi_out}" | head -n 1)"
      GPU_NAME="${smi_out%%,*}"
      mib="$(printf '%s' "${smi_out##*,}" | tr -d '[:space:]')"
      case "${mib}" in
        ''|*[!0-9.]*) ;;
        *) GPU_VRAM_GIB="${GPU_VRAM_GIB:-$(awk -v m="${mib}" 'BEGIN { printf "%.1f", m / 1024.0 }')}" ;;
      esac
      BACKEND="cuda"
      return 0
    fi
  fi

  if [ "${BACKEND}" = "cuda" ]; then
    GPU_NAME="NVIDIA CUDA (forced)"
    echo "warning: nvidia-smi is missing or found no GPU, so the CUDA build is installed without checking your GPU." >&2
    echo "warning: chonk needs nvidia-smi to size a launch. Fix the NVIDIA driver, or pass --vram-gib to chonk." >&2
    return 0
  fi

  if command -v vulkaninfo >/dev/null 2>&1 || ls /dev/dri/renderD* >/dev/null 2>&1; then
    BACKEND="vulkan"
    GPU_NAME="AMD/Intel Vulkan GPU"
    return 0
  fi

  fail "could not detect NVIDIA CUDA (nvidia-smi) or Vulkan GPU. Re-run with --backend cuda or --backend vulkan."
}

# Everything the install needs, before the first download.
check_tools() {
  problems=0
  if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
    echo "error: curl or wget is required" >&2; problems=1
  fi
  if ! command -v sha256sum >/dev/null 2>&1 && ! command -v shasum >/dev/null 2>&1; then
    echo "error: sha256sum or shasum is required for verification" >&2; problems=1
  fi
  for tool in tar gzip awk; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
      echo "error: ${tool} is required" >&2; problems=1
    fi
  done
  command -v "${PY_BIN}" >/dev/null 2>&1 || PY_BIN="python"
  if ! "${PY_BIN}" -c 'import sys; sys.exit(sys.version_info < (3, 10) or sys.maxsize <= 2**32)' </dev/null >/dev/null 2>&1; then
    echo "error: 64-bit Python 3.10 or newer is required to run chonk (python3, or set PYTHON_BIN)" >&2; problems=1
  fi
  return "${problems}"
}

fetch_file() {
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL --retry 3 -o "$2" "$1"
  else
    wget -qO "$2" "$1"
  fi
}

compute_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{ print tolower($1) }'
  else
    shasum -a 256 "$1" | awk '{ print tolower($1) }'
  fi
}

shell_quote() {
  printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

rollback_install() {
  rm -rf -- "${STAGE_DIR}" "${SHIM_TMP}"
  if [ -d "${BACKUP_DIR}" ]; then
    rm -rf -- "${INSTALL_DIR}"
    mv "${BACKUP_DIR}" "${INSTALL_DIR}" || true
  fi
}

# Runs from the last line, so a download of this script that stops halfway does nothing.
main() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --backend|--version|--install-dir|--bin-dir|--repo|--vram-gib)
        [ $# -ge 2 ] || fail "$1 requires a value" 2
        case "$1" in
          --backend) BACKEND="$2" ;;
          --version) VERSION="$2" ;;
          --install-dir) INSTALL_DIR="$2" ;;
          --bin-dir) BIN_LINK_DIR="$2" ;;
          --repo) REPO="$2" ;;
          --vram-gib) GPU_VRAM_GIB="$2" ;;
        esac
        shift 2 ;;
      --dry-run) DRY_RUN=1; shift ;;
      --check-only) CHECK_ONLY=1; shift ;;
      -h|--help) usage; exit 0 ;;
      *)
        echo "error: unknown option '$1'" >&2
        usage >&2
        exit 2 ;;
    esac
  done

  case "${BACKEND}" in
    auto|cuda|vulkan) ;;
    *) fail "invalid --backend '${BACKEND}'; expected auto|cuda|vulkan" 2 ;;
  esac

  check_install_dir "${INSTALL_DIR}" || exit 2

  OS_NAME="$(uname -s)"
  OS_ARCH="$(uname -m)"
  if [ "${OS_NAME}" != "Linux" ] && [ "${DRY_RUN}" -eq 0 ]; then
    fail "this script installs Linux binaries (detected '${OS_NAME}'). On Windows use scripts/install.ps1. There is no macOS build."
  fi
  if [ "${OS_ARCH}" != "x86_64" ] && [ "${OS_ARCH}" != "amd64" ]; then
    fail "prebuilt Linux binaries require x86_64 (detected '${OS_ARCH}')"
  fi

  detect_hardware

  if [ "${VERSION}" = "latest" ]; then
    DOWNLOAD_BASE="https://github.com/${REPO}/releases/latest/download"
  else
    DOWNLOAD_BASE="https://github.com/${REPO}/releases/download/${VERSION}"
  fi
  SUMS_URL="${DOWNLOAD_BASE}/SHA256SUMS.txt"
  TARGET_SUFFIX="linux-x64-${BACKEND}.tar.gz"
  SHIM_PATH="${BIN_LINK_DIR}/chonk"

  if [ "${DRY_RUN}" -eq 1 ]; then
    echo "[dry-run] repo=${REPO} version=${VERSION}"
    echo "[dry-run] backend=${BACKEND} gpu='${GPU_NAME}' vram_gib=${GPU_VRAM_GIB:-unknown}"
    echo "[dry-run] sha256sums_url=${SUMS_URL}"
    echo "[dry-run] asset_pattern=chonk-*-${TARGET_SUFFIX}"
    echo "[dry-run] install_dir=${INSTALL_DIR}"
    echo "[dry-run] shim_path=${SHIM_PATH}"
    echo "chonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --preset auto"
    echo "chonk run nemochonk   # v3.0 and later: downloads the model, then starts it"
    exit 0
  fi

  check_tools || exit 1

  if [ "${CHECK_ONLY}" -eq 1 ]; then
    echo "[check] os=${OS_NAME} arch=${OS_ARCH} python=${PY_BIN}"
    echo "[check] backend=${BACKEND} gpu='${GPU_NAME}' vram_gib=${GPU_VRAM_GIB:-unknown}"
    echo "[check] install_dir=${INSTALL_DIR}"
    echo "Ready to install. Nothing was downloaded or changed."
    exit 0
  fi

  # The shim must also work from other folders.
  case "${INSTALL_DIR}" in /*) ;; *) INSTALL_DIR="$(pwd)/${INSTALL_DIR}" ;; esac

  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf -- "${TMP_DIR}"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  SUMS_FILE="${TMP_DIR}/SHA256SUMS.txt"
  echo "Fetching checksum manifest from ${SUMS_URL}..."
  fetch_file "${SUMS_URL}" "${SUMS_FILE}" || fail "could not download ${SUMS_URL}. Check the network and that release '${VERSION}' exists."

  TARGET_SUFFIX_ESC="$(printf '%s' "${TARGET_SUFFIX}" | sed 's/\./\\./g')"
  MATCH_LINE="$(grep -E "^[0-9a-fA-F]{64}[[:space:]]+\*?chonk-[A-Za-z0-9._-]+-${TARGET_SUFFIX_ESC}$" "${SUMS_FILE}" || true)"
  MATCH_COUNT="$(printf '%s\n' "${MATCH_LINE}" | sed '/^$/d' | wc -l | tr -d '[:space:]')"
  if [ "${MATCH_COUNT}" -ne 1 ]; then
    fail "expected exactly 1 entry matching '*${TARGET_SUFFIX}' in ${SUMS_URL}, found ${MATCH_COUNT}"
  fi

  EXPECTED_SHA="$(printf '%s\n' "${MATCH_LINE}" | awk '{ print tolower($1) }')"
  ASSET_NAME="$(printf '%s\n' "${MATCH_LINE}" | awk '{ sub(/^\*/, "", $2); print $2 }')"
  case "${ASSET_NAME}" in
    *..*|*/*|*\\*) fail "unsafe asset filename in manifest: ${ASSET_NAME}" ;;
  esac
  ASSET_URL="${DOWNLOAD_BASE}/${ASSET_NAME}"
  ARCHIVE_PATH="${TMP_DIR}/${ASSET_NAME}"

  echo "Downloading ${ASSET_URL}..."
  fetch_file "${ASSET_URL}" "${ARCHIVE_PATH}" || fail "could not download ${ASSET_URL}"

  ACTUAL_SHA="$(compute_sha256 "${ARCHIVE_PATH}")"
  if [ "${ACTUAL_SHA}" != "${EXPECTED_SHA}" ]; then
    fail "SHA256 mismatch for ${ASSET_NAME}! expected=${EXPECTED_SHA} actual=${ACTUAL_SHA}"
  fi
  echo "SHA256 verified: ${ACTUAL_SHA}"

  EXTRACT_DIR="${TMP_DIR}/extract"
  mkdir -p "${EXTRACT_DIR}"
  tar -xzf "${ARCHIVE_PATH}" -C "${EXTRACT_DIR}"

  BUNDLE_ROOT="${EXTRACT_DIR}"
  for hit in "${EXTRACT_DIR}"/*/chonk_launch.py; do
    if [ -f "${hit}" ]; then BUNDLE_ROOT="$(dirname -- "${hit}")"; break; fi
  done
  if [ ! -f "${BUNDLE_ROOT}/chonk_launch.py" ] || [ ! -x "${BUNDLE_ROOT}/bin/llama-server" ]; then
    fail "unexpected archive structure in ${ASSET_NAME}"
  fi

  # Re-check right before atomic staged upgrade: the download can take a while.
  check_install_dir "${INSTALL_DIR}" || exit 2
  mkdir -p "$(dirname -- "${INSTALL_DIR}")" "${BIN_LINK_DIR}"
  STAGE_DIR="${INSTALL_DIR}.stage.$$"
  BACKUP_DIR="${INSTALL_DIR}.bak.$$"
  SHIM_TMP="${SHIM_PATH}.tmp.$$"
  rm -rf -- "${STAGE_DIR}" "${BACKUP_DIR}" "${SHIM_TMP}"

  cp -a "${BUNDLE_ROOT}" "${STAGE_DIR}"
  printf 'chonk.cpp %s %s\n' "${VERSION}" "${BACKEND}" > "${STAGE_DIR}/${INSTALL_MARKER}"
  if [ ! -x "${STAGE_DIR}/bin/llama-server" ] || [ ! -f "${STAGE_DIR}/chonk_launch.py" ]; then
    rm -rf -- "${STAGE_DIR}"
    fail "staged bundle verification failed"
  fi

  cat > "${SHIM_TMP}" <<EOF
#!/bin/sh
INSTALL_DIR=$(shell_quote "${INSTALL_DIR}")
DEFAULT_BACKEND="${BACKEND}"
LD_LIBRARY_PATH="\${INSTALL_DIR}/bin\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
export LD_LIBRARY_PATH
HAS_BACKEND=0
for arg in "\$@"; do
  case "\${arg}" in --backend|--backend=*) HAS_BACKEND=1; break ;; esac
done
if [ "\${HAS_BACKEND}" -eq 0 ]; then
  if [ "\${DEFAULT_BACKEND}" = "vulkan" ]; then
    export LLAMA_NEMOCHONK_GDP3=0
  fi
  set -- --backend "\${DEFAULT_BACKEND}" "\$@"
fi
exec $(shell_quote "${PY_BIN}") -B "\${INSTALL_DIR}/chonk_launch.py" --bin-dir "\${INSTALL_DIR}/bin" "\$@"
EOF
  chmod +x "${SHIM_TMP}"

  if [ -e "${INSTALL_DIR}" ]; then
    mv "${INSTALL_DIR}" "${BACKUP_DIR}" || { rm -rf -- "${STAGE_DIR}" "${SHIM_TMP}"; exit 1; }
  fi
  if ! mv "${STAGE_DIR}" "${INSTALL_DIR}" || ! mv -f "${SHIM_TMP}" "${SHIM_PATH}"; then
    rollback_install
    fail "install promotion failed; previous installation restored"
  fi
  rm -rf -- "${BACKUP_DIR}"

  echo ""
  echo "Installed chonk.cpp (${BACKEND}, GPU: ${GPU_NAME}, ${GPU_VRAM_GIB:-unknown} GiB) to ${INSTALL_DIR}"
  echo "CLI shim installed at ${SHIM_PATH}"
  case ":${PATH}:" in
    *":${BIN_LINK_DIR}:"*) ;;
    *)
      echo "Add ${BIN_LINK_DIR} to PATH if needed:"
      echo "  export PATH=\"${BIN_LINK_DIR}:\$PATH\"" ;;
  esac
  echo ""
  if grep -q '^MODEL_PACKS' "${INSTALL_DIR}/chonk_launch.py"; then
    echo "Check this machine, then download and start a model:"
    echo "chonk doctor"
    echo "chonk run nemochonk"
  else
    echo "Run with 1 line:"
    echo "chonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview-Q8_0-MXFP4.gguf --preset auto"
  fi
}

# Sourcing the script with bash (tests) only defines the helpers above. `return` only
# succeeds there when sourced. dash also accepts it in a plain run, so ask bash only.
if [ -n "${BASH_VERSION:-}" ] && (return 0 2>/dev/null); then
  return 0
fi

main "$@"
