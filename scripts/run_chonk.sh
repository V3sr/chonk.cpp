#!/usr/bin/env bash
set -euo pipefail

# Cross-GPU Linux launcher wrapper for chonk.cpp (sparse MoE specialist).
# Delegates VRAM tier detection, OS margin tightening (-fitt), model-family env flags,
# and rejected-knob guardrails to chonk_launch.py.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${ROOT_DIR}/chonk_launch.py" ]]; then
  LAUNCHER="${ROOT_DIR}/chonk_launch.py"
elif [[ -f "${SCRIPT_DIR}/chonk_launch.py" ]]; then
  LAUNCHER="${SCRIPT_DIR}/chonk_launch.py"
else
  LAUNCHER="${ROOT_DIR}/chonk_launch.py"
fi

if [[ -n "${CHONK_BIN_DIR:-}" ]]; then
  BIN_DIR="${CHONK_BIN_DIR}"
elif [[ -x "${ROOT_DIR}/bin/llama-server" ]]; then
  BIN_DIR="${ROOT_DIR}/bin"
elif [[ -x "${ROOT_DIR}/llama-server" ]]; then
  BIN_DIR="${ROOT_DIR}"
elif [[ -x "${ROOT_DIR}/build/bin/llama-server" ]]; then
  BIN_DIR="${ROOT_DIR}/build/bin"
else
  BIN_DIR="${ROOT_DIR}/llama_src/build/bin"
fi
MODEL_PATH="${CHONK_MODEL:-}"
DRAFT_PATH="${CHONK_DRAFT:-}"
BACKEND="${CHONK_BACKEND:-cuda}"
MODEL_FAMILY="${CHONK_MODEL_FAMILY:-auto}"
VRAM_GIB="${CHONK_VRAM_GIB:-}"
VRAM_TIER="${CHONK_VRAM_TIER:-auto}"
PORT="${CHONK_PORT:-8080}"
HOST="${CHONK_HOST:-127.0.0.1}"
THREADS="${CHONK_THREADS:-}"
N_PARALLEL="${CHONK_NP:-}"
HF_REPO=""
DRY_RUN=0
PRINT_CMD=0
JSON_OUT=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: run_chonk.sh --model PATH [options]

Options:
  -m, --model PATH          Target GGUF model path (or set CHONK_MODEL)
  -hf, --hf-repo REPO:QUANT Download the model from Hugging Face if needed
  -md, --draft PATH         Optional draft/MTP GGUF model (or set CHONK_DRAFT)
  --bin-dir PATH            Directory containing llama-server (default: ../llama_src/build/bin)
  --backend cuda|vulkan     Backend (default: cuda)
  --model-family NAME       auto|nemochonk|qwen4-moe|deepseek-moe|mixtral (default: auto)
  --vram-gib GIB            Override VRAM in GiB
  --vram-tier TIER          auto|8GB|10GB|12GB|16GB|24GB|32GB|48GB|96GB (default: auto)
  --preset NAME             auto|speed|quality|low-ram|long-ctx: tune for the detected model and GPU (default: off)
  -np, --n-parallel N       Concurrent slots (1..64)
  --host HOST               Bind host (default: 127.0.0.1)
  --port PORT               Listen port (default: 8080)
  -t, --threads N           CPU threads (default: physical cores)
  --dry-run                 Print command/env without looking at the GPU (assumes 24 GB unless --vram-gib is set)
  --print-cmd               Print command/env for the local GPU without starting the server
  --json                    Emit JSON launch plan
  --print-client-config C   Print settings for openwebui|cline|claude-code|openai and exit
  -h, --help                Show help
EOF
}

PY_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PY_BIN}" >/dev/null 2>&1; then
  PY_BIN="python"
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    -m|--model) MODEL_PATH="$2"; shift 2 ;;
    -md|--draft) DRAFT_PATH="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --model-family) MODEL_FAMILY="$2"; shift 2 ;;
    --vram-gib) VRAM_GIB="$2"; shift 2 ;;
    --vram-tier) VRAM_TIER="$2"; shift 2 ;;
    -np|--n-parallel) N_PARALLEL="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    -t|--threads) THREADS="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --print-cmd) PRINT_CMD=1; shift ;;
    --json) JSON_OUT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -hf|-hfr|--hf-repo) HF_REPO="$2"; shift 2 ;;
    -hf=*|-hfr=*|--hf-repo=*) HF_REPO="${1#*=}"; shift ;;
    # The launcher explains which option to use instead, and exits with 2.
    -hf*|--hf*) exec "${PY_BIN}" -B "${LAUNCHER}" "$@" ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -n "${HF_REPO}" ]]; then
  MODEL_ARGS=("-hf" "${HF_REPO}")
elif [[ -n "${MODEL_PATH}" ]]; then
  MODEL_ARGS=("--model" "${MODEL_PATH}")
else
  echo "error: --model PATH (or CHONK_MODEL) or -hf OWNER/REPO:QUANT is required" >&2
  exit 2
fi

ARGS=(
  "--bin-dir" "${BIN_DIR}"
  "${MODEL_ARGS[@]}"
  "--backend" "${BACKEND}"
  "--os" "linux"
  "--model-family" "${MODEL_FAMILY}"
  "--vram-tier" "${VRAM_TIER}"
  "--host" "${HOST}"
  "--port" "${PORT}"
)

# Leave --threads to the launcher (physical core count) unless the user set it.
if [[ -n "${THREADS}" ]]; then
  ARGS+=("--threads" "${THREADS}")
fi

if [[ -n "${DRAFT_PATH}" ]]; then
  ARGS+=("--draft" "${DRAFT_PATH}")
fi
if [[ -n "${VRAM_GIB}" ]]; then
  ARGS+=("--vram-gib" "${VRAM_GIB}")
fi
if [[ -n "${N_PARALLEL}" ]]; then
  ARGS+=("--n-parallel" "${N_PARALLEL}")
fi
if [[ "${DRY_RUN}" -eq 1 ]]; then
  ARGS+=("--dry-run")
fi
if [[ "${PRINT_CMD}" -eq 1 ]]; then
  ARGS+=("--print-cmd")
fi
if [[ "${JSON_OUT}" -eq 1 ]]; then
  ARGS+=("--json")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  ARGS+=("${EXTRA_ARGS[@]}")
fi

exec "${PY_BIN}" -B "${LAUNCHER}" "${ARGS[@]}"
