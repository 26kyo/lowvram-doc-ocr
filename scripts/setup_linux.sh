#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      echo "Usage: bash scripts/setup_linux.sh [--dry-run]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This setup script targets Linux and WSL2 only (detected $(uname -s))." >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 0 ]] && ! command -v uv >/dev/null 2>&1; then
  echo "Missing 'uv'. Install it via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

if ! command -v pdftoppm >/dev/null 2>&1; then
  echo "Note: 'pdftoppm' not found. For PDF inputs on Ubuntu/Debian/WSL, run: sudo apt install -y poppler-utils"
fi

ver_ge() {
  awk -v a="$1" -v b="$2" 'BEGIN {
    split(a, pa, "."); split(b, pb, ".");
    va = (pa[1] + 0) * 1000 + (pa[2] + 0);
    vb = (pb[1] + 0) * 1000 + (pb[2] + 0);
    exit (va >= vb ? 0 : 1);
  }'
}

INDEX_URL="https://download.pytorch.org/whl/cpu"
TORCH_SPEC="torch>=2.5.0"
GPU_DESC="CPU-only"

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+\.[0-9]+$' || true)"
  MAX_CAP="$(printf '%s\n' "$CAPS" | sort -V | tail -n1)"
  MIN_CAP="$(printf '%s\n' "$CAPS" | sort -V | head -n1)"
  DRIVER_CUDA="$(nvidia-smi | grep -oE 'CUDA Version: [0-9]+\.[0-9]+' | head -n1 | awk '{print $3}')"
  DRIVER_CUDA="${DRIVER_CUDA:-0.0}"

  if [[ -n "$MIN_CAP" && -n "$MAX_CAP" ]] && ver_ge "$MAX_CAP" "10.0" && ! ver_ge "$MIN_CAP" "7.0"; then
    echo "Warning: mixed Pascal (sm_6x) and Blackwell (sm_100+) GPUs detected; targeting Blackwell (use --device or CUDA_VISIBLE_DEVICES as needed)."
  fi

  if [[ -z "$MAX_CAP" ]]; then
    echo "Warning: nvidia-smi found but failed to parse compute capability; falling back to CPU wheel."
  elif ver_ge "$MAX_CAP" "10.0"; then
    INDEX_URL="https://download.pytorch.org/whl/cu128"
    TORCH_SPEC="torch>=2.7.0"
    GPU_DESC="NVIDIA Blackwell (compute_cap=${MAX_CAP}, driver_cuda=${DRIVER_CUDA})"
    if ! ver_ge "$DRIVER_CUDA" "12.8"; then
      echo "Warning: Blackwell (sm_120) expects NVIDIA driver CUDA >= 12.8 (detected ${DRIVER_CUDA}). Update the host NVIDIA driver if kernels fail."
    fi
  elif ver_ge "$MAX_CAP" "7.0"; then
    if ver_ge "$DRIVER_CUDA" "12.8"; then
      INDEX_URL="https://download.pytorch.org/whl/cu128"
      TORCH_SPEC="torch>=2.7.0"
    elif ver_ge "$DRIVER_CUDA" "12.6"; then
      INDEX_URL="https://download.pytorch.org/whl/cu126"
      TORCH_SPEC="torch>=2.6.0"
    elif ver_ge "$DRIVER_CUDA" "12.4"; then
      INDEX_URL="https://download.pytorch.org/whl/cu124"
      TORCH_SPEC="torch>=2.5.0"
    elif ver_ge "$DRIVER_CUDA" "12.1"; then
      INDEX_URL="https://download.pytorch.org/whl/cu121"
      TORCH_SPEC="torch>=2.5.0"
    else
      echo "Error: NVIDIA driver CUDA >= 12.1 is required (detected ${DRIVER_CUDA}). Please update your Linux/Windows NVIDIA driver." >&2
      exit 1
    fi
    GPU_DESC="NVIDIA Volta/Turing/Ampere/Ada/Hopper (compute_cap=${MAX_CAP}, driver_cuda=${DRIVER_CUDA})"
  elif ver_ge "$MAX_CAP" "6.0"; then
    INDEX_URL="https://download.pytorch.org/whl/cu124"
    TORCH_SPEC="torch==2.6.0"
    GPU_DESC="NVIDIA Pascal (compute_cap=${MAX_CAP}, driver_cuda=${DRIVER_CUDA})"
  else
    echo "Warning: compute_cap=${MAX_CAP} (< 6.0) is unsupported by modern CUDA PyTorch; using CPU wheel."
  fi
elif [[ -e /dev/kfd ]] || command -v rocm-smi >/dev/null 2>&1; then
  INDEX_URL="https://download.pytorch.org/whl/rocm6.2"
  TORCH_SPEC="torch>=2.5.0"
  GPU_DESC="AMD ROCm"
fi

echo "Detected: ${GPU_DESC}"
echo "Target PyTorch: ${TORCH_SPEC} from ${INDEX_URL}"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Would run: uv sync && uv pip install --upgrade \"${TORCH_SPEC}\" --index-url \"${INDEX_URL}\" && uv run lowvram-ocr doctor"
  exit 0
fi

uv sync
uv pip install --upgrade "$TORCH_SPEC" --index-url "$INDEX_URL"
uv run lowvram-ocr doctor
