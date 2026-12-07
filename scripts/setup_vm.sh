#!/usr/bin/env bash
# Set up a GPU VM (Ubuntu, NVIDIA driver preinstalled) for OxideNET training.
#
#   git clone https://github.com/alexchartrand/oxidenet.git && cd oxidenet
#   scripts/setup_vm.sh
#
# Installs system packages, Rust and uv, and the Python environment with CUDA PyTorch.
# Copy the training data into output/ separately. Safe to re-run.
set -euo pipefail

cd "$(dirname "$0")/.."
step() { printf '\n==> %s\n' "$*"; }

step "System packages"
# Containers often run as root without sudo installed.
SUDO=""
if [[ $EUID -ne 0 ]]; then SUDO="sudo"; fi
export DEBIAN_FRONTEND=noninteractive
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq build-essential pkg-config curl git tmux rsync

step "Rust"
if ! command -v cargo >/dev/null && [[ ! -x "$HOME/.cargo/bin/cargo" ]]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
fi
export PATH="$HOME/.cargo/bin:$PATH"
cargo --version

step "uv"
if ! command -v uv >/dev/null && [[ ! -x "$HOME/.local/bin/uv" ]]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

step "GPU driver"
REQUIRED_CUDA="13.2"
if command -v nvidia-smi >/dev/null; then
    DRIVER_CUDA="$(nvidia-smi | grep -oP 'CUDA (UMD )?Version: \K[0-9.]+' || true)"
    echo "driver supports CUDA ${DRIVER_CUDA:-unknown}"
    if [[ -n "$DRIVER_CUDA" ]] && [[ "$(printf '%s\n' "$REQUIRED_CUDA" "$DRIVER_CUDA" | sort -V | head -n1)" != "$REQUIRED_CUDA" ]]; then
        echo "WARNING: the cu132 PyTorch wheels need a driver supporting CUDA >= $REQUIRED_CUDA;" \
             "upgrade the NVIDIA driver or PyTorch will fall back to CPU" >&2
    fi
else
    echo "WARNING: nvidia-smi not found; no NVIDIA driver installed?" >&2
fi

step "Python environment (PyTorch cu132 + Rust extension)"
uv sync --extra cu132
mkdir -p output

step "Check"
uv run python -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
ls -lh output/*.oxg 2>/dev/null || echo "no .oxg in output/ yet: copy one there from your computer"

cat <<'EOF'

Done. Start training in tmux so it survives SSH disconnects:
  tmux new -s train
  uv run python -m oxidenet.main --data output/otb.oxg --epochs 10
(detach: Ctrl-b d, reattach: tmux attach -t train)
EOF
