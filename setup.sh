#!/usr/bin/env bash
# setup.sh — AI Face Recognition Agent installer
# Installs Python venv + GPU-accelerated dependencies

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "============================================"
echo " AI Face Recognition Agent — Setup"
echo "============================================"

# ── Python environment ──────────────────────────
echo "[1/4] Creating Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel 2>&1 | tail -1

# ── Detect GPU ──────────────────────────────────
echo "[2/4] Detecting hardware..."
GPU_AVAILABLE=0
if command -v nvidia-smi &>/dev/null; then
    echo "  → NVIDIA GPU detected"
    GPU_AVAILABLE=1
elif [ -f /proc/driver/nvidia/version ]; then
    echo "  → NVIDIA driver found"
    GPU_AVAILABLE=1
else
    echo "  → No GPU detected (will use CPU)"
fi

# ── Install dependencies ────────────────────────
echo "[3/4] Installing Python packages..."
if [ "$GPU_AVAILABLE" -eq 1 ]; then
    echo "  → Installing with GPU support (onnxruntime-gpu)"
    pip install onnxruntime-gpu 2>&1 | tail -1
else
    echo "  → Installing CPU-only (onnxruntime)"
    pip install onnxruntime 2>&1 | tail -1
fi

# Install remaining deps
pip install insightface opencv-python Pillow numpy python-dotenv 2>&1 | tail -3

# ── Verify ──────────────────────────────────────
echo "[4/4] Verifying installation..."
python3 -c "
import insightface
import cv2
import numpy as np
print('  ✔ insightface', insightface.__version__)
print('  ✔ opencv-python', cv2.__version__)
print('  ✔ numpy', np.__version__)

# Check ONNX providers
import onnxruntime as ort
providers = ort.get_available_providers()
print('  ✔ ONNX providers:', ', '.join(providers))
"

echo ""
echo "============================================"
echo " Setup complete!"
echo ""
echo " Quick start:"
echo "   source .venv/bin/activate"
echo "   python face_agent.py register --label alice --image examples/alice.jpg"
echo "   python face_agent.py recognize --image examples/test.jpg"
echo "============================================"
