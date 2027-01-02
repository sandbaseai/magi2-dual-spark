#!/usr/bin/env bash
# Reproducible setup script for NVIDIA DGX Spark (GB10 sm_121a) nodes.
# Run on BOTH Spark nodes before launching dual-node inference.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RBA_DIR="$REPO_DIR/third_party/RBA-MAGI-2"
RBA_COMMIT="${RBA_COMMIT:-5243c52af6db0a2a76900c9f33326a046d5b1d72}"
PYDEPS_DIR="$REPO_DIR/pydeps"
CKPT_ROOT="${MAGI2_CKPT_ROOT:-$REPO_DIR/ckpt-482b}"

echo "[1/5] Cloning upstream DAGroup-PKU/RBA-MAGI-2 (@ ${RBA_COMMIT:0:7}) and applying Blackwell sm_121a patch..."
mkdir -p "$REPO_DIR/third_party" "$PYDEPS_DIR" "$PYDEPS_DIR/bin"
if [ ! -d "$RBA_DIR/.git" ]; then
  git clone https://github.com/DAGroup-PKU/RBA-MAGI-2.git "$RBA_DIR"
  git -C "$RBA_DIR" checkout --quiet "$RBA_COMMIT"
fi
if git -C "$RBA_DIR" apply --check "$REPO_DIR/patches/rba-magi2-sm121a.patch" 2>/dev/null; then
  git -C "$RBA_DIR" apply "$REPO_DIR/patches/rba-magi2-sm121a.patch"
elif git -C "$RBA_DIR" apply --reverse --check "$REPO_DIR/patches/rba-magi2-sm121a.patch" 2>/dev/null; then
  echo "  (sm_121a patch already applied)"
else
  echo "[ERROR] Failed to apply sm_121a patch against RBA-MAGI-2 ($(git -C "$RBA_DIR" rev-parse --short HEAD))." >&2
  echo "        Reset $RBA_DIR to $RBA_COMMIT or re-clone cleanly." >&2
  exit 1
fi

echo "[2/5] Installing isolated companion dependencies into $PYDEPS_DIR (keeps base torch/vllm intact)..."
"$PYTHON_BIN" -m pip install --no-deps --upgrade --target "$PYDEPS_DIR" \
  "transformers>=5.25.0,<6.0" "huggingface-hub>=2.4.0,<3.0" \
  "tokenizers>=0.23.1,<0.24.0" "safetensors>=0.8.0" "httpx2>=2.0.0,<3.0" \
  "flash-linear-attention==0.6.2" diffusers soundfile imageio imageio-ffmpeg

# Merge fla-core==0.6.2 (provides fla.ops.gated_delta_rule Triton kernels for Qwen3.5-27B!)
"$PYTHON_BIN" -m pip install --no-deps --upgrade --target "$PYDEPS_DIR/_fla_core_tmp" fla-core==0.6.2
cp -rn "$PYDEPS_DIR/_fla_core_tmp/fla/"* "$PYDEPS_DIR/fla/" 2>/dev/null || cp -r "$PYDEPS_DIR/_fla_core_tmp/fla/"* "$PYDEPS_DIR/fla/"
rm -rf "$PYDEPS_DIR/_fla_core_tmp"

echo "[3/5] Installing zero-build PyTorch SDPA flash_attn shim & ffmpeg symlink..."
mkdir -p "$PYDEPS_DIR/flash_attn"
cp "$REPO_DIR/src/magi2_dual_spark/flash_attn_shim.py" "$PYDEPS_DIR/flash_attn/__init__.py"

FFMPEG_BIN=$("$PYTHON_BIN" -c "import sys; sys.path.insert(0, '$PYDEPS_DIR'); import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
ln -sfn "$FFMPEG_BIN" "$PYDEPS_DIR/bin/ffmpeg"

echo "[4/5] Linking checkpoint paths (if weights exist at $CKPT_ROOT)..."
ln -sfn "$CKPT_ROOT" "$RBA_DIR/ckpt"
if [ -f "$CKPT_ROOT/ear_vae/pretrained_weight/ear_vae_44k.pyt" ]; then
  ln -sfn "$CKPT_ROOT/ear_vae/pretrained_weight/ear_vae_44k.pyt" "$CKPT_ROOT/ear_vae/ear_vae_44k.pyt"
fi

echo "[5/5] Verifying sm_121a native CUDA PTX kernels & fla.ops.gated_delta_rule..."
PYTHONPATH="$REPO_DIR/src:$PYDEPS_DIR:$RBA_DIR" "$PYTHON_BIN" -c '
import torch
import fla.ops.gated_delta_rule as gdr
from inference.backends.pro6000 import sm120_quant, sm120_moe_grouped, sm120_attn_mhc
dev = torch.device("cuda:0")
print("GPU:", torch.cuda.get_device_name(0), "cap:", torch.cuda.get_device_capability(0))
print("fla.ops:", gdr.chunk_gated_delta_rule)
assert sm120_quant._get_sm120_cuda_ext(dev) is not None, "sm120_quant compile failed"
assert sm120_moe_grouped.get_sm120_moe_ext() is not None, "sm120_moe_grouped compile failed"
assert sm120_attn_mhc._get_sm120_ext(dev) is not None, "sm120_attn_mhc compile failed"
print("ALL 3 BLACKWELL sm_121a CUDA EXTENSIONS COMPILED & VERIFIED!")
'
