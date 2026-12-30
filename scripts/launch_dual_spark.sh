#!/usr/bin/env bash
# Dual NVIDIA DGX Spark (GB10 sm_121a) 200GbE ConnectX-7 RoCEv2 launcher for 482B MAGI-2 NVFP4.
#
# Example:
#   RANK0_HOST=spark-node0 RANK1_HOST=spark-node1 MASTER_ADDR=10.100.0.11 \
#   PROMPT="A cinematic tracking shot of a red fox running across fresh snow at golden sunrise..." \
#   bash scripts/launch_dual_spark.sh
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/magi2-dual-spark}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
CKPT_ROOT="${MAGI2_CKPT_ROOT:-$REPO_DIR/ckpt-482b}"
RBA_DIR="${RBA_MAGI2_DIR:-$REPO_DIR/third_party/RBA-MAGI-2}"
PYDEPS_DIR="${PYDEPS_DIR:-$REPO_DIR/pydeps}"

RANK0_HOST="${RANK0_HOST:?Set RANK0_HOST (SSH target for rank 0, e.g. spark@node0)}"
RANK1_HOST="${RANK1_HOST:?Set RANK1_HOST (SSH target for rank 1, e.g. spark@node1)}"
MASTER_ADDR="${MASTER_ADDR:?Set MASTER_ADDR (RoCEv2 IP of rank 0, e.g. 10.100.0.11)}"
MASTER_PORT="${MASTER_PORT:-29514}"

# Dual-rail 200GbE ConnectX-7 RoCEv2 defaults for NVIDIA DGX Spark
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f1np1}"
NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f1,roceP2p1s0f1}"
NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"

PROMPT="${PROMPT:-A cinematic tracking shot of a red fox running across fresh sparkling snow at golden sunrise, tall pine trees in the background, crisp crunching footsteps in the snow and gentle morning wind.}"
RESOLUTION="${RESOLUTION:-540p}"
ASPECT_RATIO="${ASPECT_RATIO:-16:9}"
FPS="${FPS:-12.5}"
SECONDS_LEN="${SECONDS_LEN:-5.0}"
STEPS="${STEPS:-16}"
SEED="${SEED:-42}"
RESIDENT_MOE="${RESIDENT_MOE:-16}"
STEP_CACHE="${STEP_CACHE:-agy_hybrid}"
EXTRA_ARGS="${EXTRA_ARGS:-}" # Pass "--one-slice" for 7.00 min max-speed mode (default: 2-slice high-precision 7.30 min)
OUTPUT="${OUTPUT:-$REPO_DIR/outputs/magi2_482b_dual_spark.mp4}"

COMMON_ENV="export MAGI2_CKPT_ROOT=$CKPT_ROOT \
  PYTHONPATH=$REPO_DIR/src:$PYDEPS_DIR:$RBA_DIR \
  PATH=$PYDEPS_DIR/bin:\$PATH \
  NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME \
  NCCL_IB_HCA=$NCCL_IB_HCA \
  NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX \
  NCCL_IB_DISABLE=0 \
  NCCL_NVLS_ENABLE=0 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"

CMD="$PYTHON_BIN -u $REPO_DIR/scripts/run_dual_spark.py \
  --config $RBA_DIR/configs/magi2.json \
  --nvfp4-dir $CKPT_ROOT/RBA-MAGI-2-NVFP4 \
  --prompt \"$PROMPT\" \
  --resolution $RESOLUTION \
  --aspect-ratio $ASPECT_RATIO \
  --fps $FPS \
  --seconds $SECONDS_LEN \
  --steps $STEPS \
  --seed $SEED \
  --resident-moe-layers $RESIDENT_MOE \
  --step-cache $STEP_CACHE \
  $EXTRA_ARGS \
  --output $OUTPUT"

echo "[launch] Rank 0: $RANK0_HOST ($MASTER_ADDR:$MASTER_PORT) | Rank 1: $RANK1_HOST"
ssh -n "$RANK1_HOST" "$COMMON_ENV MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT WORLD_SIZE=2 RANK=1 LOCAL_RANK=0; $CMD" > /tmp/magi2_rank1.log 2>&1 &
PID1=$!

ssh -n "$RANK0_HOST" "$COMMON_ENV MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT WORLD_SIZE=2 RANK=0 LOCAL_RANK=0; $CMD" 2>&1 | tee /tmp/magi2_rank0.log &
PID0=$!

wait "$PID0"
RC0=$?
wait "$PID1"
RC1=$?
echo "[launch] Finished: RC0=$RC0 RC1=$RC1 (rank1 log: /tmp/magi2_rank1.log)"
exit "$RC0"
