<div align="center">

# MAGI-2 Dual-Spark (482B NVFP4)

**Sub-10-Minute Cold End-to-End Inference for Full-Size 482B `sand-ai/MAGI-2` (Video + 44.1 kHz Stereo Audio) on `2× NVIDIA DGX Spark (GB10 sm_121a)`**

[![Built by SandBase](https://img.shields.io/badge/Built%20by-SandBase-F59E0B?style=flat-square)](https://www.sandbase.ai)
[![Model](https://img.shields.io/badge/Model-MAGI--2%20482B%20NVFP4-10B981?style=flat-square)](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4)
[![Speedup](https://img.shields.io/badge/Cold%20End--to--End-7.00%20min%20(9.69x)-3B82F6?style=flat-square)](#bare-metal-benchmark-results)
[![License](https://img.shields.io/badge/License-Apache%202.0-slate?style=flat-square)](LICENSE)

</div>

---

## Top Demo — Full 482B MAGI-2 Generated on `2× DGX Spark` in `7m 18s` Cold

<div align="center">

![MAGI-2 482B NVFP4 Red Fox Demo generated in 7m 18s cold on 2x DGX Spark](assets/demo_red_fox_7m18s.gif)

**Prompt (`seed=42`, `896×512 @ 12.5fps`, `5.2s`, 16 steps, CFG-free + 44.1 kHz stereo audio):**  
*"A cinematic tracking shot of a red fox running across fresh sparkling snow at golden sunrise, tall pine trees in the background, crisp crunching footsteps in the snow and gentle morning wind."*

| Watch with Full 44.1 kHz Stereo Audio | Description |
|---|---|
| **[Original Output Video (`demo_red_fox_7m18s.mp4`)](https://github.com/sandbaseai/magi2-dual-spark/releases/download/v0.1.0/demo_red_fox_7m18s.mp4)** (`1.7 MB`) | Unedited `v2c` (2-slice FP4) output from `2× DGX Spark` — **`7.30 min` cold / `7.00 min` warm**, `SSIM 0.9187`, `44.1 kHz` stereo snow footsteps & morning wind |
| **[5 Innovations + Live Demo Video (`magi2_optimization_showcase.mp4`)](https://github.com/sandbaseai/magi2-dual-spark/releases/download/v0.1.0/magi2_optimization_showcase.mp4)** (`1080p`) | 16-second technical highlight reel of the 5 loading & compute optimizations (`67m 48s → 7m 00s`, `9.69×`) + embedded live 482B output |

</div>

### Visual Parity Audit: `v1` Baseline (`67m 48s`) vs. `v2c` Dual-Spark (`7m 18s`, `9.29×` faster)

<div align="center">

![Side-by-side comparison: v1 Single Spark 67m48s vs v2c Dual Spark 7m18s](assets/magi2_v1_vs_v2c_compare.gif)

<sub>**Left:** `v1` Single DGX Spark (`67m 48s`, BF16 dequant, 16-step dense) &nbsp;|&nbsp; **Right:** `v2c` Dual DGX Spark (`7m 18s` cold, native `sm_121a` 2-slice FP4 + `AGY-Hybrid`, **`SSIM = 0.9187`**, **`PSNR = 26.96 dB`**)</sub>

</div>

---

## Bare-Metal Benchmark Results

Measured end-to-end on **`2× NVIDIA DGX Spark (GB10 sm_121a, 121 GiB unified LPDDR5X each)`** wired via a **0.5m QSFP56 200GbE ConnectX-7 passive DAC (Dual-Rail RoCEv2)**. Every run uses the identical prompt, `seed=42`, full `277.81 GiB` 482B NVFP4 weights, and 16 diffusion steps (zero pruning, zero distillation changes):

| Version | Hardware & Parallelism | Phase 1 Encode (`Qwen3.5-27B`, Cold) | Phase 2 Load (`482B`, Cold) | Phase 2 Denoise (16 Steps) | Phase 3 Decode (Video + Audio) | **Total Cold** | **Total Warm** | Cold Speedup | Quality vs. `v1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`v1` Baseline** | `1× DGX Spark` (`SingleCardPro6000`) | ~540s (~9m) | 307.2s | ~3,120s (~52m) | ~60s | **67m 48s** (4,068s) | ~62m 40s | `1.00×` | Reference (`SSIM 1.000`) |
| **`v2a` Diagnostic** | `2× DGX Spark` (`EP=2 + SP=2`, buffered I/O) | 357.0s | 743.0s | 1,604.8s (26.75m) | — | ~45m | ~33m | `~1.5×` | Page-cache thrash baseline |
| **`v2c` High-Precision (Default)** | **`2× DGX Spark` (`EP=2 + SP=2`, 2-slice FP4)** | **17.3s** (`load 9.1s + enc 1.7s`) | **17.8s** (`88.8 GiB`) | **391.9s** (**6.53m**, avg `24.5s/step`) | **10.7s** | **7.30 min** (`438.0s`) | **7.00 min** (`419.9s`) | **`9.29×`** | **SSIM `0.9187` / PSNR `26.96 dB`** |
| **`v2b` Max-Speed** | **`2× DGX Spark` (`EP=2 + SP=2`, 1-slice FP4)** | **15.3s** (`load 8.9s + enc 1.2s`) | **17.7s** (`88.8 GiB`) | **373.8s** (**6.23m**, avg `23.4s/step`) | **12.7s** | **7.00 min** (`419.7s`) | **6.70 min** (`401.7s`) | **`9.69×`** | **SSIM `0.9105` / PSNR `26.94 dB`** |

- **Thermal & Memory Envelope**: `90.5 GB` GPU allocation per Spark (`~114 / 121 GiB` peak unified RAM, **`Swap: 0B`** on Rank 0, zero OOM), **`~56.6 W`** per node at **`64°C`**.
- Raw per-step timing logs are archived in [`benchmarks/v2c_cold_odirect_2slice_agy16.json`](benchmarks/v2c_cold_odirect_2slice_agy16.json) and [`benchmarks/v2b_cold_odirect_1slice_agy16.json`](benchmarks/v2b_cold_odirect_1slice_agy16.json).

---

## Five Core Loading & Compute Innovations

<div align="center">

![Five Loading and Compute Innovations](assets/architecture_5_innovations.png)

</div>

1. **Zero-Copy 4-Thread `O_DIRECT` Straight into CUDA Pinned Ring Buffers (`8.76 GiB/s`, `42×` cold load speedup)**
   - On 121 GiB unified-memory GB10 nodes, buffered `safetensors` / page-cached I/O thrashes the Linux page cache and collapses NVMe throughput to `112 MB/s` (`743s` cold load).
   - [`engine.py`](src/magi2_dual_spark/engine.py) uses 4-thread `os.preadv` with `O_DIRECT` directly into 4096-byte-aligned `cudaHostAlloc` pinned buffers (`data_ptr % 4096 == 0`) — zero `mmap/munmap` TLB shootdowns, zero CPU `memcpy` — plus **Layer-0 Early Prefetch** that pre-fills all 3 host ring slots while the GPU runs the 16 resident MoE layers.
   - `88.8 GiB` Transformer cold load dropped from **`743s` → `14.4–17.8s`**.

2. **Cold Phase 1 `Qwen3.5-27B` Acceleration (`357s → 10.1–17.3s`, `21×–35×` speedup)**
   - Replaced single-threaded `transformers.from_pretrained().to(device)` with our 4-thread Zero-Copy `O_DIRECT` shard loader (`55 GiB` loaded in **`8.94s`**) and wired `fla-core==0.6.2` Triton `chunk_gated_delta_rule` kernels (`1.20s` prompt encode).

3. **Native Blackwell `sm_121a` `mxf4nvf4` FP4 Tensor Core Grouped MoE (`3.8×–5.9×` MoE kernel speedup)**
   - Ported all 3 Blackwell `sm_120a` CUDA extensions (`sm120_quant`, `sm120_moe_grouped`, `sm120_attn_mhc`) to **`sm_121a` + C++20** ([`patches/rba-magi2-sm121a.patch`](patches/rba-magi2-sm121a.patch)).
   - Eliminated `single_pro6000.py`'s `864 GiB/step` BF16 dequantization (`262.7 ms/part`) via direct `mma.sync.aligned.kind::mxf4nvf4` execution:
     - **2-slice residual NVFP4** (default): **`69.7 ms/part`** (`3.77×`, `0.99993` cosine vs BF16 — only +18s end-to-end!)
     - **1-slice standard NVFP4** (`--one-slice`): **`44.7 ms/part`** (`5.88×`, `0.99301` cosine vs BF16)

4. **Dual-Spark `EP=2 + Ulysses SP=2` over Dual-Rail 200GbE ConnectX-7 RoCEv2**
   - Splits the 8 pre-partitioned MoE parts evenly across two Sparks (`part_0..3` on Rank 0, `part_4..7` on Rank 1 = `3.375 GiB/layer/node`), expanding resident MoE capacity `4×` (`4/36` → **`16/36` layers pinned in unified RAM**) while cutting per-node NVMe streaming in half and doubling FP4 Tensor Core throughput.

5. **SM121-Native `AGY-Hybrid` Sharded Video KV Step-Caching (`skip 8/16`, zero FA4 / `cache-dit` dependency)**
   - Implemented `SM121ShardedKV` directly over `sm120_attn_mhc` (cuDNN 9.19 zero-copy GQA + PDL sinks), skipping 8/16 video diffusion blocks (`7.8–10.1s/step`) while preserving full 16-step audio generation and Log-SNR video residual correction (`SSIM = 0.9187`).

---

## Repository Structure

```text
magi2-dual-spark/
├── assets/                                   # Demo MP4, animated GIF previews, and 1080p innovations showcase
├── benchmarks/                               # Verbatim per-step JSON telemetry (v2b 1-slice & v2c 2-slice)
├── patches/
│   └── rba-magi2-sm121a.patch                # Blackwell sm_120a -> sm_121a + C++20 CUDA kernel port
├── scripts/
│   ├── download_weights.py                   # Resumable multi-stream downloader for 482B NVFP4 + companions (~342 GB)
│   ├── setup_gb10_env.sh                     # Reproducible GB10 node setup (patch, pydeps, fla-core, SDPA shim, self-test)
│   ├── run_dual_spark.py                     # CLI entrypoint
│   └── launch_dual_spark.sh                  # Dual-Spark 200GbE ConnectX-7 RoCEv2 launcher
└── src/magi2_dual_spark/
    ├── engine.py                             # Core Dual-Spark O_DIRECT + sm_121a NVFP4 + SM121 AGY-Hybrid engine
    └── flash_attn_shim.py                    # Zero-build PyTorch SDPA shim for GB10 aarch64
```

---

## Quick Start (`2× NVIDIA DGX Spark`)

### 1. Clone & Setup on Both Sparks

```bash
git clone https://github.com/sandbaseai/magi2-dual-spark.git
cd magi2-dual-spark

# Run on BOTH Rank 0 and Rank 1 (compiles & self-tests all 3 sm_121a CUDA extensions)
bash scripts/setup_gb10_env.sh
```

### 2. Download Full-Size 482B NVFP4 Weights (~342 GB) & Mirror to Rank 1

```bash
# On Rank 0 (~342 GB total: 277.81 GiB 482B NVFP4 + 56 GB Qwen3.5-27B + VAEs)
MAGI2_CKPT_ROOT=./ckpt-482b python3 scripts/download_weights.py

# Mirror RBA-MAGI-2-NVFP4 + VAEs to Rank 1 over 200GbE (~5 min at ~860 MB/s)
rsync -ah --info=progress2 ckpt-482b/RBA-MAGI-2-NVFP4 ckpt-482b/vae ckpt-482b/turbo_vae ckpt-482b/ear_vae \
  spark@<RANK1_200GBE_IP>:~/magi2-dual-spark/ckpt-482b/
```

### 3. Run Cold End-to-End Generation (`~7.30 min` 2-slice / `~7.00 min` 1-slice)

```bash
# Recommended high-precision 2-slice mode (7.30 min cold, SSIM 0.9187)
RANK0_HOST=spark@<RANK0_HOST> \
RANK1_HOST=spark@<RANK1_HOST> \
MASTER_ADDR=<RANK0_ROCE_IP> \
PROMPT="A cinematic tracking shot of a red fox running across fresh sparkling snow at golden sunrise, tall pine trees in the background, crisp crunching footsteps in the snow and gentle morning wind." \
bash scripts/launch_dual_spark.sh

# Optional max-speed 1-slice mode (7.00 min cold, SSIM 0.9105):
EXTRA_ARGS="--one-slice" RANK0_HOST=... RANK1_HOST=... MASTER_ADDR=... bash scripts/launch_dual_spark.sh
```

---

## Credits & Upstream Projects

- **Model**: [Sand.ai `MAGI-2`](https://huggingface.co/sand-ai) (Full-Size 482B joint video + audio diffusion)
- **NVFP4 Checkpoint & Base Blackwell Kernels**: [`DAGroup-PKU/RBA-MAGI-2`](https://github.com/DAGroup-PKU/RBA-MAGI-2) & [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4)
- **Engineering & Dual-Spark Engine**: [SandBase (`sandbase.ai`)](https://www.sandbase.ai) — unified models, data APIs & sandboxes for AI agents.

## License

Apache-2.0 — see [LICENSE](LICENSE). Upstream model weights and third-party components retain their respective licenses.
