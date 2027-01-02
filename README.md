<div align="center">

# MAGI-2 Dual-Spark (482B NVFP4)

**Sub-10-Minute (540p) & Native 720p Full-Size 482B `sand-ai/MAGI-2` (Joint Video + 44.1 kHz Stereo Audio & Lip-Sync) on `2× NVIDIA DGX Spark (GB10 sm_121a)`**

[![Built by SandBase](https://img.shields.io/badge/Built%20by-SandBase-F59E0B?style=flat-square)](https://www.sandbase.ai)
[![Model](https://img.shields.io/badge/Model-MAGI--2%20482B%20NVFP4-10B981?style=flat-square)](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4)
[![Speedup](https://img.shields.io/badge/540p%20Cold-7.00%20min%20(9.69x)-3B82F6?style=flat-square)](#bare-metal-benchmark-results)
[![720p](https://img.shields.io/badge/720p%206s%20Warm-16.68%20min-8B5CF6?style=flat-square)](#top-demos--720p-cinema-showcase-482b-nvfp4-on-2-dgx-spark)
[![License](https://img.shields.io/badge/License-Apache%202.0-slate?style=flat-square)](LICENSE)

</div>

---

## Top Demos — 720p Cinema Showcase (Full 482B NVFP4 on `2× DGX Spark`)

All three clips below were generated in a **single warm `--batch-json` run** on `2× NVIDIA DGX Spark (GB10 sm_121a)` at **`1280×720 @ 12.5fps · 6.0s` + 44.1 kHz stereo audio** (`2-slice` native `sm_121a` NVFP4 + `SM121 AGY-Hybrid`, `16.68 min/clip`, **zero OOM, zero Swap**).

### 1. Slow-Mo Macro Splashes → Normal-Speed Lip-Sync Close-Up (`720p · 8.0s`)

<div align="center">

![720p Slow-Motion Raindrop Umbrella & Shoe Splash into Normal-Speed Lip-Sync Dialogue](assets/01_neon_rain_dialogue_v2_720p.gif)

**[Watch Full 720p MP4 with 44.1 kHz Stereo Lip-Sync Audio (`01_neon_rain_dialogue_v2_720p.mp4`)](https://github.com/sandbaseai/magi2-dual-spark/releases/download/v0.2.1/01_neon_rain_dialogue_v2_720p.mp4)**  
<sub>Three-beat single-pass generation (`94,302` tokens): macro slow-mo raindrop crown splash on clear umbrella → hard cut to slow-mo leather shoe puddle splash → hard cut back to normal-speed close-up speaking *"Four hundred eighty-two billion parameters. Two desktop boxes. Zero cloud."* with exact lip-sync and rain foley.</sub>

</div>

### 2. Forge Sparks & Quench Steam (`720p · 6.0s`) &nbsp;|&nbsp; 3. Arctic Glacier Calving (`720p · 6.0s`)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/02_blacksmith_quench_720p.gif" alt="720p Blacksmith Forge Sparks and Water Quench" width="100%" /><br/>
      <strong>2. Blacksmith Forge &amp; Cold-Water Quench (720p · 6.0s)</strong><br/>
      <a href="https://github.com/sandbaseai/magi2-dual-spark/releases/download/v0.2.1/02_blacksmith_quench_720p.mp4"><strong>Watch 720p MP4 with Stereo Foley</strong></a><br/>
      <sub>Two synced metallic hammer strikes with flying sparks → hard cut to red-hot blade cooling &amp; explosive steam hiss.</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/03_glacier_calving_720p.gif" alt="720p Arctic Glacier Calving and Emerald Wave" width="100%" /><br/>
      <strong>3. Arctic Glacier Calving &amp; Emerald Wave (720p · 6.0s)</strong><br/>
      <a href="https://github.com/sandbaseai/magi2-dual-spark/releases/download/v0.2.1/03_glacier_calving_720p.mp4"><strong>Watch 720p MP4 with Stereo Foley</strong></a><br/>
      <sub>100m turquoise glacier wall shearing into fjord with rifle-crack ice echoes → hard cut to towering translucent ocean wave surging toward camera.</sub>
    </td>
  </tr>
</table>

### 4. Continuous 20.2s 4-Cut Tokyo Rain Cinema (`540p · 20.2s`, `116K` Tokens, Zero Swap)

<div align="center">

![20.2s 4-Cut Tokyo Rain Cinema Preview](assets/01_neon_rain_tokyo_20s_v2_540p.gif)

<sub>Single-pass **20.24s** continuous generation (`896×512 @ 12.5fps`, `253` frames, `116,168–116,283` tokens, **4 hard cuts**, 44.1 kHz stereo rain foley &amp; lip-sync) on `2× DGX Spark` with zero character drift and `0B` swap (`31.18 min` denoise at optimal `resident=2/36`, prompt in [`scripts/neon_rain_20s_v2_prompt.json`](scripts/neon_rain_20s_v2_prompt.json); full MP4 scheduled for the `v1.0.0` Release).</sub>

</div>

<div align="center">

| More Media &amp; Technical Videos | Description |
|---|---|
| **[5 Loading &amp; Compute Innovations Video (`magi2_optimization_showcase.mp4`)](https://github.com/sandbaseai/magi2-dual-spark/releases/download/v0.1.0/magi2_optimization_showcase.mp4)** (`1080p`) | 16-second technical breakdown of the 5 breakthroughs (`67m 48s → 7m 00s`, `9.69×`) + embedded 482B Red Fox demo |
| **[540p Red Fox Baseline-Matched Demo (`demo_red_fox_7m18s.mp4`)](https://github.com/sandbaseai/magi2-dual-spark/releases/download/v0.1.0/demo_red_fox_7m18s.mp4)** (`7m 18s` cold) | Apples-to-apples `seed=42` clip used to audit **`SSIM = 0.9187` / `PSNR = 26.96 dB`** against the 67-minute `v1` baseline |

</div>

### Quantitative Visual Parity Audit (`540p`, `seed=42`): `v1` (`67m 48s`) vs. `v2c` (`7m 18s`, `9.29×` faster)

<div align="center">

![Side-by-side comparison: v1 Single Spark 67m48s vs v2c Dual Spark 7m18s](assets/magi2_v1_vs_v2c_compare.gif)

<sub>**Left:** `v1` Single DGX Spark (`67m 48s`, BF16 dequant, 16-step dense) &nbsp;|&nbsp; **Right:** `v2c` Dual DGX Spark (`7m 18s` cold, native `sm_121a` 2-slice FP4 + `AGY-Hybrid`, **`SSIM = 0.9187`**, **`PSNR = 26.96 dB`**)</sub>

</div>

---

## Bare-Metal Benchmark Results

Measured end-to-end on **`2× NVIDIA DGX Spark (GB10 sm_121a, 121 GiB unified LPDDR5X each)`** wired via a **0.5m QSFP56 200GbE ConnectX-7 passive DAC (Dual-Rail RoCEv2)**. Every run uses full `277.81 GiB` 482B NVFP4 weights and 16 diffusion steps (zero pruning, zero distillation changes):

| Version / Preset | Resolution &amp; Length | Phase 1 Encode (`Qwen3.5-27B`) | Phase 2 Load (`482B`) | Phase 2 Denoise (16 Steps) | Phase 3 Decode | **Total Cold** | **Total Warm** | Speedup vs. `v1` | Quality / Memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`v1` Baseline** (`1× Spark`) | `540p` (`896×512`) · `5.2s` | ~540s (~9m) | 307.2s | ~3,120s (~52m) | ~60s | **67m 48s** | ~62m 40s | `1.00×` | Reference (`SSIM 1.000`) |
| **`v2a` Diagnostic** (`2× Spark`, buffered I/O) | `540p` (`896×512`) · `5.2s` | 357.0s | 743.0s | 1,604.8s (26.75m) | — | ~45m | ~33m | `~1.5×` | Page-cache thrash baseline |
| **`v2c` High-Precision (Default)** | **`540p` (`896×512`) · `5.2s`** | **17.3s** | **17.8s** | **391.9s** (**6.53m**, `24.5s/step`) | **10.7s** | **7.30 min** | **7.00 min** | **`9.29×`** | **SSIM `0.9187` / PSNR `26.96 dB`** (`90.5 GB` alloc) |
| **`v2b` Max-Speed** (`--one-slice`) | **`540p` (`896×512`) · `5.2s`** | **15.3s** | **17.7s** | **373.8s** (**6.23m**, `23.4s/step`) | **12.7s** | **7.00 min** | **6.70 min** | **`9.69×`** | **SSIM `0.9105` / PSNR `26.94 dB`** (`90.5 GB` alloc) |
| **`v2c` 720p 6.0s** (`resident=8–10/36`) | **`720p` (`1280×720`) · `6.0s`** (`72,547` tok) | **15.8s** *(batch)* | **13.1s** *(once)* | **996.6–1,001s** (**16.6m**, `62.3s/step`) | **13.5–14.0s** | **~17.3 min** | **16.8 min** | — | **`63.5–70.3 GB` alloc, `Swap: 0B`** |
| **`v2c` 720p 8.0s** (`resident=8/36`) | **`720p` (`1280×720`) · `8.0s`** (`94,302` tok) | **15.8s** *(batch)* | **13.1s** *(once)* | **1,433.7s** (**23.9m**, `89.6s/step`) | **19.5s** | **~24.7 min** | **24.2 min** | — | **`119/121 GiB` peak, `Swap: 0B`, zero OOM** |
| **`v2c` 540p 20.2s** (`resident=2/36`) | **`540p` (`896×512`) · `20.2s`** (`116,168` tok, 4 cuts) | **16.6s** | **9.8s** | **1,870.5s** (**31.18m**, `116.9s/step`) | **24.6s** | **32.03 min** | **31.86 min** | — | **`~97/121 GiB` peak, `Swap: 0B`** *(beats `resident=6` `35.33m` denoise by avoiding >112 GiB compaction cliff)* |

- Full benchmark report & unified-memory cliff analysis: [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md) (verbatim per-step JSONs in [`benchmarks/`](benchmarks/)).
- Verify every figure in the tables above in 1 second **without a GPU or model weights**:
  ```bash
  python3 scripts/verify_benchmarks.py
  python3 -m unittest discover -s tests -v
  ```

---

## Five Core Loading & Compute Innovations

<div align="center">

![Five Loading and Compute Innovations](assets/architecture_5_innovations.png)

</div>

1. **Zero-Copy 4-Thread `O_DIRECT` Straight into CUDA Pinned Ring Buffers (`8.76 GiB/s`, `42×` cold load speedup)**
   - On 121 GiB unified-memory GB10 nodes, buffered `safetensors` / page-cached I/O thrashes the Linux page cache and collapses NVMe throughput to `112 MB/s` (`743s` cold load).
   - [`engine.py`](src/magi2_dual_spark/engine.py) uses 4-thread `os.preadv` with `O_DIRECT` directly into 4096-byte-aligned `cudaHostAlloc` pinned buffers (`data_ptr % 4096 == 0`) — zero `mmap/munmap` TLB shootdowns, zero CPU `memcpy` — plus **Layer-0 Early Prefetch** that pre-fills all 3 host ring slots while the GPU computes the resident MoE layers.
   - `88.8 GiB` Transformer cold load dropped from **`743s` → `14.2–17.8s`**.

2. **Cold Phase 1 `Qwen3.5-27B` Acceleration (`357s → 10.1–17.3s`, `21×–35×` speedup)**
   - Replaced single-threaded `transformers.from_pretrained().to(device)` with our 4-thread Zero-Copy `O_DIRECT` shard loader (`55 GiB` loaded in **`8.9s`**) and wired `fla-core==0.6.2` Triton `chunk_gated_delta_rule` kernels (`1.2s` per prompt, **`11.35s` total for 3 prompts in batch mode**).

3. **Native Blackwell `sm_121a` `mxf4nvf4` FP4 Tensor Core Grouped MoE (`3.8×–5.9×` MoE kernel speedup)**
   - Ported all 3 Blackwell `sm_120a` CUDA extensions (`sm120_quant`, `sm120_moe_grouped`, `sm120_attn_mhc`) to **`sm_121a` + C++20** ([`patches/rba-magi2-sm121a.patch`](patches/rba-magi2-sm121a.patch)).
   - Eliminated `single_pro6000.py`'s `864 GiB/step` BF16 dequantization (`262.7 ms/part`) via direct `mma.sync.aligned.kind::mxf4nvf4` execution:
     - **2-slice residual NVFP4** (default): **`69.7 ms/part`** (`3.77×`, `0.99993` cosine vs BF16 — only +18s end-to-end at 540p!)
     - **1-slice standard NVFP4** (`--one-slice`): **`44.7 ms/part`** (`5.88×`, `0.99301` cosine vs BF16)

4. **Dual-Spark `EP=2 + Ulysses SP=2` over Dual-Rail 200GbE ConnectX-7 RoCEv2**
   - Splits the 8 pre-partitioned MoE parts evenly across two Sparks (`part_0..3` on Rank 0, `part_4..7` on Rank 1 = `3.375 GiB/layer/node`), expanding resident MoE capacity `4×` (`4/36` → **`16/36` layers at 540p / `10/36` layers at 720p**) while cutting per-node NVMe streaming in half and doubling FP4 Tensor Core throughput.

5. **SM121-Native `AGY-Hybrid` Sharded Video KV Step-Caching (`skip 8/16`, zero FA4 / `cache-dit` dependency)**
   - Implemented `SM121ShardedKV` directly over `sm120_attn_mhc` (cuDNN 9.19 zero-copy GQA + PDL sinks), skipping 8/16 video diffusion blocks (`7.8s/step` at 540p, **`10.4s/step` at 720p**) while preserving full 16-step audio/lip-sync generation and Log-SNR video residual correction (`SSIM = 0.9187`).

---

## Repository Structure

```text
magi2-dual-spark/
├── assets/                                   # 720p showcase MP4s/GIFs, 540p parity GIF, 1080p innovations showcase
├── benchmarks/                               # Verbatim per-step JSON telemetry (540p v2b/v2c & 720p 3-clip batch)
├── patches/
│   └── rba-magi2-sm121a.patch                # Blackwell sm_120a -> sm_121a + C++20 CUDA kernel port
├── scripts/
│   ├── download_weights.py                   # Resumable multi-stream downloader for 482B NVFP4 + companions (~342 GB)
│   ├── setup_gb10_env.sh                     # Reproducible GB10 node setup (patch, pydeps, fla-core, SDPA shim, self-test)
│   ├── run_dual_spark.py                     # CLI entrypoint (single prompt or --batch-json warm multi-clip mode)
│   ├── showcase_720p_prompts.json            # Exact 3 director-script 720p prompts used for the top demos above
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

### 3. Run Single-Clip (`540p` ~7.3 min) or Multi-Clip Warm Batch (`720p` 3-clip showcase)

```bash
# Single 540p clip (7.30 min cold, 2-slice high-precision)
RANK0_HOST=spark@<RANK0_HOST> \
RANK1_HOST=spark@<RANK1_HOST> \
MASTER_ADDR=<RANK0_ROCE_IP> \
PROMPT="Your cinematic director-script prompt..." \
bash scripts/launch_dual_spark.sh

# Reproduce all 3 top 720p showcase clips in one warm batch (--resident-moe-layers 10 keeps 14+ GiB RAM free)
python3 scripts/run_dual_spark.py \
  --batch-json scripts/showcase_720p_prompts.json \
  --resident-moe-layers 10 \
  --step-cache agy_hybrid
```

---

## ComfyUI Cinema Studio Integration (`540p → 1080p @ 25fps`)

Want a visual node-based cinema workshop on top of `magi2-dual-spark` (plus one-click fallback to SandBase Cloud API for single-GPU or zero-GPU users)? Our companion ComfyUI plugin `sandbaseai/ComfyUI-SandBase` *(releasing soon)* wraps this engine directly into ComfyUI:

- **End-to-End Local Workflow**: `SandBaseDirectorPrompt` → `SandBaseMAGI2Generate` (automatically flushes ComfyUI VRAM and invokes `magi2-dual-spark` over 200GbE RoCEv2 with auto-safe `resident_moe_layers`) → **SeedVR2 3B FP8 (`1080p` tiled VAE)** → **RIFE 4.7 (`25fps`)** → **`SandBaseSaveCinemaMP4`** (preserving 44.1 kHz stereo lip-sync audio).
- **Verified Timing**: Upscaling + interpolating a full `20.2s` `540p 12.5fps` clip to `1890×1080 @ 25fps` takes `21m 53s` (`~5.4 min` for a 5s clip) at `32 / 121 GiB` peak RAM on a single DGX Spark.

---

## Scope, Tested Matrix & Known Limits

We publish what has been measured end-to-end on bare metal alongside what remains untested so you know the exact envelope before deploying:

| Area | Status | Details & Caveats |
|---|---|---|
| **Hardware & Interconnect** | **Verified** | `2× NVIDIA DGX Spark (GB10 sm_121a, 121 GiB each)` linked via 0.5m QSFP56 200GbE ConnectX-7 passive DAC (Dual-Rail RoCEv2). Not yet tested on Ethernet-only links without RDMA or on external third-party machines. |
| **Resolutions & Durations** | **Verified** | `540p` (`5.2s` at `7.00–7.30 min`, `20.2s` at `31.18 min` denoise) and `720p` (`6.0s` at `16.6 min`, `8.0s` at `23.9 min`), all at `12.5fps` + 44.1 kHz stereo audio. Native `25fps` direct diffusion has not been benchmarked (use post-processing RIFE `2×` for `25fps`). |
| **Visual Parity (`v2c` vs `v1`)** | **Verified** | Audited on `540p 5.2s` (`seed=42`): `SSIM = 0.9187`, `PSNR = 26.96 dB` (`v2c` 2-slice) vs `v1` BF16 dense baseline. Long `20.2s` clips were not re-run on the 67-min `v1` baseline. |
| **Security & Upstream Rebase** | **Pending GB10 Re-Smoke** | `requirements.txt` & `setup_gb10_env.sh` were upgraded to `transformers>=5.25.0` (fixing `CVE-2026-145808`) and `patches/rba-magi2-sm121a.patch` was rebased onto pinned upstream `RBA-MAGI-2 @ 5243c52`. Forward/reverse patch application and imports passed on CPU; final 5-min GB10 `sm_121a` compile smoke test is queued for `v1.0.0`. |
| **GB10 Unified-Memory Guardrail** | **Known Limit** | Exceeding ~`112 GiB` peak on a 121 GiB GB10 node triggers Linux memory compaction and slows late denoising steps by +35% (`resident=6` is 4.15 min slower than `resident=2` on 20s 540p). Keep ≥ `15–20 GiB` free headroom and run under a cgroup with `MemorySwapMax=0` (and keep non-GPU UIs off the Spark nodes). |
| **Where Other Setups Win** | **Trade-off** | Multi-GPU datacenter nodes (`8× RTX PRO 6000` / `B200`) keep all 40 layers resident with zero NVMe streaming and are faster per step. This engine specifically targets running **full, unpruned 482B NVFP4** on two desktop GB10 boxes. |

---

## Credits & Upstream Projects

- **Model**: [Sand.ai `MAGI-2`](https://huggingface.co/sand-ai) (Full-Size 482B joint video + audio diffusion)
- **NVFP4 Checkpoint & Base Blackwell Kernels**: [`DAGroup-PKU/RBA-MAGI-2`](https://github.com/DAGroup-PKU/RBA-MAGI-2) & [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4)
- **Engineering & Dual-Spark Engine**: [SandBase (`sandbase.ai`)](https://www.sandbase.ai) — unified models, data APIs & sandboxes for AI agents.

## License

Apache-2.0 — see [LICENSE](LICENSE). Upstream model weights and third-party components retain their respective licenses.
