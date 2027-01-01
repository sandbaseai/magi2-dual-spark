# Full-Size 482B MAGI-2 NVFP4 — Bare-Metal Benchmark Report (`2× NVIDIA DGX Spark GB10`)

- **Model**: Full-Size `sand-ai/MAGI-2` (**482B total / 27B active**, 40 layers, 16 steps, CFG-free, joint video + 44.1 kHz stereo audio) via `DAGroup-PKU/RBA-MAGI-2-NVFP4` (`277.81 GiB` = `34.81 GiB` non-expert BF16/FP32 + `243.00 GiB` across 36 MoE layers).
- **Hardware**: `2× NVIDIA DGX Spark (GB10 sm_121a, 121 GiB unified LPDDR5X each)` wired via **0.5m QSFP56 200GbE ConnectX-7 passive DAC (Dual-Rail RoCEv2, `386 Gb/s` full-duplex)**.
- **Test Date**: 2026-12-30 ~ 2026-12-31. All timings below are verbatim bare-metal measurements (zero simulation, zero skipped quality checks).

---

## 1. Optimization Progression (Apples-to-Apples `540p 896×512 @ 12.5fps · 5.2s`, Red Fox, `seed=42`, 16 Steps)

| Version | Cluster & Config | Phase 1 Encode (`Qwen3.5-27B`) | Phase 2 Cold Load (`482B`) | Phase 2 Denoise (16 Steps) | Full / Cache Step | Phase 3 Decode | **Total Cold** | **Total Warm** | Cold Speedup | Quality vs. `v1` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`v1` Baseline** | `1× Spark`, `resident=4/36`, buffered NVMe, BF16 dequant, dense 16 | ~540s (~9m) | 307.2s | ~3,120s (~52m) | ~195s / — | ~60s | **67m 48s** (4,068s) | ~62m 40s | `1.00×` | Reference (`SSIM 1.000`) |
| **`v2a` Diagnostic** | `2× Spark` (`EP=2+SP=2`), `resident=14/36`, buffered I/O, 2-slice, dense 16 | 357.0s | 743.0s | 1,604.8s (26.75m) | 100.3s / — | — | ~45m | ~33m | `~1.5×` | Page-cache thrash diagnosis |
| **`v2c` High-Precision (Default)** | `2× Spark` (`EP=2+SP=2`), `resident=16/36`, Zero-Copy `O_DIRECT`, **2-slice FP4**, `AGY-Hybrid` | **17.3s** | **17.8s** | **391.9s** (**6.53m**) | **41.1s / 7.9s** | **10.7s** | **7.30 min** (`438.0s`) | **7.00 min** (`419.9s`) | **`9.29×`** | **SSIM `0.9187` / PSNR `26.96 dB`** |
| **`v2b` Max-Speed** | Same as `v2c` with **1-slice FP4** (`--one-slice`) | **15.3s** | **17.7s** | **373.8s** (**6.23m**) | **37.7s / 9.0s** | **12.7s** | **7.00 min** (`419.7s`) | **6.70 min** (`401.7s`) | **`9.69×`** | **SSIM `0.9105` / PSNR `26.94 dB`** |

---

## 2. Resolution & Duration Scaling Matrix (`2× DGX Spark`, `2-slice` NVFP4 + `SM121 AGY-Hybrid`, 16 Steps)

| Benchmark Run | Resolution & Length | Valid Tokens (`V + A + T`) | Resident MoE / Node | NVMe Stream / Step / Node | Phase 1 Encode | Phase 2 Load | Phase 2 Denoise | Full / Cache Step | Phase 3 Decode | Peak RAM (Rank 0) | Power / Temp |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`v2c` Red Fox (`540p · 5.2s`)** | `896×512 @ 12.5fps · 5.2s` | `30,726` | `16 / 36` (`90.5 GB` alloc) | `67.50 GiB` | `17.3s` | `17.8s` | **6.53 min** (`391.9s`) | `41.1s / 7.9s` | `10.7s` | `114 / 121 GiB` (`Swap 0B`) | `56.6W / 64°C` |
| **Blacksmith / Neon v1 / Eclipse (`720p · 6.0s`)** *(3-clip warm batch)* | `1280×720 @ 12.5fps · 6.0s` | `72,497 – 72,509` | `10 / 36` (`70.3 GB` alloc) | `87.75 GiB` | `17.3s` *(3 prompts)* | `14.2s` *(once)* | **16.68 min/clip** (`1,001s`) | `114.6s / 10.5s` | `14.0s/clip` | `107 / 121 GiB` (`Swap 0B`) | `91.0W / 74°C` |
| **Arctic Glacier (`720p · 6.0s`)** | `1280×720 @ 12.5fps · 6.0s` | `72,547` | `8 / 36` (`63.5 GB` alloc) | `94.50 GiB` | `15.8s` *(batch)* | `13.1s` *(once)* | **16.61 min** (`996.7s`) | `113.5s / 11.0s` | `13.5s` | `~101 / 121 GiB` (`Swap 0B`) | `~85W / 74°C` |
| **Tokyo Slow-Mo Lip-Sync (`720p · 8.0s`)** | `1280×720 @ 12.5fps · 8.0s` | `94,302` | `8 / 36` (`63.5 GB` alloc) | `94.50 GiB` | `15.8s` *(batch)* | `13.1s` *(once)* | **23.90 min** (`1,433.7s`) | `167.8s / 11.4s` | `19.5s` | `119 / 121 GiB` (`Swap 0B`) | `50–90W / 75°C` |
| **Tokyo 20s Cinema v1 (`540p · 20.2s`, Optimal RAM)** | `896×512 @ 12.5fps · 20.2s` | `116,168` | `2 / 36` (`43.3 GB` alloc) | `114.75 GiB` | `16.6s` | `9.8s` | **31.18 min** (`1,870.5s`) | `220.2s / 13.6s` | `24.6s` | `~97 / 121 GiB` (`Swap 0B`) | `90.1W / 77°C` |
| **Tokyo 20s Cinema v2 (`540p · 20.2s`, Tight RAM)** | `896×512 @ 12.5fps · 20.2s` | `116,283` | `6 / 36` (`56.8 GB` alloc) | `101.25 GiB` | `15.7s` | `12.0s` | **35.33 min** (`2,119.5s`) | `249.6s / 15.3s` | `24.7s` | `~115 / 121 GiB` (`Swap 0B`) | `80.3W / 76°C` |

---

## 3. Subsystem Micro-Benchmarks on NVIDIA GB10 (`sm_121a`)

| Subsystem | Before Optimization | After Optimization | Speedup | Fidelity / Notes |
|---|---|---|---:|---|
| **NVMe Weight Streaming** | `112 MB/s` (buffered `safe_open` / page-cache thrash) | **`8.76 GiB/s`** (4-thread zero-copy `O_DIRECT` → CUDA pinned) | **`~78×` peak / `42×` load** | `88.8 GiB` cold load: `743s → 17.7s` |
| **Phase 1 `Qwen3.5-27B` (55 GiB)** | `357s` (`from_pretrained` + pure-PyTorch fallback) | **`10.1–11.4s`** (`O_DIRECT` `8.9s` + `fla-core` `1.2s`) | **`31× – 35×`** | Bit-equivalent (`0` missing keys) |
| **MoE Kernel (`S=15,363`, 2 heads/part)** | `262.7 ms/part` (BF16 dequant + `F.grouped_mm`) | **`69.7 ms`** (2-slice) / **`44.7 ms`** (1-slice) | **`3.77×` / `5.88×`** | Cosine vs BF16: `0.99993` (2-slice) / `0.99301` (1-slice) |
| **Step Caching (`SM121 AGY-Hybrid`)** | `39–115s` on all 16 steps | **`7.8–11.4s`** on 8/16 cached steps | **`1.8× – 1.9×`** | Full 16-step audio + Log-SNR video (`SSIM 0.9187`) |

---

## 4. Key Bare-Metal Systems Findings

1. **Unified-Memory Headroom Cliff (>112 GiB on 121 GiB GB10)**: On the `20.0s` (`116K`-token) runs, pinning `6/36` MoE layers (`~115 GiB` peak after KV capture) was actually **4.15 minutes SLOWER (`35.33m` vs `31.18m`)** than pinning `2/36` (`~97 GiB` peak), because steps 8/12/16 jumped from `220s → 302s` under Linux memory-compaction pressure. **Rule of thumb on 121 GiB GB10**: keep ≥ `15–20 GiB` free headroom (`resident=16` for 540p 5s, `resident=8–10` for 720p 6–8s, `resident=2` for 540p 20s).
2. **2-Slice Beats 1-Slice Under NVMe Streaming**: Because NVMe streaming overlaps with FP4 Tensor Core execution, 2-slice (`0.99993` cosine vs BF16) adds only **+18 seconds** at 540p (`7.30m` vs `7.00m`) while lifting SSIM from `0.9105 → 0.9187`.
3. **Batch Mode Amortizes Cold Start to Nearly Zero**: In the 3-clip `720p 6.0s` warm batch (`51.33 min` total), Phase 1 (`17.3s`) + Phase 2 cold load (`14.2s`) accounted for **< 1.0%** of total wall time.
4. **Practical Capacity Limit on `2× 121 GiB` Sparks**: Smoothly supports up to **`720p · 8.0s` (`94.3K` tokens, `23.9m`)** and **`540p · 20.2s` (`116.2K` tokens, `31.2m`)** with **0B swap** and zero identity drift across 4 hard cuts.
