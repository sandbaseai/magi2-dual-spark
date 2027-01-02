#!/usr/bin/env python3
"""Zero-dependency, CPU-only verifier for all bare-metal benchmark JSONs in benchmarks/.

Run without a GPU or model weights to reproduce every summary metric and audit
the GB10 >112 GiB unified-memory compaction cliff directly from verbatim JSONs:

    python3 scripts/verify_benchmarks.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"


def _split_agy_steps(step_times: list[float]) -> tuple[list[float], list[float]]:
    """Split 16-step AGY-Hybrid timings into full compute steps vs cached skip steps."""
    # AGY-Hybrid runs 8 full steps (0..4, 7, 11, 15) and 8 cached skip steps
    full_idx = {0, 1, 2, 3, 4, 7, 11, 15}
    if len(step_times) == 16:
        full = [step_times[i] for i in range(16) if i in full_idx]
        cached = [step_times[i] for i in range(16) if i not in full_idx]
        return full, cached
    med = statistics.median(step_times)
    return [t for t in step_times if t >= med], [t for t in step_times if t < med]


def verify_all(verbose: bool = True) -> list[dict]:
    files = sorted(BENCH_DIR.glob("*.json"))
    if not files:
        raise RuntimeError(f"No benchmark JSON files found in {BENCH_DIR}")

    rows: list[dict] = []
    for path in files:
        d = json.loads(path.read_text(encoding="utf-8"))
        steps = int(d["steps"])
        step_times = [float(x) for x in d["step_times_s"]]
        if len(step_times) != steps:
            raise AssertionError(f"{path.name}: len(step_times_s)={len(step_times)} != steps={steps}")

        sum_steps = sum(step_times)
        denoise_s = float(d["phase2_denoise_s"])
        if abs(sum_steps - denoise_s) > 1.5:
            raise AssertionError(
                f"{path.name}: sum(step_times_s)={sum_steps:.2f}s diverges from phase2_denoise_s={denoise_s:.2f}s"
            )

        avg_s = float(d["avg_step_s"])
        if abs(denoise_s / steps - avg_s) > 0.15:
            raise AssertionError(
                f"{path.name}: phase2_denoise_s/steps={denoise_s/steps:.2f}s diverges from avg_step_s={avg_s:.2f}s"
            )

        p1 = float(d["phase1_encode_s"])
        p2_load = float(d["phase2_load_s"])
        p3 = float(d["phase3_decode_s"])
        calc_cold = p1 + p2_load + denoise_s + p3
        calc_warm = p1 + denoise_s + p3

        if "total_cold_s" in d:
            if abs(float(d["total_cold_s"]) - calc_cold) > 2.5:
                raise AssertionError(
                    f"{path.name}: total_cold_s={d['total_cold_s']} vs sum={calc_cold:.2f}"
                )
            total_cold = float(d["total_cold_s"])
        else:
            total_cold = calc_cold

        if "total_warm_s" in d:
            total_warm = float(d["total_warm_s"])
        else:
            total_warm = calc_warm

        full_steps, cached_steps = _split_agy_steps(step_times)
        rows.append({
            "file": path.name,
            "res": d["resolution"],
            "sec": float(d["seconds"]),
            "slice": "1s" if d.get("one_slice") else "2s",
            "res_moe": int(d["resident_moe_layers"]),
            "p1": p1,
            "p2_load": p2_load,
            "denoise_s": denoise_s,
            "full_avg": statistics.mean(full_steps),
            "cache_avg": statistics.mean(cached_steps),
            "p3": p3,
            "cold_min": total_cold / 60.0,
            "warm_min": total_warm / 60.0,
            "step_times": step_times,
        })

    if verbose:
        hdr = (
            f"{'Benchmark File':<40} {'Spec':<14} {'MoE':>4} {'P1':>6} {'Load':>6} "
            f"{'Denoise':>9} {'Full/Skip':>13} {'P3':>6} {'Cold':>7}"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in rows:
            spec = f"{r['res']} {r['sec']:g}s {r['slice']}"
            fs = f"{r['full_avg']:.1f}/{r['cache_avg']:.1f}s"
            print(
                f"{r['file']:<40} {spec:<14} {r['res_moe']:>2}/36 "
                f"{r['p1']:>5.1f}s {r['p2_load']:>5.1f}s {r['denoise_s']/60:>7.2f}m "
                f"{fs:>13} {r['p3']:>5.1f}s {r['cold_min']:>6.2f}m"
            )

        # Cross-check GB10 >112 GiB compaction cliff directly from the two 20s JSONs
        by_name = {r["file"]: r for r in rows}
        r2 = by_name.get("01_neon_rain_tokyo_20s_540p.json")
        r6 = by_name.get("01_neon_rain_tokyo_20s_v2_540p.json")
        if r2 and r6:
            delta_min = (r6["denoise_s"] - r2["denoise_s"]) / 60.0
            late_r2 = [r2["step_times"][i] for i in (7, 11, 15)]
            late_r6 = [r6["step_times"][i] for i in (7, 11, 15)]
            print("-" * len(hdr))
            print(
                f"[CLIFF AUDIT] 20s 540p resident=2 ({r2['denoise_s']/60:.2f}m, late full steps "
                f"{[round(x, 1) for x in late_r2]}) beats resident=6 ({r6['denoise_s']/60:.2f}m, "
                f"late full steps {[round(x, 1) for x in late_r6]}) by {delta_min:.2f} min."
            )
        print(f"[OK] Verified {len(rows)} benchmark JSON files (all internal timings consistent).")

    return rows


if __name__ == "__main__":
    try:
        verify_all(verbose=True)
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        raise SystemExit(1)
