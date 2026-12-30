#!/usr/bin/env python3
"""High-speed resumable multi-stream downloader for Full-Size 482B MAGI-2 NVFP4 (~342 GB total).

Downloads:
  - sand-ai/MAGI-2-TurboVAED (~0.4 GB)
  - Wan-AI/Wan2.2-TI2V-5B (Wan2.2_VAE.pth, ~2.7 GB)
  - earlab/EAR_VAE (~0.6 GB)
  - Qwen/Qwen3.5-27B (~56 GB)
  - DAGroup-PKU/RBA-MAGI-2-NVFP4 (277.81 GiB, 37 shards)

Usage:
  MAGI2_CKPT_ROOT=./ckpt-482b python3 scripts/download_weights.py
  # Optional custom mirror:
  HF_ENDPOINT=https://hf-mirror.com MAGI2_CKPT_ROOT=./ckpt-482b python3 scripts/download_weights.py
"""
from __future__ import annotations

import concurrent.futures
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

from huggingface_hub import HfApi, snapshot_download

CKPT_ROOT = Path(os.environ.get("MAGI2_CKPT_ROOT", "ckpt-482b"))
CKPT_ROOT.mkdir(parents=True, exist_ok=True)
HF_EP = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")


def fetch_file_resumable(url: str, dest: Path, expected_size: int | None = None, timeout: int = 180) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_size is not None and dest.stat().st_size == expected_size:
        return True

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 31):
        try:
            existing = part.stat().st_size if part.exists() else 0
            if expected_size is not None and existing == expected_size:
                part.rename(dest)
                return True
            if expected_size is not None and existing > expected_size:
                part.unlink()
                existing = 0

            headers = {"User-Agent": "curl/8.5.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if existing > 0 and status == 200:
                    existing = 0
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                with open(part, mode) as f:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)

            final_sz = part.stat().st_size
            if expected_size is None or final_sz == expected_size:
                part.rename(dest)
                return True
            print(f"  [retry {attempt}] {dest.name}: partial {final_sz}/{expected_size}, resuming...", flush=True)
        except Exception as e:
            wait = min(30, 3 * attempt)
            print(f"  [retry {attempt}] {dest.name}: {e} (wait {wait}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed to download {url} -> {dest}")


def download_hf_repo_parallel(repo_id: str, target_dir: Path, max_workers: int = 8) -> None:
    api = HfApi(endpoint=HF_EP)
    info = api.repo_info(repo_id=repo_id, files_metadata=True)
    files = [(s.rfilename, s.size) for s in info.siblings if s.size is not None]
    total_gb = sum(sz for _, sz in files) / (1024 ** 3)
    print(f"\n=== Parallel Download {repo_id} ({len(files)} files, {total_gb:.2f} GiB) -> {target_dir} ===", flush=True)
    t0 = time.time()

    todo = []
    done_bytes = 0
    for rel, sz in files:
        dest = target_dir / rel
        if dest.exists() and dest.stat().st_size == sz:
            done_bytes += sz
        else:
            todo.append((rel, sz))

    print(f"  Already complete: {done_bytes/(1024**3):.2f} / {total_gb:.2f} GiB ({len(todo)} remaining)", flush=True)
    if not todo:
        return

    todo.sort(key=lambda x: x[1])
    completed = 0

    def _work(item: tuple[str, int]):
        rel, sz = item
        url = f"{HF_EP}/{repo_id}/resolve/main/{rel}"
        t_f = time.time()
        fetch_file_resumable(url, target_dir / rel, expected_size=sz, timeout=180)
        return rel, sz, max(time.time() - t_f, 0.1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(_work, it) for it in todo]):
            rel, sz, dt = fut.result()
            completed += 1
            done_bytes += sz
            mbps = (sz / (1024 * 1024)) / dt
            print(
                f"  [{completed}/{len(todo)}] {rel} ({sz/(1024**3):.2f} GiB, {mbps:.1f} MB/s) | "
                f"Total: {done_bytes/(1024**3):.2f}/{total_gb:.2f} GiB",
                flush=True,
            )

    print(f"=== Finished {repo_id} in {(time.time() - t0)/60:.1f} min ===", flush=True)


def main() -> None:
    t0 = time.time()
    print(f"Target CKPT_ROOT: {CKPT_ROOT} | HF_ENDPOINT: {HF_EP}", flush=True)

    for repo_id, patterns, tdir in (
        ("sand-ai/MAGI-2-TurboVAED", None, CKPT_ROOT / "turbo_vae"),
        ("Wan-AI/Wan2.2-TI2V-5B", ["Wan2.2_VAE.pth"], CKPT_ROOT / "vae"),
        ("earlab/EAR_VAE", ["pretrained_weight/ear_vae_44k.pyt", "*.json", "README.md"], CKPT_ROOT / "ear_vae"),
    ):
        tdir.mkdir(parents=True, exist_ok=True)
        kwargs = {"repo_id": repo_id, "local_dir": str(tdir), "max_workers": 4}
        if patterns:
            kwargs["allow_patterns"] = patterns
        snapshot_download(**kwargs)

    download_hf_repo_parallel("Qwen/Qwen3.5-27B", CKPT_ROOT / "text_encoder", max_workers=6)
    download_hf_repo_parallel("DAGroup-PKU/RBA-MAGI-2-NVFP4", CKPT_ROOT / "RBA-MAGI-2-NVFP4", max_workers=8)

    ear_src = CKPT_ROOT / "ear_vae/pretrained_weight/ear_vae_44k.pyt"
    ear_dst = CKPT_ROOT / "ear_vae/ear_vae_44k.pyt"
    if ear_src.exists() and not ear_dst.exists():
        ear_dst.symlink_to(ear_src)

    print(f"\nALL DOWNLOADS COMPLETE in {(time.time() - t0)/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
