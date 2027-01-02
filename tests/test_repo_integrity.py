"""CPU-only repository integrity, benchmark consistency, patch, hygiene, and SDPA shim tests."""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import verify_benchmarks  # noqa: E402


class TestBenchmarksAndPrompts(unittest.TestCase):
    def test_all_benchmark_jsons_pass_internal_consistency(self):
        rows = verify_benchmarks.verify_all(verbose=False)
        self.assertGreaterEqual(len(rows), 7)
        by_name = {r["file"]: r for r in rows}
        self.assertIn("01_neon_rain_tokyo_20s_540p.json", by_name)
        self.assertIn("01_neon_rain_tokyo_20s_v2_540p.json", by_name)
        # Verify the documented >112 GiB unified-RAM cliff: resident=2 beats resident=6 on 20s 540p
        r2 = by_name["01_neon_rain_tokyo_20s_540p.json"]
        r6 = by_name["01_neon_rain_tokyo_20s_v2_540p.json"]
        self.assertEqual(r2["res_moe"], 2)
        self.assertEqual(r6["res_moe"], 6)
        self.assertGreater(r6["denoise_s"] - r2["denoise_s"], 240.0)

    def test_prompt_json_files_have_valid_schema(self):
        required_keys = {"id", "prompt", "resolution", "aspect_ratio", "fps", "seconds", "steps", "seed", "output"}
        prompt_files = sorted((ROOT / "scripts").glob("*prompt*.json"))
        self.assertGreaterEqual(len(prompt_files), 2)
        for pf in prompt_files:
            with self.subTest(file=pf.name):
                items = json.loads(pf.read_text(encoding="utf-8"))
                self.assertIsInstance(items, list)
                self.assertGreaterEqual(len(items), 1)
                for item in items:
                    self.assertTrue(required_keys.issubset(item.keys()), f"Missing keys in {pf.name}")
                    self.assertTrue(item["prompt"].strip())
                    self.assertIn(item["resolution"], ("540p", "720p"))
                    self.assertGreater(float(item["seconds"]), 0)
                    self.assertGreater(int(item["steps"]), 0)


class TestRepoHygieneAndSecurity(unittest.TestCase):
    def test_requirements_enforce_patched_transformers(self):
        req_text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        # Guard against CVE-2026-145808 (transformers < 5.25.0)
        m = re.search(r"^transformers>=(\d+)\.(\d+)\.(\d+)", req_text, re.MULTILINE)
        self.assertIsNotNone(m, "requirements.txt must specify transformers>=5.25.0")
        assert m is not None
        ver = tuple(int(g) for g in m.groups())
        self.assertGreaterEqual(ver, (5, 25, 0))
        self.assertIn("huggingface-hub>=2.4.0", req_text)

    def test_shell_and_python_syntax(self):
        for sh in sorted((ROOT / "scripts").glob("*.sh")):
            res = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"{sh.name}: {res.stderr}")
        for py in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")):
            ast.parse(py.read_text(encoding="utf-8"), filename=str(py))

    def test_readme_local_links_and_gif_size_limit(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        # Match markdown links/images and HTML img src attributes
        targets = re.findall(r"(?:!\[[^\]]*\]|\[[^\]]+\])\(([^)#]+)", readme)
        targets += re.findall(r'src="([^"]+)"', readme)
        for target in targets:
            t = target.strip()
            if not t or t.startswith(("http://", "https://", "mailto:")):
                continue
            p = (ROOT / t).resolve()
            self.assertTrue(p.exists(), f"Broken local path in README.md: {t}")
            if p.suffix.lower() == ".gif":
                size_mb = p.stat().st_size / (1024 * 1024)
                self.assertLess(size_mb, 10.0, f"GIF exceeds GitHub 10 MiB inline limit: {t} ({size_mb:.2f} MiB)")

    def test_sm121a_patch_targets_expected_files(self):
        patch_text = (ROOT / "patches" / "rba-magi2-sm121a.patch").read_text(encoding="utf-8")
        for expected in (
            "inference/backends/pro6000/sm120_attn_mhc.py",
            "inference/backends/pro6000/sm120_moe_grouped.py",
            "inference/backends/pro6000/sm120_quant.py",
        ):
            self.assertIn(expected, patch_text)
        self.assertIn("compute_{", patch_text)

    def test_no_leaked_internal_hostnames_or_paths(self):
        forbidden = ("spark-8643", "spark-b652", "/Users/shengtaozhang", "/home/spark/")
        for ext in ("*.py", "*.sh", "*.md", "*.json", "*.txt", "*.patch"):
            for path in ROOT.rglob(ext):
                if ".git" in path.parts or "outputs" in path.parts or "tests" in path.parts:
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                for token in forbidden:
                    self.assertNotIn(token, text, f"Unexpected internal string {token!r} in {path}")


class TestFlashAttnShim(unittest.TestCase):
    def test_sdpa_shim_matches_reference_attention(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch not installed in stdlib-only environment")
        import torch
        import torch.nn.functional as F
        from magi2_dual_spark.flash_attn_shim import flash_attn_func

        torch.manual_seed(0)
        q = torch.randn(2, 16, 4, 32, dtype=torch.float32)
        k = torch.randn(2, 16, 4, 32, dtype=torch.float32)
        v = torch.randn(2, 16, 4, 32, dtype=torch.float32)

        for causal in (False, True):
            out = flash_attn_func(q, k, v, causal=causal)
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal
            ).transpose(1, 2)
            self.assertEqual(tuple(out.shape), tuple(q.shape))
            self.assertLess(float((out - ref).abs().max()), 1e-5)

        out_probs = flash_attn_func(q, k, v, return_attn_probs=True)
        self.assertIsInstance(out_probs, tuple)
        self.assertEqual(len(out_probs), 3)

        # GQA head mismatch (H_q=8, H_kv=2)
        qg = torch.randn(1, 12, 8, 32, dtype=torch.float32)
        kg = torch.randn(1, 12, 2, 32, dtype=torch.float32)
        vg = torch.randn(1, 12, 2, 32, dtype=torch.float32)
        out_gqa = flash_attn_func(qg, kg, vg, causal=False)
        ref_gqa = F.scaled_dot_product_attention(
            qg.transpose(1, 2),
            kg.transpose(1, 2).repeat_interleave(4, dim=1),
            vg.transpose(1, 2).repeat_interleave(4, dim=1),
        ).transpose(1, 2)
        self.assertEqual(tuple(out_gqa.shape), tuple(qg.shape))
        self.assertLess(float((out_gqa - ref_gqa).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
