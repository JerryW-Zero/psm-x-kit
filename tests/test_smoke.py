# -*- coding: utf-8 -*-
"""无 GPU、无网络、无第三方依赖的冒烟测试。

两种跑法收集结果一致（全部走 unittest，不依赖 pytest）：

    python -m unittest discover -s tests -v
    python tests/test_smoke.py
"""
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from psmx import bench, detect, router  # noqa: E402


class TestDetect(unittest.TestCase):
    def test_structure(self):
        d = detect.detect(with_torch=False)
        self.assertIsInstance(d["cpu"]["logical_cores"], int)
        self.assertIs(d["torch"]["ok"], False)
        self.assertIsInstance(d["nvidia"], dict)


class TestRouter(unittest.TestCase):
    def test_rejects_unknown(self):
        self.assertIs(router.route("no_such_task", {})["ok"], False)

    def test_covers_all_profiles(self):
        d = {"nvidia": {"ok": False}, "torch": {"ok": False}, "llm_endpoints": []}
        for t in router.TASK_PROFILES:
            r = router.route(t, d)
            self.assertIn("device", r)
            self.assertIn("reason", r)

    def test_single_kernel_goes_cpu(self):
        r = router.route("single_kernel", {})
        self.assertEqual(r["device"], "cpu")
        self.assertTrue(r["ok"])

    def test_protected_endpoint_registered(self):
        self.assertIn("http://127.0.0.1:8080", router.DEFAULT_POLICY["protected_endpoints"])


class TestBench(unittest.TestCase):
    def test_cpu_kernel_runs_or_explains(self):
        r = bench.cpu_kernel(n_mem=1000, n_query=64)
        self.assertTrue(r.get("ok") or r.get("skipped"))


class TestCLI(unittest.TestCase):
    def test_selftest_passes(self):
        p = subprocess.run([sys.executable, os.path.join(ROOT, "psmx.py"), "selftest"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
