# -*- coding: utf-8 -*-
"""无 GPU、无网络依赖的冒烟测试：python -m pytest tests/ 或直接 python tests/test_smoke.py"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from psmx import bench, detect, router  # noqa: E402


def test_detect_structure():
    d = detect.detect(with_torch=False)
    assert isinstance(d["cpu"]["logical_cores"], int)
    assert d["torch"]["ok"] is False
    assert isinstance(d["nvidia"], dict)


def test_router_rejects_unknown():
    assert router.route("no_such_task", {})["ok"] is False


def test_router_covers_all_profiles():
    d = {"nvidia": {"ok": False}, "torch": {"ok": False}, "llm_endpoints": []}
    for t in router.TASK_PROFILES:
        r = router.route(t, d)
        assert "device" in r and "reason" in r


def test_single_kernel_goes_cpu():
    r = router.route("single_kernel", {})
    assert r["device"] == "cpu" and r["ok"]


def test_protected_endpoint_registered():
    assert "http://127.0.0.1:8080" in router.DEFAULT_POLICY["protected_endpoints"]


def test_cpu_kernel_runs_or_explains():
    r = bench.cpu_kernel(n_mem=1000, n_query=64)
    assert r.get("ok") or r.get("skipped")


def test_cli_selftest_passes():
    p = subprocess.run([sys.executable, os.path.join(ROOT, "psmx.py"), "selftest"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\n{len(fns)} passed")
