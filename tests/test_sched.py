# -*- coding: utf-8 -*-
"""调度层单测：不需要 GPU、不需要网络、不需要 torch。

用假设备快照驱动，验证"没有硬件时也给出明确结论"这条底线。
"""
import threading
import time
import unittest

from psmx import sched


def fake_snap(cuda_free=8000.0, compute_ready=True, endpoints=None):
    devs = [{
        "id": "cuda:0", "kind": "cuda", "name": "Fake GPU",
        "total_mib": 12288.0, "free_mib": cuda_free,
        "util_pct": 0.0, "temp_c": 40.0, "source": "nvidia-smi",
        "compute_ready": compute_ready,
    }]
    for i, ep in enumerate(endpoints or []):
        devs.append({
            "id": "endpoint:%d" % i, "kind": "endpoint", "name": ep["base"],
            "free_mib": None, "source": "http",
            "models": ep.get("models", ["m"]), "embeddings": ep.get("embeddings", False),
            "protected": ep.get("protected", False),
        })
    devs.append({"id": "cpu:0", "kind": "cpu", "name": "cpu", "free_mib": None,
                 "source": "local", "logical_cores": 8})
    return {"devices": devs, "raw": {}, "protected": ["http://127.0.0.1:8080"]}


class TestMemoryGuard(unittest.TestCase):
    def test_unknown_free_is_rejected(self):
        g = sched.MemoryGuard()
        ok, why, _ = g.try_acquire({"id": "cuda:0", "kind": "cuda", "free_mib": None}, 100)
        self.assertFalse(ok)
        self.assertIn("可信", why)

    def test_double_acquire_respects_held(self):
        g = sched.MemoryGuard(default_reserve_mib=0, min_free_after_mib=0)
        dev = {"id": "cuda:0", "kind": "cuda", "free_mib": 1000.0}
        ok1, _, granted1 = g.try_acquire(dev, 600)
        self.assertTrue(ok1)
        ok2, why2, _ = g.try_acquire(dev, 600)   # 1000-600 已占用，再要 600 应拒
        self.assertFalse(ok2)
        self.assertIn("不足以", why2)
        g.release("cuda:0", granted1)
        ok3, _, _ = g.try_acquire(dev, 600)
        self.assertTrue(ok3)

    def test_cpu_and_endpoint_never_reserve(self):
        g = sched.MemoryGuard()
        ok, _, granted = g.try_acquire({"id": "cpu:0", "kind": "cpu"}, 8000)
        self.assertTrue(ok)
        self.assertEqual(granted, 0.0)


class TestTaskRouter(unittest.TestCase):
    def setUp(self):
        self.guard = sched.MemoryGuard(default_reserve_mib=0, min_free_after_mib=0)

    def test_picks_cuda_when_memory_enough(self):
        r = sched.TaskRouter(fake_snap(cuda_free=8000.0), self.guard)
        p = r.plan("contrastive")
        self.assertTrue(p["ok"])
        self.assertEqual(p["device_id"], "cuda:0")
        self.assertFalse(p["degraded"])

    def test_refuses_when_memory_short(self):
        r = sched.TaskRouter(fake_snap(cuda_free=500.0), self.guard)
        p = r.plan("train_lora")
        self.assertFalse(p["ok"])
        self.assertIn("不足以", p["reason"])

    def test_heavy_task_refused_without_torch(self):
        r = sched.TaskRouter(fake_snap(cuda_free=8000.0, compute_ready=False), self.guard)
        p = r.plan("train_lora")
        self.assertFalse(p["ok"])
        self.assertIn("CUDA", p["reason"])

    def test_single_kernel_stays_on_cpu(self):
        r = sched.TaskRouter(fake_snap(cuda_free=8000.0), self.guard)
        self.assertEqual(r.plan("single_kernel")["device_id"], "cpu:0")

    def test_embedding_requires_capability(self):
        r1 = sched.TaskRouter(fake_snap(endpoints=[{"base": "http://h:1", "embeddings": False}]), self.guard)
        self.assertFalse(r1.plan("embedding")["ok"])
        r2 = sched.TaskRouter(fake_snap(endpoints=[{"base": "http://h:1", "embeddings": True}]), self.guard)
        p = r2.plan("embedding")
        self.assertTrue(p["ok"])
        self.assertEqual(p["device"], "endpoint")


class TestScheduler(unittest.TestCase):
    def _mk(self, workers=2, retries=1):
        snap = fake_snap(cuda_free=8000.0, endpoints=[{"base": "http://h:1"}])
        guard = sched.MemoryGuard(default_reserve_mib=0, min_free_after_mib=0)
        rtr = sched.TaskRouter(snap, guard)
        sch = sched.Scheduler(snap, rtr, guard=guard, workers=workers,
                              retries=retries, retry_backoff=0.01)
        return sch, guard

    def test_two_devices_run_concurrently(self):
        sch, _ = self._mk()
        marks = []

        def gpu(plan):
            marks.append("gpu_start")
            time.sleep(0.3)
            marks.append("gpu_end")
            return "gpu"

        def ep(plan):
            marks.append("ep_start")
            time.sleep(0.3)
            marks.append("ep_end")
            return "ep"

        t0 = time.time()
        res = sch.run([("batch_kernel", gpu, 512, 1), ("llm_infer", ep, 0, 2)])
        wall = time.time() - t0
        sch.close()
        self.assertTrue(all(r["ok"] for r in res))
        # 串行要 0.6s；并行应明显更短
        self.assertLess(wall, 0.55)
        self.assertIn("ep_start", marks[:2])

    def test_reservation_released_after_run(self):
        sch, guard = self._mk()
        sch.run([("batch_kernel", lambda p: 1, 512, 1)])
        sch.close()
        self.assertEqual(guard.snapshot(), {})

    def test_retry_then_success(self):
        sch, _ = self._mk(retries=2)
        state = {"n": 0}

        def flaky(plan):
            state["n"] += 1
            if state["n"] < 2:
                raise RuntimeError("显存抖动")
            return "ok"

        res = sch.run([("batch_kernel", flaky, 512, 1)])
        sch.close()
        self.assertTrue(res[0]["ok"])
        self.assertEqual(res[0]["attempts"], 2)

    def test_rejected_plan_is_reported_not_raised(self):
        snap = fake_snap(cuda_free=100.0)
        guard = sched.MemoryGuard(default_reserve_mib=0, min_free_after_mib=0)
        rtr = sched.TaskRouter(snap, guard)
        sch = sched.Scheduler(snap, rtr, guard=guard, workers=1, retries=0)
        res = sch.run([("train_lora", lambda p: 1, 7000, 1)])
        sch.close()
        self.assertFalse(res[0]["ok"])
        self.assertIn("不足以", res[0]["error"])


class TestMonitor(unittest.TestCase):
    def test_stats_from_injected_probe(self):
        seq = [{"ok": True, "gpus": [{"free_mib": f, "util_pct": 50, "temp_c": 60}]}
               for f in (1000.0, 800.0)]
        it = iter(seq)
        m = sched.Monitor(interval=0.5, probe=lambda: next(it))
        m.sample_once()
        m.sample_once()
        st = m.stats()
        self.assertEqual(st["samples"], 2)
        self.assertEqual(st["free_min"], 800.0)
        self.assertEqual(st["free_drift"], -200.0)

    def test_stats_without_gpu(self):
        m = sched.Monitor(interval=0.5, probe=lambda: {"ok": False, "reason": "无 nvidia-smi"})
        m.sample_once()
        self.assertEqual(m.stats()["samples"], 0)


if __name__ == "__main__":
    unittest.main()
