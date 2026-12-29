# -*- coding: utf-8 -*-
"""显存/温度监控：后台采样，供调度器与人工判断共用。

为什么单独一层：nvidia-smi 是外部进程，采样要限频；而且"训练跑崩前先看温度"
这类判断不该写进调度逻辑里，应该由监控数据说话。
"""
from __future__ import annotations

import threading
import time

from .. import detect


class Monitor:
    def __init__(self, interval=2.0, max_samples=600, probe=None):
        self.interval = max(0.5, float(interval))
        self.max_samples = max_samples
        self._probe = probe or detect.nvidia_smi
        self._samples = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    # ---- 生命周期 ----
    def start(self):
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="psmx-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=self.interval + 2)

    def _loop(self):
        while not self._stop.is_set():
            self.sample_once()
            self._stop.wait(self.interval)

    # ---- 采样 ----
    def sample_once(self):
        res = self._probe()
        rec = {"t": time.time(), "ok": bool(res.get("ok")), "gpus": res.get("gpus") or []}
        with self._lock:
            self._samples.append(rec)
            if len(self._samples) > self.max_samples:
                del self._samples[: len(self._samples) - self.max_samples]
        return rec

    def latest(self):
        with self._lock:
            return self._samples[-1] if self._samples else None

    def stats(self):
        with self._lock:
            samples = [s for s in self._samples if s["ok"] and s["gpus"]]
        if not samples:
            return {"samples": 0, "reason": "无有效采样（没有 nvidia-smi 或尚未开始）"}
        utils, temps, frees = [], [], []
        for s in samples:
            g = s["gpus"][0]
            if g.get("util_pct") is not None:
                utils.append(g["util_pct"])
            if g.get("temp_c") is not None:
                temps.append(g["temp_c"])
            if g.get("free_mib") is not None:
                frees.append(g["free_mib"])
        out = {
            "samples": len(samples),
            "util_avg": round(sum(utils) / len(utils), 1) if utils else None,
            "util_max": max(utils) if utils else None,
            "temp_max": max(temps) if temps else None,
            "free_min": min(frees) if frees else None,
            "free_last": frees[-1] if frees else None,
        }
        if len(frees) >= 2:
            # 采样首尾对比：净下降说明有未释放的占用（泄漏或别人在用）
            out["free_drift"] = round(frees[-1] - frees[0], 1)
        return out
