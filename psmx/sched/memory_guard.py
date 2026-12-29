# -*- coding: utf-8 -*-
"""显存护栏：在并发调度里防止"两个任务都看到够用，然后一起 OOM"。

三个概念要分清
--------------
- free_mib      ：驱动报的余量（只有 nvidia-smi 可信）
- held_mib      ：本进程其它任务已预约、还没释放的量
- available_mib ：free_mib - held_mib，准入判断只看这个

铁律：free_mib 为 None 时一律不允许 GPU 准入。宁可排队，不要赌。
"""
from __future__ import annotations

import threading


class MemoryGuard:
    def __init__(self, default_reserve_mib=512, min_free_after_mib=256):
        self.default_reserve_mib = default_reserve_mib
        self.min_free_after_mib = min_free_after_mib
        self._held = {}
        self._lock = threading.Lock()
        self._events = []

    # ---- 查询 ----
    def held(self, device_id):
        with self._lock:
            return self._held.get(device_id, 0.0)

    def available(self, device):
        free = device.get("free_mib")
        if free is None:
            return None
        return float(free) - self.held(device["id"])

    # ---- 准入 ----
    def try_acquire(self, device, need_mib):
        """返回 (ok, reason, granted_mib)。ok=True 时调用方必须配对 release。"""
        dev_id = device["id"]
        kind = device.get("kind")
        if kind == "endpoint":
            if device.get("protected"):
                return True, "受保护端点的只读调用不占本进程显存", 0.0
            return True, "端点显存由该服务自管，不纳入本进程预算", 0.0
        if kind == "cpu":
            return True, "CPU 任务不占显存", 0.0

        avail = self.available(device)
        if avail is None:
            return False, "拿不到可信显存余量（nvidia-smi 无输出），拒绝 GPU 准入", 0.0

        want = max(float(need_mib), 0.0)
        if want <= 0:
            # 未声明需求时按默认预留估算，避免"零成本"任务无限并发
            want = float(self.default_reserve_mib)

        if avail < want + self.min_free_after_mib:
            return False, ("%s 可用 %.0f MiB 不足以容纳 %.0f MiB（另需保留 %.0f MiB）"
                           % (dev_id, avail, want, self.min_free_after_mib)), 0.0

        with self._lock:
            self._held[dev_id] = self._held.get(dev_id, 0.0) + want
        self._log("acquire", dev_id, want)
        return True, "已预约 %.0f MiB" % want, want

    def release(self, device_id, granted_mib):
        if not granted_mib:
            return
        with self._lock:
            left = max(0.0, self._held.get(device_id, 0.0) - float(granted_mib))
            if left:
                self._held[device_id] = left
            else:
                self._held.pop(device_id, None)
        self._log("release", device_id, granted_mib)

    # ---- 观测 ----
    def _log(self, op, dev_id, mib):
        self._events.append({"op": op, "device": dev_id, "mib": round(float(mib), 1)})
        if len(self._events) > 500:
            del self._events[:250]

    def events(self):
        return list(self._events)

    def snapshot(self):
        with self._lock:
            return dict(self._held)
