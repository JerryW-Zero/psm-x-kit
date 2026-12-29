# -*- coding: utf-8 -*-
"""任务路由：把"这个任务该落在哪台设备"从口头约定变成可执行判定。

与 psmx/router.py 的分工
------------------------
- router.py      ：纯策略，只按任务画像 + 显存数字给出结论（无状态、可单测）。
- task_router.py ：带上下文的路由，会看本进程已预约显存、端点能力、受保护端点，
                   并把结论翻译成内存护栏能执行的准入请求。
"""
from __future__ import annotations

from ..router import TASK_PROFILES

# 需要把权重+梯度+优化器放进显存的任务，CPU 降级基本没意义，只作最后手段
_HEAVY = {"train_lora", "dpo"}


class TaskRouter:
    def __init__(self, snapshot, guard=None, prefer_kind=("cuda", "endpoint", "cpu")):
        self.snap = snapshot
        self.guard = guard
        self.prefer_kind = prefer_kind

    # ---- 内部 ----
    def _devices(self, kind):
        return [d for d in self.snap.get("devices", []) if d.get("kind") == kind]

    def _pick_cuda(self):
        cudas = self._devices("cuda")
        if not cudas:
            return None
        ready = [d for d in cudas if d.get("compute_ready")] or cudas
        # 余量最大者优先；余量未知的排最后
        ready.sort(key=lambda d: (d.get("free_mib") is None, -(d.get("free_mib") or 0)))
        return ready[0]

    def _pick_endpoint(self, need_embeddings=False):
        eps = [d for d in self._devices("endpoint")]
        if need_embeddings:
            eps = [d for d in eps if d.get("embeddings")]
        # 受保护端点优先（它本来就是常驻服务，不额外占资源）
        eps.sort(key=lambda d: (not d.get("protected"), d["id"]))
        return eps[0] if eps else None

    # ---- 对外 ----
    def plan(self, task, need_mib=None, reserve=True):
        """返回 {"ok", "task", "device", "device_id", "need_mib", "degraded", "reason"}。

        reserve=False 为干跑：只判断"此刻能不能接"，不占用额度（用于计划预览）。
        """
        prof = TASK_PROFILES.get(task)
        if prof is None:
            return {"ok": False, "task": task, "device": None,
                    "reason": "未知任务类型 %r，可选：%s" % (task, sorted(TASK_PROFILES))}

        need = prof["needs"]
        want = float(need_mib if need_mib is not None else prof.get("min_free_mib") or 0)

        if need == "cpu":
            return {"ok": True, "task": task, "device": "cpu", "device_id": "cpu:0",
                    "need_mib": 0.0, "degraded": False,
                    "reason": prof["why"] + "；单条查询走 CPU 更划算"}

        if need in ("llm", "llm_embed"):
            ep = self._pick_endpoint(need_embeddings=(need == "llm_embed"))
            if ep is None:
                return {"ok": False, "task": task, "device": None,
                        "reason": "没有可用端点" + ("（或未开启 embeddings）" if need == "llm_embed" else "")}
            ok, why, granted = (True, "端点只读调用", 0.0)
            if self.guard and reserve:
                ok, why, granted = self.guard.try_acquire(ep, 0)
            elif self.guard:
                why = "端点只读调用（预览，不占额度）"
            return {"ok": ok, "task": task, "device": "endpoint", "device_id": ep["id"],
                    "endpoint": ep["name"], "need_mib": granted, "degraded": False,
                    "protected": bool(ep.get("protected")), "reason": prof["why"] + "；" + why}

        # 需要算力：cuda 优先
        dev = self._pick_cuda()
        if dev is None:
            return {"ok": True, "task": task, "device": "cpu", "device_id": "cpu:0",
                    "need_mib": 0.0, "degraded": True,
                    "reason": prof["why"] + "；本机无 NVIDIA 计算设备，降级到 CPU"}

        if self.guard and reserve:
            ok, why, granted = self.guard.try_acquire(dev, want)
            if not ok:
                return {"ok": False, "task": task, "device": "cuda", "device_id": dev["id"],
                        "need_mib": want, "reason": prof["why"] + "；" + why}
        elif self.guard:
            avail = self.guard.available(dev)
            if avail is None:
                return {"ok": False, "task": task, "device": "cuda", "device_id": dev["id"],
                        "need_mib": want, "reason": prof["why"] + "；余量未知，预览即拒绝"}
            if avail < want + self.guard.min_free_after_mib:
                return {"ok": False, "task": task, "device": "cuda", "device_id": dev["id"],
                        "need_mib": want,
                        "reason": prof["why"] + "；可用 %.0f MiB 不足以容纳 %.0f MiB（预览）"
                                  % (avail, want)}
            granted, why = want, "预览：需 %.0f MiB，当前可用 %.0f MiB" % (want, avail)
        else:
            granted, why = want, "未启用护栏"

        warn = None
        if not dev.get("compute_ready"):
            warn = "检测到 NVIDIA 显卡但当前 Python 跑不了 CUDA，需换带 CUDA 的解释器"

        if task in _HEAVY and dev.get("compute_ready") is False:
            return {"ok": False, "task": task, "device": "cuda", "device_id": dev["id"],
                    "need_mib": 0.0, "reason": warn}

        out = {"ok": True, "task": task, "device": "cuda", "device_id": dev["id"],
               "device_name": dev.get("name"), "need_mib": granted,
               "degraded": False, "reason": prof["why"] + "；" + why}
        if warn:
            out["warning"] = warn
        return out

    def plan_all(self, reserve=False):
        """默认干跑：给"这台机器现在能干什么"的全景，不占用任何额度。"""
        return {t: self.plan(t, reserve=reserve) for t in TASK_PROFILES}
