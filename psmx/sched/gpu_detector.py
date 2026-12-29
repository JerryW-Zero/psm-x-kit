# -*- coding: utf-8 -*-
"""GPU 探测：把"这台机器有哪些计算设备"变成结构化列表。

设计原则
--------
1. 只认驱动层能看到的设备：NVIDIA 走 nvidia-smi，推理端点走 HTTP，其余归 CPU。
2. 不假设任何非 NVIDIA 显卡能跑 CUDA —— Vulkan / Metal 设备不会出现在 cuda 列表里。
3. 显存余量宁可为 None 也不猜：调用方拿到 None 必须当作"不可用于准入"。
"""
from __future__ import annotations

import os

from .. import detect

# 受保护端点：只允许只读调用，不参与抢占式调度（可用环境变量追加）
_DEFAULT_PROTECTED = ["http://127.0.0.1:8080"]


def protected_endpoints():
    extra = [u.strip() for u in os.environ.get("PSMX_PROTECTED_ENDPOINTS", "").split(",") if u.strip()]
    return _DEFAULT_PROTECTED + extra


def snapshot(with_torch=True):
    """返回 {"devices": [...], "raw": {...}, "protected": [...]}。"""
    raw = detect.detect(with_torch=with_torch)
    devices = []

    nv = raw.get("nvidia") or {}
    torch_ok = bool((raw.get("torch") or {}).get("cuda_available"))
    if nv.get("ok"):
        for i, g in enumerate(nv.get("gpus") or []):
            devices.append({
                "id": "cuda:%d" % i,
                "kind": "cuda",
                "name": g.get("name"),
                "total_mib": g.get("total_mib"),
                "free_mib": g.get("free_mib"),
                "util_pct": g.get("util_pct"),
                "temp_c": g.get("temp_c"),
                "source": "nvidia-smi",
                # 有卡 != 当前解释器能算：torch 未装或无 CUDA 版时为 False
                "compute_ready": torch_ok,
            })

    prot = protected_endpoints()
    for i, ep in enumerate(raw.get("llm_endpoints") or []):
        if not ep.get("ok"):
            continue
        base = ep["base"].rstrip("/")
        devices.append({
            "id": "endpoint:%d" % i,
            "kind": "endpoint",
            "name": base,
            "free_mib": None,          # 端点侧显存由该服务自己管，这里不可见
            "source": "http",
            "models": ep.get("models"),
            "embeddings": ep.get("embeddings"),
            "protected": base in prot,
        })

    devices.append({
        "id": "cpu:0",
        "kind": "cpu",
        "name": "cpu",
        "free_mib": None,
        "source": "local",
        "logical_cores": (raw.get("cpu") or {}).get("logical_cores"),
    })
    return {"devices": devices, "raw": raw, "protected": prot}


def devices_by_kind(snap, *kinds):
    return [d for d in snap.get("devices", []) if d.get("kind") in kinds]


def by_id(snap, device_id):
    for d in snap.get("devices", []):
        if d.get("id") == device_id:
            return d
    return None


def summary(devices):
    """一行一台设备，给人看的简表。"""
    lines = []
    for d in devices:
        free = d.get("free_mib")
        tail = ""
        if d["kind"] == "cuda":
            tail = " total=%.0f MiB free=%s util=%s%%" % (
                d.get("total_mib") or 0,
                "?" if free is None else "%.0f MiB" % free,
                "?" if d.get("util_pct") is None else "%.0f" % d["util_pct"],
            )
            if not d.get("compute_ready"):
                tail += " [torch 不可用]"
        elif d["kind"] == "endpoint":
            tail = " models=%s embeddings=%s%s" % (
                d.get("models"), d.get("embeddings"),
                " [受保护]" if d.get("protected") else "")
        lines.append("%-12s %-10s %s%s" % (d["id"], d["kind"], d.get("name"), tail))
    return "\n".join(lines)


if __name__ == "__main__":
    import json
    s = snapshot()
    print(json.dumps({"devices": s["devices"]}, ensure_ascii=False, indent=2))
    print(summary(s["devices"]))
