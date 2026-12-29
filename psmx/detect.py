# -*- coding: utf-8 -*-
"""PSM-X 硬件与后端探测：零第三方依赖，Windows / Linux / macOS 通用。

设计原则
--------
1. 只做探测，不加载模型、不建 CUDA 上下文（除非显式要求）。
2. 任何一项探测失败都不抛异常，只在结果里记 ok=False 和原因。
3. 显存数字宁可报"不可信"也不报错数——WDDM 下 CUDA 会骗人。
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys


def _run(cmd, timeout=15):
    """执行外部命令，失败返回 (None, 错误串)。"""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            return None, (p.stderr or p.stdout or "").strip()[:300]
        return p.stdout.strip(), None
    except FileNotFoundError:
        return None, "命令不存在"
    except subprocess.TimeoutExpired:
        return None, "超时"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def cpu_info():
    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "logical_cores": os.cpu_count(),
    }
    ram = None
    try:
        if sys.platform.startswith("win"):
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                ram = {"total_gib": round(st.ullTotalPhys / 2**30, 1),
                       "avail_gib": round(st.ullAvailPhys / 2**30, 1)}
        else:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            ram = {"total_gib": round(total / 2**30, 1), "avail_gib": None}
    except Exception:  # noqa: BLE001
        pass
    info["ram"] = ram
    try:
        import numpy

        info["numpy"] = numpy.__version__
    except Exception:  # noqa: BLE001
        info["numpy"] = None
    return info


def nvidia_smi():
    """不导入 torch，直接用 nvidia-smi —— 唯一可信的显存来源。"""
    exe = shutil.which("nvidia-smi") or (
        r"C:\Windows\System32\nvidia-smi.exe" if os.path.exists(r"C:\Windows\System32\nvidia-smi.exe") else None
    )
    if not exe:
        return {"ok": False, "reason": "未找到 nvidia-smi"}
    out, err = _run([exe, "--query-gpu=name,memory.total,memory.used,memory.free,"
                           "utilization.gpu,temperature.gpu,driver_version,pcie.link.gen.current,"
                           "pcie.link.width.current",
                     "--format=csv,noheader,nounits"])
    if out is None:
        return {"ok": False, "reason": err}
    gpus = []
    for line in out.splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) < 9:
            continue
        gpus.append({
            "name": f[0],
            "total_mib": _num(f[1]), "used_mib": _num(f[2]), "free_mib": _num(f[3]),
            "util_pct": _num(f[4]), "temp_c": _num(f[5]),
            "driver": f[6], "pcie_gen": f[7], "pcie_width": f[8],
        })
    return {"ok": True, "gpus": gpus, "source": "nvidia-smi"}


def _num(s):
    try:
        return float(s)
    except Exception:  # noqa: BLE001
        return None


def torch_backend():
    """可选：有 torch 才探。不建 CUDA 上下文以外的动作。"""
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": f"未安装 torch（{type(e).__name__}）"}
    info = {"ok": True, "version": torch.__version__, "cuda_build": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()), "devices": []}
    if info["cuda_available"]:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["devices"].append({
                "index": i,
                "name": p.name,
                "capability": ".".join(str(x) for x in torch.cuda.get_device_capability(i)),
                "total_mib": round(p.total_memory / 2**20, 0),
                "sm_count": getattr(p, "multi_processor_count", None),
            })
        # 明确标注不可信：Windows WDDM 下 mem_get_info 会虚高
        try:
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["mem_get_info_free_mib"] = round(free_b / 2**20, 0)
            info["mem_get_info_reliable"] = not sys.platform.startswith("win")
            if sys.platform.startswith("win"):
                info["warning"] = ("WDDM 下 cudaMemGetInfo 会报接近满额的空闲显存，"
                                   "不可用于判断余量；请以 nvidia-smi 的 memory.free 为准")
        except Exception:  # noqa: BLE001
            pass
    return info


def llm_endpoints(urls=None, timeout=3):
    """探测 OpenAI 兼容端点（llama.cpp / ollama / vLLM 均可）。"""
    import urllib.request

    if urls is None:
        env = os.environ.get("PSMX_LLM_URLS", "")
        urls = [u.strip() for u in env.split(",") if u.strip()] or ["http://127.0.0.1:8080"]
    out = []
    for base in urls:
        rec = {"base": base, "ok": False}
        try:
            with urllib.request.urlopen(base.rstrip("/") + "/v1/models", timeout=timeout) as r:
                body = json.loads(r.read().decode("utf-8", "replace"))
            models = [m.get("id") or m.get("name") for m in body.get("data", body.get("models", []))]
            rec.update({"ok": True, "models": [m for m in models if m]})
            # 探测 embeddings 能力（多数 llama.cpp 默认关闭）
            try:
                req = urllib.request.Request(
                    base.rstrip("/") + "/v1/embeddings",
                    data=json.dumps({"input": ["probe"], "model": (rec["models"] or ["probe"])[0]}).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=max(timeout, 10)) as r:
                    json.loads(r.read().decode())
                rec["embeddings"] = True
            except Exception as e:  # noqa: BLE001
                rec["embeddings"] = False
                rec["embeddings_error"] = str(e)[:120]
        except Exception as e:  # noqa: BLE001
            rec["reason"] = f"{type(e).__name__}: {e}"[:160]
        out.append(rec)
    return out


def detect(with_torch=True):
    return {
        "cpu": cpu_info(),
        "nvidia": nvidia_smi(),
        "torch": torch_backend() if with_torch else {"ok": False, "reason": "已跳过"},
        "llm_endpoints": llm_endpoints(),
    }


if __name__ == "__main__":
    print(json.dumps(detect(), ensure_ascii=False, indent=2))
