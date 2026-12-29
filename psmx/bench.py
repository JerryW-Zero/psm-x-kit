# -*- coding: utf-8 -*-
"""PSM-X 基准：三组可独立运行的测量，没有对应硬件就自动跳过并说明原因。

  cuda_gemm   需要 torch + CUDA（无则跳过）
  cpu_kernel  需要 numpy（无则跳过）；这是 RKHS 核记忆的 CPU 侧基线
  llm_http    只需 HTTP，任何 OpenAI 兼容端点都能测（llama.cpp / ollama / vLLM）
"""
from __future__ import annotations

import json
import time
import urllib.request


# ---------------------------------------------------------------- CUDA GEMM
def cuda_gemm(sizes=(1024, 2048, 4096), warmup=3, iters=10):
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "skipped": True, "reason": f"未安装 torch（{type(e).__name__}）"}
    if not torch.cuda.is_available():
        return {"ok": False, "skipped": True, "reason": "torch 存在但 CUDA 不可用"}

    torch.backends.cuda.matmul.allow_tf32 = True
    rows = []
    for n in sizes:
        a = torch.randn(n, n, device="cuda", dtype=torch.float16)
        b = torch.randn(n, n, device="cuda", dtype=torch.float16)
        for _ in range(warmup):
            a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            a @ b
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / iters
        rows.append({"n": n, "ms": round(dt * 1e3, 2),
                     "tflops_fp16": round(2 * n**3 / dt / 1e12, 2)})
        del a, b
        torch.cuda.empty_cache()

    # 风格编码器形状：一次 1024 条 x 768 维 -> 512 维
    enc = {}
    for name, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        x = torch.randn(1024, 768, device="cuda", dtype=dtype)
        w = torch.randn(768, 512, device="cuda", dtype=dtype)
        for _ in range(5):
            x @ w
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            x @ w
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 50
        enc[name] = {"ms_per_batch": round(dt * 1e3, 3),
                     "samples_per_sec": round(1024 / dt, 0)}
        del x, w
        torch.cuda.empty_cache()

    return {"ok": True, "device": torch.cuda.get_device_name(0),
            "gemm": rows, "encoder_1024x768x512": enc,
            "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / 2**20, 0)}


# ---------------------------------------------------------------- CPU kernel
def cpu_kernel(n_mem=10000, n_query=512, dim=768, reps=1):
    try:
        import numpy as np
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "skipped": True, "reason": f"未安装 numpy（{type(e).__name__}）"}

    rng = np.random.default_rng(0)
    X = rng.standard_normal((n_mem, dim), dtype=np.float32)
    Q = rng.standard_normal((n_query, dim), dtype=np.float32)
    sigma = 1.0

    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        d2 = (Q * Q).sum(1)[:, None] + (X * X).sum(1)[None, :] - 2.0 * (Q @ X.T)
        _ = np.exp(-np.maximum(d2, 0) / (2 * sigma * sigma))
        times.append(time.perf_counter() - t0)
    dt = min(times)
    return {"ok": True, "shape": f"{n_query}x{n_mem}x{dim}",
            "ms": round(dt * 1e3, 1),
            "ms_per_single_query": round(dt * 1e3 / n_query, 4)}


# ---------------------------------------------------------------- LLM over HTTP
def _post(url, payload, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def llm_http(base="http://127.0.0.1:8080", n_predict=(32, 64),
             prompt="用一句话说明你喜欢什么样的聊天方式。", reps=2):
    base = base.rstrip("/")
    rows = []
    for n in n_predict:
        for _ in range(reps):
            try:
                t0 = time.perf_counter()
                r = _post(base + "/completion", {
                    "prompt": prompt, "n_predict": n, "temperature": 0.7,
                    "top_p": 0.9, "cache_prompt": False, "stream": False,
                })
                wall = time.perf_counter() - t0
                tim = r.get("timings") or {}
                rows.append({
                    "n_predict": n,
                    "wall_ms": round(wall * 1e3, 0),
                    "tokens": tim.get("predicted_n"),
                    "prompt_ms": round(tim.get("prompt_ms", 0) or 0, 1),
                    "decode_tok_per_sec": round(tim.get("predicted_per_second", 0) or 0, 2),
                })
            except Exception as e:  # noqa: BLE001
                rows.append({"n_predict": n, "error": f"{type(e).__name__}: {e}"[:160]})
                break
    ok = [r for r in rows if "decode_tok_per_sec" in r]
    summary = {}
    for n in n_predict:
        vals = [r["decode_tok_per_sec"] for r in ok if r["n_predict"] == n]
        if vals:
            summary[str(n)] = round(sum(vals) / len(vals), 2)
    return {"ok": bool(ok), "base": base, "runs": rows,
            "decode_tok_per_sec_avg": summary,
            "prompt_ms_avg": round(sum(r.get("prompt_ms", 0) for r in ok) / len(ok), 1) if ok else None}


def run_all(llm_base=None):
    import os

    base = llm_base or os.environ.get("PSMX_LLM_BASE", "http://127.0.0.1:8080")
    return {
        "cuda_gemm": cuda_gemm(),
        "cpu_kernel": cpu_kernel(),
        "llm_http": llm_http(base),
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# ---------------------------------------------------------------- 双设备并行（D 项）
def _kernel_loop(seconds):
    """在 GPU 上持续跑 fp16 GEMM，返回 (iters, tflops)。无 CUDA 抛运行时错误以外的说明。"""
    import torch  # 调用方保证可用

    n = 4096
    a = torch.randn(n, n, device="cuda", dtype=torch.float16)
    b = torch.randn(n, n, device="cuda", dtype=torch.float16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    iters = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        a @ b
        iters += 1
        if iters % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    del a, b
    torch.cuda.empty_cache()
    return iters, (2 * n ** 3 * iters / dt / 1e12)


def _gen_loop(base, n_reqs, n_predict, prompt="讲一句关于雨的话。"):
    """连续请求端点，返回 (tokens, tok_per_sec, wall)。"""
    total, t0 = 0, time.perf_counter()
    for _ in range(n_reqs):
        r = _post(base.rstrip("/") + "/completion", {
            "prompt": prompt, "n_predict": n_predict, "temperature": 0.7,
            "top_p": 0.9, "cache_prompt": False, "stream": False,
        })
        total += ((r.get("timings") or {}).get("predicted_n") or 0)
    wall = time.perf_counter() - t0
    return total, (total / wall if wall else 0.0), wall


def parallel_gain(base="http://127.0.0.1:8080", kernel_secs=8.0, gen_reqs=4, n_predict=64):
    """D 项：调度后总吞吐。

    三组测量：
      A 只有 GPU 重负载（持续 GEMM，固定时长）
      B 只有端点生成（固定请求数）
      C 两者经调度器同时跑
    串行基线 = A + B；并行收益 = (A+B)/C。
    同时比较 C 里两条链路各自的速率衰减，避免"总吞吐涨了但服务被打坏"。
    """
    from .sched import MemoryGuard, Scheduler, TaskRouter, snapshot

    try:
        import torch  # noqa: F401
        has_cuda = __import__("torch").cuda.is_available()
    except Exception:  # noqa: BLE001
        has_cuda = False

    out = {"base": base, "kernel_secs": kernel_secs, "gen_reqs": gen_reqs,
           "n_predict": n_predict, "ok": True}

    # A: GPU 单独
    if has_cuda:
        iters_a, tflops_a = _kernel_loop(kernel_secs)
        t_a = kernel_secs
    else:
        iters_a, tflops_a, t_a = 0, None, 0.0
        out["cuda"] = "无可用 CUDA，A/C 的 GPU 侧跳过"

    # B: 端点单独
    try:
        toks_b, tps_b, t_b = _gen_loop(base, gen_reqs, n_predict)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "reason": "端点不可用: %s: %s" % (type(e).__name__, e)}

    out["A_gpu_alone"] = {"secs": round(t_a, 2), "iters": iters_a,
                          "tflops": round(tflops_a, 2) if tflops_a else None}
    out["B_llm_alone"] = {"secs": round(t_b, 2), "tokens": toks_b,
                          "tok_per_sec": round(tps_b, 2)}

    # C: 两者同时，经调度器
    snap = snapshot(with_torch=has_cuda)
    guard = MemoryGuard()
    rtr = TaskRouter(snap, guard)
    sch = Scheduler(snap, rtr, guard=guard, workers=2, retries=0,
                    max_parallel_per_device=1, logger=None)

    box = {}

    def job_gpu(plan):
        if not has_cuda:
            return {"skipped": True}
        it, tf = _kernel_loop(kernel_secs)
        box["gpu"] = (it, tf)
        return {"iters": it, "tflops": round(tf, 2)}

    def job_llm(plan):
        toks, tps, wall = _gen_loop(base, gen_reqs, n_predict)
        box["llm"] = (toks, tps, wall)
        return {"tokens": toks, "tok_per_sec": round(tps, 2), "secs": round(wall, 2)}

    t_c0 = time.perf_counter()
    items = []
    if has_cuda:
        items.append(("batch_kernel", job_gpu, 512, 1))
    items.append(("llm_infer", job_llm, 0, 2))
    res = sch.run(items, timeout=kernel_secs * 4 + gen_reqs * n_predict * 2 + 120)
    t_c = time.perf_counter() - t_c0
    sch.close()

    serial = t_a + t_b
    out["C_parallel"] = {"wall_secs": round(t_c, 2),
                         "speedup_vs_serial": round(serial / t_c, 2) if t_c else None,
                         "tasks": [{"task": r["task"], "ok": r["ok"],
                                    "device": r["plan"].get("device_id"),
                                    "ms": r["elapsed_ms"], "error": r["error"]}
                                   for r in res if r]}
    if "gpu" in box:
        it_c, tf_c = box["gpu"]
        out["C_parallel"]["gpu_tflops"] = round(tf_c, 2)
        out["C_parallel"]["gpu_vs_alone_pct"] = (
            round((tf_c - tflops_a) / tflops_a * 100, 1) if tflops_a else None)
    if "llm" in box:
        toks_c, tps_c, wall_c = box["llm"]
        out["C_parallel"]["llm_tok_per_sec"] = round(tps_c, 2)
        out["C_parallel"]["llm_vs_alone_pct"] = (
            round((tps_c - tps_b) / tps_b * 100, 1) if tps_b else None)
    return out
