# -*- coding: utf-8 -*-
"""PSM-X 设备路由器：把"哪张卡算什么"写成可执行规则，而不是口头约定。

三条硬规则（来自实测，写进代码而不是文档里）
------------------------------------------------
1. 保护优先级：protected 端点（默认 8080 正式推理服务）不参与任何抢占式调度。
2. 显存看 nvidia-smi，不看 cudaMemGetInfo —— Windows WDDM 下后者会虚高十倍。
3. 单条在线查询的核计算走 CPU（实测 0.13ms/条，省掉 H2D），批量才上 GPU。
"""
from __future__ import annotations

# 任务类型 -> 能力画像
TASK_PROFILES = {
    "train_lora":      {"needs": "cuda",   "min_free_mib": 6000, "why": "训练要权重+梯度+优化器状态，显存需求大"},
    "dpo":             {"needs": "cuda",   "min_free_mib": 6000, "why": "DPO 需同时常驻 policy 与 reference"},
    "contrastive":     {"needs": "cuda",   "min_free_mib": 3000, "why": "对比学习 batch 较大"},
    "batch_kernel":    {"needs": "cuda",   "min_free_mib": 400,  "why": "批量核矩阵，实测峰值 <150MiB"},
    "batch_encode":    {"needs": "cuda",   "min_free_mib": 400,  "why": "风格编码器批量前向"},
    "single_kernel":   {"needs": "cpu",    "min_free_mib": 0,    "why": "单条查询 CPU 0.13ms，搬运不划算"},
    "llm_infer":       {"needs": "llm",    "min_free_mib": 0,    "why": "走已加载的推理服务，不重复占显存"},
    "embedding":       {"needs": "llm_embed", "min_free_mib": 0, "why": "需要端点以 --embeddings 启动"},
}

DEFAULT_POLICY = {
    "protected_endpoints": ["http://127.0.0.1:8080"],
    "protected_note": "正式推理服务最高保护优先级：不重启、不替换、不参与抢占",
}


def _gpu_by_backend(detect_result, backend):
    """按后端挑 GPU。vulkan 端点无法从这里得知跑在哪张卡，交由调用方指定。

    注意：torch 未安装 != 没有 CUDA 卡。只要 nvidia-smi 能列出 NVIDIA 卡，
    就说明驱动层有可用 GPU，此时返回 via="nvidia-smi" 并标记 torch_missing，
    由调用方给出"装 CUDA 版 torch"的提示，而不是错误地说"无 CUDA"。
    """
    if backend != "cuda":
        return None
    t = detect_result.get("torch") or {}
    if t.get("ok") and t.get("cuda_available"):
        devs = t.get("devices") or []
        if devs:
            return {"kind": "cuda", "name": devs[0]["name"], "index": 0,
                    "total_mib": devs[0].get("total_mib"), "via": "torch"}
    nv = detect_result.get("nvidia") or {}
    if nv.get("ok") and nv.get("gpus"):
        g = nv["gpus"][0]
        return {"kind": "cuda", "name": g.get("name"), "index": 0,
                "total_mib": g.get("total_mib"), "via": "nvidia-smi",
                "torch_missing": True}
    return None


def free_mib_trusted(detect_result, gpu_name=None):
    """只用 nvidia-smi 的 free_mib；拿不到就返回 None（不猜）。"""
    nv = detect_result.get("nvidia") or {}
    if not nv.get("ok"):
        return None
    for g in nv.get("gpus", []):
        if gpu_name is None or gpu_name.lower() in (g.get("name") or "").lower():
            return g.get("free_mib")
    return None


def route(task, detect_result, policy=None):
    policy = policy or DEFAULT_POLICY
    prof = TASK_PROFILES.get(task)
    if prof is None:
        return {"task": task, "device": None, "ok": False,
                "reason": f"未知任务类型 {task!r}，可选：{sorted(TASK_PROFILES)}"}

    need = prof["needs"]
    reason = prof["why"]

    if need == "cpu":
        return {"task": task, "device": "cpu", "ok": True,
                "reason": reason + "；已实测单条 0.13ms，无需 GPU"}

    if need in ("llm", "llm_embed"):
        eps = detect_result.get("llm_endpoints") or []
        for ep in eps:
            if not ep.get("ok"):
                continue
            if need == "llm_embed" and not ep.get("embeddings"):
                return {"task": task, "device": None, "ok": False,
                        "endpoint": ep["base"],
                        "reason": "端点未开启 embeddings（llama.cpp 需以 --embeddings 启动）",
                        "fix": "重启该端点并加 --embeddings；注意 protected 端点需人工批准"}
            return {"task": task, "device": "llm_endpoint", "endpoint": ep["base"], "ok": True,
                    "reason": reason + f"；端点模型 {ep.get('models')}"}
        return {"task": task, "device": None, "ok": False,
                "reason": "没有可用的 OpenAI 兼容端点（设置 PSMX_LLM_URLS）"}

    # 需要 GPU
    gpu = _gpu_by_backend(detect_result, "cuda")
    if not gpu:
        return {"task": task, "device": "cpu", "ok": True, "degraded": True,
                "reason": reason + "；但本机无可用 CUDA，降级到 CPU（会明显变慢）"}

    warn = None
    if gpu.get("torch_missing"):
        warn = ("torch 未安装或不是 CUDA 版；本机检测到 NVIDIA 显卡但当前解释器跑不了 CUDA，"
                "要真跑这项任务需换用带 CUDA 的 Python 环境")

    free = free_mib_trusted(detect_result, gpu["name"])
    if free is None:
        out = {"task": task, "device": "cuda:0", "ok": True, "uncertain": True,
               "gpu": gpu["name"],
               "reason": reason + "；但拿不到可信的 nvidia-smi 余量，运行前需人工确认"}
        if warn:
            out["warning"] = warn
        return out
    if free < prof["min_free_mib"]:
        out = {"task": task, "device": None, "ok": False, "gpu": gpu["name"],
               "free_mib": free, "need_mib": prof["min_free_mib"],
               "reason": f"{gpu['name']} 仅剩 {free:.0f} MiB，低于该任务门槛 "
                         f"{prof['min_free_mib']} MiB；先释放显存或改期"}
        if warn:
            out["warning"] = warn
        return out
    out = {"task": task, "device": "cuda:0", "gpu": gpu["name"],
           "free_mib": free, "ok": True, "reason": reason}
    if warn:
        out["warning"] = warn
    return out


def route_all(detect_result, policy=None):
    return {t: route(t, detect_result, policy) for t in TASK_PROFILES}
