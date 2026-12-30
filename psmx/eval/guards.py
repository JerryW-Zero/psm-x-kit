# -*- coding: utf-8 -*-
"""三个守门检查（对应 R57）：泄漏、近零 loss、复读。

这些不是"评估指标"，是训练前的体检。历史上出现过的三种症状各对应一项，
任何一项不通过都不该开训。
"""
from __future__ import annotations

from .style_eval import repetition


def leak(train_records, evalset):
    from .evalset import isolation
    res = isolation(train_records, evalset)
    res["check"] = "leak"
    return res


def degenerate(losses, near_zero=1e-3, min_points=5):
    """loss 长期贴近 0 通常意味着标签泄漏进输入，而不是学得好。"""
    losses = [float(x) for x in losses]
    if len(losses) < min_points:
        return {"check": "degenerate", "ok": True, "reason": "样本点太少，不判定",
                "losses": len(losses)}
    tail = losses[-min_points:]
    avg = sum(tail) / len(tail)
    ok = avg > near_zero
    return {"check": "degenerate", "ok": ok, "avg_loss": round(avg, 6),
            "reason": "正常" if ok else "最近 %d 个 loss 平均值 %.2e 已接近 0，疑似标签泄漏"
                                       % (min_points, avg)}


def repetition_guard(texts, max_dup=0.35, min_distinct2=0.05):
    rep = repetition(texts)
    ok = rep["dup_ratio"] <= max_dup and rep["distinct2"] >= min_distinct2
    return {"check": "repetition", "ok": ok, **rep,
            "reason": "正常" if ok else "重复度过高（dup=%.2f, distinct2=%.3f）"
                                       % (rep["dup_ratio"], rep["distinct2"])}


def preflight(train_records, evalset, losses=None, sample_outputs=None):
    checks = [leak(train_records, evalset)]
    if losses is not None:
        checks.append(degenerate(losses))
    if sample_outputs is not None:
        checks.append(repetition_guard(sample_outputs))
    return {"ok": all(c["ok"] for c in checks), "checks": checks}
