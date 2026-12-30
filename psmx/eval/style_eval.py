# -*- coding: utf-8 -*-
"""风格评测指标（对应 R5、R54）：检索侧与生成侧分开算。

四个指标各管一件事，不合成一个总分 —— 合成分数最容易掩盖"某一项其实崩了"：
  register_fit   期望语域标记是否真的出现（够不够像）
  leakage        其他语域标记是否漏进来（像不像串了味道）
  repetition     是否塌成复读机（R57 里出现过的症状）
  jsd            输出分布与参考分布的差距（整体形状）
"""
from __future__ import annotations

import math
import re
from collections import Counter

from ..style.register import MARKERS


def _count(text, words):
    return sum(text.count(w) for w in words)


def register_fit(texts, expected="colloquial"):
    if not texts:
        return 0.0
    hits = 0
    for t in texts:
        mine = _count(t, MARKERS.get(expected, []))
        others = sum(_count(t, MARKERS[k]) for k in MARKERS if k != expected)
        if mine > others:
            hits += 1
    return round(hits / len(texts), 4)


def leakage(texts, banned=("formal",)):
    if not texts:
        return 0.0
    leak = 0
    for t in texts:
        if any(_count(t, MARKERS[b]) > 0 for b in banned):
            leak += 1
    return round(leak / len(texts), 4)


def repetition(texts):
    if not texts:
        return {"dup_ratio": 0.0, "distinct1": 0.0, "distinct2": 0.0}
    norm = [re.sub(r"\s+", "", t) for t in texts]
    dup = 1.0 - len(set(norm)) / len(norm)

    def distinct(n):
        grams = []
        for t in norm:
            grams.extend(t[i:i + n] for i in range(max(1, len(t) - n + 1)))
        return round(len(set(grams)) / max(1, len(grams)), 4)

    return {"dup_ratio": round(dup, 4), "distinct1": distinct(1), "distinct2": distinct(2)}


def _dist(texts, markers):
    c = Counter()
    for t in texts:
        for m in markers:
            c[m] += t.count(m)
    total = sum(c.values()) or 1
    return {m: c[m] / total for m in markers}


def jsd(p, q):
    keys = set(p) | set(q)
    def _norm(d):
        s = sum(d.get(k, 0.0) for k in keys) or 1.0
        return {k: d.get(k, 0.0) / s for k in keys}
    p, q = _norm(p), _norm(q)
    out = 0.0
    for k in keys:
        m = 0.5 * (p[k] + q[k])
        if p[k] > 0:
            out += 0.5 * p[k] * math.log(p[k] / m, 2)
        if q[k] > 0:
            out += 0.5 * q[k] * math.log(q[k] / m, 2)
    return round(out, 4)


def distribution_distance(preds, refs, register="colloquial"):
    markers = MARKERS.get(register, [])
    return jsd(_dist(preds, markers), _dist(refs, markers))


def report(preds, refs, expected_register="colloquial", banned=("formal",)):
    return {
        "n": len(preds),
        "register_fit": register_fit(preds, expected_register),
        "leakage": leakage(preds, banned),
        "repetition": repetition(preds),
        "jsd": distribution_distance(preds, refs, expected_register),
    }


# ---- 检索侧（与生成侧分开评估，R5）----
def retrieval_report(hits, expected_channels, top_k=5):
    """看检索有没有把对的通道排到前面。expected_channels 与 hits 顺序对应。"""
    hits = hits[:top_k]
    if not hits:
        return {"hit_at_k": 0.0, "channel_precision": 0.0}
    good = sum(1 for h, ch in zip(hits, expected_channels) if h["channel"] == ch)
    first = 1.0 if hits and hits[0]["channel"] == expected_channels[0] else 0.0
    return {"hit_at_k": round(first, 4),
            "channel_precision": round(good / len(hits), 4),
            "channels": [h["channel"] for h in hits]}
