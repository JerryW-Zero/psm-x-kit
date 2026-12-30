# -*- coding: utf-8 -*-
"""语域判定（对应 R6-R9、R46）：先把"这是口语还是书面还是技术讨论"判出来。

它是数据入库的第一道分类器，不是生成质量评估器。刻意用规则：
可解释、可单测、在合成数据上没有训练成本，也便于以后换成模型而不改调用方。
"""
from __future__ import annotations

import re

COLLOQUIAL = "colloquial"
FORMAL = "formal"
TECHNICAL = "technical"

# 三组标记词也供评测与污染检测复用（见 psmx/eval/style_eval.py）
MARKERS = {
    COLLOQUIAL: ["哈哈", "这也太", "不是吧", "整", "行吧", "啊", "呀", "嘛", "emmm", "笑死",
                 "？", "！", "哦", "嗯", "咋", "呗"],
    FORMAL: ["因此", "综上", "并非", "本文", "由此可见", "首先", "其次", "然而", "不仅",
             "所谓", "值得", "无论是", "这一现象", "多因素", "综上所述"],
    TECHNICAL: ["显存", "吞吐", "延迟", "并发", "参数", "推理", "训练", "显卡", "调度",
                "显存占用", "gpu", "cuda", "vulkan", "batch", "token", "内存", "缓存"],
}

_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_SENT = re.compile(r"[^。！？!?\n]+")


def _density(text, words):
    return sum(text.count(w) for w in words)


def classify(text):
    """返回 dict(register, scores, evidence)。分数为归一化后的相对强度。"""
    text = text or ""
    low = text.lower()
    sents = [s for s in _SENT.findall(text) if s.strip()] or [text]
    avg_len = sum(len(s) for s in sents) / max(1, len(sents))

    coll = _density(text, MARKERS[COLLOQUIAL]) * 1.0 + len(_EMOJI.findall(text)) * 1.5
    coll += 1.5 if avg_len <= 12 else 0.0          # 短句更口语
    coll += 0.5 if "？" in text or "！" in text else 0.0

    form = _density(text, MARKERS[FORMAL]) * 1.2
    form += 1.0 if avg_len >= 30 else 0.0          # 长句更书面
    form += 0.5 if "。" in text else 0.0

    tech = _density(low, MARKERS[TECHNICAL]) * 1.2
    tech += 0.5 if re.search(r"\d+\s*(gb|mb|ms|tok)", low) else 0.0

    raw = {COLLOQUIAL: coll, FORMAL: form, TECHNICAL: tech}
    total = sum(raw.values()) or 1.0
    scores = {k: round(v / total, 4) for k, v in raw.items()}
    best = max(scores, key=lambda k: scores[k])
    return {"register": best, "scores": scores,
            "evidence": {"avg_sentence_len": round(avg_len, 1),
                         "emoji": len(_EMOJI.findall(text)),
                         "markers": {k: _density(low if k == TECHNICAL else text, v)
                                     for k, v in MARKERS.items()}}}
