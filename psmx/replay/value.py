# -*- coding: utf-8 -*-
"""样本学习价值评分与四级分流（对应 R14-R20、R35）。

核心立场（R15）：高损失 ≠ 高价值。自动回复、引用错配、纯媒体占位这些样本
损失往往很大，但它们教给模型的是错的东西，必须先按"风险"压下去再谈价值。
"""
from __future__ import annotations

import re
from collections import Counter

AUTO_REPLY_PATTERNS = [
    "此消息为自动回复", "[自动回复]", "【自动回复】", "您已添加", "消息已发出，但被对方拒收",
    "对方正在输入", "该消息类型暂不支持", "撤回了一条消息",
]
MEDIA_ONLY = re.compile(r"^\s*[\[【(（]?\s*(图片|视频|语音|表情|文件|链接|动画表情|照片|位置|转账|红包)\s*[\]】)）]?\s*$")
TRUNCATED_END = ("…", "...", "。。")

# 七项指标权重：初值由规则给出，必须用实验确定（R17），这里不假装是结论
DEFAULT_WEIGHTS = {"Q": 0.20, "I": 0.30, "S": 0.20, "C": 0.15, "N": 0.10, "K": 0.05, "R": 0.35}

HIGH, NORMAL, REVIEW, QUARANTINE = "high", "normal", "review", "quarantine"


class Sample(object):
    """一条待评估样本。字段刻意保持最小：只放判定真正需要的信息。"""

    def __init__(self, text, author="self", source="chat", session=None, contact=None,
                 scene="wechat_daily", context_ok=True, has_quote=False,
                 quoted_author=None, corrected=False, draft=None, register=None):
        self.text = text or ""
        self.author = author
        self.source = source
        self.session = session or "s0"
        self.contact = contact
        self.scene = scene
        self.context_ok = context_ok
        self.has_quote = has_quote
        self.quoted_author = quoted_author
        self.corrected = corrected
        self.draft = draft
        self.register = register


class CorpusStats(object):
    """用于算新颖度与一致性：字符 3-gram 覆盖率 + 整体质心余弦。"""

    def __init__(self, dim=64):
        from ..memory.nodes import embed
        self._embed = embed
        self.dim = dim
        self.seen = Counter()
        self._sum = [0.0] * dim
        self._n = 0

    def _grams(self, text):
        t = re.sub(r"\s+", "", text or "")
        return [t[i:i + 3] for i in range(max(1, len(t) - 2))]

    def observe(self, text):
        for g in self._grams(text):
            self.seen[g] += 1
        v = self._embed(text, dim=self.dim)
        self._sum = [a + b for a, b in zip(self._sum, v)]
        self._n += 1

    def novelty(self, text):
        grams = self._grams(text)
        if not grams:
            return 0.0
        known = sum(1 for g in grams if self.seen.get(g))
        return 1.0 - known / len(grams)

    def consistency(self, text):
        if not self._n:
            return 0.5
        centroid = [x / self._n for x in self._sum]
        v = self._embed(text, dim=self.dim)
        dot = sum(a * b for a, b in zip(centroid, v))
        na = sum(a * a for a in centroid) ** 0.5
        nb = sum(b * b for b in v) ** 0.5
        return round(dot / (na * nb), 4) if na and nb else 0.5


def contamination(sample):
    """返回 (flags, risk)。risk 是 0-1，越接近 1 越该隔离。"""
    text = sample.text or ""
    flags = []
    if any(p in text for p in AUTO_REPLY_PATTERNS):
        flags.append("auto_reply")
    if MEDIA_ONLY.match(text):
        flags.append("media_only")
    if not sample.context_ok:
        flags.append("context_missing")
    if text.strip().endswith(TRUNCATED_END) and len(text.strip()) <= 12:
        flags.append("truncated")
    if sample.has_quote and sample.quoted_author and sample.quoted_author not in ("self", sample.author):
        # 引用别人的话却把整段当成"我说的"：最常见的身份错配（R19）
        flags.append("quote_identity_mismatch")
    if sample.author == "other":
        flags.append("not_self")
    risk = {"auto_reply": 0.9, "media_only": 0.85, "quote_identity_mismatch": 0.8,
            "context_missing": 0.7, "truncated": 0.5, "not_self": 1.0}
    score = max([risk[f] for f in flags], default=0.0)
    return flags, round(score, 3)


def features(sample, corpus=None, register=None):
    from ..style.register import COLLOQUIAL
    flags, risk = contamination(sample)
    text = sample.text or ""
    reg = register or sample.register

    q = 1.0 if sample.context_ok else 0.25
    q *= 0.5 if len(text.strip()) < 2 else 1.0

    identity = {"self": 1.0, "unknown": 0.45, "other": 0.0}.get(sample.author, 0.45)
    if "quote_identity_mismatch" in flags:
        identity = max(0.0, identity - 0.5)

    style = 0.5
    if reg == COLLOQUIAL or sample.source == "chat":
        style = 0.8 if len(text) <= 40 else 0.6
    if sample.corrected:
        style = min(1.0, style + 0.2)

    correction = 0.0
    if sample.corrected and sample.draft is not None and sample.draft != text:
        correction = 1.0
    elif sample.corrected:
        correction = 0.5

    novelty = corpus.novelty(text) if corpus else 0.5
    consist = corpus.consistency(text) if corpus else 0.5
    return {"Q": round(q, 3), "I": round(identity, 3), "S": round(style, 3),
            "C": round(correction, 3), "N": round(novelty, 3), "K": round(consist, 3),
            "R": risk, "flags": flags}


def score(f, weights=None):
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    p = (w["Q"] * f["Q"] + w["I"] * f["I"] + w["S"] * f["S"] + w["C"] * f["C"]
         + w["N"] * f["N"] + w["K"] * max(0.0, f["K"]) - w["R"] * f["R"])
    return round(p, 4)


def level(f, p):
    """四级分流。隔离优先于分数：风险一旦超标，再高分的样本也不进池。"""
    if f["R"] >= 0.6 or f["I"] < 0.2:
        return QUARANTINE
    if f["R"] >= 0.3 or f["I"] < 0.6:
        return REVIEW
    if p >= 0.55:
        return HIGH
    return NORMAL


def evaluate(sample, corpus=None, weights=None, register=None):
    f = features(sample, corpus=corpus, register=register)
    p = score(f, weights)
    return {"text": sample.text, "level": level(f, p), "score": p,
            "features": f, "session": sample.session, "contact": sample.contact,
            "scene": sample.scene, "source": sample.source, "corrected": sample.corrected}
