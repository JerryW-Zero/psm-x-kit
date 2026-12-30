# -*- coding: utf-8 -*-
"""三通道 + 场景权重（对应 R6-R13）。

铁律：聊天与作文永不同池。通道是数据来源的第一分类，语域是第二分类，
两者都不允许多值混用（混池会被 register 校验直接拒绝）。
"""
from __future__ import annotations

from . import nodes

CHAT = "chat"
ESSAY = "essay"
STYLE = "style"
CHANNELS = (CHAT, ESSAY, STYLE)

# 五类场景的初始权重：规则给初值，实际权重应靠反馈调（R13）
SCENE_WEIGHTS = {
    "wechat_daily":  {CHAT: 0.75, ESSAY: 0.10, STYLE: 0.15},
    "tech_chat":     {CHAT: 0.55, ESSAY: 0.30, STYLE: 0.15},
    "formal_article": {CHAT: 0.10, ESSAY: 0.75, STYLE: 0.15},
    "tech_analysis": {CHAT: 0.25, ESSAY: 0.60, STYLE: 0.15},
    "intimate":      {CHAT: 0.80, ESSAY: 0.05, STYLE: 0.15},
}


class ChannelWeights(object):
    """场景 → 通道权重；可被反馈微调，但被夹在 [0.02, 0.95] 并重新归一。"""

    def __init__(self, table=None):
        self.table = {k: dict(v) for k, v in (table or SCENE_WEIGHTS).items()}

    def scenes(self):
        return sorted(self.table)

    def weight(self, scene, channel):
        return self.table.get(scene, {}).get(channel, 0.0)

    def get(self, scene):
        return dict(self.table.get(scene, self.table["wechat_daily"]))

    def adjust(self, scene, channel, delta):
        """反馈驱动：正反馈抬权重，负反馈压权重；保持每场景权重和为 1。"""
        row = self.table.setdefault(scene, dict(SCENE_WEIGHTS["wechat_daily"]))
        row[channel] = min(0.95, max(0.02, row.get(channel, 0.0) + float(delta)))
        total = sum(row.values()) or 1.0
        for k in row:
            row[k] = round(row[k] / total, 6)
        return row


class ChannelIndex(object):
    """按通道归档父/子节点；通道之间物理隔离，检索时才融合。"""

    def __init__(self, max_chars=120):
        self.max_chars = max_chars
        self.parents = {c: [] for c in CHANNELS}

    def add(self, doc_id, channel, text, meta=None):
        if channel not in CHANNELS:
            raise ValueError("未知通道 %r，仅支持 %s" % (channel, list(CHANNELS)))
        parent = nodes.build(doc_id, text, channel=channel, meta=meta, max_chars=self.max_chars)
        self.parents[channel].append(parent)
        return parent

    def nodes(self, channel=None):
        if channel:
            return list(self.parents.get(channel, []))
        out = []
        for c in CHANNELS:
            out.extend(self.parents[c])
        return out

    def counts(self):
        return {c: len(self.parents[c]) for c in CHANNELS}

    def assert_pure(self, channel, register):
        """通道与语域互斥校验：聊天通道不允许混入书面语域样本（R9/R46）。"""
        if channel == CHAT and register == "formal":
            raise ValueError("书面语域样本不允许进入聊天通道（会污染口语风格）")
        if channel == ESSAY and register == "colloquial":
            raise ValueError("纯口语样本不允许进入作文通道（会污染书面风格）")
        return True
