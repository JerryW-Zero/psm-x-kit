# -*- coding: utf-8 -*-
"""表达策略选择 π(a|x,c)（对应 R24-R27、R55）。

策略层只决定"用哪种方式说"，不生成文字 —— 生成仍交给 llama.cpp / Qwen。
先规则先验，再按用户反馈做计数更新；显式不做强化学习（R27）。

防塌缩：任何策略概率被夹在 [floor, cap]，连续正反馈也不会让分布退化成单选。
"""
from __future__ import annotations

import random
from enum import Enum


class Strategy(str, Enum):
    DIRECT = "DIRECT"
    CASUAL = "CASUAL"
    HUMOR = "HUMOR"
    EXPLANATORY = "EXPLANATORY"
    EMOTIONAL = "EMOTIONAL"
    CONCISE = "CONCISE"
    FORMAL = "FORMAL"


ALL = [s.value for s in Strategy]

# 场景 → 策略先验（规则，未经训练）
SCENE_PRIOR = {
    "wechat_daily":   {"DIRECT": 1.0, "CASUAL": 3.0, "HUMOR": 2.0, "CONCISE": 2.5, "EXPLANATORY": 0.8, "EMOTIONAL": 0.7, "FORMAL": 0.1},
    "tech_chat":      {"DIRECT": 1.2, "CASUAL": 1.8, "HUMOR": 1.5, "EXPLANATORY": 3.0, "CONCISE": 1.2, "EMOTIONAL": 0.3, "FORMAL": 1.0},
    "formal_article": {"DIRECT": 0.5, "CASUAL": 0.2, "HUMOR": 0.3, "EXPLANATORY": 3.5, "CONCISE": 0.5, "EMOTIONAL": 0.5, "FORMAL": 4.0},
    "tech_analysis":  {"DIRECT": 1.0, "CASUAL": 0.4, "HUMOR": 0.4, "EXPLANATORY": 4.0, "CONCISE": 0.8, "EMOTIONAL": 0.2, "FORMAL": 2.5},
    "intimate":       {"DIRECT": 1.0, "CASUAL": 2.5, "HUMOR": 2.0, "CONCISE": 1.5, "EXPLANATORY": 0.5, "EMOTIONAL": 3.5, "FORMAL": 0.1},
}


def _normalize(d):
    total = sum(d.values()) or 1.0
    return {k: v / total for k, v in d.items()}


class StrategyPicker(object):
    def __init__(self, prior=None, decay=0.97, floor=0.01, cap=0.6):
        self.prior = {k: dict(v) for k, v in (prior or SCENE_PRIOR).items()}
        self.decay = decay
        self.floor = floor
        self.cap = cap
        self._counts = {}

    # ---- 先验 ----
    def prior_for(self, scene, register=None):
        base = dict(self.prior.get(scene, self.prior["wechat_daily"]))
        if register == "formal":
            base["FORMAL"] += 2.5
            base["EXPLANATORY"] += 1.0
            base["CASUAL"] *= 0.3
            base["HUMOR"] *= 0.3
        elif register == "technical":
            base["EXPLANATORY"] += 1.5
            base["CASUAL"] *= 0.7
        elif register == "colloquial":
            base["CASUAL"] += 1.5
            base["CONCISE"] += 0.5
        return _normalize(base)

    # ---- 分布 ----
    def distribution(self, scene, register=None):
        base = self.prior_for(scene, register)
        counts = self._counts.get(scene, {})
        total_feedback = sum(counts.values())
        if total_feedback:
            # 反馈占比最多占一半，规则先验始终保底（防止少量反馈把分布带跑偏）
            weight = min(0.5, total_feedback / (total_feedback + 8.0))
            mixed = {k: (1 - weight) * base[k] + weight * (counts.get(k, 0.0) / total_feedback)
                     for k in base}
        else:
            mixed = dict(base)
        # 夹取并重归一（防塌缩）
        clipped = {k: min(self.cap, max(self.floor, v)) for k, v in mixed.items()}
        return _normalize(clipped)

    # ---- 选择 ----
    def choose(self, scene, register=None, rng=None, mode="sample"):
        dist = self.distribution(scene, register)
        if mode == "argmax":
            return max(dist, key=lambda k: dist[k])
        rng = rng or random.Random(0)
        r = rng.random()
        acc = 0.0
        for k in sorted(dist):
            acc += dist[k]
            if r <= acc:
                return k
        return max(dist, key=lambda k: dist[k])

    # ---- 反馈 ----
    def update(self, scene, strategy, reward=1.0):
        row = self._counts.setdefault(scene, {})
        for k in list(row):
            row[k] *= self.decay
        row[strategy] = row.get(strategy, 0.0) + float(reward)
        return self.distribution(scene)

    def reset(self):
        self._counts = {}
