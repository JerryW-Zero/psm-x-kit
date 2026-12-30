# -*- coding: utf-8 -*-
"""按学习价值回放采样（对应 R18、R20、R52）。

两条硬约束：
  1. quarantine 样本永不出现在任何批次里（不靠概率，靠过滤）。
  2. 人工纠错样本有保底配额 —— 它们通常只有个位数，按纯概率采样几乎抽不到（R20）。
"""
from __future__ import annotations

import random


class ReplaySampler(object):
    def __init__(self, records, correction_floor=0.2, include_review=False, min_score=0.05,
                 dedupe=True):
        self.records = list(records)
        self.correction_floor = float(correction_floor)
        self.include_review = include_review
        self.min_score = float(min_score)
        self.dedupe = dedupe
        bad = [r for r in self.records if r.get("level") == "quarantine"]
        if bad:
            self.records = [r for r in self.records if r.get("level") != "quarantine"]
        self.dropped_quarantine = len(bad)

    def _dedupe(self, recs):
        """同一句话只留价值最高的一条，但把出现次数记成 freq 权重。

        只去重不带频次，会把"我确实常这么说"这个信息一起抹掉（实验里表现为
        标记词基频漂移）。所以去重的是条目，保留的是权重。
        """
        if not self.dedupe:
            return recs
        best = {}
        for r in recs:
            key = "".join(str(r.get("text", "")).split())
            cur = best.get(key)
            if cur is None:
                item = dict(r)
                item["freq"] = 1
                best[key] = item
            else:
                cur["freq"] += 1
                if float(r.get("score", 0.0)) > float(cur.get("score", 0.0)):
                    freq = cur["freq"]
                    best[key] = dict(r)
                    best[key]["freq"] = freq
        kept = list(best.values())
        self.deduped = len(recs) - len(kept)
        return kept

    def pool(self, include_review=None):
        allow_review = self.include_review if include_review is None else include_review
        want = {"high", "normal"}
        if allow_review:
            want.add("review")
        recs = [r for r in self.records if r.get("level") in want]
        return self._dedupe(recs)

    def _weights(self, recs):
        import math
        out = []
        for r in recs:
            base = max(self.min_score, float(r.get("score", 0.0)))
            out.append(base * (1.0 + math.log1p(float(r.get("freq", 1)))))
        return out

    def sample(self, n, rng=None, include_review=None):
        rng = rng or random.Random(0)
        pool = self.pool(include_review)
        if not pool or n <= 0:
            return []
        picks = []
        corrections = [r for r in pool if r.get("corrected")]
        quota = int(round(n * self.correction_floor))
        if corrections and quota > 0:
            picks.extend(rng.sample(corrections, min(quota, len(corrections))))

        rest = [r for r in pool if r not in picks]
        need = n - len(picks)
        weights = self._weights(rest)
        if need > 0 and rest:
            if need >= len(rest):
                picks.extend(rest[:need])
            else:
                # 无放回加权抽样：按权重做多次抽取并去重
                chosen, seen = [], set()
                guard = 0
                while len(chosen) < need and guard < need * 50:
                    pick = rng.choices(rest, weights=weights, k=1)[0]
                    guard += 1
                    key = id(pick)
                    if key in seen:
                        continue
                    seen.add(key)
                    chosen.append(pick)
                picks.extend(chosen)
        rng.shuffle(picks)
        return picks

    def stats(self):
        pool = self.pool()
        return {
            "total": len(self.records) + self.dropped_quarantine,
            "usable": len(pool),
            "dropped_quarantine": self.dropped_quarantine,
            "corrections": sum(1 for r in pool if r.get("corrected")),
            "levels": {lv: sum(1 for r in self.records if r.get("level") == lv)
                       for lv in ("high", "normal", "review")},
        }
