# -*- coding: utf-8 -*-
"""八层流水线的串接（对应 R33-R40、R51）：一条文本进来，走完判定就落到该去的地方。

顺序是有讲究的：身份核验必须在价值评分之前 —— 不是本人说的话，
分数再高也不能进训练集。这是 R51 说的"P0 先做分类与身份核验"。
"""
from __future__ import annotations

from . import memory, replay, style


class Pipeline(object):
    def __init__(self, weights=None, shrink_k=5.0, identity_min=0.6):
        self.weights = memory.ChannelWeights(weights)
        self.index = memory.ChannelIndex()
        self.profile = style.StyleProfile(shrink_k=shrink_k)
        self.picker = style.StrategyPicker()
        self.corpus = replay.CorpusStats()
        self.identity_min = identity_min
        self.records = []
        self.rejected = []
        self._n = 0

    # ---- 入口 ----
    def ingest(self, text, source="chat", author="self", session="s0", contact=None,
               scene="wechat_daily", corrected=False, draft=None, meta=None, register=None):
        reg = register or style.classify(text)["register"]
        channel = memory.CHAT if source == "chat" else memory.ESSAY

        # 1) 通道/语域互斥（R9、R46）
        self.index.assert_pure(channel, reg)

        # 2) 身份核验（R34、R51）：非本人样本不进训练，但可以进记忆供检索对照
        sample = replay.Sample(text, author=author, source=source, session=session,
                               contact=contact, scene=scene, corrected=corrected,
                               draft=draft, register=reg)
        feats = replay.features(sample, corpus=self.corpus, register=reg)
        if author != "self":
            self.rejected.append({"reason": "identity_not_self", "text": text,
                                  "session": session, "author": author})
            self.index.add("r%d" % len(self.rejected), channel, text,
                           dict(meta or {}, contact=contact, scene=scene, role="other"))
            return {"status": "rejected_identity", "register": reg, "features": feats}

        p = replay.score(feats)
        lv = replay.level(feats, p)

        # 3) 污染隔离：仍然入库供检索，但不进训练池（R19）
        self._n += 1
        doc_id = "d%d" % self._n
        rec = {"id": doc_id, "text": text, "source": source, "author": author,
               "register": reg, "session": session, "contact": contact, "scene": scene,
               "corrected": corrected, "draft": draft, "level": lv, "score": p,
               "features": feats}
        self.records.append(rec)
        self.index.add(doc_id, channel, text, dict(meta or {}, contact=contact, scene=scene))

        status = {"quarantine": "quarantined", "review": "needs_review"}.get(lv, "accepted")
        if status == "accepted":
            self.profile.add(text, contact=contact, scene=scene, register=reg)
        self.corpus.observe(text)
        return {"status": status, "doc_id": doc_id, "level": lv, "score": p,
                "register": reg, "features": feats}

    # ---- 查询侧 ----
    def retrieve(self, query, scene="wechat_daily", top_k=5, **kw):
        return memory.search(self.index, query, scene=scene, weights=self.weights,
                             top_k=top_k, **kw)

    def choose_strategy(self, scene="wechat_daily", register=None, rng=None):
        return {"strategy": self.picker.choose(scene, register, rng=rng),
                "distribution": self.picker.distribution(scene, register)}

    def feedback(self, scene, strategy, reward=1.0):
        return self.picker.update(scene, strategy, reward)

    def adjust_channel(self, scene, channel, delta):
        return self.weights.adjust(scene, channel, delta)

    # ---- 训练集 ----
    def build_training_sets(self):
        usable = [r for r in self.records if r["level"] in ("high", "normal")]
        return replay.build(usable)

    def preflight(self, evalset, losses=None, sample_outputs=None):
        from .eval import guards
        return guards.preflight(self.records, evalset, losses=losses,
                                sample_outputs=sample_outputs)

    def report(self):
        levels = {}
        for r in self.records:
            levels[r["level"]] = levels.get(r["level"], 0) + 1
        return {"ingested": len(self.records), "rejected_identity": len(self.rejected),
                "levels": levels, "channels": self.index.counts(),
                "profile_counts": self.profile.counts(),
                "strategies": {s: round(v, 3) for s, v in
                               self.picker.distribution("wechat_daily").items()}}
