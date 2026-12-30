# -*- coding: utf-8 -*-
"""A/B/C 三臂对照实验（对应 R58）。

  A 单池混训：聊天与作文一起抽，向量化时不区分来源（很多项目的默认做法）
  B 多通道路由：聊天只喂对话，作文只喂书面风格；检索按场景权重融合
  C 多通道 + 价值回放：在 B 上再加 P_i 打分、污染隔离与纠错保底

学习者是一个"标记词频模型"：从被选中的样本里数标记词，再按策略模板生成回复。
它当然不是 Qwen，但足以测出数据管线本身的影响 —— 混池会不会把作文腔带进聊天。

所有结论仅限合成数据。真实数据上的确认必须另行授权。
"""
from __future__ import annotations

import random

from ..eval import style_eval
from ..memory import channels as ch
from ..memory import retrieve
from ..replay import sampler as rp_sampler
from ..replay import splits, value
from ..style import policy
from ..style.register import MARKERS
from . import synth

TEMPLATES = {
    "DIRECT": "%s。", "CASUAL": "%s啊", "HUMOR": "笑死，%s", "EXPLANATORY": "因为%s，所以先这样",
    "EMOTIONAL": "%s，唉", "CONCISE": "%s", "FORMAL": "综上，%s。",
}


def _marker_list():
    out = []
    for reg in MARKERS:
        out.extend(MARKERS[reg])
    return out


MARKS = _marker_list()
BODIES = list(dict.fromkeys(synth.CHAT_BODY + synth.TECH_BODY + synth.ESSAY_BODY))


def _count(text, words):
    return sum(text.count(w) for w in words)


class MarkerLearner(object):
    """最小学习者：只学"这类场景下我常用哪些标记词"。"""

    def __init__(self):
        self.counts = {}
        self.bodies = {}
        self.n = 0

    def observe(self, text, weight=1.0):
        for m in MARKS:
            c = _count(text, m)
            if c:
                self.counts[m] = self.counts.get(m, 0.0) + c * weight
        for b in BODIES:
            if b in text:
                self.bodies[b] = self.bodies.get(b, 0.0) + weight
        self.n += 1

    def distribution(self):
        total = sum(self.counts.values()) or 1.0
        return {m: v / total for m, v in self.counts.items()}

    def generate(self, rng, strategy):
        dist = self.distribution()
        marks = list(dist)
        weights = [dist[m] for m in marks]
        mark = rng.choices(marks, weights=weights, k=1)[0] if marks else "行吧"
        if self.bodies:
            bodies = list(self.bodies)
            bw = [self.bodies[b] for b in bodies]
            body = rng.choices(bodies, weights=bw, k=1)[0]
        else:
            body = "行吧"
        return TEMPLATES.get(strategy, "%s") % (body + mark)


def _select_uniform(records, n, rng):
    if n >= len(records):
        return list(records)
    return rng.sample(records, n)


def run(seed=0, n_train=90, kernel_verbose=False):
    data = synth.make(seed=seed)
    train, evals, eval_sessions = splits.split_sessions(data["records"], ratio=0.25, seed=seed)

    # ---- 打分（C 臂用；A/B 也打分以便统计，只是不使用）----
    corpus = value.CorpusStats()
    scored = []
    for r in train:
        s = value.Sample(r["text"], author=r.get("author", "self"), source=r["source"],
                         session=r["session"], contact=r.get("contact"),
                         scene=r.get("scene", "wechat_daily"), register=r.get("register"),
                         has_quote=r.get("has_quote", False),
                         quoted_author=r.get("quoted_author"),
                         corrected=r.get("corrected", False), draft=r.get("draft"))
        res = value.evaluate(s, corpus=corpus)
        res.update({k: r.get(k) for k in ("contact", "scene", "register", "draft")})
        res["text"] = r["text"]
        res["source"] = r["source"]
        res["author"] = r.get("author", "self")
        scored.append(res)
        corpus.observe(r["text"])

    chat = [r for r in scored if r["source"] == "chat" and r.get("author") == "self"]
    essay = [r for r in scored if r["source"] == "essay"]
    rng = random.Random(seed)

    arms = {}
    pools = {
        "A_pooled": _select_uniform(scored, n_train, rng),
        "B_channels": _select_uniform(chat, n_train, rng),
        "C_channels_replay": rp_sampler.ReplaySampler(chat, correction_floor=0.2).sample(n_train, rng=rng),
    }

    picker = policy.StrategyPicker()
    refs = [r["text"] for r in evals if r.get("author") == "self" and r["source"] == "chat"]
    for name, pool in pools.items():
        learner = MarkerLearner()
        for rec in pool:
            learner.observe(rec["text"])
        g = random.Random(seed + 7)
        preds = []
        for item in refs:
            scene = "wechat_daily"
            st = picker.choose(scene, "colloquial", rng=g)
            preds.append(learner.generate(g, st))
        rep = style_eval.report(preds, refs, expected_register="colloquial", banned=("formal",))
        rep["pool_size"] = len(pool)
        rep["pool_sources"] = {"chat": sum(1 for r in pool if r["source"] == "chat"),
                               "essay": sum(1 for r in pool if r["source"] == "essay")}
        rep["levels"] = {lv: sum(1 for r in pool if r.get("level") == lv)
                         for lv in ("high", "normal", "review", "quarantine")}
        arms[name] = rep

    # ---- 检索侧对照：混池 vs 三通道 ----
    idx_mixed = ch.ChannelIndex()
    idx_split = ch.ChannelIndex()
    for i, r in enumerate(train):
        meta = {"contact": r.get("contact"), "scene": r.get("scene")}
        idx_mixed.add("m%d" % i, ch.CHAT, r["text"], meta)
        idx_split.add("d%d" % i, ch.CHAT if r["source"] == "chat" else ch.ESSAY, r["text"], meta)

    queries = [(r.get("prompt") or r["text"][:6], r["source"]) for r in evals
               if r.get("author") == "self"][:12]
    src = {}
    for i, r in enumerate(train):
        src["m%d" % i] = r["source"]
        src["d%d" % i] = r["source"]

    def top1_is_chat(index):
        if not queries:
            return 0.0
        hit = 0
        for q, _s in queries:
            res = retrieve.search(index, q, scene="wechat_daily", top_k=3, graph=False)
            if res["hits"]:
                hit += 1 if src.get(res["hits"][0]["doc_id"]) == "chat" else 0
        return round(hit / len(queries), 4)

    retrieval = {"pooled_top1_chat": top1_is_chat(idx_mixed),
                 "channel_top1_chat": top1_is_chat(idx_split),
                 "n_queries": len(queries)}

    return {"seed": seed, "n_train": n_train, "eval_sessions": eval_sessions,
            "eval_items": len(refs), "arms": arms, "retrieval": retrieval,
            "score_stats": {lv: sum(1 for r in scored if r.get("level") == lv)
                            for lv in ("high", "normal", "review", "quarantine")}}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), ensure_ascii=False, indent=2))
