# -*- coding: utf-8 -*-
"""检索：按通道打分 → 场景权重融合 → 递归下钻 → 图谱扩展（对应 R1、R3、R11）。

四级输出：
  hits[i].score          融合后的总分
  hits[i].contributions  每个通道贡献了多少（可解释，便于调权重）
  hits[i].snippet        递归下钻后真正交给生成侧的子节点
  hits[i].via            "channel" / "graph"，图谱扩展来的要标明
"""
from __future__ import annotations

from . import nodes
from .channels import ChannelWeights


def cosine(a, b):
    if not a or not b:
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def _score_parent(parent, qv, recursive):
    """父节点得分 = 自身相似度 与 最佳子节点相似度 取大（递归检索的基础）。"""
    best_child, best_score = None, cosine(qv, parent.vector)
    ceof = best_score
    for child in parent.children:
        s = cosine(qv, child.vector)
        if s > ceof:
            best_child, ceof = child, s
    if recursive:
        return ceof, best_child
    return best_score, None


def search(index, query, scene="wechat_daily", weights=None, top_k=5,
           recursive=True, graph=True, per_channel=3):
    weights = weights or ChannelWeights()
    qv = nodes.embed(query)
    w = weights.get(scene)

    per = {}
    for channel in index.parents:
        scored = []
        for parent in index.parents[channel]:
            s, child = _score_parent(parent, qv, recursive)
            if s <= 0:      # 完全不像的节点不占名额，也免得把图谱扩展的名额吃掉
                continue
            scored.append((s, parent, child))
        scored.sort(key=lambda x: -x[0])
        per[channel] = scored[:per_channel]

    fused = {}
    for channel, scored in per.items():
        for s, parent, child in scored:
            item = fused.setdefault(parent.id, {"parent": parent, "child": child,
                                                "contributions": {}})
            item["contributions"][channel] = round(w.get(channel, 0.0) * s, 6)
            if child is not None:
                item["child"] = child
    ranked = sorted(fused.values(),
                    key=lambda it: -sum(it["contributions"].values()))[:top_k]

    hits = []
    for it in ranked:
        parent, child = it["parent"], it["child"]
        total = sum(it["contributions"].values())
        snippet = (child.text if child is not None else parent.summary)
        hits.append({
            "doc_id": parent.doc_id, "channel": parent.channel,
            "score": round(total, 6),
            "contributions": it["contributions"],
            "snippet": snippet, "parent_summary": parent.summary,
            "via": "channel", "meta": dict(parent.meta),
        })

    if graph and hits:
        # 图谱扩展：同一联系人/同一场景下的兄弟节点，按 0.5 系数补充（R3）
        seen = {(h["doc_id"], h["channel"]) for h in hits}
        for h in list(hits):
            meta = h.get("meta") or {}
            for channel in index.parents:
                for parent in index.parents[channel]:
                    if (parent.doc_id, channel) in seen:
                        continue
                    pm = parent.meta or {}
                    same_contact = meta.get("contact") and pm.get("contact") == meta.get("contact")
                    same_scene = meta.get("scene") and pm.get("scene") == meta.get("scene")
                    if same_contact or same_scene:
                        seen.add((parent.doc_id, channel))
                        hits.append({
                            "doc_id": parent.doc_id, "channel": channel,
                            "score": round(0.5 * h["score"], 6),
                            "contributions": {channel: round(0.5 * h["score"], 6)},
                            "snippet": parent.summary, "parent_summary": parent.summary,
                            "via": "graph", "meta": dict(pm),
                        })
                        break

    hits.sort(key=lambda h: -h["score"])
    return {"query": query, "scene": scene, "weights": w,
            "hits": hits[:max(top_k, len(ranked))], "channel_hits": {c: len(v) for c, v in per.items()}}
