# -*- coding: utf-8 -*-
"""独立评测集（对应 R54）：按会话隔离，绝不与训练集重叠。

评测集只放"目标"（这个人、这个场景、期望语域）与参考文本，
不参与任何训练与权重调整，否则测出来的相似度是自己骗自己。
"""
from __future__ import annotations


class EvalSet(object):
    def __init__(self, items=None):
        self.items = list(items or [])

    def add(self, query, reference, session, contact=None, scene="wechat_daily",
            expected_register="colloquial"):
        self.items.append({"query": query, "reference": reference, "session": session,
                           "contact": contact, "scene": scene,
                           "expected_register": expected_register})
        return self

    def sessions(self):
        return sorted({it["session"] for it in self.items})

    def __len__(self):
        return len(self.items)

    def references(self):
        return [it["reference"] for it in self.items]


def from_records(records, limit=None):
    """从样本里取参考回复建评测集；调用方保证这些会话不在训练集里。"""
    items = []
    for r in records:
        if r.get("author", "self") != "self":
            continue
        items.append({"query": r.get("prompt") or "", "reference": r.get("text", ""),
                      "session": r.get("session", "s0"), "contact": r.get("contact"),
                      "scene": r.get("scene", "wechat_daily"),
                      "expected_register": r.get("register", "colloquial")})
        if limit and len(items) >= limit:
            break
    return EvalSet(items)


def isolation(train_records, evalset):
    """训练/评测会话是否泄漏。返回 dict，ok=False 时调用方必须停下来。"""
    train_sessions = {r.get("session", "s0") for r in train_records}
    eval_sessions = set(evalset.sessions())
    overlap = sorted(train_sessions & eval_sessions)
    return {"ok": not overlap, "overlap": overlap,
            "train_sessions": len(train_sessions), "eval_sessions": len(eval_sessions),
            "reason": "无重叠" if not overlap else "评测会话出现在训练集：%s" % overlap}
