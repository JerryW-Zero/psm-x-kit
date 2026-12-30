# -*- coding: utf-8 -*-
"""四个训练任务的切分（对应 R41-R47、R44）。

硬约束：作文/文章永远不进对话模仿池。这不是偏好问题 —— 混进去就会让聊天回复带上
议论文腔（方案 R9 说的正是这个）。所以这里用异常而不是警告。
"""
from __future__ import annotations

from collections import defaultdict

DIALOGUE = "dialogue_sft"
ESSAY_SFT = "essay_style_sft"
DPO = "style_dpo"
REPR = "style_representation"
TASKS = (DIALOGUE, ESSAY_SFT, DPO, REPR)


class SplitError(ValueError):
    pass


def route(record):
    """给一条样本指定它属于哪个训练任务。"""
    source = record.get("source", "chat")
    register = record.get("register")
    if record.get("task"):
        task = record["task"]
        if task not in TASKS:
            raise SplitError("未知任务 %r" % task)
    elif record.get("draft") is not None and record.get("corrected"):
        task = DPO
    elif source == "essay":
        task = ESSAY_SFT
    else:
        task = DIALOGUE

    if task == DIALOGUE and (source == "essay" or register == "formal"):
        raise SplitError("书面样本不得进入对话模仿池（来源=%s, 语域=%s）" % (source, register))
    if task == ESSAY_SFT and register == "colloquial":
        raise SplitError("纯口语样本不得进入书面风格池")
    return task


def build(records):
    """按任务分桶；表征学习额外吃所有本人聊天样本（R45）。"""
    buckets = defaultdict(list)
    for rec in records:
        task = route(rec)
        buckets[task].append(rec)
        if (task == DIALOGUE and rec.get("author", "self") == "self"
                and rec.get("scene")):
            buckets[REPR].append(rec)
    return {t: buckets.get(t, []) for t in TASKS}


def split_sessions(records, ratio=0.2, seed=0):
    """按会话切分，绝不按行切 —— 同一会话的相邻消息几乎互为答案（防泄漏，R57）。"""
    import random
    sessions = sorted({r.get("session", "s0") for r in records})
    rng = random.Random(seed)
    rng.shuffle(sessions)
    n_eval = max(1, int(round(len(sessions) * ratio))) if len(sessions) > 1 else 0
    eval_set = set(sessions[:n_eval])
    train = [r for r in records if r.get("session", "s0") not in eval_set]
    evals = [r for r in records if r.get("session", "s0") in eval_set]
    return train, evals, sorted(eval_set)
