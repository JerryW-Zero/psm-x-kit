# -*- coding: utf-8 -*-
"""样本可信度筛选原型（对应 R56、R15）。

问题：损失很大的样本，可能是"稀有但有用"，也可能是"标错了"。只看 loss 分不开。

判据（两条一起用）：
  loss 高 + 同类支撑低   → 噪声：它的近邻里几乎没有同类，标签很可能是错的
  loss 高 + 同类支撑够   → 稀有但有用：同类存在，只是模型还没学会
梯度一致性作为辅助信号一并记录（与同类平均更新方向的余弦），不单独作为判据 ——
共识梯度在训练收敛后趋近于零，方向不稳定，单靠它会误判。

本原型只做离线判据验证；接进真实训练需要 3060 + 真实数据，未做（不假装做过）。
"""
from __future__ import annotations

import math


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(v):
    return math.sqrt(sum(x * x for x in v)) or 1.0


def _cos(a, b):
    return _dot(a, b) / (_norm(a) * _norm(b))


def _sig(z):
    return 1.0 / (1.0 + math.exp(-z))


def fit_logistic(pairs, steps=80, lr=1.0):
    dim = len(pairs[0][0])
    w = [0.0] * dim
    for _ in range(steps):
        grad = [0.0] * dim
        for x, y in pairs:
            p = _sig(_dot(w, x))
            for i in range(dim):
                grad[i] += (p - y) * x[i]
        for i in range(dim):
            w[i] -= lr * grad[i] / max(1, len(pairs))
    return w


def support(pairs, k=3):
    """同类支撑：在特征空间最近的 k 个样本里，同标签的比例。"""
    out = []
    for i, (x, y) in enumerate(pairs):
        sims = []
        for j, (x2, y2) in enumerate(pairs):
            if i == j:
                continue
            sims.append((_cos(x, x2), y2))
        sims.sort(key=lambda t: -t[0])
        top = sims[:k]
        if not top:
            out.append(0.5)
            continue
        out.append(sum(1 for _s, y2 in top if y2 == y) / float(len(top)))
    return out


def analyse(pairs, w=None, high_loss=None, support_min=0.5, k=3):
    if w is None:
        w = fit_logistic(pairs)
    sup = support(pairs, k=k)

    class_dir = {0: [0.0] * len(pairs[0][0]), 1: [0.0] * len(pairs[0][0])}
    counts = {0: 0, 1: 0}
    for x, y in pairs:
        for i, v in enumerate(x):
            class_dir[y][i] += v
        counts[y] += 1
    for y in (0, 1):
        if counts[y]:
            class_dir[y] = [v / counts[y] for v in class_dir[y]]

    losses_all = []
    for x, y in pairs:
        p0 = _sig(_dot(w, x))
        losses_all.append(-(y * math.log(max(p0, 1e-9)) + (1 - y) * math.log(max(1 - p0, 1e-9))))
    if high_loss is None:
        # 没有绝对阈值时用分位数：取损失最高的四分之一当"高损失"
        ordered = sorted(losses_all)
        high_loss = ordered[min(len(ordered) - 1, int(0.75 * len(ordered)))]

    items = []
    for (x, y), s in zip(pairs, sup):
        p = _sig(_dot(w, x))
        loss = -(y * math.log(max(p, 1e-9)) + (1 - y) * math.log(max(1 - p, 1e-9)))
        g = [(p - y) * xi for xi in x]
        cons = round(_cos(g, class_dir[y]), 4)
        if loss >= high_loss and s < support_min:
            tag = "drop_noise"
        elif loss >= high_loss:
            tag = "keep_informative"
        else:
            tag = "keep_normal"
        items.append({"loss": round(loss, 4), "support": round(s, 4),
                      "grad_consistency": cons, "tag": tag,
                      "p": round(p, 4), "y": y})
    keep = sum(1 for o in items if o["tag"].startswith("keep"))
    return {"items": items, "keep_ratio": round(keep / max(1, len(items)), 4),
            "dropped": sum(1 for o in items if o["tag"] == "drop_noise")}


def select(pairs, w=None, **kw):
    rep = analyse(pairs, w, **kw)
    keep = [p for p, o in zip(pairs, rep["items"]) if o["tag"].startswith("keep")]
    return keep, rep
