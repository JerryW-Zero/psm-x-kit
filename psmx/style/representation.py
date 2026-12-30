# -*- coding: utf-8 -*-
"""风格表征：z_style = z_global + z_contact + z_scene + z_register（对应 R48、R38）。

为什么每项都要收缩：某个联系人只聊过 3 句，直接取均值会把噪声当成"这个联系人的风格"。
所以偏移项都乘 n/(n+k)，样本少就自动趋近全局。
"""
from __future__ import annotations

from ..memory.nodes import embed as _embed

DIM = 64
PARTS = ("global", "contact", "scene", "register")


def _zero(dim=DIM):
    return [0.0] * dim


def _add(a, b, scale=1.0):
    return [x + scale * y for x, y in zip(a, b)]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _div(v, n):
    return [x / n for x in v] if n else list(v)


def _norm(v):
    return sum(x * x for x in v) ** 0.5


class StyleProfile(object):
    def __init__(self, dim=DIM, shrink_k=5.0):
        self.dim = dim
        self.k = float(shrink_k)
        self._sum = {"global": _zero(dim)}
        self._n = {"global": 0}
        self._parts = {"contact": {}, "scene": {}, "register": {}}

    # ---- 采样 ----
    def add(self, text, contact=None, scene=None, register=None):
        v = _embed(text, dim=self.dim)
        self._sum["global"] = _add(self._sum["global"], v)
        self._n["global"] += 1
        for key, name in (("contact", contact), ("scene", scene), ("register", register)):
            if not name:
                continue
            bucket = self._parts[key].setdefault(name, {"sum": _zero(self.dim), "n": 0})
            bucket["sum"] = _add(bucket["sum"], v)
            bucket["n"] += 1
        return self

    # ---- 估计 ----
    def global_vec(self):
        return _div(self._sum["global"], self._n["global"]) if self._n["global"] else _zero(self.dim)

    def _offset(self, key, name):
        bucket = self._parts[key].get(name)
        if not bucket or not bucket["n"]:
            return _zero(self.dim), 0.0
        mean = _div(bucket["sum"], bucket["n"])
        shrink = bucket["n"] / (bucket["n"] + self.k)
        diff = _sub(mean, self.global_vec())
        return _add(_zero(self.dim), diff, shrink), shrink

    def parts(self, contact=None, scene=None, register=None):
        g = self.global_vec()
        out = {"global": g}
        for key, name in (("contact", contact), ("scene", scene), ("register", register)):
            vec, shrink = self._offset(key, name)
            out[key] = vec
            out["%s_shrink" % key] = round(shrink, 4)
        return out

    def combine(self, contact=None, scene=None, register=None):
        p = self.parts(contact, scene, register)
        total = list(p["global"])
        for part in PARTS[1:]:
            total = _add(total, p[part])
        return total

    def decompose(self, contact=None, scene=None, register=None):
        p = self.parts(contact, scene, register)
        return {"norms": {k: round(_norm(p[k]), 4) for k in PARTS},
                "shrink": {k: p.get("%s_shrink" % k, 1.0) for k in PARTS[1:]},
                "total_norm": round(_norm(self.combine(contact, scene, register)), 4)}

    def counts(self):
        return {"global": self._n["global"],
                "contact": {k: v["n"] for k, v in self._parts["contact"].items()},
                "scene": {k: v["n"] for k, v in self._parts["scene"].items()},
                "register": {k: v["n"] for k, v in self._parts["register"].items()}}
