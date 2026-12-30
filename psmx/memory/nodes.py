# -*- coding: utf-8 -*-
"""层次化节点：把长文切成父/子两级，节点自带摘要与向量（对应 R1、R2）。

为什么分两级：检索先命中父节点（一段完整的语境），再把子节点交给生成侧当参考。
只存扁平切片会丢掉"这句话属于哪一段"的信息，这正是方案 R2 强调的点。
"""
from __future__ import annotations

import hashlib
import math
import re

DIM = 128

_SENT = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
_TOKEN = re.compile(r"[0-9A-Za-z_]+|[\u4e00-\u9fff]")


def tokens(text):
    return _TOKEN.findall(text.lower())


def embed(text, dim=DIM):
    """哈希词袋向量，符号哈希降低碰撞偏差。"""
    v = [0.0] * dim
    for t in tokens(text):
        h = int(hashlib.md5(t.encode("utf-8")).hexdigest()[:8], 16)
        v[h % dim] += -1.0 if h & 1 else 1.0
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm else v


def summarize(text, max_chars=36):
    m = _SENT.match(text.strip())
    s = (m.group(0) if m else text).strip()
    return s[:max_chars]


class Node(object):
    __slots__ = ("id", "level", "text", "summary", "vector", "parent", "doc_id",
                 "channel", "meta", "children")

    def __init__(self, id, level, text, parent=None, doc_id=None, channel=None, meta=None):
        self.children = []
        self.id = id
        self.level = level          # "parent" / "child"
        self.text = text
        self.summary = summarize(text)
        self.vector = embed(text)
        self.parent = parent
        self.doc_id = doc_id
        self.channel = channel
        self.meta = dict(meta or {})

    def to_dict(self):
        return {"id": self.id, "level": self.level, "summary": self.summary,
                "doc_id": self.doc_id, "channel": self.channel,
                "meta": dict(self.meta), "chars": len(self.text)}


def segment(text, max_chars=120):
    """按句切分并合并到不超过 max_chars 的片段。"""
    out, buf = [], ""
    for m in _SENT.finditer(text):
        s = m.group(0).strip()
        if not s:
            continue
        if buf and len(buf) + len(s) > max_chars:
            out.append(buf)
            buf = s
        else:
            buf += s
    if buf:
        out.append(buf)
    return out or ([text.strip()] if text.strip() else [])


def build(doc_id, text, channel=None, meta=None, max_chars=120):
    """返回父节点；子节点挂在 parent.children 上。"""
    pieces = segment(text, max_chars=max_chars)
    parent = Node("%s#p" % doc_id, "parent", text, doc_id=doc_id, channel=channel, meta=meta)
    for i, piece in enumerate(pieces):
        child = Node("%s#c%d" % (doc_id, i), "child", piece, parent=parent,
                     doc_id=doc_id, channel=channel, meta=meta)
        parent.children.append(child)
    return parent
