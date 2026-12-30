# -*- coding: utf-8 -*-
"""多通道记忆层：层次化节点 + 三通道索引 + 递归检索。

对应方案 R1-R13。全部零依赖，向量是哈希词袋，够做离线对照实验，
不代表生产级的语义表示（生产应换成真 embedding）。
"""
from .channels import CHAT, CHANNELS, ESSAY, SCENE_WEIGHTS, STYLE, ChannelIndex, ChannelWeights
from .nodes import Node, build, embed, segment, summarize
from .retrieve import cosine, search

__all__ = [
    "CHAT", "ESSAY", "STYLE", "CHANNELS", "SCENE_WEIGHTS",
    "ChannelIndex", "ChannelWeights",
    "Node", "build", "embed", "segment", "summarize",
    "cosine", "search",
]
