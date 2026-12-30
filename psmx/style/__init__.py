# -*- coding: utf-8 -*-
"""风格层：语域判定 + 四段可加表征 + 表达策略选择。"""
from .policy import ALL as STRATEGIES
from .policy import SCENE_PRIOR, Strategy, StrategyPicker
from .register import COLLOQUIAL, FORMAL, MARKERS, TECHNICAL, classify
from .representation import PARTS, StyleProfile

__all__ = ["classify", "COLLOQUIAL", "FORMAL", "TECHNICAL", "MARKERS",
           "StyleProfile", "PARTS",
           "Strategy", "StrategyPicker", "SCENE_PRIOR", "STRATEGIES"]
