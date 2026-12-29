# -*- coding: utf-8 -*-
"""PSM-X 异构调度层。

把"哪张卡算什么"从文档变成四个可组合的部件：

    gpu_detector  -> 这台机器有哪些设备
    memory_guard  -> 允不允许此刻把活派给它
    gpu_monitor   -> 派过去之后它还好吗
    task_router   -> 这个任务该走谁
    gpu_scheduler -> 排队、限流、重试、记账

约定：全部零第三方依赖；没有 GPU、没有 nvidia-smi、没有端点时，
每一层都必须给出"为什么不能做"，而不是抛异常。
"""
from __future__ import annotations

from .gpu_detector import by_id, devices_by_kind, protected_endpoints, snapshot, summary
from .gpu_monitor import Monitor
from .gpu_scheduler import Scheduler, TaskResult
from .memory_guard import MemoryGuard
from .task_router import TaskRouter

__all__ = [
    "snapshot", "by_id", "devices_by_kind", "protected_endpoints", "summary",
    "MemoryGuard", "Monitor", "TaskRouter", "Scheduler", "TaskResult",
]
