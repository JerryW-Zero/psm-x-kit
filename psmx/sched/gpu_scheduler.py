# -*- coding: utf-8 -*-
"""异构调度器：优先级队列 + 按设备限流 + 显存护栏 + 失败重试。

设计取舍（都是踩过坑之后的决定）
--------------------------------
1. 准入在提交时做，预约随任务走：宁可保守地占着额度排队，也不让队列里的任务
   在真正开跑时才发现显存被别的任务吃掉。
2. 同一设备默认只允许 1 个并发任务（max_parallel_per_device=1）。显卡并行
   会把 12 GB 切成两份互相拖慢，收益远不如排队。
3. 端点任务不占显存额度，但受保护端点永远只做只读调用。
4. 失败重试默认 1 次，退避 1 秒 —— 显存抖动类失败重试有效，逻辑错误重试也无效，
   所以不设更多。
"""
from __future__ import annotations

import queue
import threading
import time
import uuid


class TaskResult(dict):
    __getattr__ = dict.get


class _Job:
    __slots__ = ("jid", "task", "fn", "plan", "priority", "name")

    def __init__(self, jid, task, fn, plan, priority, name):
        self.jid, self.task, self.fn = jid, task, fn
        self.plan, self.priority, self.name = plan, priority, name


class Scheduler:
    def __init__(self, snapshot, router, guard=None, monitor=None,
                 workers=2, retries=1, retry_backoff=1.0,
                 max_parallel_per_device=1, logger=None):
        self.snap = snapshot
        self.router = router
        self.guard = guard
        self.monitor = monitor
        self.workers = max(1, int(workers))
        self.retries = max(0, int(retries))
        self.retry_backoff = retry_backoff
        self._logger = logger
        self._q = queue.PriorityQueue()
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._slots = {}
        self._slot_lock = threading.Lock()
        self._parallel = max_parallel_per_device
        self._results = []
        self._res_lock = threading.Lock()
        self._open = True
        self._threads = []
        self._threads_lock = threading.Lock()
        self._ensure_threads()

    # ---- 基础设施 ----
    def _log(self, msg):
        if self._logger:
            self._logger(msg)

    def _ensure_threads(self):
        with self._threads_lock:
            while len(self._threads) < self.workers:
                t = threading.Thread(target=self._worker, daemon=True,
                                     name="psmx-worker-%d" % len(self._threads))
                t.start()
                self._threads.append(t)

    def _slot(self, device_id):
        with self._slot_lock:
            sem = self._slots.get(device_id)
            if sem is None:
                sem = threading.Semaphore(self._parallel)
                self._slots[device_id] = sem
            return sem

    # ---- 提交 ----
    def submit(self, task, fn, need_mib=None, priority=5, name=None):
        plan = self.router.plan(task, need_mib=need_mib)
        jid = uuid.uuid4().hex[:8]
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        job = _Job(jid, task, fn, plan, (int(priority), seq), name or task)
        if not plan.get("ok"):
            with self._res_lock:
                self._results.append(TaskResult(
                    id=jid, name=job.name, task=task, ok=False, plan=plan,
                    error=plan.get("reason"), attempts=0, elapsed_ms=0.0, value=None))
            self._log("[skip] %s -> %s" % (job.name, plan.get("reason")))
            return jid
        self._q.put((job.priority, jid, job))
        self._log("[queued] %s -> %s" % (job.name, plan.get("device_id")))
        return jid

    # ---- 执行 ----
    def _worker(self):
        while True:
            try:
                prio, jid, job = self._q.get(timeout=0.2)
            except queue.Empty:
                if not self._open:
                    return
                continue
            if job is None:
                self._q.task_done()
                return
            self._run_job(job)
            self._q.task_done()

    def _run_job(self, job):
        plan = job.plan
        dev_id = plan.get("device_id") or "cpu:0"
        sem = self._slot(dev_id)
        sem.acquire()
        t0 = time.time()
        attempts, last_err, value = 0, None, None
        try:
            while attempts <= self.retries:
                attempts += 1
                try:
                    value = job.fn(plan)
                    last_err = None
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = "%s: %s" % (type(e).__name__, e)
                    self._log("[retry] %s 第 %d 次失败: %s" % (job.name, attempts, last_err))
                    if attempts <= self.retries:
                        time.sleep(self.retry_backoff)
        finally:
            sem.release()
            if self.guard and plan.get("need_mib"):
                self.guard.release(dev_id, plan.get("need_mib") or 0)
        elapsed = round((time.time() - t0) * 1000.0, 1)
        res = TaskResult(id=job.jid, name=job.name, task=job.task, ok=last_err is None,
                         plan=plan, value=value, error=last_err,
                         attempts=attempts, elapsed_ms=elapsed)
        with self._res_lock:
            self._results.append(res)
        self._log("[%s] %s on %s attempts=%d %.0f ms"
                  % ("ok" if res["ok"] else "fail", job.name, dev_id, attempts, elapsed))

    # ---- 收尾 ----
    def join(self, timeout=None):
        deadline = None if timeout is None else time.time() + timeout
        while True:
            if self._q.unfinished_tasks == 0:
                return True
            if deadline and time.time() > deadline:
                return False
            time.sleep(0.02)

    def results(self):
        with self._res_lock:
            return list(self._results)

    def close(self):
        self._open = False
        for _ in self._threads:
            self._q.put(((1 << 30), uuid.uuid4().hex, None))
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    # ---- 便捷入口 ----
    def run(self, items, timeout=None):
        """items: [(task, fn, need_mib, priority), ...]；返回按提交顺序的结果列表。"""
        ids = [self.submit(*it) for it in items]
        self.join(timeout=timeout)
        by_id = {r["id"]: r for r in self.results()}
        return [by_id.get(i) for i in ids]
