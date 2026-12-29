#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""psmx —— PSM-X 可移植工具入口。

    python psmx.py detect               # 硬件/后端探测
    python psmx.py bench [--what all]   # 三组基准（缺硬件自动跳过）
    python psmx.py route [--task X]     # 按能力路由设备
    python psmx.py selftest             # 无硬件也能跑的自检
    python psmx.py sched                # 异构调度层：设备清单 + 准入计划
    python psmx.py bench --what parallel # D 项：调度后总吞吐（串行 vs 并行）

零第三方依赖即可运行；装有 torch / numpy 时自动启用对应基准。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from psmx import bench, detect, router  # noqa: E402
from psmx import sched  # noqa: E402


def _dump(obj, out=None):
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    print(text)
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"\n[已写入] {out}", file=sys.stderr)


def cmd_detect(a):
    _dump(detect.detect(with_torch=not a.no_torch))


def cmd_bench(a):
    what = a.what
    res = {}
    if what in ("all", "cuda"):
        res["cuda_gemm"] = bench.cuda_gemm()
    if what in ("all", "cpu"):
        res["cpu_kernel"] = bench.cpu_kernel()
    if what in ("all", "llm"):
        res["llm_http"] = bench.llm_http(a.base)
    if what == "parallel":
        res["parallel_gain"] = bench.parallel_gain(
            a.base, kernel_secs=a.kernel_secs, gen_reqs=a.gen_reqs, n_predict=a.n_predict)
    _dump(res, a.out)


def cmd_route(a):
    d = detect.detect()
    if a.task:
        _dump(router.route(a.task, d))
    else:
        _dump({"policy": router.DEFAULT_POLICY, "routes": router.route_all(d)})


def cmd_selftest(a):
    """CI 也能跑：不要求任何 GPU 或网络。"""
    checks = []

    def chk(name, cond, detail=""):
        checks.append({"name": name, "pass": bool(cond), "detail": detail})

    d = detect.detect(with_torch=False)
    chk("cpu 探测返回合规结构", isinstance(d.get("cpu", {}).get("logical_cores"), int),
        str(d.get("cpu", {}).get("logical_cores")))
    chk("nvidia 探测不抛异常", isinstance(d.get("nvidia"), dict))
    chk("torch 跳过时不报错", d["torch"].get("ok") is False)

    for t in router.TASK_PROFILES:
        r = router.route(t, {"nvidia": {"ok": False}, "torch": {"ok": False}, "llm_endpoints": []})
        chk(f"路由 {t} 有明确结论", "device" in r and "reason" in r, str(r.get("device")))
    chk("未知任务被拒绝",
        router.route("nope", {})["ok"] is False)
    chk("保护端点已登记",
        "http://127.0.0.1:8080" in router.DEFAULT_POLICY["protected_endpoints"])

    k = bench.cpu_kernel()
    chk("cpu_kernel 可运行或可解释跳过", k.get("ok") is True or k.get("skipped") is True,
        k.get("reason", "已运行"))

    passed = sum(1 for c in checks if c["pass"])
    _dump({"passed": passed, "total": len(checks), "checks": checks},
          getattr(a, "out", None))
    return 0 if passed == len(checks) else 1


def cmd_sched(a):
    """异构调度层：看清设备、看清每个任务会被送到哪、为什么。"""
    snap = sched.snapshot(with_torch=not a.no_torch)
    guard = sched.MemoryGuard()
    rtr = sched.TaskRouter(snap, guard)
    plans = rtr.plan_all()
    if a.json:
        _dump({"devices": snap["devices"], "plans": plans,
               "protected": snap["protected"]}, a.out)
        return 0
    print("== 设备 ==")
    print(sched.summary(snap["devices"]))
    print("\n== 准入计划（need_mib 已按本进程已预约额度扣减）==")
    for t, p in plans.items():
        dev = p.get("device_id") or "-"
        flag = "OK " if p.get("ok") else "NO "
        extra = " [降级]" if p.get("degraded") else ""
        print("%s%-14s -> %-12s %s%s" % (flag, t, dev, p.get("reason", ""), extra))
        if p.get("warning"):
            print("    ! %s" % p["warning"])
    print("\n受保护端点（只读，绝不抢占）：%s" % ", ".join(snap["protected"]))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="psmx", description="PSM-X 个人表达模型 · 硬件与基准工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("detect", help="硬件与后端探测（只读）")
    p.add_argument("--no-torch", action="store_true")
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("bench", help="跑基准")
    p.add_argument("--what", choices=["all", "cuda", "cpu", "llm", "parallel"], default="all")
    p.add_argument("--kernel-secs", type=float, default=8.0, help="D 项：GPU 侧持续时间")
    p.add_argument("--gen-reqs", type=int, default=4, help="D 项：端点请求数")
    p.add_argument("--n-predict", type=int, default=64, help="D 项：每次生成 token 数")
    p.add_argument("--base", default=os.environ.get("PSMX_LLM_BASE", "http://127.0.0.1:8080"))
    p.add_argument("--out")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("route", help="按任务类型路由设备")
    p.add_argument("--task")
    p.set_defaults(func=cmd_route)

    p = sub.add_parser("sched", help="异构调度层：设备清单与准入计划")
    p.add_argument("--no-torch", action="store_true")
    p.add_argument("--json", action="store_true", help="输出 JSON 而不是表格")
    p.add_argument("--out")
    p.set_defaults(func=cmd_sched)

    p = sub.add_parser("selftest", help="无硬件自检")
    p.add_argument("--out")
    p.set_defaults(func=cmd_selftest)

    a = ap.parse_args(argv)
    return a.func(a) or 0


if __name__ == "__main__":
    raise SystemExit(main())
