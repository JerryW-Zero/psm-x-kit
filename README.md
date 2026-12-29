# PSM-X · 个人表达模型（工具层）

> **当前状态：v0.2.0 —— 测量 + 路由 + 异构调度三层已可跑，模型层尚未开始。**
> 这里发布的是"硬件怎么用"这一层：探测设备、测量真实性能、把任务派到正确的设备上，
> 并且用调度器保证并发时不会互相踩死。
> **不包含任何模型权重，也不包含任何私人数据。**

---

## 1. 这是什么

PSM-X（Personal Style Model）要做的是：让大模型学的是**"在这个联系人、这个场景、这段上下文里你会怎么表达"**，而不是背你的口头禅。

整个系统分四层：

| 层 | 职责 | 本仓库是否包含 |
|---|---|---|
| 测量层 | 探测硬件、跑基准，把"哪张卡快"从直觉变成数字 | ✅ |
| 路由层 | 把"哪类任务落在哪个设备"写成可执行判定 | ✅ |
| 调度层 | 排队、限流、显存护栏、失败重试、并发记账 | ✅ |
| 模型层 | 分层贝叶斯 + RKHS 核记忆 + 不确定性 | ❌ 设计中 |
| 生成层 | 沿用现成 LLM（llama.cpp / 任意 OpenAI 兼容端点） | ❌ 不重造 |

**为什么先做这三层**：因为"哪张卡快""能不能同时跑"这类问题，凭直觉判断会错得离谱。见第 4、6 节的实测。

---

## 2. 快速开始

不需要安装任何东西，Python 3.8+ 即可：

```bash
python psmx.py detect                 # 这台机器有什么
python psmx.py bench                  # 三组基准，缺硬件自动跳过并说明原因
python psmx.py route                  # 每种任务该落在哪个设备上（纯策略）
python psmx.py sched                  # 调度层视角：设备清单 + 准入计划（带护栏）
python psmx.py bench --what parallel  # D 项：串行 vs 调度后并行的总吞吐
python psmx.py selftest               # 无 GPU、无网络也能跑的自检（CI 用）
```

可选增强（**装了才会自动启用，不装也能跑**）：

```bash
pip install numpy    # 启用 cpu_kernel 基准
pip install torch    # 启用 cuda_gemm 基准（需 CUDA 版）
```

指定推理端点：

```bash
# 方式一：环境变量（可多个，逗号分隔）
export PSMX_LLM_URLS="http://127.0.0.1:8080,http://127.0.0.1:11434"
# Windows PowerShell
$env:PSMX_LLM_URLS = "http://127.0.0.1:8080"

# 方式二：命令行
python psmx.py bench --what llm --base http://127.0.0.1:8080
```

---

## 3. 四条写进代码的硬规则

全部来自实测踩坑，不是风格偏好。

**① 显存只看 `nvidia-smi`，不看 `cudaMemGetInfo`。**
Windows WDDM 下 `torch.cuda.mem_get_info()` 会报接近满额的空闲显存。实测一台机器：

| 来源 | 报告的"可用显存" |
|---|---|
| `torch.cuda.mem_get_info()` | 11057 MiB |
| `nvidia-smi memory.free` | **1000 MiB** |

信前者会导致显存溢出。`psmx/detect.py` 在 Windows 上会主动打上 `mem_get_info_reliable: false`。

**② 余量未知 = 不许准入。**
`MemoryGuard` 在拿不到可信 `free_mib` 时直接拒绝 GPU 准入，不允许"赌一把"。

**③ 正式推理服务不参与调度。**
`protected_endpoints` 里的端点只读调用，绝不重启、不替换、不抢占；它即使开着 embeddings 也永远排在"只读"这一档。

**④ 单条查询的核计算走 CPU，批量才上 GPU。**
实测 RBF 核矩阵（512 查询 × 10000 记忆 × 768 维）：

| 设备 | 耗时 | 单条查询等效 |
|---|---|---|
| CPU / numpy | 64.6 ms | **0.126 ms** |
| GPU（含 30 MB H2D 搬运） | 5.0 ms | — |
| GPU（纯计算） | 3.3 ms | — |

批量快 12.9 倍，但单条只要 0.126 ms —— **在线服务没必要为它开显存**。

---

## 4. 参考实测数据

以下是一台"工作站 + 一张消费级卡 + 一张旧专业卡"的真实数字，供你对照自己的结果。

**RTX 3060 12GB（CUDA 12.1 / torch 2.4.1）**

| 项目 | 结果 |
|---|---|
| fp16 GEMM 1024 / 2048 / 4096 | 15.39 / 22.84 / **24.55 TFLOPS** |
| fp16 GEMM 4096（空闲机器） | **27.02 TFLOPS** |
| 风格编码器 1024×768×512 | fp16 **0.10 ms/批**（≈1000 万条/秒） |
| 峰值显存 | **104 MiB**（远小于直觉） |

**Radeon Pro W5500 8GB（Vulkan / llama.cpp Q4_K_M 9B，无 CUDA、Windows 无 ROCm）**

| 项目 | 结果 |
|---|---|
| decode 速度 | **23.0 – 23.4 tok/s** |
| prompt 处理 | 118 – 176 ms |
| `/v1/embeddings`（`--embeddings --pooling mean`） | dim **4096**，n=8 时 **4.7 条/秒** |
| 语义抽查余弦 | 近义 0.92 / 0.91，无关 0.77（未做指令化微调，只适合作特征） |

**结论：这张卡不能当 PyTorch 计算节点**，它的价值在于"推理和向量化可以一直在线"。

**两卡并行（3060 满负荷 + W5500 同时服务）**

| 指标 | 单卡 | 并行 | 变化 |
|---|---|---|---|
| 3060 fp16 | 22.84 TFLOPS | 24.47 TFLOPS | +7%（时钟爬升） |
| W5500 decode | 23.20 tok/s | 23.15 tok/s | **−0.2%** |

结论：**两张卡是真正独立的**，并行互不干扰。

**一个反直觉的对照**：同一台机器上，8B int4 模型走自研 PyTorch 逐层推理只有 **1.24 tok/s**，而 9B Q4 走 llama.cpp 有 **23.2 tok/s**，相差 19 倍。差距不在显卡，在推理实现。
→ **推论：生成一律交给 llama.cpp 之类的优化内核，不要在 PyTorch 里手写解码循环。**

---

## 5. 异构调度层（v0.2.0 新增）

五个部件，职责单一，可以只用其中一个：

| 模块 | 职责 | 关键约束 |
|---|---|---|
| `gpu_detector` | 枚举 cuda / endpoint / cpu 设备 | 非 NVIDIA 卡不会伪装成 cuda |
| `memory_guard` | 预约与释放显存额度 | 余量为 None 时一律拒绝 |
| `gpu_monitor` | 后台采样利用率/温度/余量 | 首尾余量差用于发现泄漏 |
| `task_router` | 任务 → 设备，带上下文 | 支持 `reserve=False` 干跑预览 |
| `gpu_scheduler` | 优先级队列 + 按设备限流 + 重试 | 同设备默认单并发 |

用法：

```python
from psmx import sched

snap  = sched.snapshot()
guard = sched.MemoryGuard()
rtr   = sched.TaskRouter(snap, guard)
sch   = sched.Scheduler(snap, rtr, guard=guard, workers=2, retries=1)

sch.run([
    ("batch_kernel", my_kernel_fn, 512, 1),   # 送 3060（需 512 MiB）
    ("llm_infer",    my_gen_fn,      0,   2),  # 送端点，不占显存
])
```

设计取舍（都是被现实教育过的）：

1. **准入在提交时做**，预约随任务走 —— 宁可保守排队，也不让队列里的任务开跑时才发现显存没了。
2. **同一设备默认单并发** —— 把 12 GB 切成两份互相拖慢，收益远不如排队。
3. **重试默认 1 次** —— 显存抖动值得重试，逻辑错误重试也无效。
4. **被拒绝的任务返回原因，不抛异常** —— 调度器不该让调用方去猜。

---

## 6. D 项：调度后总吞吐实测

同一台机器，3060 持续跑 fp16 GEMM（8 秒）+ 端点连续生成 4 次 × 64 token：

| 组 | 内容 | 耗时 | 吞吐 |
|---|---|---|---|
| A | 只有 GPU 重负载 | 8.00 s | 27.02 TFLOPS |
| B | 只有端点生成 | 4.44 s | 20.52 tok/s |
| C | **两者经调度器并发** | **8.19 s** | GPU 26.40 TFLOPS / LLM 19.89 tok/s |

- 串行基线 = 8.00 + 4.44 = **12.44 s**
- 调度后 = **8.19 s** → **总吞吐提升 1.52×**
- 代价：GPU −2.3%，端点 −3.0%

**这就是"双卡不是一个 20 GB 大卡，而是两个能并行的节点"的量化答案。**

> 注：B 组 tok/s 低于第 4 节的 23 tok/s，是因为这里每次只生成 64 token，prompt 开销占比高；两组不可直接横向比较。

---

## 7. 目录结构

```
psm-x-kit/
├── psmx.py                     # CLI: detect / bench / route / sched / selftest
├── psmx/
│   ├── detect.py               # 硬件与后端探测（零依赖）
│   ├── bench.py                # cuda_gemm / cpu_kernel / llm_http / parallel_gain
│   ├── router.py               # 无状态策略判定
│   └── sched/
│       ├── gpu_detector.py     # 设备枚举
│       ├── memory_guard.py     # 显存预约
│       ├── gpu_monitor.py      # 后台采样
│       ├── task_router.py      # 带上下文的准入
│       └── gpu_scheduler.py    # 队列 / 限流 / 重试 / 记账
├── configs/example.json
└── tests/                      # 21 个用例，全程不需要 GPU
```

---

## 8. 跨平台支持

| 平台 | 探测 | CPU 基准 | LLM 基准 | CUDA 基准 | 调度层 |
|---|---|---|---|---|---|
| Windows 10/11 | ✅ | ✅ | ✅ | ✅（需 CUDA 版 torch） | ✅ |
| Linux | ✅ | ✅ | ✅ | ✅ | ✅ |
| macOS（含 Apple Silicon） | ✅ | ✅ | ✅ | 跳过（无 CUDA） | ✅ |

CI 在 ubuntu / windows / macos × Python 3.9 / 3.12 上跑 `selftest` 与全部单测。

**没有任何硬编码路径**，不写注册表、不调系统专有接口（Windows 内存查询走 `ctypes`，失败则留空）。

---

## 9. 它明确不做什么

- ❌ 不训练模型
- ❌ 不读取任何聊天记录
- ❌ 不修改、不重启、不替换任何已有推理服务
- ❌ 不代替你判断 —— `route` / `sched` 只给建议，执行与否由人决定

---

## 10. 隐私边界

本仓库是"能公开的那一半"，边界写清楚：

| 内容 | 是否在仓库里 |
|---|---|
| 方法与代码 | ✅ |
| 硬件与性能测量结果 | ✅ |
| 个人路径、账号、令牌、设备名 | ❌ 已清除；仅保留 Windows 系统级标准路径（如 `C:\Windows\System32`） |
| 聊天记录、数据集、导出文件 | ❌ 从不包含 |
| 训练出的权重（LoRA / adapter） | ❌ 不发布 |

**为什么权重不发布**：任何在真实聊天记录上训练出的权重，都编码了第三方的私人对话。把它传到 GitHub 等于把朋友和家人的聊天内容永久公开，且无法撤回。

---

## 11. 路线图

- [x] 硬件探测 + 三组基准 + 设备路由
- [x] 异构调度层（护栏 / 监控 / 队列 / 重试）
- [x] 双设备并行总吞吐实测
- [ ] 分层贝叶斯个性化（全局 / 联系人 / 场景三层，部分池化）
- [ ] RKHS 核记忆（多核加权，权重由独立评测集决定）
- [ ] 不确定性估计（低维风格特征上的高斯过程）
- [ ] 独立评测集与消融实验

---

## 12. 许可证

MIT，见 `LICENSE`。
