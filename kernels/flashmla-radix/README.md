# FlashMLA-HCU

FlashMLA-HCU 是面向 Hygon DCU `gfx936` 的 BF16 稀疏预填充注意力实现。当前版本支持 64 个 query head、1 个 KV head、512 维 QK 和 V，以及 SWA 的 128 个索引槽和 CSA 的 640 个索引槽。调用方提供准备好的 Q、KV 和索引。本库完成稀疏 QK、softmax、PV 及输出写回。模型的索引生成、KV 缓存管理和 decode 使用各自的组件。

## 文件结构

| 路径 | 内容 |
| --- | --- |
| [kernels/gfx93/prefill/sparse/](kernels/gfx93/prefill/sparse/) | gfx936 稀疏 prefill kernel 和编译期布局，主实现是 `phase1.cuh` |
| [kernels/](kernels/) | softmax、参数定义、类型和编译期辅助工具 |
| [api/include/](api/include/) 与 [api/launch.cu](api/launch.cu) | C 头文件与 HIP stream 调度入口 |
| [api/python/flashmla_hcu/](api/python/flashmla_hcu/) | 通过 C ABI 调用的 PyTorch HIP 封装 |
| [tests/](tests/) | 基础正确性回归，以及面向 DS4.1 生产场景的性能与精度套件 |
| [third_party/kerutils/](third_party/kerutils/) | 构建所需的上游辅助头文件 |
| [build.sh](build.sh) | 使用 Hygon DTK 编译共享库 |
| [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | 上游来源、版权和许可 |

## 快速开始

在可访问海光 `gfx936` DCU 的 Linux 环境中执行以下命令。编译需要 Git、Hygon DTK 的 `aicc` 和 `nm`，测试需要 Python 3.10+ 和 DTK 配套的 HIP 版 PyTorch。用仓库自带的合成用例跑通编译和测试，无需 DeepSeek 权重或 SGLang 服务。

### 1. 拉取并编译

```sh
git clone https://github.com/liuyx19/FlashMLA-HCU.git
cd FlashMLA-HCU
git clone https://github.com/HYGON-AI/hytlass.git third_party/hytlass
git -C third_party/hytlass checkout --detach 4fad709bb75d1854daca5c3343886b4e2cc2da74
bash build.sh
```

默认产物为 `build/libflashmla_hcu.so`。如果 DTK 或 HYTLASS 已经安装在其他位置，可通过 `AICC` 和 `HYTLASS_ROOT` 指定路径。Python 接口默认加载该产物，也支持显式库路径或 `FLASHMLA_HCU_LIBRARY` 环境变量。

### 2. 运行正确性回归

在仓库根目录运行以下命令。测试在 DCU 上执行算子，与 CPU 参考结果比对。出现 `skipped ... needs gfx936` 或 `needs a gfx936 HIP GPU` 时，检查 PyTorch 是否为 HIP 构建，以及当前进程是否能看到 `gfx936` 设备。

```sh
PYTHONPATH=api/python python -m unittest discover -s tests -v
```

### 3. 运行性能与精度套件

首次使用可以直接测试上一步编译出的库。终端显示逐例精度和耗时，JSON 保存原始样本和汇总。

```sh
PYTHONPATH=api/python python tests/run_production_suite.py \
  --json build/production-suite.json
```

可用 `--list` 查看场景名称，重复传入 `--case NAME` 运行指定场景。用 `--device N` 选择当前进程可见的第 N 张卡，默认使用 0 号卡。

## DS4.1 Prefill 场景、版本对比与真实回放

对采用本库 BF16 Prefill 接口的部署，64 个 Q head、1 个 KV head、512 维、张量类型以及每条分支的索引槽宽固定。`query_rows` 是本次调用的新 query 行数，随 chunk、尾块、前缀命中、批处理和上下文并行方式变化。`kv_rows` 是拼接后的 BF16 工作区行数，随各请求的 SWA 窗口并集和 CSA 历史 gather 变化。`indices` 的值是工作区行号，每条 query 的有效槽数可小于 128 或 640。CSA Full 和 Reuse 的索引在模型侧准备，这两种模式使用相同的 CSA 张量接口。

`unittest` 保留原有正确性回归，包含短提示、混合前缀、空索引行、`sink`、`lengths`，以及 `Tkv=65,536` 和 `131,072` 两侧的分派检查。

`run_production_suite.py` 默认生成 17 个 **按生产形状建模的合成场景**。它覆盖 SWA 的混合短请求和 CP8 整块及尾块，C2 的历史从欠满到满载、Full/Reuse 的 `lengths` 签名、长历史整块及尾块、混合并发，还有第 20 层 C1 的大工作区。512K 场景按服务形状建模，并有扫描前缀内 `-1` 和空 padding 行压力用例。默认等权，用于对比同一套形状的版本变化。

### 对比基线和候选

在改动 kernel 之前编译并保留基线库。完成改动后编译候选库，再用两个库跑同一套输入。两个库均使用本仓库的 C ABI。

```sh
bash build.sh build/baseline.so   # 在优化前执行并保留这个文件
bash build.sh build/candidate.so  # 在完成改动后执行
PYTHONPATH=api/python python tests/run_production_suite.py \
  --baseline-library build/baseline.so --library build/candidate.so \
  --json build/production-suite.json
```

### 回放真实生产输入

使用 `--manifest` 读取自己抓取的 `.pt` 文件。捕获文件沿用 DS4.1 抽取脚本格式，即 `inputs` 包含 `q`、`kv`、`indices`、`sm_scale` 和原调用有传入的 `attn_sink`、`topk_length`，`outputs` 依次包含注意力输出、最大分数和 LSE。文件路径相对清单，`sha256` 可选。权重使用相同观测窗口内该代表用例对应的调用次数。`weight_basis` 记录来源。下面的 JSON 用于说明清单格式，运行时填入实际抓取文件和权重。

```json
{
  "weight_basis": "示例权重，实际使用时填写线上 trace 的采样窗口与计数",
  "cases": [
    {"name": "c2-full-tail-r0", "group": "CSA-C2", "file": "n260000-c260000-l2-r0.pt", "weight": 1},
    {"name": "c1-tail-r0", "group": "CSA-C1", "file": "n260000-c260000-l20-r0.pt", "weight": 1}
  ]
}
```

```sh
PYTHONPATH=api/python python tests/run_production_suite.py \
  --manifest /path/to/captures.json \
  --baseline-library build/baseline.so --library build/candidate.so \
  --json build/production-replay.json
```

### 结果怎么看

终端打印逐例正确性、候选和基线耗时。JSON 还保存输出、最大分数及 LSE 的误差、失败位置、有效 Q/KV 对数、P50/P95、A/A 波动、配对胜数及原始计时。设备侧执行完整输入，CPU FP64 用现有容差抽查选定 query 行。有基线库或线上抓取输出时，另外逐元素做全量位级比对。测试默认 5 次预热、31 组轮转，每组每臂 5 次单调用 HIP Graph 重放，GPU event 计时排除数据准备和上卡传输。精度失败会返回非零状态，并且不生成该范围的有效汇总。

加权耗时按 `Σ(调用次数 × 单次 P50)` 计算，报告同时列出 SWA、C2、C1 和逐例可分辨回退。总收益高于加权 A/A 波动且无可分辨的单例回退，可作为候选通过代表性算子筛选的证据。单卡回放的计时边界止于 FlashMLA。端到端 TTFT 的验收仍需在 SGLang 中验证实际命中、CP 最慢 rank、上下游重叠及完整请求。

## 调用

从仓库根目录用 `PYTHONPATH=api/python python example.py` 执行下面的 Python 示例。

```python
import torch
from flashmla_hcu import SparsePrefill

prefill = SparsePrefill()
q = torch.randn(16, 64, 512, device="cuda", dtype=torch.bfloat16)
kv = torch.randn(512, 1, 512, device="cuda", dtype=torch.bfloat16)
indices = torch.randint(512, (16, 1, 128), device="cuda", dtype=torch.int32)
output, maximum, lse = prefill(q, kv, indices, scale=512**-0.5)
```

传入的张量需连续且位于同一设备。无效索引用负数或超出 KV 行数的值表示。可选的 `lengths` 为每个 query 的有效索引槽数，范围为 0 到 top-k。可选的 `sink` 参与输出归一化。返回的 `maximum` 和 `lse` 是加入 sink 前的统计量。Python 入口跟随 PyTorch 当前 HIP stream。C 调用方可参考 [flashmla_hcu.h](api/include/flashmla_hcu.h)。

## 保留的优化

该版本以公开上游源码为开发起点，保留 R20 的 kernel 及后续验证的成对 LDS 读取、连续向量写回和长历史 CSA 分片缩放。
