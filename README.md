# sglang-HCU

在 Linux x86_64 海光 gfx936 上运行 DeepSeek V4.1 Flash W4A8。Prefill 和 Decode 分开部署，通过 Mooncake 传输 KV，Router 提供 OpenAI 兼容接口。

## 运行参数

| 项目 | 默认值 |
| --- | --- |
| 模型权重 | `DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head` |
| 节点 | Prefill 和 Decode 各占一台 8 卡 gfx936 节点 |
| Prefill 并行 | TP8 / CP8 / EP8 |
| Decode 并行 | TP8 / DP8 / EP8 |
| 最大上下文 | 1,048,576 tokens |
| 静态显存比例 | Prefill 0.83，Decode 0.86 |
| 默认端口 | P/D 31000，bootstrap 9998，Router 15888 |
| 服务模型名 | `ds41-pd` |

## 文件结构

| 路径 | 内容 |
| --- | --- |
| `python/sglang/` | SGLang 模型、调度、算子调用和服务代码 |
| `kernels/megamoe/` | gfx936 W4A8 完整融合专家计算源码 |
| `kernels/flashmla/` | gfx936 稀疏 Prefill 注意力源码 |
| `kernels/deepgemm/` | 历史打分和 mHC 的 gfx936 源码 |
| `kernels/ops/` | 路由、派发、回传、RoPE、TopK 等附加算子源码 |
| `vendor/` | 按提交固定的 SGLang HCU、DeepGEMM、FlashMLA、LightOp、DeepEP 和 Mooncake 源码子模块 |
| `docker/` | 从 DTK 环境编译算子并构建 Apptainer 镜像 |
| `runtime/ds41/` | P/D 运行配置、专家放置表和算子加载配置 |
| `deploy/` | P/D/Router 启动脚本和站点配置模板 |
| `benchmark/` | OpenAI 兼容接口冒烟请求和 TTFT 测量脚本 |

## 镜像构建

构建环境采用 **DTK 26.04.x、Python 3.10、PyTorch HCU 2.11.0**。默认从海光发布的 Ubuntu 22.04 / DTK OCI 镜像获取工具链和平台运行时。构建机需要 Git、支持构建的 Apptainer 环境，以及访问依赖源码和镜像仓库的网络。目标部署节点需要匹配的宿主 DCU 驱动和天龙 SHCA/RDMA 用户态及设备权限。

```bash
git clone --branch main https://github.com/liuyx19/sglang-HCU.git
cd sglang-HCU
bash docker/build-sif.sh "$PWD/sglang-hcu-gfx936.sif"
```

脚本拉取源码子模块，构建框架、Router 和库，编译 `kernels/` 中的 gfx936 算子，将构建结果和运行配置装入 SIF，并写出镜像的 SHA-256 文件。修改本仓库的算子源码后，使用新的输出文件名重跑同一命令。

- `HCU_DTK_IMAGE` 可指定其他兼容的 DTK OCI 镜像。通过 digest 指定时可固定基础环境。选择的镜像需要提供 SHCA 开发头文件和运行依赖。
- 完整融合 MegaMoE 算子随本仓库源码构建。它调用的 HCU 原生 `megamoe._C` 负责设备与缓冲区支持，由 DTK 环境提供。若镜像未安装兼容包，在构建命令前设置 `HCU_MEGAMOE_WHEEL=/path/to/megamoe-….whl`。这个包还需携带 W4A8 源码和通信布局头文件，供路由和回传扩展编译。
- FlashMLA 的平台 Python 扩展默认从公开子模块构建。部署环境若要求特定 HCU wheel ABI，可以用 `HCU_FLASHMLA_WHEEL=/path/to/flash_mla-….whl` 指定平台包。本仓库的稀疏 Prefill 算子仍随镜像从源码编译。

## 部署

把产出的 SIF 和 `deploy/` 放到两台节点可读的位置，并复制配置模板。

```bash
cp deploy/deploy.env.example deploy/deploy.env
```

填写 `IMAGE`、`MODEL_DIR`、`P_IP`、`D_IP`、两端网卡和 HCA，以及各角色可写的运行目录。权重由部署者提供，以只读方式挂载。Router 可部署在 Prefill 节点，P/D 的 bootstrap 端口需与 Router 的配置一致。

```bash
# Prefill 节点
bash deploy/launch.sh p deploy/deploy.env

# Decode 节点
bash deploy/launch.sh d deploy/deploy.env

# Router 节点
bash deploy/launch.sh pdroute deploy/deploy.env
```

在已有的双节点 Slurm 分配内，可以使用 `bash deploy/slurm-existing-allocation.sh P_NODE D_NODE deploy/deploy.env` 启动三个进程。Router 默认监听 15888，可通过 `/workers` 查看两个 worker 的注册状态。

## 许可

SGLang 及其 Apache-2.0 适配部分的条款见 [LICENSE](LICENSE)。附加算子保留各自的源码声明和目录内许可证。第三方子模块沿用各自仓库的许可，DTK、宿主驱动、平台 wheel 和模型权重按各自供应方的许可使用。组件来源见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
