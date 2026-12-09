# SGLang for DeepSeek V4.1 Flash on gfx936

留用版本 **C7 + G + M05**。运行版本以 tag `ds41-gfx936-megamoe` 和 [release.json](release.json) 为准。

面向 Linux x86_64 海光 gfx936，两台节点各 8 张 DCU。Prefill 使用 TP8 / CP8 / EP8，Decode 使用 TP8 / DP8 / EP8，Mooncake 为 P/D 传输后端。最大上下文为 1,048,576 tokens。留用参数分别是 P 显存比例 0.83、D 显存比例 0.86。对外模型名为 `ds41-pd`，默认 Router 端口为 15888。

## 交付结构

| 路径 | 内容 |
| --- | --- |
| `python/sglang/` | 从冻结运行时镜像导出的 SGLang 已安装代码。适配版发行号为 `0.5.18+dtk2604.torch2110.2611121419.g151923.dpsk`。原始上游 Git 历史与完整构建工程不在这份导出中。 |
| `kernels/megamoe/` | 已留用 C7 + G + M05 核源码。编译参数和加载入口见 [构建说明](kernels/megamoe/BUILD.md)。 |
| `runtime/ds41/` | 部署时加载的代码、精确的 GPU 二进制、P/D 专家放置、设备拓扑和运行配置。所有文件受 SHA-256 清单约束。 |
| `docker/` | Apptainer 构建配方，继承已冻结的 DTK/SGLang 底座。 |
| `deploy/` | 接到已有节点的 P/D/Router 启动命令和站点参数样例。 |
| `benchmark/` | API 冒烟请求与 130K/260K 固定输入 TTFT 脚本。 |
| `provenance/` | 留用证据的源码指纹、基础软件包版本和交付差异。 |

本仓库交付采用 **Git 源码 + 锁定底座 SIF + 同 tag 运行层**。底座 SIF 提供 DTK/HIP、PyTorch、SGLang Router、Mooncake、DeepEP、原生 MegaMoE、LightOp、DeepGEMM、FlashMLA 及其余完全冻结的镜像用户态依赖。仓库运行层携带本版实际使用的完整融合库 `mega.so`、R20 FlashMLA、选择性 DeepGEMM 的 score 和 mHC 库以及当前 P/D 定制代码。启动脚本将运行层挂到容器内 `/opt/ds41`，所以即使沿用原 SIF 文件，实际生效的是这个 tag 的版本。

底座必须匹配 [release.json](release.json) 中的 `parent_sif` 指纹。请准备与已验证环境兼容的宿主 DCU 驱动、设备访问和 SHCA/RDMA 链路。模型权重采用部署方有权限使用的现有目录。仓库与 SIF 均不含模型张量。

## 以固定底座 SIF 部署

1. 从这个 tag 拉取仓库。使用离线交付时可以从 `.bundle` 拉取。

   ```bash
   git clone --branch ds41-gfx936-megamoe https://github.com/liuyx19/sglang-HCU.git
   cd sglang-HCU
   cp deploy/deploy.env.example deploy/deploy.env
   ```

   离线部署时，也可将克隆地址替换为交付目录里的 `sglang-ds41-gfx936-megamoe.bundle`。

2. 将 `BASE_SIF` 指向同一发布包的 `sglang-ds41-gfx936-ttft-a232ce99b6.sif`。将 `MODEL_DIR` 指向实际可读的 `DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head` 并填写两节点的 IP、网卡和 HCA。每个角色应使用自己的可写运行目录。用以下命令在开机前核对文件。

   ```bash
   python3 scripts/verify_release.py --base-sif /path/to/sglang-ds41-gfx936-ttft-a232ce99b6.sif
   ```

3. 在 Prefill 节点、Decode 节点和可访问两端的 Router 节点分别运行以下三条命令。Router 可放在 Prefill 节点。进程以前台方式运行，生产上由你已有的 Slurm 作业或服务管理器托管。在已有分配内可使用 `deploy/slurm-existing-allocation.sh P_NODE D_NODE deploy/deploy.env` 一起启动三种角色。

   ```bash
   bash deploy/launch.sh p deploy/deploy.env
   bash deploy/launch.sh d deploy/deploy.env
   bash deploy/launch.sh pdroute deploy/deploy.env
   ```

   当前版本的启动脚本检查 `config.json` 与 `tokenizer_config.json` 指纹。模型目录在容器内固定为 `/models/ds41`，以只读方式挂载。HCAs、端口以及 tokenizer 绑定核可以按节点配置调整。没有 squashfuse 的部署环境可以在维护节点将底座展开为 Apptainer sandbox，校验原 SIF 后把 `BASE_SIF` 指向已展开的目录。

## 构建单文件 SIF

在有 Apptainer 构建能力的 Linux 环境，用现有底座和此 tag 构建。镜像将在构建阶段装入运行层和仓库里的 SGLang 代码。模型权重仍在运行时挂载。

```bash
bash docker/build-sif.sh /path/to/sglang-ds41-gfx936-ttft-a232ce99b6.sif /path/to/sglang-ds41-gfx936-megamoe.sif
```

构建完成后，将 `BASE_SIF` 指向新文件并设置 `DS41_EMBEDDED=1`，其余步骤相同。当前交付包含构建配方和可用的底座与运行层组合。单文件新 SIF 尚未执行构建。

## 后续部署验收

首次验收建议用独立运行目录。在 `deploy.env` 里设 `DS41_FUSION_PROOF=1`，启动后运行独立的 130K 冷请求，再读取 P 的运行目录 `witness/megamoe/rank0.json` 至 `rank7.json`。这组回执由冻结插件在完整融合路径实际执行后生成，包含库 SHA、普通核调用计数和设备错误。R20 的实际映射回执写入 `witness/flashmla/`。性能测量使用普通运行目录和默认的 `DS41_FUSION_PROOF=0`。

```bash
curl http://ROUTER:15888/workers
curl http://ROUTER:15888/v1/models
python3 benchmark/smoke_test.py --url http://ROUTER:15888
python3 benchmark/benchmark_ttft.py --url http://ROUTER:15888 --lengths 130000 260000
```

之前留用服务的固定输入冷请求 TTFT 中位数为 **1730.10 ms / 3493.51 ms**。本次仓库整理只做文件核对，没有启动 P、D、Router 或发送推理请求。

## 组织方式参考

SGLang 官方将源码、镜像构建、版本发布和按模型编写的启动配方分开。AMD 的 SGLang 部署也提供了跟 ROCm 版本绑定的镜像。我方以配套的 gfx936 SIF 和独立运行层保留同样的版本边界。[SGLang 安装](https://docs.sglang.io/docs/get-started/install) · [SGLang Releases](https://github.com/sgl-project/sglang/releases) · [DeepSeek V4.1 启动配方](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx) · [AMD ROCm SGLang 部署](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/sglang.html)

[上游 SGLang 许可证](LICENSE) 适用于上游来源部分。镜像内平台专用组件及其他第三方组件沿用各自的许可证和供应方式。公开 Git 仓库发布代码和运行层。底座 SIF 通过配套离线包提供。

