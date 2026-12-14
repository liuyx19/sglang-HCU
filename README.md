# SGLang HCU · X449E

在两台 Hygon gfx936 节点上部署 DeepSeek V4.1 Flash 的 W4A8 推理服务。Prefill 和 Decode 各占 8 张 DCU，用户通过 PD Router 访问模型 `ds41-pd`。本次发行固定为 **X449E**。

| 部分 | 使用的配置 |
| --- | --- |
| Prefill | TP8、CP8、EP8，静态显存比例 0.85，交错式上下文并行 |
| Decode | TP8、DP8、EP8，静态显存比例 0.86，DSPARK 草稿块 5，草稿 token 参数 6 |
| 上下文和缓存 | 上限 1,048,576，逻辑分块 32,768。E 在此模型上将每卡注意力输出暂存限制为 192 MiB，实际整块最多 24,576。历史打分暂存限制为 128 MiB |
| 计算和通信 | KV32 Radix FlashMLA、DG-THREE、MegaGate、完整融合 MegaMoE、Mooncake SHCA |
| 服务 | Chat 并行和增量分词，优先收取完成的批次，直接准备 DSPARK 位置，按段聚合隐藏状态 |

## 运行条件

准备同一高速互联域内的两台 x86_64 Linux 计算节点，每台拥有八张 gfx936、可用的 HCU 驱动和 hyhal、SHCA 网卡、足够的主存和共享内存。示例使用 Apptainer 1.3.4、Bash 和 Python 3.10 或更高版本。确认两台机器的服务端口、引导端口与路由端口互通。服务默认监听集群网络，请在可信网络中部署，并由使用方配置访问控制。

模型权重由用户提供，使用 `DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head`。启动时校验 `config.json` 与 `tokenizer_config.json`，文件指纹在 [release.json](release.json)。请只挂载可信权重，启动参数允许模型自定义代码。运行目录需单独可写，两端不要共用同一个角色目录。不要将运行目录指向仓库、权重或家目录。

## 获取发行版本

[发行附件](https://github.com/liuyx19/sglang-HCU/releases/tag/ds41-gfx936-x449e)提供 X449E 的 Linux 用户态、HCU 运行库、原生扩展和启动脚本。无需另外准备旧版 SGLang、Docker 基础镜像或之前的实验目录。主机驱动、设备、网络、Apptainer 和权重由部署环境提供。第三方二进制的版本见 [release.json](release.json)。

~~~bash
git clone --branch ds41-gfx936-x449e --depth 1 https://github.com/liuyx19/sglang-HCU.git
cd sglang-HCU
python3 deploy/fetch.py
cp deploy/deploy.env.example deploy/deploy.env
~~~

安装脚本读取 [文件清单](deploy/x449e.json)，检查每个分片与合并文件的 SHA-256，并打印 `IMAGE` 的绝对路径。默认下载目录为仓库下的 `artifacts`，可用 `--cache /absolute/path` 替换。两台机器请使用相同发行文件。若计算节点无法访问 GitHub，可以先在联网机器下载，再将文件复制到共享盘。

### 从工作树启动

开发时可使用 Git 中的 Python 源码、启动脚本及发行版的原生扩展。安装 `squashfs-tools` 后执行以下命令。解包目录须位于支持 Linux 权限和符号链接的文件系统上。

~~~bash
python3 deploy/fetch.py --source
~~~

将打印的 `IMAGE` 和 `X449E_SOURCE` 一并写入配置。此模式直接运行解出的用户态目录，挂载本仓库的 `python/sglang` 和 `runtime/ds41`，不需要另一个基础镜像。启动时不下载代码。用 `--native-only` 可单独安装并校验 42 个原生库。若已有完整的 X449E SIF，使用 `--sif /absolute/path/sglang_0.5.18_X449E_pd.sif` 跳过分片下载。离线模式还需要把 `X449E-gfx936-native.tar.gz` 复制到缓存目录，再加 `--offline`。获取制品后再修改源码，避免初次校验将本地改动识别为发行文件差异。

### 使用集群分发的完整 TAR

已取得 `sglang_0.5.18_X449E_pd.tar` 和同目录的 `.sha256` 文件时，执行以下命令即可取出部署部分。解包出的 `deployment` 目录代替下文的 `deploy`，无需再次拉取仓库。TAR 同时保留 Docker 与 OCI 清单及完整文件系统层。

~~~bash
sha256sum -c sglang_0.5.18_X449E_pd.tar.sha256
tar -xf sglang_0.5.18_X449E_pd.tar deployment
(cd deployment && sha256sum -c SHA256SUMS)
cp deployment/deploy.env.example deployment/deploy.env
~~~

## 配置 P、D 与 Router

编辑 `deploy/deploy.env`。使用绝对路径，填入实际的集群地址和网卡。主机名用于 Slurm 分配，IP 用于服务间通信。相关变量完整列表见 [deploy.env.example](deploy/deploy.env.example)。

| 变量 | 填写内容 |
| --- | --- |
| `IMAGE` | 经过校验的 SIF 或解出的用户态目录 |
| `MODEL_DIR` | 两个节点均可读取的模型权重根目录 |
| `P_IP`、`D_IP` | 两台节点互通的 IPv4 地址。默认路由部署在 P 节点 |
| `P_INTERFACE`、`D_INTERFACE` | 每台节点的实际网络接口 |
| `P_HCAS`、`D_HCAS` | 两端各自可用的 SHCA 列表 |
| `RUNTIME_BASE` | 独立、可写的绝对路径，脚本分别使用其下的 `p`、`d`、`pdroute` 子目录 |
| `P_PORT`、`D_PORT`、`BOOTSTRAP_PORT` | 默认 31000、31000、9998 |
| `ROUTER_IP`、`ROUTER_PORT`、`METRICS_PORT` | 默认 P 的地址、15888、9001 |
| `P_TOKENIZER_CPUS`、`D_TOKENIZER_CPUS` | 可选。指定时必须属于当前作业 CPU 亲和性允许的集合 |

在 P、D 两端先检查文件。以下命令在仓库根目录执行。

~~~bash
set -a
source deploy/deploy.env
set +a
bash deploy/run-sif.sh "$IMAGE" verify "$RUNTIME_BASE/check"
DS41_VERIFY_MODEL=1 bash deploy/run-sif.sh "$IMAGE" verify "$RUNTIME_BASE/check" --model
~~~

### 在已申请的双节点 Slurm 作业中一键启动

~~~bash
bash deploy/slurm-existing-allocation.sh "$P_NODE" "$D_NODE" "$PWD/deploy/deploy.env"
~~~

先设置 `P_NODE` 和 `D_NODE` 为作业内的两个主机名。配置文件、脚本、镜像和权重需在两台机器的相同路径可读。脚本使用现有 `SLURM_JOB_ID`，每个角色以前台步骤运行。默认两端各请求 128 个 CPU，路由请求 2 个 CPU。可通过 `P_CPUS_PER_TASK`、`D_CPUS_PER_TASK` 和 `ROUTER_CPUS_PER_TASK` 调整。

### 分别启动三个进程

也可在已经分配设备的节点上分别执行下列命令。保持三个前台进程运行，路由可以和两个工作进程同时启动。

~~~bash
# P 节点
bash deploy/launch.sh p "$PWD/deploy/deploy.env"
# D 节点
bash deploy/launch.sh d "$PWD/deploy/deploy.env"
# P 节点的另一终端
bash deploy/launch.sh pdroute "$PWD/deploy/deploy.env"
~~~

`DRY_RUN=1` 可在独立的空运行目录中预览命令。首次启动须等 P、D 加载完权重和路由健康检查通过。P 端随后自动用合成数据预热和激活融合专家、FlashMLA，核验各八个 rank 的回执，清空两端缓存。**看到 P 端日志中的 `X449E_READY` 和本次启动生成的 `$RUNTIME_BASE/p/ready.json` 后再接收业务流量。** 失败时查看同目录 `failed.json` 及 P、D、Router 日志。先确认模型指纹、端口和 SHCA 设备，避免将预热中的服务当作可用实例。

## 验证与源码位置

~~~bash
curl -fsS "http://$P_IP:$ROUTER_PORT/workers"
python3 benchmark/smoke_test.py --url "http://$P_IP:$ROUTER_PORT"
~~~

- [运行时入口](runtime/ds41/bin/entrypoint.py) 和 [激活流程](runtime/ds41/bin/activate.py) 负责初始配置、校验、预热和发布计划。
- [Prefill 参数](runtime/ds41/experiment/release/p/serve-p.sh) 与 [Decode 参数](runtime/ds41/experiment/release/d/serve-d.sh) 给出两端的完整启动逻辑。模型策略见 [selected.json](runtime/ds41/experiment/release/selected.json)。
- [SGLang 源码](python/sglang) 与 [P 端扩展](runtime/ds41/experiment/release/p/overlay-p) 和 [D 端扩展](runtime/ds41/experiment/release/d/overlay-d) 配合使用。
- [MegaMoE](kernels/megamoe)、[MegaGate](kernels/megagate)、[FlashMLA Radix](kernels/flashmla-radix) 和 [DeepGEMM 相关实现](kernels/deepgemm) 可供开发。依赖的 HCU 原生组件随发行环境提供，部分组件只提供二进制。可选的 vendor 子模块用于代码参考，启动无需初始化子模块。
- [第三方说明](THIRD_PARTY_NOTICES.md) 和各组件的许可随仓库或用户态保留。镜像不包含模型权重、测试请求、SSH 配置或线上缓存。发行副本清理了编译器标识中的构建凭据，FlashMLA 代码段校验记录见 [compiler-metadata.json](runtime/ds41/compiler-metadata.json)。
