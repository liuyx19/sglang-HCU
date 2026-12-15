# SGLang HCU · X449F R5+D2 · v1.0

本仓库在两台 Hygon gfx936 节点上部署 DeepSeek V4.1 Flash W4A8。Prefill 和 Decode 各使用 8 张 DCU，PD Router 提供模型名为 `ds41-pd` 的接口。
[依赖下载](https://github.com/liuyx19/sglang-HCU/releases/tag/sglang-gfx936-publish-v1.0) · [依赖清单](deploy/x449f.json) · [SHA-256](deploy/SHA256SUMS) · [运行配置](release.json)

**本版由用户在 Linux 上从源码构建镜像。** 仓库提供服务源码、项目算子源码及构建和启动脚本。Release 提供编译与运行依赖。模型权重、宿主机驱动及调度环境由部署方准备。

| 模块 | 发行版配置 |
| --- | --- |
| Prefill | TP8、CP8、EP8。静态显存比例 0.85，交错式上下文并行 |
| Decode | TP8、DP8、EP8。静态显存比例 0.86，DSPARK 草稿块 5，草稿 token 参数 6 |
| 调度 | 上下文上限 1,048,576。单一请求独占且没有在途传输等竞争时，可用到 32,768 的分块预算。混合、繁忙或缓存等条件不允许时使用受保护预算，整块上限 24,576 |
| 注意力 R5 | 保留 KV32 Radix 与 DG-THREE，引入 [CP8 注意力与 WoA 交接](kernels/flashmla-cp8)。在支持的布局和精度下直接输出 WoA 所需的 INT8 数据与缩放因子，其他路径保留兼容实现 |
| Decode D2 | 符合条件的贪心解码在请求内部使用已提交 token 的历史做后缀匹配，目标模型仍逐步验证草稿。其他采样模式保持原解码路径 |
| 专家与服务 | 保留 MegaGate、对称缓冲、完整融合 MegaMoE、Mooncake SHCA、Chat 并行与增量分词 |

## 运行条件

准备同一高速互联域内的两台 x86_64 Linux 计算节点，每台拥有八张 gfx936、可用的 HCU 驱动和 hyhal、SHCA 网卡、足够的主存和共享内存。示例使用 Apptainer 1.3.4、Bash 和 Python 3.10 或更高版本。确认两台机器的服务端口、引导端口与路由端口互通。服务默认监听集群网络，请在可信网络中部署，并由使用方配置访问控制。

模型权重由用户提供，使用 `DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head`。启动时校验 `config.json` 与 `tokenizer_config.json`，文件指纹在 [release.json](release.json)。请只挂载可信权重，启动参数允许模型自定义代码。运行目录需单独可写，两端不要共用同一个角色目录。不要将运行目录指向仓库、权重或家目录。

## 获取仓库

~~~bash
git clone --branch sglang-gfx936-publish-v1.0 --depth 1 https://github.com/liuyx19/sglang-HCU.git sglang-HCU
cd sglang-HCU
cp deploy/deploy.env.example deploy/deploy.env
~~~

使用 Linux 文件系统，保留仓库中的文件权限与换行符。计算节点无法访问 GitHub 时，先在联网机器下载相应附件，把完整缓存目录复制到共享盘。若 Python 无法读取系统证书，请通过 `SSL_CERT_FILE` 指向本机的可信 CA 证书包。

## 准备构建环境

在 x86_64 Linux 上准备 Python 3.10 或更高版本、GNU tar、zstd、squashfs-tools 和 Apptainer。构建流程使用普通用户权限。建议在本地盘或支持 Linux 权限、符号链接和可执行文件的共享盘上预留 80 GiB 以上可用空间。构建目录须为新的绝对路径，避免使用逗号和冒号。

Release 包含 54 个依赖文件。构建脚本会按清单校验每个文件的 SHA-256 和长度。

| 类别 | 内容与用途 |
| --- | --- |
| `X449F-userspace.tar.zst.part001` 到 `part052` | 分卷压缩的 Linux 用户态、DTK、PyTorch 和 HCU 依赖。解压后检查没有预装 SGLang 和项目运行目录。分卷不含本项目的服务镜像 |
| `X449F-hytlass-headers.tar.gz` | 原生算子需要的 HYTLASS 头文件与第三方许可 |
| `X449F-python310-hcu.tar.gz` | 四个 Python 3.10 原生扩展，按清单装入 Python 包 |

从仓库构建服务时不需要原始基础镜像。上述编译器和第三方运行库沿用厂商二进制。41 个项目原生库由 [编译脚本](deploy/build-kernels.py) 在隔离环境中重新编译，覆盖完整 MegaMoE 和 FlashMLA 等实现。编译产物按 [ABI 清单](deploy/abi-gfx936.json) 和本次构建的哈希校验，部分编译器生成的元数据可能不同。发布脚本会更新本地依赖哈希并记录实际构建结果。

## 从源码生成自己的 SIF

在仓库根目录执行以下命令。构建机可访问 GitHub 时直接运行。

~~~bash
export CACHE="$PWD/artifacts"
export WORK="$HOME/sglang-build/X449F"
python3 -B deploy/build-image.py --cache "$CACHE" --work "$WORK" --jobs 4
(cd "$WORK" && sha256sum -c sglang_0.5.18_X449F_pd.sif.sha256)
~~~

计算节点没有外网时，可先在联网机器上下载依赖。将整个仓库及 `artifacts` 缓存目录带到构建机，再执行离线命令。两种方式选其一。

~~~bash
# 联网机器
python3 -B deploy/fetch.py --cache "$PWD/artifacts"

# 离线构建机，重新进入仓库根目录
export CACHE="$PWD/artifacts"
export WORK="$HOME/sglang-build/X449F"
python3 -B deploy/fetch.py --offline --cache "$CACHE"
python3 -B deploy/build-image.py --offline --cache "$CACHE" --work "$WORK" --jobs 4
(cd "$WORK" && sha256sum -c sglang_0.5.18_X449F_pd.sif.sha256)
~~~

[镜像构建入口](deploy/build-image.py) 调用 [源码构建器](deploy/build-from-source.py)，合并本地编译产物，检查运行时和 Python 导入，最后封装并验证 SIF。产物如下。

- `$WORK/sglang_0.5.18_X449F_pd.sif` 是本次构建的运行镜像，旁边的 `.sha256` 对应本次生成的文件。
- `$WORK/receipt.json` 记录项目原生库清单、ABI 检查和构建哈希。
- 如果源码编译及目录验证均成功，只有打包步骤中断，可先排查磁盘空间及工具链，再用 `python3 -B deploy/build-image.py --pack-built --work "$WORK" --jobs 4` 复用该构建目录。

将 SIF 放在两台机器都能读取的同一绝对路径，并把这个路径写入配置文件的 `IMAGE`。模型权重不打包进镜像。建议从新的运行目录启动，避免复用其他版本生成的缓存和进程状态。

## 配置 P、D 与 Router

编辑 `deploy/deploy.env`。使用绝对路径，填入实际的集群地址和网卡。主机名用于 Slurm 分配，IP 用于服务间通信。相关变量完整列表见 [deploy.env.example](deploy/deploy.env.example)。

| 变量 | 填写内容 |
| --- | --- |
| `IMAGE` | 本地构建并通过校验的 SIF 绝对路径 |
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

`DRY_RUN=1` 可在独立的空运行目录中预览命令。首次启动须等 P、D 加载完权重和路由健康检查通过。P 端随后自动用合成数据预热和激活融合专家、FlashMLA，核验各八个 rank 的回执，清空两端缓存。**看到 P 端日志中的 `X449F_READY` 和本次启动生成的 `$RUNTIME_BASE/p/ready.json` 后再接收业务流量。** 失败时查看同目录 `failed.json` 及 P、D、Router 日志。先确认模型指纹、端口和 SHCA 设备，避免将预热中的服务当作可用实例。

## 验证与源码位置

~~~bash
curl -fsS "http://$P_IP:$ROUTER_PORT/workers"
python3 benchmark/smoke_test.py --url "http://$P_IP:$ROUTER_PORT"
~~~

- [运行时入口](runtime/ds41/bin/entrypoint.py) 和 [激活流程](runtime/ds41/bin/activate.py) 负责初始配置、校验、预热和发布计划。
- [Prefill 参数](runtime/ds41/experiment/release/p/serve-p.sh) 与 [Decode 参数](runtime/ds41/experiment/release/d/serve-d.sh) 给出两端的完整启动逻辑。模型策略见 [selected.json](runtime/ds41/experiment/release/selected.json)。
- [SGLang 源码](python/sglang) 与 [P 端扩展](runtime/ds41/experiment/release/p/overlay-p) 和 [D 端扩展](runtime/ds41/experiment/release/d/overlay-d) 配合使用。
- [MegaMoE](kernels/megamoe)、[MegaGate](kernels/megagate)、[FlashMLA CP8](kernels/flashmla-cp8)、[FlashMLA Radix](kernels/flashmla-radix) 和 [DeepGEMM 相关实现](kernels/deepgemm) 可供开发。依赖的 HCU 原生组件随发行环境提供，部分组件只提供二进制。可选的 vendor 子模块用于代码参考，启动无需初始化子模块。
- X449F 沿用 X449E 的 [MegaMoE HIP 源码](kernels/megamoe/mega.hip)。[算子编译说明](kernels/megamoe/BUILD.md) 中的 X449E 标识指这份实现的来源。部署 v1.0 时请使用上方的整套构建命令，脚本会编译融合算子并登记本次生成的库和校验值。
- [第三方说明](THIRD_PARTY_NOTICES.md) 和各组件的许可随仓库或运行依赖保留。镜像不包含模型权重、测试请求、SSH 配置或线上缓存。发行副本清理了编译器标识中的构建凭据，FlashMLA 代码段校验记录见 [compiler-metadata.json](runtime/ds41/compiler-metadata.json)。
