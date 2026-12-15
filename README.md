# SGLang HCU · X449F R5+D2

> **v1.0 源码候选**　可先拉取代码。完整容量测试及两个启动路径的最终验收仍在进行。依赖附件和镜像分片将在正式版发布后开放下载，当前只拉取仓库还不能直接部署。

[编译入口](deploy/build-from-source.py) · [算子清单](deploy/abi-gfx936.json) · [依赖清单](deploy/x449f.json)

~~~bash
git clone --depth 1 --branch release/x449f-r5-d2 https://github.com/liuyx19/sglang-HCU.git
cd sglang-HCU
~~~

本仓库在两台 Hygon gfx936 节点上部署 DeepSeek V4.1 Flash W4A8。Prefill 和 Decode 各使用 8 张 DCU，PD Router 提供模型名为 `ds41-pd` 的接口。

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


## 构建与部署

[构建脚本](deploy/build-kernels.py) 在两节点分别从源码编译了 41 个项目原生库。编译使用的 HCU 工具链、运行依赖和 4 个供应商 Python 扩展需要通过正式版附件获取。模型权重和宿主机驱动另备。请以正式发布标签对应的启动和下载说明为准。

## 查看实现

- [运行时入口](runtime/ds41/bin/entrypoint.py) 和 [激活流程](runtime/ds41/bin/activate.py) 负责初始配置、校验、预热和发布计划。
- [Prefill 参数](runtime/ds41/experiment/release/p/serve-p.sh) 与 [Decode 参数](runtime/ds41/experiment/release/d/serve-d.sh) 给出两端的完整启动逻辑。模型策略见 [selected.json](runtime/ds41/experiment/release/selected.json)。
- [SGLang 源码](python/sglang) 与 [P 端扩展](runtime/ds41/experiment/release/p/overlay-p) 和 [D 端扩展](runtime/ds41/experiment/release/d/overlay-d) 配合使用。
- [MegaMoE](kernels/megamoe)、[MegaGate](kernels/megagate)、[FlashMLA CP8](kernels/flashmla-cp8)、[FlashMLA Radix](kernels/flashmla-radix) 和 [DeepGEMM 相关实现](kernels/deepgemm) 可供开发。依赖的 HCU 原生组件随发行环境提供，部分组件只提供二进制。可选的 vendor 子模块用于代码参考，启动无需初始化子模块。
- [第三方说明](THIRD_PARTY_NOTICES.md) 和各组件的许可随仓库或用户态保留。镜像不包含模型权重、测试请求、SSH 配置或线上缓存。发行副本清理了编译器标识中的构建凭据，FlashMLA 代码段校验记录见 [compiler-metadata.json](runtime/ds41/compiler-metadata.json)。
