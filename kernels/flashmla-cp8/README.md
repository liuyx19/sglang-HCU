# FlashMLA CP8 输出交接

这里保留 gfx936 上 FlashMLA 稀疏 Prefill 和输出打包使用的 C 接口、HIP 源文件、头文件及第三方声明。程序启动时使用发行包内已编译的动态库。仅在重新编译这三个扩展时需要以下步骤。

## 数据路径

在上下文并行度为 8 的 Prefill 前向中，SWA 的局部窗口和 CSA 的压缩历史走不同的索引路径。满足输入布局、量化格式、设备和执行流要求时，注意力输出在写出阶段直接生成 WoA 所需的 INT8 数据和缩放因子。调用方把该结果交给本次前向的 WoA 消费一次。没有满足条件的前向继续走已有 FlashMLA 和投影实现。

| 动态库 | 作用 |
| --- | --- |
| libcp8_pack.so | 稀疏注意力输出打包 |
| libcp8_csa.so | 压缩历史注意力与输出打包，可记录稀疏访问顺序 |
| libcp8_replay.so | 按记录的顺序重放，用于核对打包前后的结果 |

集成逻辑位于 [Prefill 运行目录](../../runtime/ds41/experiment/release/p/overlay-p/)。其中 cp8_attention.py 负责调用条件和交接，cp8_fusion.py 负责分组输出投影与下一次投影的量化。cp8_query.py 和 cp8_score.py 分别负责查询投影和 Indexer 历史打分的分流。CP8、量化格式和单卡矩阵维度是这个构建的接口约束。请勿将此目录直接作为其他网络或并行拓扑的通用算子包。

## 重新编译

构建主机需提供适配 gfx936 的 Hygon DTK、aicc、bash、nm 和 Git。HYTLASS 使用 [固定提交](https://github.com/HYGON-AI/hytlass/tree/4fad709bb75d1854daca5c3343886b4e2cc2da74)。以下命令在本目录执行，编译输出默认放入 build 子目录。

~~~bash
git clone https://github.com/HYGON-AI/hytlass.git third_party/hytlass
git -C third_party/hytlass checkout --detach 4fad709bb75d1854daca5c3343886b4e2cc2da74
export HYTLASS_ROOT="$PWD/third_party/hytlass"
export AICC=/opt/dtk/bin/aicc
CP8_PACK_OUT=1 bash build.sh
CP8_ORDER=save bash build.sh
CP8_ORDER=replay bash build.sh
~~~

编译产物默认不覆盖已验证的发布文件。使用编译结果做开发时，应在隔离环境中重新核对投影输入、缩放、归一化统计和访问顺序，重新生成校验清单后再部署。构建时应核查 [第三方说明](THIRD_PARTY_NOTICES.md) 与 [许可证](LICENSE)。
