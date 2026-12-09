# 第三方组件

- [HYGON-AI/sglang-das](https://github.com/HYGON-AI/sglang-das) 与 [SGLang](https://github.com/sgl-project/sglang) 提供 SGLang HCU 适配、算子构建和 Router 源码，采用 Apache-2.0。
- [HYGON-AI/FlashMLA-das](https://github.com/HYGON-AI/FlashMLA-das) 提供 FlashMLA HCU 源码，并引用 HYTLASS。稀疏 Prefill 扩展的原始许可见 [kernels/flashmla/](kernels/flashmla/)。
- [HYGON-AI/deepgemm-das](https://github.com/HYGON-AI/deepgemm-das) 和 [HYGON-AI/lightop](https://github.com/HYGON-AI/lightop) 提供 GEMM 和 HCU 算子构建源。相关许可证见 [kernels/deepgemm/](kernels/deepgemm/) 和各子模块。
- [HYGON-AI/DeepEP-das](https://github.com/HYGON-AI/DeepEP-das) 与其 rocSHMEM 子模块提供专家通信源码。[HYGON-AI/mooncake-das](https://github.com/HYGON-AI/mooncake-das) 提供 KV 传输代码。各组件与其依赖沿用上游许可证。
- 设备通信、编译工具链及原生 HCU MegaMoE 扩展由 HCU 平台提供，适用供应方的发布条款。
