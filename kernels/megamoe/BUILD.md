# X449E · gfx936 MegaMoE

本目录保存在线融合专家的 HIP 源文件。运行时直接使用经过指纹校验的共享库。可以在独立 DTK 26.04.x 开发环境检查或重编译。

~~~bash
cd kernels/megamoe
hipcc --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC -x hip mega.hip -o mega.so
~~~

重新编译所得文件与发行二进制可能不同。生产启动时加载的库及指纹见 [selected.json](../../runtime/ds41/experiment/release/selected.json)。修改二进制需要单独验证和更新计划。
