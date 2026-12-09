# gfx936 MegaMoE

从仓库根目录执行 `bash docker/build-sif.sh /path/to/output.sif`，构建会用 DTK HIP 编译本目录的 `mega.hip` 并写入镜像。

独立生成共享库时可在 DTK 26.04.x 环境执行：

```bash
hipcc --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC -x hip mega.hip -o mega.so
```

共享库导出 `launch_moe_raw`。SIF 构建脚本将新产物写入运行计划的目标路径，并更新其指纹。
