# gfx936 MegaMoE 构建

`mega.hip`、`shared_expert.hpp`、`tiles.hpp` 和 `w4a8_intrinsics.h` 来自已留用的编译快照。在底座 SIF 的 DTK 环境中，从本目录执行与留用版相同的编译命令。

```bash
hipcc --offload-arch=gfx936 -O3 -std=c++17 -shared -fPIC -x hip mega.hip -o mega.so
```

运行入口是 `launch_moe_raw`，设备核是 `routed_moe_tasks_sharedconsumer05`。发布运行层里的 `mega.so` 是经原留用验证的二进制。它由冷启动计划引用并按 SHA-256 校验。修改源码时需要将新二进制连同计划、版本信息与文件清单一起更新，在新 tag 上完成验证。

