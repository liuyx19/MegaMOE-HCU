# MegaMoE gfx936 八卡完整融合

仓库保留一套 HIP C++ 完整融合实现 `full-build-c96025723567`（`routed-lds-xor-01`），用于后续独立优化。设备核在每个 rank 内用一次合作启动完成 EP 派发、W4A8 路由专家、W8A8 共享专家、跨卡回写与有序合并。该实现在路由专家的投影中使用 XOR 修改片上共享存储的寻址布局。Router、Top-K 和输入准备位于核外，输入准备仍计入完整 MoE 对照。

从归档历史按最新口径筛选通过正确性检查的候选，再对四个入围实现测试同一批真实输入。以 130K 和 260K 两个 L10 窗口的完整 MoE 中位数等权平均选版。胜出源码在筛选中平均 **8.604 ms**，与第二名相差 0.099 ms。这是有限样本的实测排名，首尾块样本可用于后续检验候选的覆盖范围。

## 与线上 MoE 对照

线上参照为 `ttft-a232ce99b6` 的 P3/F1 MoE 路径，在同一 D 节点的八卡隔离回放中复现。下表 B 用包内 Makefile 重新编译后实测。两档都通过八卡逐位检查。

| 真实窗口 | 线上路径 A，ms | 完整融合 B，ms | 配对 B−A，ms | B 的单个融合核，ms | A/A 波动，ms | B 胜出组数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 130K · 65536 · L10 | 7.787 | 8.510 | +0.733 | 8.241 | 0.059 | 0/5 |
| 260K · 131072 · L10 | 7.861 | 8.780 | +0.919 | 8.559 | 0.065 | 0/5 |

完整边界从真实 BF16 激活与 Top-K 就绪计到最终 MoE 输出可读，按八卡中最慢的 GPU event 汇总。每档一组预热与五组正式 A/A/B。配对差先按组计算，再取中位数。A/A 波动是每组两次 A 的绝对差中位数。单核列只度量 B 的设备核区间。此版本用于算子开发，服务 TTFT 需要在 SGLang 集成后另行测量。

同一重编二进制还通过了 130K 和 260K 的 L20 尾块逐位校验，实测回执在 `test/evidence/verify-tails/`。

## 文件

- `kernel/` 包含唯一一套融合核、依赖头文件和 Makefile。核心入口为 `routed_moe`、`prepare_moe` 与 `launch_moe`。
- `api/` 包含 SGLang EP 缓冲区接入示例、C ABI 与 Triton 输入准备示例。
- `test/` 包含八卡回放、汇总程序、资产索引及重新编译后的实测回执。
- `real-ep8-assets.tar` 单独交付，大小约 34.41 GB，包含两档输入各自的首块、中块、尾块、服务采集输出、对应层的权重及 P3/F1 参考文件。解压后是 `assets/`。测试可在一台八卡机器离线运行。

## 编译并运行

使用与留用版匹配的 Linux gfx936 DTK 容器，设备为同一互连域的 8 张 gfx936 DCU。实测环境使用 Torch 2.11.0、HIP 6.3.26113、SGLang 0.5.18 的 DTK 构建，以及镜像内的 `megamoe`、`lightop`、`deepgemm` 和 Triton。可以复用交付的 `sglang-ds41-gfx936-ttft-a232ce99b6.sif` 容器。编译和回放入口在容器内运行，设备与仓库目录需要可见和可写。实际版本记录在 `test/evidence/verify-release/*/run.json`。

先克隆源码，然后通过项目交付方获取 `real-ep8-assets.tar`（约 34.41 GB）。该归档包含真实输入、参考权重、预期输出与 P3/F1 对照组件。把归档放在仓库根目录。进入能看到仓库目录和全部 8 张 DCU 的 DTK 容器，再执行编译和回放命令。

```bash
git clone https://github.com/liuyx19/MegaMOE-HCU.git
cd MegaMOE-HCU
```

```bash
sha256sum -c SHA256SUMS
# 将 real-ep8-assets.tar 放到仓库根目录后校验。
sha256sum -c real-ep8-assets.tar.sha256
tar -xf real-ep8-assets.tar
make -C kernel

OMP_NUM_THREADS=1 python3 test/replay.py --assets assets \
  --case 130000:65536:10 --candidate release=kernel/mega.so \
  --groups 5 --verify-assets --out runs/130k

OMP_NUM_THREADS=1 python3 test/replay.py --assets assets \
  --case 260000:131072:10 --candidate release=kernel/mega.so \
  --groups 5 --verify-assets --out runs/260k
```

从各目录的 `summary.json` 读取原生与候选中位数、配对差、胜出组数及八卡实际加载身份。进一步修改 kernel 后再次执行 `make -C kernel`，并为每次回放指定新结果目录。六个可运行窗口及正确性检查见 `test/README.md`。服务侧调用示例见 `api/README.md`。

W4A8 的源码来源见 [W4A8_ORIGIN.md](W4A8_ORIGIN.md)。
