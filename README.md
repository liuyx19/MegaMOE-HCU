# MegaMoE gfx936 八卡完整融合

[S4b MegaMoE 八卡真实输入回放](s4b-ep8/README.md)包含线上留用的 HIP 核、18 组请求的 43 个真实快照索引，以及独立运行与耗时对照。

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

## 仓库结构

```text
MegaMOE-HCU/
├── kernel/
│   ├── mega.hip                  # HIP 编译入口。定义 Args、routed_moe 和宿主侧启动接口
│   ├── tiles.hpp                 # 路由专家的 W4A8 分块投影、SwiGLU、量化和 Down 直接回写
│   ├── shared_expert.hpp         # 共享专家的 W8A8 投影、激活和中间张量布局
│   ├── w4a8_intrinsics.h         # gfx936 加载、矩阵指令、等待和数值转换辅助代码
│   └── Makefile                  # 用 hipcc 编译 mega.hip 及其头文件，生成 mega.so
├── api/
│   ├── README.md                 # SGLang EP8 接入步骤及工作区要求
│   ├── sglang_example.py         # ctypes 参数绑定、共享权重排布和融合核启动示例
│   └── input_prefix.py           # 核外 Triton 输入准备，量化并直写 EP 缓冲
├── test/
│   ├── README.md                 # 六个真实窗口、正确性检查和计时口径
│   ├── replay.py                 # 八卡回放，对照 P3/F1，检查正确性并采集 GPU event
│   ├── summarize.py              # 汇总各 rank 耗时、配对差和正确性结果
│   ├── asset-archive.json        # 独立数据包的大小、SHA-256 和窗口列表
│   ├── asset-manifest.json       # 数据包内部文件的索引与 SHA-256
│   ├── selected-build.json       # 留用候选的源码、二进制哈希和筛选结果
│   ├── api-example-check.json    # 共享权重排布对照和 Args 二进制结构校验
│   └── evidence/
│       ├── verify-release/       # 两个 L10 主对照的运行参数、逐 rank 结果和汇总
│       └── verify-tails/         # 两个 L20 尾块的运行参数和正确性汇总
├── README.md                     # 仓库说明、实测对照和复现命令
├── SHA256SUMS                    # 发布文件的校验清单
├── real-ep8-assets.tar.sha256    # 独立真实数据包的校验值
├── W4A8_ORIGIN.md                # W4A8 代码来源和适配说明
├── LICENSES/                     # 第三方许可文本
├── .gitattributes                # 源文件换行与 Git 文本属性
└── .gitignore                    # 忽略本地数据、运行结果和编译产物
```

`real-ep8-assets.tar` 约 34.41 GB，由交付方单独提供。解压得到 `assets/`，包括两档输入的首块、中块、尾块，以及服务采集输出、对应层的权重和 P3/F1 参考组件。`kernel/mega.so` 由本地编译生成，回放结果写到 `--out` 指定的目录。

## 一次 MoE 调用启动几个 GPU kernel

**融合主体在每个 rank 上只启动一次 `routed_moe<3>`。** EP8 一次调用中，8 个 rank 在各自的卡上各提交一次融合主体，共 8 次 GPU dispatch。每次 dispatch 包含多个协作线程块。

- **编译时**，`Makefile` 只把 `mega.hip` 作为编译入口。`mega.hip` 通过 `#include` 引入专家实现，`tiles.hpp` 再引入 `w4a8_intrinsics.h`。这些文件一起编译进 `mega.so`。
- **启动时**，宿主侧 `prepare_moe()` 查询协作启动能力和资源上限，`launch_moe()` 通过一次 `hipLaunchCooperativeKernel` 提交 `routed_moe<3>`。`gate_tile()`、`down_tile()`、`shared_projection()`、`combine()` 等设备函数在同一个 GPU 网格内执行。即便设备函数没有被内联，调用它也不会新增一次 kernel launch。
- **核内执行时**，主体按已准备的 Top-K ID 组批，从 peer 缓冲读取激活，执行 W4A8 路由专家的 Gate/Up、SwiGLU 和 Down，直接把 Down 结果写回来源 rank。各卡发出自己的回写通知后即可执行 W8A8 共享专家，再等待其他 rank 的回写通知，最后有序加权合并并输出 BF16。`grid.sync()` 同步本卡的协作线程块，跨卡通过 peer 内存和通知信号协调。
- **核外**，Router 和 Top-K 已经完成。真实数据回放的候选 B 每 rank 先启动一次 Triton `_produce_ep`，完成量化、物理 ID 映射并写入 EP 缓冲，随后启动一次融合主体。性能表中的「完整融合 B」计入这两段，「B 的单个融合核」只计入 `routed_moe<3>`。
- **初始化时**，`initialize_exact_bf16_silu()` 另外启动 `populate_silu_bf16` 生成查表数据。它在 worker 初始化阶段执行，位于逐次 MoE 调用和上述计时窗口之外。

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
