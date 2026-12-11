# MegaMoE gfx936 八卡回放

本分支提供 线上留用的 MegaMoE 融合核，以及基于真实 EP8 输入的独立回放。入口为 `launch_moe_direct41_epoch`，设备核为 `routed_moe_tasks_sharedconsumer05`。回放从已准备的量化激活、物理专家 ID、路由权重和共享专家输入开始，包含专家计算、卡间通信、回写与 BF16 合并。上游 MegaGate 和 FFN 准备位于这个计时边界之外。

## 文件结构

| 路径 | 内容 |
|---|---|
| `s4b-ep8/kernel/` | HIP 融合核、配套头文件、`build.sh`、生产构建与重编译哈希 |
| `s4b-ep8/run_suite.py`、`replay.py`、`replay_layout.py` | 用例编排、八 rank 进程与 IPC、工作区重建 |
| `s4b-ep8/run_container.sh` | 从 SIF 文件启动独立回放 |
| `s4b-ep8/case-index.json`、`fixtures.json` | 43 个真实快照的文件与校验索引、18 组固定 ID 请求定义 |
| `s4b-ep8/capture*.py`、`standard_ttft.py` | 服务侧采集和标准请求工具 |
| `s4b-ep8/compare.py`、`comparison.json`、`验证报告.md` | 线上与回放对照工具、逐调用数据和汇总 |
| `s4b-ep8/replay-baseline.json`、`replay-sif-smoke.json` | 全量回放结果和直接从 SIF 启动的三次快照验证 |
| `kernel/`、`api/`、`test/` | 仓库历史版本及其配套 ABI、示例和证据 |
| `SHA256SUMS`、`W4A8_ORIGIN.md`、`LICENSES/` | 文件校验、源码来源和许可 |

## SCNet 数据

真实权重、激活、期望输出和线上采集记录位于以下共享目录，需要 SCNet 读取权限。

```bash
DATASET_DIR='/public/home/liuyx19/scnet-ds41-oneevolve3-redeploy-20261125/fused-moe-dcu-20261209/general-prefill-v1/flashmla-general-20261211/.dcu/s4b-megamoe-replay-v2'
IMAGE='/public/home/liuyx19/ds41/runtime/sglang_dsv41_20261112pd.sif'
```
实际执行不需要sglang镜像，dataset文件夹通过scnet快传获取

```
rayfile-c -a zzefile.scnet.cn -P 65012 -u liuyx19 -w 5306a83256bGl1eXgxOQ==_f626fbdaddff9c9a -no-meta -symbolic-links follow -retry 10 -retrytimeout 30 -o download -s '/scnet-ds41-oneevolve3-redeploy-20261125/fused-moe-dcu-20261209/general-prefill-v1/flashmla-general-20261211/.dcu/s4b-megamoe-replay-v2' -d <请输入下载目标全路径并替换尖括号及本内容> 
```

`$DATASET_DIR/cases/` 包含各快照和按层分开的八卡权重，`$DATASET_DIR/timings/` 保存线上事件，`$DATASET_DIR/case-index.json` 是远端索引。GitHub 提供索引和报告，实际回放读取 SCNet 数据。

## 拉取与测试

申请同一互连域、支持 peer access 的 8 张 gfx936 DCU。使用兼容的海光 DTK 环境，Python 需要 `torch`、`numpy` 和镜像内的 `megamoe` IPC 扩展。准备足够显存容纳每 rank 权重和工作区。独立回放无需启动 SGLang。

```bash
git clone --branch dev/Megamoe-8rank --single-branch https://github.com/liuyx19/MegaMOE-HCU.git
cd MegaMOE-HCU
sha256sum -c SHA256SUMS
```

进入能看到检出目录、上述 SCNet 路径和全部 8 张卡的 DTK 容器，设置 `DATASET_DIR`，然后从仓库根目录执行。

```bash
cd s4b-ep8
bash kernel/build.sh kernel/mega.so
python3 run_suite.py --dataset "$DATASET_DIR/cases" --index case-index.json   --library kernel/mega.so --output replay-baseline --groups single-4k single-32k
```

移除 `--groups` 并换一个输出目录即可测试全量。每个快照默认 8 次预热、16 次正式测量。核对输入文件 SHA-256、BF16 输出逐字节、专家计数、生产基线 CTA 数和设备错误位。选用新核时用 `--library` 指向新产物，结果单独写入新目录。SIF 直接运行方式见 [回放说明](s4b-ep8/README.md)。

```bash
python3 compare.py "$DATASET_DIR" replay-baseline/summary.json replay-comparison.json
```

## 覆盖矩阵与实测

18 组固定 ID 请求抽取了 43 个八卡快照。长请求选首块、中间块和尾块，4k 与 32k 额外抽查第 1、10、19 层。不整齐尾块包含某些 rank 收到零专家行的情况。等长双请求和 ragged 有真实同批调用，两组长短混合按服务实际拆批保留。

线上区间使用生产 owner stream 上的 GPU event，线上和回放均对每次调用取八卡本地耗时最大值，再取中位数。TTFT 独立测量。全量回放 43 个快照均通过，直接从 SIF 启动的 3 个 4k 快照也通过。独立重编译库与 S4b 生产库 SHA-256 一致。

| 最大 rank 行数 | 快照数 | 回放／服务差值中位数 | 差值范围 |
|---|---:|---:|---:|
| 1 至 64 行 | 3 | -84.2% | -85.4% 至 -82.2% |
| 65 至 2048 行 | 10 | -59.6% | -65.8% 至 +4.2% |
| 2049 至 4096 行 | 30 | +0.2% | -22.4% 至 +1.8% |

2049 至 4096 行的 30 个快照中有 29 个落在 ±2%。例外是 `ragged-3` 中实际合批的 8193+16385 调用，线上 7.386 ms、回放 5.732 ms。小形状与混合批次的在线同步和调度时间不可用单调乘数换算。

| 请求组 | 代表快照 | 在线直接融合核调用数 | 在线调用区间累计 ms | 请求 TTFT 中位数 ms |
|---|---:|---:|---:|---:|
| single-4k | 3 | 21 | 114.060 | 398.509 |
| single-32k | 3 | 21 | 165.195 | 475.103 |
| regression-130000 | 3 | 81 | 598.478 | 1640.807 |
| regression-260000 | 3 | 161 | 1181.426 | 3323.671 |
| single-8k | 1 | 21 | 98.845 | 417.850 |
| single-16k | 1 | 21 | 96.073 | 420.691 |
| single-64k | 2 | 41 | 312.369 | 853.553 |
| single-128k | 3 | 81 | 603.660 | 1649.077 |
| single-256k | 3 | 161 | 1190.267 | 3355.957 |
| single-512k | 3 | 321 | 2386.844 | 7302.197 |
| odd-4099 | 1 | 21 | 121.046 | 400.545 |
| odd-32769 | 2 | 42 | 258.695 | 822.910 |
| odd-65539 | 3 | 62 | 397.577 | 1174.650 |
| odd-262147 | 3 | 182 | 1275.433 | 3694.949 |
| equal-2x4k | 1 | 21 | 117.700 | 445.754, 420.321 |
| ragged-3 | 2 | 42 | 277.288 | 776.849, 797.524, 800.904 |
| mixed-4k-64k | 3 | 62 | 436.571 | 968.666, 1158.134 |
| mixed-4k-512k | 3 | 342 | 2511.777 | 463.333, 7210.958 |

批次组的 TTFT 按成员分别列出。在线调用区间累计指每次调用八个 rank 的最大本地 elapsed 再求和，未对齐设备绝对时钟，不能作为精确关键路径占比。短组合中同一 wave 的成员可能被服务拆到不同批次。

| 快照 | rank0 行数 | 在线最慢 rank ms | 在线最快 rank ms | 独立回放 ms | 相对差值 |
|---|---:|---:|---:|---:|---:|
| single-4k/call-0000-L10 | 512 | 4.853 | 1.663 | 1.990 | -59.0% |
| single-4k/call-0000-L01 | 512 | 4.760 | 1.775 | 2.080 | -56.3% |
| single-4k/call-0000-L19 | 512 | 5.036 | 1.500 | 1.780 | -64.7% |
| single-32k/call-0000-L10 | 4096 | 7.588 | 6.880 | 7.661 | +1.0% |
| single-32k/call-0000-L01 | 4096 | 7.388 | 6.969 | 7.394 | +0.1% |
| single-32k/call-0000-L19 | 4096 | 7.531 | 7.030 | 7.567 | +0.5% |
| regression-130000/call-0000-L10 | 4096 | 7.393 | 6.761 | 7.362 | -0.4% |
| regression-130000/call-0001-L10 | 4096 | 7.268 | 6.860 | 7.245 | -0.3% |
| regression-130000/call-0003-L10 | 3962 | 7.033 | 6.650 | 7.012 | -0.3% |
| regression-260000/call-0000-L10 | 4096 | 7.459 | 6.781 | 7.468 | +0.1% |
| regression-260000/call-0003-L10 | 4096 | 7.221 | 6.835 | 7.174 | -0.6% |
| regression-260000/call-0007-L10 | 3828 | 7.078 | 6.631 | 7.147 | +1.0% |
| single-8k/call-0000-L10 | 1024 | 3.824 | 2.369 | 2.504 | -34.5% |
| single-16k/call-0000-L10 | 2048 | 4.039 | 3.899 | 4.210 | +4.2% |
| single-64k/call-0000-L10 | 4096 | 8.074 | 7.346 | 8.141 | +0.8% |
| single-64k/call-0001-L10 | 4096 | 7.589 | 6.868 | 7.577 | -0.2% |
| single-128k/call-0000-L10 | 4096 | 7.593 | 6.861 | 7.552 | -0.5% |
| single-128k/call-0001-L10 | 4096 | 7.048 | 6.401 | 7.096 | +0.7% |
| single-128k/call-0003-L10 | 4096 | 7.222 | 6.840 | 7.238 | +0.2% |
| single-256k/call-0000-L10 | 4096 | 7.577 | 6.861 | 7.561 | -0.2% |
| single-256k/call-0003-L10 | 4096 | 7.163 | 6.831 | 7.176 | +0.2% |
| single-256k/call-0007-L10 | 4096 | 7.523 | 7.370 | 7.489 | -0.5% |
| single-512k/call-0000-L10 | 4096 | 7.269 | 6.609 | 7.389 | +1.7% |
| single-512k/call-0007-L10 | 4096 | 7.481 | 7.329 | 7.556 | +1.0% |
| single-512k/call-0015-L10 | 4096 | 8.072 | 7.725 | 8.115 | +0.5% |
| odd-4099/call-0000-L10 | 513 | 5.162 | 1.691 | 2.020 | -60.9% |
| odd-32769/call-0000-L10 | 4096 | 7.798 | 7.115 | 7.939 | +1.8% |
| odd-32769/call-0001-L10 | 8 | 5.005 | 0.521 | 0.732 | -85.4% |
| odd-65539/call-0000-L10 | 4096 | 7.466 | 6.828 | 7.515 | +0.7% |
| odd-65539/call-0001-L10 | 4096 | 7.114 | 6.572 | 7.129 | +0.2% |
| odd-65539/call-0002-L10 | 8 | 4.745 | 0.751 | 0.750 | -84.2% |
| odd-262147/call-0000-L10 | 4096 | 7.615 | 7.307 | 7.610 | -0.1% |
| odd-262147/call-0004-L10 | 4096 | 7.261 | 6.971 | 7.259 | -0.0% |
| odd-262147/call-0008-L10 | 8 | 4.138 | 0.524 | 0.738 | -82.2% |
| equal-2x4k/call-0000-L10 | 1024 | 4.929 | 2.433 | 2.724 | -44.7% |
| ragged-3/call-0000-L10 | 513 | 5.027 | 1.697 | 1.996 | -60.3% |
| ragged-3/call-0001-L10 | 3073 | 7.386 | 5.599 | 5.732 | -22.4% |
| mixed-4k-64k/call-0000-L10 | 512 | 5.746 | 1.750 | 1.968 | -65.8% |
| mixed-4k-64k/call-0001-L10 | 4096 | 7.967 | 7.343 | 8.092 | +1.6% |
| mixed-4k-64k/call-0002-L10 | 4096 | 7.692 | 6.986 | 7.555 | -1.8% |
| mixed-4k-512k/call-0000-L10 | 512 | 5.536 | 1.726 | 1.959 | -64.6% |
| mixed-4k-512k/call-0008-L10 | 4096 | 7.388 | 7.067 | 7.481 | +1.3% |
| mixed-4k-512k/call-0016-L10 | 4096 | 8.040 | 7.705 | 8.135 | +1.2% |

长请求的大块可用于筛选 kernel 候选。短输入和极小尾块的在线耗时还受到达节奏和流依赖影响，回放收益需要通过 S4b 端到端测试确认。
