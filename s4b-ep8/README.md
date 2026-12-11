# S4b MegaMoE EP8 真实输入回放

基线是 S4b 当前 P 服务的 gfx936 MegaMoE，原始入口 `launch_moe_direct41_epoch`，设备核 `routed_moe_tasks_sharedconsumer05`。`kernel/` 包含生产源码和其头文件。输入来自标准固定 ID 测试的真实推理请求。仓库内保存源码、回放工具和用例索引，较大的量化权重与激活文件保存在 SCNet 共享盘。

## 回放范围

融合核从对称缓冲中的 INT8 激活、行 scale、物理专家 ID、路由权重和共享专家打包输入开始，执行八卡路由收集、专家计算、共享专家、跨卡回写及合并，生成 BF16 输出。上游 mHC/FFN 准备和 MegaGate 在真实请求中产生这些输入。独立模式根据记录重建指针、IPC、TaskState 和 epoch，由回放程序发布生产者就绪信号。

标准测试中的 18 组覆盖 4k 至 512k、130k/260k、非整齐长度、等长合批、长短混合。每组保留代表性真实调用，长请求选首块、中间块和尾块，4k 与 32k 额外覆盖不同层。采集以实际调度形成的批次和每 rank 行数为准。

## 运行

在与生产兼容的 gfx936 DTK 镜像中运行。需要可实际互访的八张卡、容器内的 `torch`、`numpy`、`megamoe` 和可访问的数据目录。`megamoe` 是本地 IPC/对称缓冲分配库，回放不导入 SGLang 或启动 HTTP 服务。在 `s4b-ep8/` 下运行以下命令。`DATASET_DIR` 指向真实数据目录，其中包含 `cases/` 和 `timings/`。基线库由源码重建，实测 SHA-256 与服务中的库一致。

```bash
bash kernel/build.sh kernel/mega.so
python3 run_suite.py \
  --dataset "$DATASET_DIR/cases" --index case-index.json \
  --library kernel/mega.so --output replay-baseline
```

可先加 `--groups single-4k single-32k regression-130000`。独立计时默认每个调用 8 次预热、16 次测量，报告每个 rank 的分布和每次取八卡最大值后的中位数。校验包括捕获文件 SHA256、与 S4b 期望 BF16 输出逐字节一致、专家分配计数、设备错误位及基线 CTA 数。分配超出显存时使用记录中活跃工作区，保留所用区间的别名及容量分支条件。

已有 GPU 分配时，也可从宿主机直接使用镜像文件，无需运行中的 Apptainer instance。

```bash
module load apps/apptainer/1.3.4
bash run_container.sh "$IMAGE" "$SHARED_ROOT" "$REPO_RELATIVE_PATH" replay-baseline \
  --groups single-4k single-32k
```

`IMAGE` 是 DTK 镜像文件，`SHARED_ROOT` 是可挂载的共享实验目录，`REPO_RELATIVE_PATH` 是仓库相对该目录的路径。去掉 `--groups` 即覆盖完整集合。

已验证的真实数据和镜像绝对路径见 [仓库首页的 SCNet 数据](../README.md#scnet-数据)。自行部署时可参考 [配置示例](dataset-location.example.json)。独立启动入口会按需挂载宿主海光驱动目录，并在镜像内设置 DTK 动态库搜索路径。若驱动装在其他位置，设置 `HYHAL_ROOT` 指向安装目录。

如需中途结束回放，在输出目录创建空文件 `stop-after-current`。程序会等当前快照的八卡通信资源全部释放，在下一个快照前退出。移除该文件后用相同的输出目录运行，已完成快照会被跳过。

编译自定义核时保留导出的 ABI 和协议，并使用新的输出目录。

```bash
bash kernel/build.sh kernel/mega-candidate.so
python3 run_suite.py \
  --dataset "$DATASET_DIR/cases" --index case-index.json \
  --library kernel/mega-candidate.so --output replay-candidate
python3 compare.py "$DATASET_DIR" replay-candidate/summary.json candidate-comparison.json
```

本仓库的默认门槛是输出逐字节一致。改变数学顺序的候选若需容差，应另立验证口径并同时检查模型行为。

## 与服务耗时的关系

在线计时是原融合核入口两侧、同一 owner stream 的 GPU event 区间。落盘请求独立执行。对照脚本逐卡匹配真实 batch 的 context、prefix、行数、缓冲容量、实际 CTA 数和 ABI 模式，再比较逐调用八卡最大 elapsed time。在线计时与落盘来自同一固定 ID 配方的不同请求，路由数据从落盘请求采得。计时对照因此约束同调度形状，路由逐位对照由独立回放结果与落盘输出完成。

回放中的 rank 从屏障后启动，缺少线上调度的到达顺序、相邻模块缓存状态及 PD 交接。单层通信协议和每 rank 工作量真实可测，回放下降比例用于筛选候选。服务全程的核耗时预算由在线 21 层和各 chunk 的实测累计提供，最终 TTFT 收益由同一 S4b 环境的端到端交错对照确认。

## 数据与采集

GitHub 分支包含用例索引、校验摘要和计时证据。真实量化权重、激活和期望输出按 SCNet 数据目录交付。若要使用 `run_container.sh` 的默认布局，可在可挂载的仓库目录准备 `cases/`，或传入 `--dataset` 指定容器内的其他数据路径。

`capture_driver.py` 和 `capture.py` 用于已有 S4b 受管服务的采集。采集需要有效的 S4b release 清单、控制目录、标准固定 ID fixtures、首 token 参考结果以及已授权的路由服务。执行者负责独占该服务的采集时段。单独回放仅读取数据目录，通过本地进程间通信运行。

见 [验证报告](验证报告.md)、[逐调用线上对照](comparison.json) 和 [独立镜像复验](replay-sif-smoke.json)。W4A8 适配代码沿用仓库的 [来源说明](../W4A8_ORIGIN.md) 和 [MIT 许可文本](../LICENSES/DeepGEMM-das-MIT.txt)。
