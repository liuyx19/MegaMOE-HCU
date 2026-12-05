# 接入 SGLang Prefill

`sglang_example.py` 展示如何从已经暂存到 EP 对称缓冲区的操作数调用融合核。对比测试中实际使用的工作区创建和字段绑定在 `../test/replay.py` 的 `worker` 与 `complete_measure`，其中包含八个 rank 的 peer 指针和 Uncached 通知区交换、形状、权重排布和逐位参考。

1. 初始化 worker 时绑定该 rank 的 DCU，在当前 stream 上创建一个 `FusionLauncher`。从现有 `megamoe` EP 缓冲和 IPC 组准备常驻工作区。`error`、`recv_stats`、`counts`、`offsets`、`routes`、`experts`、`inverse` 与各中间缓冲的大小见回放入口。原生代码使用 `prepare_moe` 返回的驻留上限启动合作网格。八卡 IPC 信号区在首次调用前清零并交换句柄。
2. 载入每层权重时调用 `pack_shared_weight` 处理两组共享专家权重，随层绑定 `sw1/sw2` 和尺度。路由专家使用原 SGLang 的 HIPC W4 权重与尺度，分别设置普通和副本槽位权重指针。
3. 在 Router 和 Top-K 之后生成物理 ID、量化激活、尺度及路由权重。如果该 worker 已有实际单槽分流表，可以调用 `input_prefix.produce_ep` 一次写完四类操作数。选择正确的分组表作为 `group` 并将 `out` 设为该层 BF16 输出。
4. 在同一 stream 提交 `launcher.launch(...)`，八卡使用相同的单调递增代际编号。完整 kernel 产生路由与共享结果相加后的输出。工作区与 IPC 映射须存活至最后一个消费事件。融合路径命中后由这个输出直接交给后续残差路径。保留服务原来的 fallback，并在部署前单独验证调度、显存、各 rank 命中与 TTFT。

```python
from api.sglang_example import FusionLauncher

# Worker 初始化，在 cuda device 和当前 stream 就绪后执行。
launcher = FusionLauncher('/path/to/kernel/mega.so', stream.cuda_stream)

# 每层调用。ep_buffer、workspace 和 epoch 由 SGLang 的 EP worker 管理。
launcher.launch(ep_buffer, workspace, ep_rank, epoch, tokens, stream.cuda_stream)
result = workspace['out']
```

`Args` 与 `kernel/mega.hip` 的结构体 ABI 一致。修改字段、权重布局或工作区之后，同步修改接入和回放绑定。服务接入示例需结合现有 SGLang worker 使用。离线 `test/replay.py` 可直接验证二进制和真实输入。
