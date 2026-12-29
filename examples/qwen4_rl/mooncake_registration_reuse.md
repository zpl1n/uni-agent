# Qwen4 在 PD 切换时复用 Mooncake 内存注册

SGLang 已提供默认关闭的实验开关，在同一权重版本、同一设备的 Qwen4 TP2 实例上交接整批本地注册。角色队列、线程、索引分配器和对端连接仍会重建。只有各 rank 都确认传输已排空且底层分配有效才允许交接。以下性能数据来自未启用复用的基线。

## 独立服务对照

使用锁定的 SGLang 版本，在相同环境分别运行两条命令。八张卡需要全部健康且空闲。两组均运行三个 TP2 实例，只有变更角色的实例会收到 `SGLANG_PD_MOONCAKE_REUSE=1`。参考服务和固定 P、D 实例保持原配置。

```bash
python3 examples/qwen4_rl/container/a5.py pd-rebalance --workspace "$WORKSPACE" --model "$MODEL" --profile-switch --run
python3 examples/qwen4_rl/container/a5.py pd-rebalance --workspace "$WORKSPACE" --model "$MODEL" --profile-switch --reuse-mooncake --run
```

在各自结果目录的 `pd/qwen4-pd-*/switch-profile.json` 检查两方向耗时。复用组还需核对 `reuse`。三次往返应得到 12 份 rank 提交，`hits=12`，`fallbacks=0`，`batch_register_calls=0`，`batch_deregister_calls=0`，`issues` 为空。调用次数只统计角色切换，初始注册和最终退出不计。复用区域数与字节数按所有提交累加，不能用作单卡常驻容量。仅检查零调用无法证明复用，报告还要求明确命中、真实非零字节和同一个传输引擎。回退会保留报告并拒绝本轮性能验收。

两次运行都应完成 28 组配对请求、通过路由和 logprob 检查，且退出码为零。先对照函数时间和切换总耗时，再单独评估 RL。训练验证请使用 [同轮训练入口](README.md#同轮训练中复用-mooncake-注册并验证重分片) 的 `--profile-switch --reuse-mooncake`。仅切换角色的实例可以复用同一轮内的注册，Train 前后仍执行注销与重新注册。

## 为什么先做注册复用

独立服务使用 Qwen4 BF16、三个 TP2 实例，固定一组 P 和一组 D，第三组在 `1P2D` 与 `2P1D` 间往返三次。使用 [pd_service.py](pd_service.py) 的 `--switch-mode rebalance --profile-switch --switch-cycles 3`，用 [pd_profile.py](pd_profile.py) 按最后完成提交的 rank 统计主机端函数独占时间。两个 rank 并行，耗时不相加。

| 每次切换的均值 | D → P | P → D |
|---|---:|---:|
| 总耗时 | 17.052 s | 18.681 s |
| `engine.batch_deregister` | 6.753 s | 8.442 s |
| `engine.batch_register` | 6.811 s | 6.795 s |
| 两项占总耗时 | 79.55% | 81.56% |
| `Thread.join` | 0.424 s | 0.345 s |
| 健康检查中未与提交重叠的部分 | 3.005 s | 3.014 s |

在其他耗时不变、复用零额外开销的假设下，完全消除两项调用每次最多可省约 **14.40 秒**。实际还要排空传输、校验分配和重置元数据。独立服务的健康检查计入总耗时，切换前的请求排空和切换后的第一条请求均未计入。每个方向只有三个样本，不能外推 RL 吞吐或尾延迟。

本轮 28 组请求的专家路由全部与非 PD 参考一致，最大 logprob 绝对差为 0。两次控制器回包比最后一个 rank 完成早约 12～15 ms，原汇总器拒绝了这两条记录。修正重叠计时后用原始数据离线复验通过，原容器退出码仍为 1。验收新实现需另外检查整次运行的退出码。

## 103 个区域能否直接复用

6 次切换的 12 份 rank 提交记录中，进程内的传输引擎均已复用。每份记录注销和注册的区域均为 113 个，共 30,266,261,424 字节。其中 103 个区域再次以相同地址和长度注册，共 30,266,248,624 字节。差额为 10 个区域、12,800 字节。

这个差额与首 token 元数据缓冲区（AUX）的默认布局完全吻合。独立服务限制 4 个并发请求，P 有 8 行。关闭自定义信息、采样掩码、校验和及推测解码，且没有 DSA 种子时，`MetadataBuffers.get_buf_infos()` 返回 10 个张量。每行分别占 `64 + 64 + 64 + 64 + 512 + 512 + 64 + 128 + 64 + 64 = 1,600` 字节。用该类单独在 CPU 上验证了 8 行共 12,800 字节，16 行共 25,600 字节。

现有 `disaggregation/switch_profile.py::record_regions` 仅对去重后的 `(ptr, length)` 求交集。它无法证明 10 个区域都是 AUX，也无法证明其余 103 个区域的存储从未释放。下一轮先在 `MooncakeKVManager._kv_args_registrations()` 和 `MooncakeTransport.register_all()` 之间采集各类逻辑键数、去重区域数、字节数以及底层分配是否存活。一个区域可能同时关联 KV 和 STATE，单列共享区域，汇总只计一次。只输出计数和失败原因，地址留在进程内。

## 最小实现

SGLang 路径均相对 `python/sglang/srt/`。首版增加默认关闭的开关，只在固定 TP2、无在途请求、同一进程和设备、无额外 staging 或临时注册的 Mooncake 路径启用。

1. **由调度器持有内存。** 在 `managers/scheduler.py::Scheduler.init_disaggregation` 中为 Qwen4 预留 `max(2 * max_running_requests, 2 * req_to_token_pool.size)` 行 `MetadataBuffers`。P 和 D 仍各按原容量创建 `ReqToMetadataIdxAllocator`，不扩大并发上限。保留 KV 池、状态池、元数据张量及其底层存储的强引用。每次冷注册创建新的 `_Lease`，注销即失效。静态池在交接前重新查询 KV 和 STATE 的实际区域，避免沿用失效的缓存。
2. **按实际分配校验整批注册。** 从 `disaggregation/prefill.py::PrefillBootstrapQueue._init_kv_manager` 和 `disaggregation/decode.py::DecodePreallocQueue._init_kv_manager` 取得新角色的 KV、AUX、STATE 清单。用 `disaggregation/mooncake/buffers.py` 的 `MooncakeBufferKey(kind, index, sub)` 逐项匹配引擎、会话、物理设备、存储所有者、分配代次、地址、长度、行跨度和数据布局。先校验数组长度与状态类型顺序，再调用 `BufferKeys.pair`，防止 `zip` 截短。按现有规则跳过零长区域并保留多个键共享同一分配的关系。AUX 的注册描述中设备为 `-1`，但 `disaggregation/utils.py::metadata_buffer_device` 在 NPU 上返回 `npu`，必须检查实际张量设备。
3. **一次交接整个 Transport。** 修改 `disaggregation/role_switch.py::handle_pd_role_switch` 与 `teardown_disaggregation`，把原来无条件释放的元数据及 `MooncakeTransport` 暂存到调度器。旧 `disaggregation/mooncake/conn.py::MooncakeKVManager.teardown` 在安全排空后转移唯一所有权，保留其他清理。`disaggregation/mooncake/registration_reuse.py` 将新 manager 的注册延迟到重建完成。各 rank 使用 TP 的 CPU 通信组交换校验结果，全部命中才接管原 transport。只允许旧 manager、调度器、新 manager 中的一方负责关闭注册。避免用进程全局的地址表跨实例查找。
4. **重置内容并更新对端。** 旧写入全部完成后原地重置 AUX，不分配新张量。按构造时的初值清零，包括 `bootstrap_room` 和可选的 `kv_checksum`，若存在 DSA 索引则恢复为 `-1`。保留原有前缀缓存释放流程。新建请求状态、对端注册表、套接字和工作线程。保留 `disaggregation/common/conn.py` 的 `rank_generation` 和 `CommonKVReceiver._setup_bootstrap_infos` 复查逻辑，即使端口重用也须在代次变化时重新发送对端 KV 参数。

`disaggregation/mooncake/transport.py::register_all` 指出 MemFabric 只在同一批次合并相互重叠的 2 MiB 对齐范围。直接保留 103 个区域并单独重登 10 个小区域可能导致跨批重叠。第一版只做整批命中或整批重建。将来若要按组复用，需按设备把每个区间起点向下、终点向上对齐至 2 MiB，对新旧区间求重叠连通分量，验证引擎支持后再按整组处理。

## 切换与训练边界

以下伪代码描述一次切换的提交阶段。预检期间只读取状态，不改变所有权。

```text
暂停路由并排空本地请求、对端写入、后台任务
所有 rank 确认空闲、无挂起请求、无卸载或权重更新
旧 manager 停止工作线程，调度器接管原注册与存储
切换角色，构造新清单，比较全量映射并汇总各 rank 的校验结果
若全部匹配
    重置 AUX，在原存储上移交本地注册
否则若旧分配仍有效且确认没有传输
    在旧分配仍受保护时整批注销，成功后再整批注册新清单
否则
    停止派发并隔离该实例
所有 rank 确认注册和新角色均就绪后，控制器恢复派发
```

- **排空条件。** 保留 `is_fully_idle()`、`PD_HELD` 和 PD 队列检查。复用路径先停止并检查工作线程，再限时等待执行器完成。跟踪未完成的传输与执行器任务，并确认远端已停止写入。`disaggregation/transport/base.py` 允许传输报告 `FAILED` 后继续访问内存一段时间。工作线程超时、传输结果不确定时，禁止交接或提前释放存储。
- **失败处理。** 复用路径在引擎确认成功后才提交注册表变更，`batch_register_strict` 遇到重叠或失败会报错。注销返回非零、部分注册失败或各 rank 无法确认结果时，标记实例不可用，保留底层分配至安全清理。进入集体操作前统一各 rank 的错误状态，防止某个 rank 提前退出而其余 rank 挂起。
- **路由与训练。** `CommonKVManager.__init__` 可能提前向 bootstrap 发布新路由。提交期间保持入口关闭，收到全组就绪确认后才放行。verl 的 `verl/workers/rollout/sglang/utils/pd_switch.py::PDRouteTable` 继续按权重版本排空与调度，保留 `enter_train` 检查。进入 Train 时，沿 `async_sglang_server.py::SGLangHttpServer.sleep` 和 SGLang 的 `managers/scheduler_components/weight_updater.py::release_memory_occupation` 完整注销、同步设备，再暂停 KV 内存。恢复时重新获取地址与布局，完整注册后再开放推理。有 `weight_updater.offload_tags`、权重更新或 TP 重建时禁止交接。即使开启 `SGLANG_NPU_KEEP_KV_RESIDENT`，也保留训练边界的注销与重新注册。

## 验收与后续优化

| 层次 | 检查方法 |
|---|---|
| SGLang 单测 | 在 `test/registered/unit/disaggregation/` 扩展角色切换、注册和连接缓存测试。覆盖同址换分配、共享别名、零长区域、对齐重叠、AUX 容量变化、注销失败、线程超时、单 rank 失败和连续往返后的资源释放。 |
| 独立服务 | 开关关闭和打开各跑同样的三次往返。每次命中要求两个 rank 的 `batch_register` 与 `batch_deregister` 调用次数均为零，并记录实际复用字节数和回退原因。全部 28 组请求通过，采样与路由一致，logprob 最大绝对差不超过 `0.0001`。检查第 3、5 次切回 P 后的握手、切回 D 后首请求耗时与传输重试。 |
| RL | 使用 `pd-train-cycle --steps 2 --profile-switch` 对照。每步同版本按 8 / 16 / 8 分批，核对 32 条轨迹的身份、零丢失、零重复入批、R3 与下一版本权重。单列排空、切换、休眠、恢复、首条响应、总步时与吞吐。检查多次切换后的显存、已注册字节数、线程及套接字数量是否持续增长。 |

完成上述对照后，再按剩余等待时间决定是否让通信线程和套接字常驻。保留健康检查，分别报告独立服务与训练路径的结果。
