# Qwen4 长尾推理与完整组采样

本阶段分开验证两个问题。第一个是固定权重时，预先给长请求分配独立实例能否缩短整批完成时间。第二个是异步到达的轨迹能否按完整 GRPO 组进入训练批。两项验证都不启动跨池并行训练，也不迁移在途 KV。

## M1　生成和复核同一批负载

在 Uni-Agent 根目录运行。以下输出路径需要尚未存在。生成器只依赖 Python 标准库。

```bash
python examples/qwen4_rl/longtail_workload.py --output requests.jsonl --seed 42
```

默认生成 16 个问题组，每组两个会话。短、中、长各 10、4、2 组，输入长度为 64、128、256，输出预算为 16、64、256。开启 `--ignore-eos` 后每轮共 1,856 个输出 token。使用合成 token ID 便于复测，长度与预算在默认数据中有意相关。该数据仅适用于性能测试，不能衡量真实任务的长尾预测准确率或模型奖励。可通过 `--prompt-lengths`、`--budgets`、`--mix` 改变分布。

每条请求记录逻辑 ID、UID、会话序号、调度决定、实例、请求起止时间、生成的 token 和 logprob。每个 HTTP 调用有独立的阶段时间。配对的 P、D 共享一个请求 ID 和 bootstrap room。计时使用同一轮的单调时钟，P 和 D 的重叠区间只算一次。客户端在收到异常或超时后记录失败，不重发。

## M3　独立 Fast 实例

在已安装对应算子及 SGLang 依赖的隔离环境中使用可信的 Qwen4 BF16 权重。启动前确认分配的卡空闲，容器仅映射获分配的设备，按逻辑序号从 0 开始排列。下面的 `MODEL` 和 `SGLANG_ROOT` 分别指向模型目录与锁定的 SGLang 源码目录。

```bash
python examples/qwen4_rl/fast_lane_bench.py \
  --layout dual --model "$MODEL" --sglang-root "$SGLANG_ROOT" \
  --workload requests.jsonl --output dual-abba \
  --pairs 2 --concurrency 4 --fast-concurrency 1 --verify-isolated
```

| 布局 | 普通调度 | 规则分流 |
|---|---|---|
| `dual`，4 卡 | 两个 TP2 混合实例，按在途数均衡派发 | 第一个 TP2 处理普通请求，第二个 TP2 优先接收预测长请求 |
| `pd-fast`，8 卡 | 1P2D，每实例 TP2，保留的第四个实例空闲 | 同一 1P2D 加一个独立 TP2 混合实例 |

两种模式的总并发上限相同。`dual` 的两个实例在对照组均参与生成，适合比较同等资源下的调度收益。`pd-fast` 的对照组少一个活跃实例，应同时报告活跃卡数和预留卡数，不能把增加的容量算成纯粹的调度收益。混合实例自行处理 Prefill 和 Decode。快车道使用普通 SGLang 的低并发配置，未实现专用融合推理内核。

`--threshold` 默认 256。派发器只依据输入长度进行首次分流，不读取输出预算、真实输出长度或长短标签。当 Fast 已满时，普通实例先处理较短的请求，普通队列为空后可以接收剩余长请求。`--fast-concurrency` 可调节 Fast 的并发上限。实验中不改变 TP 组，权重版本固定。

`--verify-isolated` 在正式计时前，对每种输入长度选一条请求，比较 Fast 与各普通实例独立执行时的前 16 个生成 token（预算更短时取实际预算）、R3 路由和 logprob。要求 ID 与路由相同，logprob 最大绝对差不超过 0.0001。此检查与并发输出的逐请求比较单列。预热与测量分开，默认按普通、分流、分流、普通顺序执行。每轮输出请求明细和汇总，`comparison.json` 记录成对的输出差异和吞吐比。

如需对接已有独立服务，可直接运行客户端。保留相同的工作负载、并发、版本与停止策略，在规则组追加 `--fast-url "$FAST_URL"`。使用 PD 时还需传入 `--prefill-url`、`--bootstrap-host`、`--bootstrap-port`，并将 `--regular-url` 指向 D，可重复指定多个 D。

```bash
python examples/qwen4_rl/fast_lane_client.py --workload requests.jsonl \
  --regular-url "$REGULAR_URL" --regular-url "$FAST_URL" --mode baseline \
  --concurrency 4 --ignore-eos --output baseline.jsonl
python examples/qwen4_rl/fast_lane_client.py --workload requests.jsonl \
  --regular-url "$REGULAR_URL" --fast-url "$FAST_URL" --mode rules \
  --concurrency 4 --ignore-eos --output rules.jsonl
python examples/qwen4_rl/longtail_report.py --workload requests.jsonl \
  --baseline baseline.jsonl --results rules.jsonl --output metrics.json
```

- `wall_s` 覆盖整批请求从到达到最后一条完成的时间。`tail_wait_s` 是最后完成时间减去 P90 完成时间。P90 变早时，这个差值也可能变大，因此需要同时看整批耗时。
- `group_wait_s` 衡量同组两个会话的完成时间差。`effective` 仅计入两个会话均成功的组。各通道吞吐均采用同一整批耗时作分母。
- `valid` 检查会话、结果、版本和计时完整性。`same_outputs` 独立检查输出 ID。即使完整性通过，输出也可能不同。缺失、重复或失败的请求不能用于声明有效加速。非流式接口无法直接观测首 token 时延，相应指标为空。
- `policy_version` 是客户端标记。服务未返回版本或只返回默认值时，不能凭该字段证明权重已经同步。

## M2　有界窗口完整组采样

使用 `sources.lock.json` 中的外置 verl。保留原有同步 PDT 的校验规则，通过 `--window-groups` 显式启用新的单轮、非 PD、同卡异步采样入口。以下命令只预览训练配置。

```bash
python examples/qwen4_rl/smoke_data.py --output-dir fifo-data --train-rows 48
python examples/qwen4_rl/launch.py --backend sglang --model "$MODEL" \
  --smoke-dir fifo-data --steps 3 --window-groups 20 --dry-run
```

每步训练需要 16 组，每组恰好 2 个成功会话，每个会话一条真实轨迹。采样器按派发序号从窗口内选择最早完成条件的组。最老未完成组限制后续派发和入批。每次取满一批后暂缓补发，直到训练器请求下一步。允许最老的生成片段落后当前已发布权重一个版本。失败组、缺行、身份错配、超出版本预算或等待超时都会显式报错。正常运行期间按 UID 防止重复入批，跨进程崩溃后的持久化幂等性及 Actor 更新回执仍需单独验证。

在隔离且初始为空的 Ray 和 TransferQueue 环境中，从 verl 仓根目录执行真实队列测试。测试使用合成的张量和版本标签，不加载模型。

```bash
python -m tests.trainer.ppo.v1.test_windowed_fifo_tq_on_cpu
```

预期三步累计派发 20、36、48 组，每步选中 32 条，最终 96 个不同轨迹键，无剩余组。该测试不包含优化器更新、跨池权重发布、在途迁移或训练与生成重叠。
