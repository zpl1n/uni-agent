# Qwen4 长尾推理与完整组采样

多轮工具调用引起的 Prefill 回流与角色切换实验见[工具调用预测与 P/D 吞吐对照](tool_pd.md)。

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

## 四卡对照实验

将四张卡分为两个独立的 TP2 混合推理实例，使用同一个固定的 Qwen4 BF16 checkpoint。启动参数可参考 `pd_service.plan(..., fast_lane_layout="dual")`，两个实例都需启用 R3、关闭 Radix Cache，使用 token ID 请求。下面的入口连接已预热、无其他流量的两个服务，不负责启停服务。输出目录必须尚未创建。

```bash
python examples/qwen4_rl/fast_lane_study.py \
  --regular-url "$REGULAR" --fast-url "$FAST" --config "$MODEL/config.json" \
  --phase all --suite all --repeats 1 --output study
```

- `parity.json` 比较同一提示词在两个服务上单条、同长和异长请求下的结果。原生批请求和两个并发 HTTP 请求分别执行两次。记录首个分歧的 token 和 R3 行、公共前缀内的 logprob 最大绝对差，并区分专家集合变化与集合内排序变化。位置从 0 起算。Prefill 的时间戳相同不能证明 Decode 合批。
- `matrix/summary.json` 中每个场景都有双普通实例 FIFO 基线和 Fast 并发上限为 1、2、3 的三组对照。总并发固定为 4，输入至少 256 token 的请求可进入 Fast，满载时允许回流。每种配置复用同一批请求。紧凑场景为 8 组中有 2 或 3 组长请求，长输出预算 64 或 128。默认场景为 16 组中有 2 组长请求，长输出预算 256。组数和其他预算也随场景改变，跨场景不能只归因于长请求占比。峰值是客户端在途数。
- `--repeats` 仅控制性能矩阵。正式比较时增加重复数，检查 `valid`、`same_outputs` 和每轮配对结果。墙钟加速比按同场景基线耗时除以候选耗时计算。输出变化时只能比较固定 token 预算下的处理时间。

### 排查并发数值偏差

四卡 `--layout dual` 默认采用以下设置。两个 TP2 实例使用相同参数，总并发上限仍为 4。八卡 `pd-fast` 的启动参数保持原样。

- `--prefill-max-requests 1` 限制每次 Prefill 新接收的请求数。多条提示词打包时，即使提示词的第一个 token 相同，改变总行数也可能让残差流出现差异。这个限制会降低 Prefill 合批能力。
- `SGLANG_NPU_QSA_BATCH_INVARIANT=1` 在普通 eager Decode 时按 query 创建独立 GBSA 调度，每一步中各注意力层复用调度。各请求仍可一起 Decode，GBSA 的调用次数会随批大小增加。此选项不适用于图回放或投机解码。显式设置 `SGLANG_NPU_QSA_EAGER_FIA=1` 时 FIA 路径优先，单条基准也可能改变。
- `--disable-overlap-schedule` 统一诊断与逐 token 回放的调度条件。仅关闭调度重叠不能消除合批偏差。

在干净的环境中给 `fast_lane_bench.py --layout dual` 加 `--native-batching` 可以复测原生调度。外部服务须自行设置上述启动参数，客户端无法更改已经运行的服务。未固定权重、使用采样或改变推理内核时，不能从本实验推断输出等价。

以下命令用于连接两个独立的在线实例，均以各实例自己的单条输出为基准。先用自由生成检查批内所有位置，再用固定前缀排除前序输出变化。固定前缀需要启动时额外开启 `SGLANG_ENABLE_QWEN4_REPLAY=1` 并指定 `--sampling-defaults openai`。

```bash
python examples/qwen4_rl/fast_lane_parity.py --batch-sweep \
  --endpoint "$REGULAR" --endpoint "$FAST" --config "$MODEL/config.json" \
  --workload requests.jsonl --tokens 16 --repeats 2 --output sweep.json
python examples/qwen4_rl/fast_lane_parity.py --fixed-prefix --transport both \
  --endpoint "$REGULAR" --endpoint "$FAST" --config "$MODEL/config.json" \
  --workload requests.jsonl --tokens 16 --repeats 2 --output fixed.json
```

`--batch-sweep` 每端每次重复比较 11 条结果，覆盖两种双请求组合、三请求和四请求。`--fixed-prefix` 将每条请求的前 15 个输出固定为单条参考中相应的 token，比较这些 token 的原始 logprob 与 R3，并让第 16 个 token 自由生成。检查 `completed` 和 `consistent` 两个字段。判定要求输出 ID 和 R3 相同、共同前缀 logprob 最大绝对差不超过 1e-5。原生 HTTP 批量提交的请求数不能代替服务日志里的实际 Decode 并发数。

性能矩阵的每个配对结果还给出 `same_logprobs`，用于检查整条输出的概率值是否完全相同。只有输出 ID 一致且双方都有完整概率时才比较。缺失或无法对齐时该字段为空，`logprob_compared_requests` 给出实际可比较的条数。矩阵不采集 R3，需结合独立探针判断。

## M4　分段交接验证

`--phase handoffs` 测试两种方向，在两种重算模式下每个跨实例案例都配一个原实例分段对照。默认对 64、128、256 token 的输入各生成 16 个 token，在第 1、8、15 个输出之后交接。源请求先自然完成，交接的对象是已提交的 token 前缀。下面两种模式要求目标重新计算状态。传输状态的验证见下节。

1. `--recovery prefill` 把源输出追加到提示词，目标一次 Prefill 后只生成余下部分。
2. `--recovery decode_replay` 要求两个服务使用锁定的 SGLang，设置 `SGLANG_ENABLE_QWEN4_REPLAY=1`、`--disable-overlap-schedule`、`--sampling-defaults openai` 及相同的显式 `--weight-version`。使用普通非投机、非 PD 的贪心采样，保持自动截断和自定义处理器关闭。目标只 Prefill 原始提示词，然后按顺序强制输出源端的前缀，随后恢复贪心生成。服务端限制前缀最多 256 个 token。

```bash
python examples/qwen4_rl/fast_lane_study.py \
  --regular-url "$REGULAR" --fast-url "$FAST" --config "$MODEL/config.json" \
  --phase handoffs --recovery decode_replay --policy-version "$VERSION" \
  --output replay
```

回放前先在两个实例上分别强制与原结果不同的两个 token，再发普通请求复核约束已解除。任一检查失败均停止该轮。版本字段用于核对服务返回的版本标签，不能验证权重内容。`--policy-version` 同时传给交接实验和性能矩阵。使用默认预热客户端时，把服务端和实验参数都设成显式版本 `0`。

设提示长为 p，已生成 k 个 token。源的前 k 个 token 与 logprob 保留，目标回放的前 k 个结果丢弃。目标第 p+k−1 行 R3 对应消费源端最后一个 token，这一行必须保留。关闭缓存时每次交接额外计算 p+k−1 个前向位置。对照请求的时间单独记录，`relay_s` 计源请求开始至目标返回，`handoff_gap_s` 只计两次请求间的客户端间隔。

`handoffs.jsonl` 逐例记录请求、耗时和偏差。输出 ID 与 R3 必须完全相同，logprob 最大绝对差不超过 1e-4。两种重算模式的数值偏差作为诊断结果记录，不会使已完整执行的实验进程退出失败。检查 `handoffs.json` 内的 `pass` 和 `committed`，后者只代表本进程的去重记录，未写入训练队列。

### 同权重版本下的 KV 和递归状态迁移

四张 NPU 运行两个 TP2 混合实例。两端须加载相同的 Qwen4 BF16 检查点并固定权重。版本标签由调用者指定，不能用同一标签掩盖不同的权重。以下命令从 `examples/qwen4_rl` 执行，输出目录必须尚不存在。

```bash
python fast_lane_bench.py --layout dual --state-transfer --verify-isolated \
  --model "$MODEL" --sglang-root "$SGLANG_ROOT" --output "$OUT" \
  --policy-version "$VERSION" --mf-protocol device_sdma
```

该模式先预热，再验证两个方向的 18 次交接。每个案例都以源实例上不中断生成的结果为对照。提示长为 p、源已生成 k 个 token 时，源端只有 p+k−1 行已写入状态，最后一个 token 已采样、尚未参与前向。目标接收完整 token 历史作绑定和采样上下文，在自己的物理槽中恢复前 p+k−1 行状态，从最后一个 token 直接开始 Decode。源端与目标端各自返回的专家路由按该边界拼接。目标端无需重复计算前缀。

- 每个 rank 用 Mooncake 传输 KV、QSA 压缩索引及未完成组、GDN 卷积与时序状态，以及模型启用的 PLE 状态。源端导出独立快照后可释放原请求槽。四个进程各持有 128 MiB 发送和 128 MiB 接收缓冲区。两份成功回执到齐前不得复用发送快照。
- 服务与验证器在同一主机、同一用户下运行。私有目录用于传递端点、清单和回执，保留在本机，禁止发布。每次启动使用新目录。传输超时或恢复失败时不自动重放、不降级到 Prefill，不复用未确认的快照。
- `handoffs.jsonl` 记录每例传输字节、两个 rank 各阶段耗时的最大值、实际目标前向次数及数值差异。校验模式对发送与接收字节做主机摘要，模型状态通过设备传输。导出含打包和传输，各项耗时不可直接相加。此模式用于正确性验证。
- 通过条件为两份回执、目标 Prefill 和回放均为 0、Decode 步数等于剩余预算、额外前向位置为 0、输出 token 和 R3 一致，且 logprob 最大绝对差不超过 1e-4。任一案例失败会返回非零退出码。完整通过时 `handoffs.json` 中 `cross.committed` 应为 18。
- 首版只支持相同 TP 布局、单次一个请求、空闲目标、固定边界、纯文本贪心生成。暂未处理跨版本重用、多个请求并发抢占、进程崩溃后的恢复或训练入批。
