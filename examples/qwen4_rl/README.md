# 在 Uni-Agent 上开发 Qwen4-35B-A3B 的 Ascend RL

有关现有能力的组合限制、待补接口和实验顺序，请参阅 [PD 调度、长尾推理与 RL 整合方案](integration.md)。

八卡固定 TP2 的在线策略入口、两轮工具任务和四组对照见 [单轮 RL 内根据工具回流切换 P/D](pdt_online.md)。

长尾实验请参阅[可复现负载、完整组异步采样与独立快车道](longtail.md)，包含四卡双 TP2 和八卡 1P2D 加 Fast 的运行与验收方法。

本目录提供 GRPO 配置、版本检查和 SGLang PD 对照工具。首轮范围为单机、文本工具调用、BF16、冻结 Host VP 词表、R3 专家路由回放。默认用 SGLang 生成、FSDP-Turbo 训练，vLLM-Ascend 用于对照。

## 延长训练

默认运行两步。给 `a5.py` 的 `pd-train`、`sglang` 或 `vllm` 增加 `--steps 50`，容器会生成 800 条独立训练题，每题采样两次。使用 `launch.py --smoke-dir` 直接启动时，先用 `smoke_data.py --train-rows 800` 准备数据，再传入相同的 `--steps 50`。

验收按单次运行核对每步指标、50 批会话、R3 的训练和评估回放，以及 SGLang 两端从 0 到 50 的权重版本。报告单列零梯度步。短任务关闭存盘，遇到其他任务让卡后将从头重试，不合并不同运行的步数。训练奖励可用于排查稳定性，不能替代独立验证集上的收敛评估。

## 已验证范围

在 Uni-Agent 单轮文本任务上，以下三种 FSDP-Turbo 组合均完成两步 GRPO。每步有 16 个输入和 32 个成功输出，失败会话、失败 UID、未完成任务及轨迹版本滞后均为零。

| 生成方式 | 验收结果 |
| --- | --- |
| vLLM-Ascend 对照 | 两步梯度非零，完成 R3 回放及权重同步。比较精度时须考虑 `lm_head.weight` 从 FP32 到 BF16 的转换。 |
| SGLang 非 PD，两个 TP4 副本 | 两个副本均确认版本 0、1、2，两步均记录了训练与评估的 40 层、top-8 路由输入。 |
| SGLang PD，1P4 + 1D4 | P、D 均确认版本 0、1、2，两步均完成路由回放。训练进程的设备归属通过 `LOCAL_RANK`、Ray 分配及可见卡序共同核验。 |

独立 PD 服务使用同一条 45 token 的输入，对照 TP4 分别生成 1 和 16 个 token。两组的首 token 交接、输出 ID 和专家路由均一致，最大 logprob 绝对差为 0。服务清理时监控记录了让卡，容器返回值为 0，已单独复核两份结果文件。

传输日志显示 Mooncake 的 `AscendDirectTransport`。仅设置 TENT 和 MemFabric 参数不足以确认实际使用了 MemFabric 或 URMA。上述短任务未验证多轮工具调用、多模态训练、长程收敛或跨节点传输。

Ascend 950 不支持对 NZ 格式的 MoE gate/up 权重切片执行原地 `copy_`。SGLang 训练及独立对照服务通过 `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=on` 保持 ND 格式，以支持增量刷新。该选择可能影响吞吐。

## 运行时切换 P/D 角色

以下阶段需要显式开启。切换时保持实例的设备、TP 宽度和权重刷新目标不变。每个实例有独立的 Bootstrap 端口，切换前等待当前请求完成，逐个预检再提交。出现部分切换、版本不一致或响应异常时停止该轮，重新启动实例后再恢复服务。

| 阶段 | 初始拓扑与切换 | 验收依据 |
| --- | --- | --- |
| `pd-swap` | 2 个 TP4 实例互换角色，再切回 | 对比同一 PID 的角色、`/model_info`、输出 token、logprob 和 R3 路由 |
| `pd-rebalance` | 3 个 TP2 实例，1P2D → 2P1D → 1P2D | 保留一组 P/D，第三个实例往返切换。检查每种拓扑的全部 P/D 组合 |
| `pd-train-swap` | 8 卡同步训练，TP4，初始 P 和 D 在相邻权重版本互换 | 检查每轮请求的 P/D 实例编号、两组 IPC 版本、R3 和样本滞后 |
| `pd-train-rebalance` | 8 卡同步训练，TP2，1P3D 与 2P2D 交替 | 检查四组 IPC 版本、各轮全部合法配对以及每轮完成的 32 条输出 |

独立服务的三实例实验在 8 卡容器中使用 6 张卡。守护程序仍要求 8 张卡全空闲。训练使用全部 8 张卡，每组 TP 都与训练 rank 同卡，因而 TP2 对应四个实例。训练阶段从 v0 开始，每次权重刷新后由首个请求触发当轮切换。至少运行 3 步可以观察到切回。当前实现按权重版本调度，未按负载自动决策，也不迁移正在解码的请求。

可先预览配置。检查通过后在容器入口选择相应阶段。独立服务的 `switches.jsonl` 记录实例 PID 和预检、提交结果，`result-*.json` 记录每组输出对照。训练的 `verification.json` 记录 `pd_pairs` 和 `ipc_slots`。IPC 日志中 `role` 为启动时的物理分组，实际请求角色看 `pd_pair`。

```bash
python3 examples/qwen4_rl/launch.py --dry-run --pd --smoke-dir "$SMOKE_DIR" --pd-switch swap --steps 3
python3 examples/qwen4_rl/launch.py --dry-run --pd --smoke-dir "$SMOKE_DIR" --pd-switch rebalance --steps 3
```

### 单轮内切换推理角色并训练

`pd-train-cycle` 和 `pd-train-static` 各用四个 TP2 实例、同一批 16 个问题、每题两次独立采样。每个训练步只使用一个权重版本。前 8 条请求完成后，入口暂停派发，等待在途 P、D 请求全部返回，再核对各实例版本和角色。第 24 条后再次执行相同检查。按请求派发顺序分组，不迁移正在解码的请求。

| 阶段 | 动态组 cycle | 固定组 static |
| --- | --- | --- |
| 第 1 至 8 条 | 1P3D | 1P3D |
| 第 9 至 24 条 | 2P2D，槽位 3 从 D 切到 P | 1P3D，保持相同的等待与预检 |
| 第 25 至 32 条 | 1P3D，槽位 3 从 P 切回 D | 1P3D |
| 训练与恢复 | 全部 8 卡交给 FSDP-Turbo，刷新权重，恢复四组推理实例 | 相同 |

在 `launch.py` 中传入 `--pd --pd-switch cycle --smoke-dir "$SMOKE_DIR" --steps 1` 即可在一轮内验证完整路径。固定组把 `cycle` 改为 `static`。四实例 TP2 的静态显存比例默认 0.70，可通过容器内的 `ROLLOUT_GPU_MEM_UTIL` 调整。多步对照应固定模型、输入、采样参数与并发，分开运行，使用相同的步数。

- [pdt.py](pdt.py) 只用于单轮实验。它等待每批生成结束，按 UID、会话号、轨迹号生成预期键，记录队列确认写入的实际键。日志只保存键的 SHA-256 前 128 位。每步只允许一次 Actor 批次和一个 PPO epoch。
- [训练侧检查](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/trainer/ppo/v1/pdt_audit.py) 核对回放采样与分片后的 Actor 入批键，剔除合成填充行，Actor RPC 成功返回后记录完成。缺失、重复、跨步复用或版本滞后都使验收失败。检查范围到训练 RPC 回执，不覆盖进程崩溃后的持久化重放。
- [验收报告](container/pdt_report.py) 在 `verification.json` 的 `pdt.rounds` 中逐步列出各阶段的实际 P/D 配对、身份核对结果、等待在途请求的耗时、角色切换耗时以及各实例释放和恢复耗时。切换计时包含预检和提交，固定组仅预检。整体交接 `to_train_s` 覆盖全部实例休眠，`to_rollout_s` 覆盖唤醒、权重刷新和 KV 缓存恢复。各实例并行工作，不能把它们的耗时相加。
- `all_steps` 按训练总步时计算每秒轨迹数、总 token 和回复 token 吞吐。步时覆盖采样到新权重发布及推理恢复，已包含切换和交接。多步时另列 `after_first_step` 排除首步预热。包含容器启动和退出的墙钟时间单列为 `container_wall_s`。仅在两份报告均无异常且步数相同的情况下做对照。

#### 在 TP2 同轮切换中启用 Decode Graph

默认使用 Eager。实验需要配套的 verl `configure_pd_decode_graph` 和 SGLang 的 `SGLANG_NPU_QSA_BATCH_INVARIANT` 支持。在独占的八卡环境中运行两步，第二步用于验证第一次训练更新后的推理。

```bash
python examples/qwen4_rl/container/a5.py pd-train-cycle --steps 2 \
  --workspace "$WORKSPACE" --model "$MODEL" \
  --profile-switch --reuse-mooncake --decode-graph --rollout-hccl-default --run
```

四个 TP2 实例启动时都捕获 Decode 图，包括初始角色为 Prefill 的实例。Prefill 保持 Eager，每次最多处理一条请求。Decode 图的最大批量为 8。移除 `--decode-graph` 可恢复默认配置。该开关只用于固定 TP 的 `pd-train-cycle`。

示例在 P、D 服务启动前移除继承的 `HCCL_OP_EXPANSION_MODE`，保留训练侧设置。该选项不会跳过设备或 TP 显存检查。若需对照强制 AIV 与运行时默认选路，可在相同环境中只移除 `--rollout-hccl-default`，分别记录每个 rank 各批量的捕图结果。遇到 207004 时要核实日志是否包含 `rtsIpcMemImportByKey`，并区分捕图时的 HCCL 通信与刷权时的 IPC。

常规验收覆盖角色、轨迹、训练和权重版本。若要证明复用了原图，还需在 SGLang 的捕图与实际回放处分别计数。对每个进程、TP rank 和图形状，核对切回 Decode 和权重刷新后仍回放同一张图、没有新增捕图。第二步结束后的最后一次权重发布没有后续采样，不能据此判断该版本的回放。比较新权重下的 Graph 和 Eager 时，应同时核对 token、逐 token logprob 和 R3 专家路由。

### 固定 TP2 的 Decode Graph 与 Eager 对照

将 `MODEL_DIR` 设为模型目录，在相同设备、数据和权重上分别运行以下两条命令。每次启动前确认八张卡都空闲。

```bash
python examples/qwen4_rl/container/a5.py pd-train-cycle --model "$MODEL_DIR" --steps 2 --profile-switch --reuse-mooncake --rollout-hccl-default --compare-decode --decode-graph --run
python examples/qwen4_rl/container/a5.py pd-train-cycle --model "$MODEL_DIR" --steps 2 --profile-switch --reuse-mooncake --rollout-hccl-default --compare-decode --run
```

`--compare-decode` 将两组的 SGLang 随机种子固定为 42，Prefill 每批最多 1 个请求，QSA 使用批量不变模式。异步请求到达顺序仍可能导致输出长度差异。两组均应报告实际输出 token 数和每秒完成轨迹数。以两步成功训练的 64 条轨迹除以两步 `timing_s/step` 之和作为训练吞吐。按 `event=rollout_batch` 的 `elapsed_ns` 累计采样和队列写入时间，单独计算采样吞吐。容器墙钟另含初始化、编译、捕图和退出。

同步训练在最后一次刷权成功后，通过原有四个实例并行派发正常退出请求。检查 `event=pd_shutdown` 的四条回执，要求每条的 `exitcodes=0,0`。健康、已排空的 NPU TP2 服务会在关闭 NPU 运行时前注销最后一组 Mooncake 内存并释放独占的传输引擎。此操作只发生在最终退出时。在线切换仍复用传输引擎，其他组件共用引擎时跳过提前释放。

### 代码分工和调用路径

- 独立推理从 [pd_service.py](pd_service.py) 的 `switch_roles()` 发起预检和提交。每个实例使用独立的临时管理密钥，管理请求走本机 `/pd_role_switch`。切换结束后，`verify_topology()` 对每一对 P、D 单独发请求。
- 训练从 [launch.py](launch.py) 的 `--pd-switch` 进入。[sglang_pd_replica.py](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/rollout/sglang/sglang_pd_replica.py) 为每个实例分配独立的 Bootstrap 端口。每个物理实例对应固定的权重刷新通道。
- [PDRouteTable](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/rollout/sglang/utils/pd_switch.py) 在新权重版本的第一个请求到来时检查在途请求数，由 [async_sglang_server.py](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/rollout/sglang/async_sglang_server.py) 核对所有实例的版本和角色，直接调用 SGLang 的 `pd_role_switch()`。全部提交成功后更新路由表，按当前 P 的端口派发请求。若预检或提交失败，拒绝继续派发。
- SGLang 的 [handle_pd_role_switch()](https://github.com/zpl1n/sglang/blob/0a5a07f0aaffb8b728c25cc5509b68dc0f14c723/python/sglang/srt/disaggregation/role_switch.py) 已实现角色切换。新增的 NPU 分支在显式关闭 Decode 计算图时跳过图内存检查和捕获，保持 eager 执行。
- [sglang_rollout.py](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/rollout/sglang/sglang_rollout.py) 记录物理实例编号和已确认的权重版本。[verify.py](container/verify.py) 核对每个版本的实际请求配对、完成数、权重发布、R3 回放和训练指标。FSDP-Turbo 的权重更新接口保持不变。

### Qwen4-35B-A3B 单机实测

独立推理在昇腾上使用同一条 45 token 输入，分别生成 1 和 16 个 token。每轮遍历该布局下的所有 P/D 配对，逐次和相同 TP 的非分离推理结果对照。

| 阶段 | 实例角色变化 | 去程 | 回程 | 通过的请求数 |
| --- | --- | ---: | ---: | ---: |
| `pd-swap` | 两个 TP4 实例互换后复原 | 31.03 s | 31.70 s | 6/6 |
| `pd-rebalance` | 第三个 TP2 实例 D → P → D | 16.96 s | 18.54 s | 12/12 |

所有实例的服务 PID 保持不变。三实例实验中，第三个实例先接收第一个实例的预填充结果，切换后向第二个实例发送预填充结果，切回后再次负责解码。全部请求的首 token 交接、输出 token ID 和专家路由均与对照一致，最大 logprob 绝对差为 0。表中用时包含角色预检、提交和服务就绪检查，每种配置只测了一次往返。请求在切换前已完成，未测试并发流量下的服务可用性。

在 Uni-Agent + SGLang + FSDP-Turbo 的同步训练中，`pd-train-swap` 以两个 TP4 实例运行了 3 步。表中的实例编号从 0 开始，箭头从 P 指向 D。

| 训练步 | 采样权重版本 | P → D | 完成输出 | 更新后的权重版本 | Actor 梯度范数 |
| --- | --- | --- | ---: | --- | ---: |
| 1 | v0 | 0 → 1 | 32 | v1 | 8.0318 |
| 2 | v1 | 1 → 0 | 32 | v2 | 3.1213 |
| 3 | v2 | 0 → 1 | 32 | v3 | 5.0887 |

两个实例都确认了 v0 到 v3 的权重。每步的训练与评估均记录了 40 层、top-8 的 R3 输入，最大轨迹滞后为 0。容器退出码为 0，退出期间的设备查询超时触发了重复调度。用同一版 `verify()` 复核完整训练日志，未发现异常。守护程序现会在设备查询返回后复查容器进程的退出状态。四实例 `pd-train-rebalance` 也已在三步训练中验证了跨版本 1P3D → 2P2D → 1P3D，96 条输出均成功。该测试仅验证跨轮切换，单轮内切换使用上面的独立阶段验收。

### A3 独立推理与动态 PD 训练

A3 的八张物理卡各含两个芯片。启动器读取整机的健康状态、物理 ID 和进程表，连续三次确认全部空闲后只向容器映射一组八个芯片。用 `--first-device 0` 或 `--first-device 8` 指定该组的起始物理 ID。容器内两种配置都使用逻辑 ID 0–7。若驱动提示命名空间冲突，进程表为空也无法确认该组已释放。保持原有设备共享配置，等待设备释放或选择已获授权的空闲组。

工作区应包含 `uni-agent/examples/qwen4_rl` 和 `sglang/python`。使用含 CANN、PyTorch、torch_npu 和 A3 算子的 SGLang 镜像，镜像入口需能执行 `python3`。缺少依赖时，可用 `--wheels` 指向仅含所需兼容 wheel 的目录，容器内通过 `--no-index --no-deps` 安装。镜像与模型文件保持不变。

```bash
python3 examples/qwen4_rl/container/a3.py pd-rebalance \
  --workspace "$WORKSPACE" --model "$MODEL" --image "$IMAGE" \
  --first-device 8 --wheels "$WHEELS" --window-minutes 60 \
  --kernel-source "$WORKSPACE/sgl-kernel-npu"
```

默认打印命令，加入 `--run` 后执行。将阶段改为 `check` 可只核验设备、权重和分词器，`pd-swap` 使用两组 TP4。时间窗口包含等待空闲和运行时间。若检测到外部 NPU 进程或无法确认设备状态，守护程序只按本次创建的容器 ID 与名称核对并停止自有容器，写入 `yielded` 后退出。

三实例 TP2 实验在 64 GiB 芯片上加载权重后占用约 53 GiB，默认静态显存比例不足以分配 KV 缓存。A3 的 `pd-rebalance` 对参考服务和全部实例统一设置 `--mem-fraction-static 0.93`。A5 的默认配置保持不变。

若镜像自带完整的 2201 原生库，但缺少 Qwen4 的 Python 和 Triton 接口，可用 `--kernel-source` 指向 [sgl-kernel-npu 的已验证源码版本](https://github.com/sgl-project/sgl-kernel-npu/tree/c80ddd5a04ecabf4fc46a15b8dc841dd6f4c58d3)。容器将 Python 源码复制到临时用户目录，链接镜像内的原生库和算子清单。该选项不编译或替换原生库，原生接口仍须与该源码兼容。已包含完整算子和接口的镜像可以省略此选项。

A3 的 CGDR 算子要求 BF16 循环状态。启动器对本轮的所有实例设置 `SGLANG_MAMBA_SSM_DTYPE=bfloat16`。SGLang 在 2201 架构上用 FP32 复现压缩 KV 的 E4M3FN 缩放因子舍入。若缺少 GBSA 调度接口，`SGLANG_NPU_QSA_EAGER_FIA=1` 使用逐请求掩码注意力。该路径需要同步可见长度，限 eager 执行。以上配置用于同精度、同硬件的正确性对照，跨设备的精度和性能需另行评估。Mooncake 通过 `device_sdma` 请求本机传输，实际使用的传输后端以服务日志为准。

单机三实例实测使用 45 token 输入，每个布局的两组 P/D 配对分别生成 1 和 16 个 token。第三个 TP2 实例 D → P 用时 15.06 s，P → D 用时 3.30 s。三个服务的进程 ID 保持不变。12 次输出的首 token、生成 ID 和专家路由均与同配置的 TP2 参考服务一致，最大 logprob 绝对差为 0。六个 TP 进程均记录了 MemFabric 以 `device_sdma` 初始化成功。以上数据只覆盖一次无在途请求的往返切换。

两实例 TP4 实测完成 P/D 互换和恢复，分别用时 14.50 s 和 2.39 s。两次切换前后共 6 次对照，生成 ID、首 token 和专家路由与 TP4 参考服务一致，最大 logprob 绝对差为 0。以上切换耗时均在请求排空后测得。

#### A3 三步同步训练

训练需要工作区下的 `uni-agent`、`verl-qwen4`、`sglang` 和 `FSDPTurbo` 四个完整源码目录，分别只读挂载。按 `sources.lock.json` 检查 verl 和 SGLang 的 Git 版本。训练镜像还需具备 Ray、Hydra、TransferQueue 和 FSDP-Turbo 的 Python 依赖。可以通过同一个 `--wheels` 目录离线提供。启动前会按 2201 清单检查原生算子、厂商库和 Python 入口。

训练配方默认要求 AscendC 因果卷积和 GDN。离线 wheel 目录还要包含与设备匹配的 [FLA NPU](https://github.com/flashserve/flash-linear-attention-npu) 和带 Triton 接口的 [MindSpeed-Ops](https://gitcode.com/Ascend/MindSpeed-Ops/tree/5e9ab7ccce967a1c0d93d3ed8b382e88857184a2)。A3 环境已用 `flash-linear-attention-npu-a3==26.9.1` 和上述 MindSpeed-Ops 源码构建的 Python wheel 完成接口加载检查。预检会加载 FLA 原生库，并检查前后向接口。完整训练还需通过以下实卡验收。

```bash
python3 examples/qwen4_rl/container/a3.py pd-train-rebalance \
  --workspace "$WORKSPACE" --model "$MODEL" --image "$IMAGE" \
  --first-device 8 --wheels "$WHEELS" --steps 3 --window-minutes 65 \
  --kernel-source "$WORKSPACE/sgl-kernel-npu" --run
```

`pd-train-rebalance` 使用四个 TP2 实例，三步依次运行 1P3D、2P2D 和 1P3D。要在两个 TP4 实例之间互换角色，将阶段改为 `pd-train-swap`。两个阶段均在权重更新边界切换。动态 PD 冒烟训练将 `max_num_seqs` 限制为 8，与任务并发上限一致，避免关闭 Radix 缓存时按默认并发预留过多循环状态。每步仍有 16 个问题，每题采样 2 次。

A3 训练会启用 `SGLANG_NPU_KEEP_KV_RESIDENT=1`。在使用 MemFabric SDMA 的环境中，注销后立即解除 KV 的物理映射可能触发 `aclrtUnmapMem` 失败。该配置从分配时就将 KV 与可卸载的权重分开。训练期间 KV 缓冲区仍占显存，调度器照常清空缓存并注销和重新注册通信缓冲区，权重继续按阶段卸载和恢复。该选项不会跨步骤复用已生成的 KV。保留 KV 时，动态 PD 冒烟训练将每个实例的 token 容量上限设为 4096，覆盖 8 个并发会话各 320 个 token 及分页开销。TP2 另外将权重同步分桶目标调为 256 MiB，为 FSDP 的完整张量收集预留显存。单个不可拆分的大张量仍可能超过分桶目标。A3 四实例训练默认开启 `qwen4_flattened_ipc`，用 SGLang 的 `flattened_bucket` 把同一桶中的多个张量打包，每个 TP 进程只打开本地对应的句柄。单张量桶无需额外拷贝。

A3 两个训练阶段默认使用 `--weight-ipc device`。若原生 NPU 权重句柄创建失败，可以在相同命令中显式加上 `--weight-ipc host` 做对照。此时每个训练进程把当前桶同步复制到容器内的 CPU 共享内存，配对的 SGLang 进程按原始类型和形状加载，全部实例确认后再释放该桶。单张量也走这条路径。需要足够的容器共享内存，权重刷新可能变慢。此选项不改变 P/D 之间的 `device_sdma` 传输，不会自动切换路径。每个已发布版本会记录 `transport=host`，验收会拒绝路径不符或混用的日志。

检查运行目录里的 `verification.json`。三步需完成 96 条输出，每步覆盖全部合法 P/D 配对，所有实例都确认 v0 到 v3，R3 训练与评估记录齐全，轨迹滞后为 0。缺少关键日志时即使容器正常退出，启动器也会返回失败。若守护程序主动让出资源，则只写入 `yielded`。

### TP4 和双 TP2 之间的权重重分片

这个独立验证允许重建实例。四张卡先运行一个 TP4，再分别用前两张和后两张卡运行两个 TP2，最后恢复 TP4。四个实例按顺序启动。原有 `pd_role_switch` 和 RL 训练路径保持同 TP，下面的流程不迁移请求、KV、优化器状态或 MTP 权重。

在 Uni-Agent 仓库根目录设置 `MODEL` 为 Qwen4-35B-A3B BF16 checkpoint，`SGLANG` 为下文锁定的 SGLang 仓库根目录。CPU 检查需要 PyTorch 和 safetensors。

```bash
python -m examples.qwen4_rl.verify_tp_reshard \
  --model-path "$MODEL" --sglang-root "$SGLANG" > tp-checkpoint.json
```

[CPU 验证程序](verify_tp_reshard.py) 逐个读取索引里的权重，独立构造两种 TP 的参考分片。对两个 TP2 副本分别验证 TP4 → TP2 → TP4 每个 rank 的形状、类型和原始字节。PLE 大词表按连续四个文件为一段校验，完整运行时表的 rank 归属由实卡检查覆盖。检查报告列出排除项，`--skip-ple-tables` 仅用于缩小调试范围。

[实卡验证程序](tp_reshard_smoke.py) 在独立的昇腾容器中沿用 `pd_service` 的设备可见性和 ND 格式配置。用 `SCRATCH` 指向仅本任务可读写的临时目录，预留三份运行时模型快照的容量。若使用共享内存，需同时保证主机可用内存充足。报告文件必须是新文件。

```bash
python -m examples.qwen4_rl.tp_reshard_smoke \
  --model-path "$MODEL" --sglang-root "$SGLANG" \
  --scratch-dir "$SCRATCH" --report tp-engines.json
```

- SGLang 的 [快照接口](https://github.com/zpl1n/sglang/blob/0a5a07f0aaffb8b728c25cc5509b68dc0f14c723/python/sglang/srt/weight_sync/qwen4_snapshot.py) 只用于独占、空闲的 BF16 实例，要求纯 TP、相同模型配置和显式权重版本。通过 `Engine.collective_rpc("qwen4_tp_snapshot", action="export", path=..., version=...)` 将运行时参数和 PLE 缓冲区按 rank 写成 safetensors。使用新目录，每个实例独占一个目录，所有 rank 完成后才允许消费。
- 恢复时传 `action="restore"`。TP2 读取一个 TP4 目录，TP4 还要传入第二个 TP2 目录 `replica_path`，两个副本逐位一致才可合并。[分片逻辑](https://github.com/zpl1n/sglang/blob/0a5a07f0aaffb8b728c25cc5509b68dc0f14c723/python/sglang/srt/weight_sync/qwen4_reshard.py) 分别处理带门控的 Q、KV 副本、GDN、MoE、视觉塔、词表及复制参数。目标用原有存储写入并读回，刷新归一化与卷积缓存。
- 验收使用 `verify_reference=True`。新实例先从相同 checkpoint 独立加载参考权重，再逐项对比从源快照计算出的分片，写入后逐位读回，比较恢复前后及同 TP 实例的贪心 token。任一 rank 出错就放弃该目标实例，所有阶段都通过才写成功报告。真实训练版本若已偏离初始 checkpoint，应以对应版本为参考。

### 单实例原地重分片

```bash
python -m examples.qwen4_rl.tp_inplace \
  --model-path "$MODEL" --sglang-root "$SGLANG" \
  --input-ids "$PROMPT_JSON" --rounds 2 --report tp-inplace.json
```

使用仅有 0–3 号设备的独立昇腾容器。输入是 1 到 1024 个文本 token ID 的 JSON 数组。仅启动一个 TP4 Engine。准备阶段在同四个调度进程内创建 [0, 1] 和 [2, 3] 两个 TP2 子组，分配另一套模型参数存储和独立缓存池。TP2 模型用 dummy 模式初始化，全部分片写入成功后才能推理。两种布局同时占用设备内存。本实验在空闲的纯 TP 引擎上运行，无在途请求。

每次调用 `qwen4_inplace_reshard` 的 `roundtrip` 操作，四个 rank 经原 TP4 通信组分块交换张量，原位写入已分配的目标存储。两组 TP2 在各自上下文生成 4 个 token，然后合回 TP4。每块数据读回校验，合回前还与 TP4 原权重逐位比对。切换过程不导出 CPU 权重快照。发生错误时放弃本次引擎，不发布成功报告。

- `prepare_s` 记录首次组网和分配。每轮 `rpc_s` 包含排空检查、缓存清理、两个方向的转换与核验、TP2 推理和控制通信。`tp4_generate_s` 单独记录返回 TP4 后的生成。
- 逐方向看 `tp4_to_tp2` 和 `tp2_to_tp4` 四个 rank 的 `seconds` 最大值。它们包含校验和设备同步。参与者 PID、参数存储地址、同布局贪心输出、分片数量及每卡写入字节均受检查。
- 该入口在一次独占 RPC 内完成往返。普通调度循环在 RPC 返回后仍使用 TP4。它不提供在线 TP2 请求路由或 KV 迁移，也不改变默认 RL 训练命令。

### 四卡常驻重分片

在独立容器中给上面的实卡命令追加 `--resident-rounds 2`。同一组四张卡先各自启动两个 TP2 副本，再在这四张卡上启动一个 TP4 引擎。三个引擎预热后保持进程和通信组，按两个方向轮流承担推理，每个方向都实际导出、重排、逐位核对并写回权重。两组 TP2 并发操作。每张卡需要同时容纳两种布局的权重及运行时开销，默认限制为 8192 个 KV 缓存 token 和 4096 个上下文 token。

`sessions` 记录初始 PID、调度进程、启动耗时与基线输出。每轮用 `operations` 核对进程身份，分别记录快照 RPC 及生成耗时。`forward_s` 从 TP4 导出开始到两个 TP2 均完成 4 个贪心 token，`reverse_s` 从两份 TP2 并发导出开始到 TP4 完成生成。两项都包含 CPU 快照和逐位校验，排除初始化与轮末文件清理。报告独立于重建模式。若提供训练版本，两份 TP2 原始快照必须保留到验收结束。

### 验证一次 PDT 更新后的权重

在独占的八卡昇腾环境中，可以用同一个容器依次完成同步训练和重分片验收。运行前按下文准备依赖和镜像，设置 `MODEL` 指向 BF16 模型，`DEADLINE` 为带时区的 ISO 截止时间。

```bash
python examples/qwen4_rl/container/a5.py pd-train-cycle --steps 1 \
  --model "$MODEL" --reshard --watch-until "$DEADLINE" --run
```

1. 四个 TP2 实例按 1P3D → 2P2D → 1P3D 生成同一轮的 32 条轨迹，随后执行训练。最后一次权重更新和 KV 恢复完成后，物理槽 0 和 1 各导出一份相同版本的在线权重。导出耗时包含在该步的训练到推理交接时间中。
2. 训练进程退出后，单独重建实例。先检查两份 TP2 逐位一致并恢复为 TP4。每个 rank 均须有文字层投影与预载基座不同。随后 TP4 → 双 TP2 → TP4，每个 TP2 与对应训练快照比较，最终 TP4 与首次恢复出的 TP4 比较。所有写入都要读回，推理输出按相同 TP 比较。这个实验不在线调整进程组。
3. `verification.json` 汇总原有的轨迹、R3 和权重发布验收，另核对两个槽的导出版本、耗时以及 `reshard.json` 的四个阶段。原始快照使用容器私有共享内存，结束时清理。该选项将共享内存上限设为 640 GiB，使用前确认主机有足够可用内存。

## 同轮训练中复用 Mooncake 注册并验证重分片

```bash
python examples/qwen4_rl/container/a5.py pd-train-cycle --steps 1 \
  --model "$MODEL" --profile-switch --reuse-mooncake --reshard \
  --rollout-hccl-default --sync-ipc --watch-until "$DEADLINE" --run
```

`DEADLINE` 使用带时区的 ISO 时间。只在改变角色的 TP2 实例上复用注册。每步两次切换共需 4 份 rank 提交，全部命中，切换期间没有批量注册、注销或回退。交给 Train 前仍需注销，恢复后按真实地址重新注册。Qwen4 同轮训练的权重更新结束请求只提交一次，最多等待 300 秒。失败时不发布新版本。

查看 `switch-profile.json` 的逐次记录和 `verification.json` 的验收结果。分别检查切换、轨迹入批以及训练后权重的 TP4 → 两个 TP2 → TP4 一致性。独立服务的耗时包含健康探针，不能直接当作训练中的切换耗时。

## PD 切换的函数级计时

在 `container/a5.py pd-rebalance` 命令上加 `--profile-switch`，保留原有的模型、工作目录和空闲监控参数。先运行同 TP 的非 PD 参考，再让三个 TP2 实例做三次 `1P2D → 2P1D → 1P2D` 往返。每次切换前后的探针继续校验采样、logprob 和路由。仅切换角色的实例接收 `SGLANG_PD_SWITCH_PROFILE_DIR`。直接运行 `pd_service.py` 时使用 `--switch-mode rebalance --profile-switch --switch-cycles 3`。

在本次服务日志目录查看 `switch-profile.json`。按方向统计切换墙钟、预检、提交和健康检查。函数的 `self_pct` 取每次最后完成提交的 rank 的独占时间之和除以同方向切换总时间。子调用已经扣除，不叠加并行 rank，也不累加父子函数的 `total_s`。`commit_outer_s` 包含调度线程调用前后的等待。各 rank 原始记录在 `switch-profiles/`，控制器时间窗在 `switch-epochs.json`。

`engine.batch_deregister` 和 `engine.batch_register` 统计主机调用耗时。`reregister_bytes` 只计同一次切换里先成功注销又以相同地址和长度注册的区域。地址不落盘，地址相同也不能证明底层分配仍然有效。服务探针完成后才开始计时，结果不包含在途请求排空、训练和权重刷新。

同一台主机上运行 `container/a5.py pd-train-cycle --steps 1 --profile-switch` 可直接量化 RL 过程中的两次切换，也可同时启用 `--reshard`。训练模式从 verl 的路由表开始预检，测量四个实例的版本核对和角色提交，slot 3 的两个 TP rank 提供函数计时。排空时长单列在 `drain_ns`，不计入 `switch_ns`。训练没有额外的 HTTP 健康探针，`health_s` 为零。主机使用同一单调时钟，按版本和阶段关联日志。缺少任一方向、任一 rank 或时间窗重叠都会使验收失败。结果目录下的 `switch-profile.json` 保留逐轮数据，`verification.json` 中的 `switch_profile` 提供按方向的均值。

同一实例再次成为 Prefill 时，原有的 Decode 可能仍缓存旧的 rank 端口。启用角色切换的 Decode 在命中缓存时复查 `/route`，对端代次或地址变更时重新发送 KV 参数。静态且无代次的连接保留原有缓存行为。每次切换后先写入控制器时间窗，再验证全部 P/D 配对。若任一请求失败，已落盘的窗口仅用于排查，不能视为全程通过。

调度器的响应可能早于另一个 TP rank 完成。按 `controller_wall_s` 读取原始控制器耗时，`rank_tail_s` 是最晚 rank 超出提交回包的时间。独立服务的 `health_wall_s` 记录完整健康检查，`health_s` 仅计没有与提交重叠的部分。训练模式没有健康探针。`wall_s` 和函数占比以控制器与所有 rank 都完成为准。任何跨到下一次切换的提交都不能通过校验。

若首次 Prefill 在 TP 集合通信处报错，可在 `pd-train-cycle` 上加 `--prewarm-tp` 做单变量对照。该选项把 SGLang 的 `pre_warm_nccl` 设为真，在每个 rollout TP 组初始化时执行一次小张量 AllReduce。NPU 后端使用 HCCL。预热默认关闭，不改变权重传输方式、角色布局或切换计时起点。记录启动耗时，避免把提前建链误算为端到端加速。

在 `pd-rebalance --profile-switch` 上增加 `--reuse-mooncake`，可用相同的 28 组请求验证 [Mooncake 整批注册复用](mooncake_registration_reuse.md)。该选项默认关闭，仅作用于切换角色的 TP2 实例。报告须证明 12 份 rank 提交全部命中，且切换期间底层注册和注销调用均为零。

## 定位 TP 通信和权重导入故障

在四张独立 NPU 的容器中设 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3`，确保 SGLang 已在 Python 搜索路径中。运行 `python3 examples/qwen4_rl/tp_ipc_probe.py`，由一个四卡发送组分别给两个 TP2 组传递 16 个合成 BF16 张量。每个接收进程检查设备、复制内容和三种大小的 AllReduce。进程共用 NPU 时，默认使用动态端口。加 `--prewarm` 可在 IPC 前额外检查接收组。

用 `tp_ipc_reshard.py --model-path "$MODEL" --sglang-root "$SGLANG" --scratch-dir /dev/shm --report "$REPORT"` 独立检查整模型 IPC 与 TP 转换，沿用训练后重分片的共享内存容量。两份 TP2 各自接收一份手工修改的真实 BF16 投影，按原矩阵逐位核对各分片，再执行 TP4 → 双 TP2 → TP4。此对照不含优化器更新，报告为 `synthetic_ipc`，不能替代训练验收。

八卡 `container/a5.py pd-train-cycle` 支持两个独立选项。使用 `--diagnose-tp` 在权重和 KV 交接的六个边界验证各 TP 组的 1 KiB 和 2 MiB BF16 求和，按 `SGLANG_NPU_TP` 的阶段、设备、rank 和状态定位首个错误。使用 `--sync-ipc` 在释放导入张量前等待 NPU 拷贝完成，便于对照检查跨进程内存生命周期。两项默认关闭，启用后的时延不作为性能基线。

在 `pd-train-cycle` 中加 `--rollout-hccl-default` 可单独清除 P、D 服务进程从训练脚本继承的 `HCCL_OP_EXPANSION_MODE`，由运行时选择通信模式。训练进程和端口配置保持原值。此选项默认关闭。与 `--diagnose-tp` 合用时，逐 rank 检查 `before_release` 的模式是否为 `unset`，再比较首次求和及后续阶段。环境变量为空缺不能证明运行时排除了 AIV，具体路径需核对 HCCL 日志。

## 源码准备

Uni-Agent 维护任务、Gateway、训练入口和端到端验收。[sources.lock.json](sources.lock.json) 按完整 Git 提交锁定两个独立仓库，分支名仅用于首次获取代码。两份源码与 `uni-agent` 目录同级。

| 工作目录 | 锁定提交 | 维护范围 |
| --- | --- | --- |
| `../verl-qwen4` | [zpl1n/verl · 35196fb3](https://github.com/zpl1n/verl/commit/35196fb3f41d66fd31993036a1da8cdd1e5d6c35) | NPU PD 调度、按版本切换角色、R3、权重同步和 MoE 统计 |
| `../sglang` | [zpl1n/sglang · 0a5a07f0](https://github.com/zpl1n/sglang/commit/0a5a07f0aaffb8b728c25cc5509b68dc0f14c723) | Qwen4 BF16 权重重分片、Ascend GDN 精度与 Decode 计算图切换 |

从 Uni-Agent 根目录执行下列命令，在空的同级目录中准备依赖。已有本地修改的工作树应先保存改动。vLLM 对照可省略 SGLang。训练使用独立的 `verl-qwen4`，仓库原有的 `verl` 子模块继续用于兼容性回归。

```bash
branch=publish/qwen4-ascend-rl-pd
git clone --branch "$branch" --single-branch https://github.com/zpl1n/verl.git ../verl-qwen4
git -C ../verl-qwen4 checkout --detach 35196fb3f41d66fd31993036a1da8cdd1e5d6c35
git -C ../verl-qwen4 submodule update --init recipe

git clone --branch "$branch" --single-branch https://github.com/zpl1n/sglang.git ../sglang
git -C ../sglang checkout --detach 0a5a07f0aaffb8b728c25cc5509b68dc0f14c723
```

训练还需在 `../FSDPTurbo` 准备 [Ascend/FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo) 的 `c39973e8d6ed9090dccdd2c4e11a66eee53f7fae` 版本。运行 `--check-sources` 会核对源码目录、远端 URL 和提交号。可以保留上游 `origin`，将 fork 添加为另一个远端。检查过程只读，`modified` 表示有本地改动。

```bash
python3 examples/qwen4_rl/launch.py --check-sources
python3 examples/qwen4_rl/launch.py --dry-run
python3 examples/qwen4_rl/launch.py --backend vllm --dry-run
python3 examples/qwen4_rl/launch.py --pd --dry-run
```

## 运行与验收

使用者需自行提供可信模型和安装好相应后端的镜像。模型使用 `trust_remote_code`，请先审核模型代码。镜像入口应为 Bash，工作目录为 `/ua/uni-agent`，并能通过 `PYTHONPATH` 导入 `/ua/verl-qwen4`、`/ua/uni-agent`、`/ua/FSDPTurbo` 和 SGLang 的 `/ua/sglang/python`。启动脚本将工作区只读挂载到 `/ua`，模型只读挂载到 `/model`，单次运行输出写入 `/results`。SGLang 实卡任务还会检查 3510 算子清单与动态库。

先后执行两个后端的预检、两步训练、独立 PD 对照和 PD 训练。省略 `--run` 可预览。对于共享节点，可为实卡任务增加 `--watch-until "$DEADLINE"`。截止时间采用带时区的 ISO 8601 格式。监控会等待连续三次空闲，在提交前再查一次。发现其他 NPU 进程时只停止本次启动且完整 ID 和名称均已核验的容器，重新等候空闲。

```bash
a5=examples/qwen4_rl/container/a5.py
python3 "$a5" check-vllm --image "$VLLM_IMAGE" --model "$MODEL" --run
python3 "$a5" check-sglang --image "$SGLANG_IMAGE" --model "$MODEL" --run
python3 "$a5" check-kernel --image "$SGLANG_IMAGE" --model "$MODEL" --run
python3 "$a5" vllm --image "$VLLM_IMAGE" --model "$MODEL" --run
python3 "$a5" sglang --image "$SGLANG_IMAGE" --model "$MODEL" --run
python3 "$a5" pd-service --image "$SGLANG_IMAGE" --model "$MODEL" --run
python3 "$a5" pd-train --image "$SGLANG_IMAGE" --model "$MODEL" --run
```

- 三次训练都用同一个 [短任务](smoke.py)。[smoke_data.py](smoke_data.py) 生成 32 条训练题、8 条独立验证题和任务配置。ReAct 单轮计算余数，按可见答案打分，经过 Gateway、Agent runner、TransferQueue 和 GRPO。每步 16 个 prompt，每个采样 2 次，长度上限 256/64，训练两步，关闭恢复、存盘和定期评估。该用例不需要外部沙箱，不覆盖长轨迹、多轮工具和检查点恢复。
- [verify.py](container/verify.py) 从 `console.log` 核验两步梯度、损失、更新时间、路由统计、样本版本跨度和陈旧度。FSDP-Turbo 需打印两轮 eval/train 的 40 层、top-8 回放输入。SGLang 还需看到两个 TP4 副本或 P/D 双端确认发布版本 0、1、2。`verification.json` 保存指标和失败原因，`job-exit-code` 记录容器返回值，`exit-code` 包含验收结果。轨迹写到 `agent/`。这些证据不能单独证明路由值与权重逐元素正确。
- [pd_service.py](pd_service.py) 先运行单个 TP4 对照，回收该服务后再运行 P=0–3、D=4–7，比较生成 1 和 16 个 token 时的输出 ID、专家路由、logprob。结果和三端日志位于 `pd/`。默认报告最大 logprob 差，可单独指定 `--max-logprob-diff`。首 token 交接元数据缺失时须额外检查服务日志。

### 自定义训练任务

[launch.py](launch.py) 复用 `verl-qwen4/examples/ascend_extras/grpo_trainer/run_qwen4_35b_fsdp_turbo.sh`，优先导入锁定的 verl。默认单机 8 卡、生成 TP4、PP1、训练 2 步。默认 [SWE ReAct](../quickstart/training/task_config_react.yaml) 需 veFaaS 和匹配的 Uni-Agent parquet。也可用 `--smoke-dir` 传入上述短任务的目录。SGLang 从完整 checkpoint 加载冻结表并开启 `enable_fp32_lm_head`。vLLM 沿用上游 `dummy` 和首次同步恢复冻结表的逻辑。

```bash
python3 examples/qwen4_rl/launch.py --run --backend sglang \
  --model "$MODEL" --train "$AGENT_TRAIN" --val "$AGENT_VAL" --task-config "$TASK_CONFIG"
```

直接使用 `--run --pd` 时，需设置本机可达的 `SGLANG_HOST_IP` 和可读的 `MC_TENT_CONF`，保持物理卡 0–7 顺序。容器入口按本机地址生成 TENT 配置。仅开放实验性的单机 1P4 + 1D4、DP1、PP1。

## verl 版本选择

原始子模块 `769b3e60` 保留用于兼容性回归。Qwen4 分支基于 [verl 上游 main 的 `3e5ad2c1`](https://github.com/verl-project/verl/commit/3e5ad2c180a480972823d96f3334ef066d336751)，该版本已包含 [#9338](https://github.com/verl-project/verl/pull/9338)。开发和训练请检出上方锁定的 fork 提交。审阅时可直接查看[相对上游基线的改动](https://github.com/zpl1n/verl/compare/3e5ad2c180a480972823d96f3334ef066d336751...35196fb3f41d66fd31993036a1da8cdd1e5d6c35)。

[包重排 #8978](https://github.com/verl-project/verl/pull/8978) 涉及 `utils`、`tools` 和 rollout 引擎路径。现有 `uni_agent/_verl_compat.py` 按需选择两个布局，缺少传递依赖时原样报错。若要回移到原始子模块，按下表拆分，不宜整体 cherry-pick。

| 顺序 | 目标文件和函数（相对锁定的 verl 仓库） | 必须保留的行为 |
| --- | --- | --- |
| 1 | `verl/workers/engine/fsdp/fsdp_turbo_impl.py` 的 `prepare_model_inputs`、`_get_per_tensor_param` | 已有 [#8825](https://github.com/verl-project/verl/pull/8825) 的 vLLM 加载器，先带入 [#9126](https://github.com/verl-project/verl/pull/9126) 的 HF 导出和 [#9102](https://github.com/verl-project/verl/pull/9102) 的 FSDP-Turbo R3。校验路由和 packed token 的 offsets 一致，CP 切片和补齐使用相同位置。 |
| 2 | `transformer_impl.py::_init_language_model`、`fsdp_turbo_impl.py::_build_module`、`_init_language_model`、`_get_hf_export_per_tensor_param` | 使用注册的 `qwen4_moe` 和 `load_frozen_vocab_model`。冻结 Host VP 的 n-gram 表，投影、门和卷积仍训练。常规刷新跳过冻结表，独立 HF 导出包含它。暂不引入训练词表的 #9281。 |
| 3 | `workers/config/model.py::get_hf_head_dtype`、`fsdp_turbo_impl.py::_enable_fp32_projection`、`prepare_model_outputs`、`workers/config/rollout.py::validate_vllm_head_dtype` | 保留 FP32 投影和输出检查，vLLM 校验解析后的 head 精度，SGLang 开启对应选项后还需校验真实 logits 和 logprob。 |
| 4 | `workers/engine/fsdp/utils/checkpoint_manager.py::sync_checkpoint_errors`、`_write_hf_shards` | 只有 rank 0 写分片，其他 rank 继续消费权重流，统一上报 I/O 错误。测试保存、恢复和从 HF 冷启动。 |
| 5 | `workers/rollout/vllm/vllm_async_server.py`、`utils/tokenizer/tokenizer.py::build_multimodal_processor_inputs`、`workers/rollout/utils.py::dedup_image_tokens` | 保留 vLLM 的路由开关和暂停兼容性。计划支持图像时同步迁移 processor 直传 ID、占位符折叠以及 agent_loop 的调用方。 |
| 6 | `utils/profiler/flops_counter.py::_estimate_qwen4_moe_flops` 和 `workers/engine_workers.py` | 统计区分前向和训练，计入 QSA。仅在指标口径一致后做吞吐对比。 |

## 已实现的接口

1. `uni_agent/gateway/session/codec.py::MessageCodec` 与 [Qwen4ContinuousTokenBuilder](../../uni_agent/gateway/session/qwen4.py) 按原始 token ID 处理思考段、控制符和工具参数。增量拼接保留已采样 ID、工具 call ID 和并行结果顺序。显式选择 `multi_turn.format=qwen4`。
2. `uni_agent/framework/entry.py::build_agent_framework` 读取 HF 配置。`framework.py::_align_qwen4_routed_experts` 在写入 TransferQueue 前校验 Qwen4 R3 训练样本的整数类型、层数、top-k 和时间维度。最后一个 token 尚未预测下一个 token 时补 `-1`。全掩码样本没有路由时也保留该列，防止批量合并丢失有效路由。
3. [权重刷新](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/rollout/sglang/sglang_rollout.py) 在 `sglang_rollout.py::ServerAdapter._update_qwen4_ipc` 避开进程外 HTTP 客户端缺少的 `Engine.serialize_tensors_per_rank` 及服务端 `get_parallel()` 上下文。每个 TP 组聚合句柄，等待 HTTP 确认并同步错误，刷新完成才发布版本。只覆盖非量化、无 LoRA/MTP、PP1、DP1、等宽 TP 的 NPU Qwen4 全量更新。已验证双端版本刷新，故障恢复还需单独测试。两个版本发布 RPC 不具备原子回滚能力。
4. [服务暂停与恢复](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/rollout/sglang/sglang_pd_replica.py) 在 `SGLangPDReplica.abort_all_requests` 先停 P，再停所有 D。`resume_generation` 等 D 全部恢复才开放 P，暂停失败需重新暂停。
5. [R3 路由拼接](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/rollout/sglang/utils/pd_routes.py) 在 `SGLangHttpServer._generate_disaggregated` 等待放行，`generate` 返回 P 的专家 ID。`join_pd_outputs` 校验派发和两端版本，按 `prompt_len + output_len - 1` 拼接。**首个生成 token 和它的 logprob 已在 D 返回值中**，只需补回 P 路由，重复拼接 token 会破坏训练对齐。
6. [NPU 拓扑](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/rollout/sglang/sglang_pd_replica.py) 为显式开启的 Qwen4 NPU PD 启动分配两组物理卡，检查节点、TP/DP/PP、网络和设备序号。Ray 回调线程的当前设备可能默认为 0，不能据此判断训练进程的设备。
7. [回放日志](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/workers/engine/fsdp/fsdp_turbo_impl.py) 记录 FSDP-Turbo 每次切换 eval/train 后首个 packed 输入的路由形状。[Ray 初始化](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/trainer/main_ppo.py) 在 `ray.init` 前解析 `oc.env`，把实际模块路径、跟踪开关和 PD 网络变量传给 worker。
8. [MoE 统计](https://github.com/zpl1n/verl/blob/35196fb3f41d66fd31993036a1da8cdd1e5d6c35/verl/trainer/ppo/metric_utils.py) 按每条提示词的实际长度提取 V1 右补齐批次的响应路由，跳过末尾未送回模型的 token。有效位置的非法专家编号仍会触发告警。此改动仅影响指标计算。

## SGLang PD 与两代 NPU 的缺口

在 [锁定版本的 SGLang](https://github.com/zpl1n/sglang/tree/0a5a07f0aaffb8b728c25cc5509b68dc0f14c723/python/sglang/srt) 下沿 `python/sglang/srt` 跟踪。P 和 D 使用同一组 bootstrap host、port 和随机 room。KV、模型运行状态、首 token 元数据和 RL 路由有不同的传输路径，必须分别校验。

| 对象 | 代码位置 | 检查方法 |
| --- | --- | --- |
| KV 页及跨请求状态 | `mem_cache/static_kv_storage.py::_static_state_entries`、`mem_cache/memory_pool.py::_iter_transfer_state_entries`、`disaggregation/utils.py::setup_state_kv_args` | 比较 P/D 的层与 buffer 顺序、页大小、dtype、条目数。`MAMBA` 覆盖 GDN 和 PLE 所需的历史状态。每个请求的卷积、n-gram 历史与训练时冻结的词表权重分开验证。 |
| QSA 未完成压缩的状态 | `mem_cache/qsa_kv_pool.py::get_qsa_pending_state_buf_infos`、`disaggregation/decode.py::state_transfer_payloads` | `QSA_PENDING` 保存请求对应的 K 和 RoPE 位置环形缓冲，覆盖压缩边界前后及部分尾块。 |
| QSA 已压缩状态 | `get_qsa_compressed_state_buf_infos`、`disaggregation/mooncake/conn.py::maybe_send_extra` | `QSA_COMPRESSED` 按 KV 页索引。两类 QSA 都要求索引精确匹配，不允许静默截短或按普通 K/V 对半分。 |
| 首 token 和采样元数据 | `disaggregation/prefill.py::_send_kv`、`disaggregation/decode.py::_commit_transfer_to_req` | 比较短答、长答和首 token 即结束的采样 ID、logprob。专家路由另走 P/D 返回值，参考 [SGLang 路由测试](https://github.com/zpl1n/sglang/blob/0a5a07f0aaffb8b728c25cc5509b68dc0f14c723/test/registered/unit/disaggregation/test_pd_decode_routed_experts.py)。 |

[SGLang PD 文档](https://github.com/zpl1n/sglang/blob/0a5a07f0aaffb8b728c25cc5509b68dc0f14c723/docs/docs/advanced_features/pd_disaggregation.mdx) 描述了两种设备可用的传输组件。下列两种 MemFabric 配置仍需分别实测。公开模型推理和通用 NPU PD 用例不能证明 Qwen4 多轮 RL 正确。

| 环境 | 首轮通信选择 | 待补齐的证据 |
| --- | --- | --- |
| A5，先用 950DT | Mooncake + TENT + MemFabric，参考 `MF_PROTOCOL=device_urma` | 确认容器可加载 `libmf_smem.so`，设备可见性、URMA、实际传输日志和 CANN 算子版本匹配。跑通 BF16 非 PD 后再测相同 TP 的跨卡传输、GDN、PLE、QSA 和权重更新。 |
| A3 | 同一传输栈，参考 `MF_PROTOCOL=device_sdma` | 在实际 A3 节点核对 BF16 算子、Host VP 内存、每卡余量、P/D 拓扑和 SDMA。复跑同一组 token 与路由对照，记录失败点。量化推理数据无法替代本次 BF16 测试。 |

两端需一致配置 `MC_USE_TENT=1`、`ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true` 和可读的 `MC_TENT_CONF`，检查进程日志没有回落至 TCP。另一条 `transfer_backend=ascend` 路径走 `disaggregation/ascend/{conn,transfer_engine}.py`，单独配置 `ASCEND_MF_STORE_URL` 及 `ASCEND_MF_TRANSFER_PROTOCOL`。两条路径的协议名与环境变量须分开。设备和网络地址按实机选择。

### 实卡前后的开发顺序

1. **P0，先验非 PD**。在 `SGLangHttpServer.launch_server` 核对实际加载的 SGLang、NPU 算子、模型映射及冻结表。用相同 checkpoint、相同文本和种子执行 vLLM 与 SGLang 两步训练，比较首步和首次刷权后的 logprob、R3、版本、显存及主存。检查 `ServerAdapter._gather_ipc_request` 绑定的卡与 TP rank 一致。验证 checkpoint 导出后冻结表和 hash buffer 与原始权重逐项相同。
2. **P0，先独立验证 PD 服务**。使用相同模型和 TP 的独立 P、D 及非 PD 服务，开启 `--enable-return-routed-experts`，先关闭 MTP、前缀复用和量化。用 [probe_pd.py](probe_pd.py) 并发请求两端。脚本校验格式、完整路由和 token，对照模式还比较路由字节及最大 logprob 差。服务未返回 P 的首 token 元数据时 `handoff_compared=false`，该项仍需核查。输出相同不能证明底层状态逐字节正确，还需结合两端 transfer 日志检查。
3. **P0，验收 NPU PD 训练**。检查 `SGLangPDReplica.launch_servers` 的映射和各端 bootstrap，在 `sglang_rollout.py::_init_server_adapter` 核对 TP 组。实测暂停期间无派发、双端完成更新、异常后不继续训练旧版本样本。记录真实 Mooncake、MemFabric 和 URMA 传输日志。
4. **P1，回归与扩展**。覆盖长 prompt、多轮工具、压缩和 KV 页边界、缓存命中、取消及重试。在 `managers/scheduler.py::_retract_batches` 下强制触发回收，验证 QSA 与 GDN 在恢复后保持一致。分别跑 10 和 50 步并检查 R3 行数、混合版本、token/logprob 对齐、奖励、吞吐和峰值内存。稳定后再评估异构 TP、跨机、MTP、多模态和可训练 PLE。

```bash
python3 examples/qwen4_rl/probe_pd.py \
  --prefill "$P_URL" --decode "$D_URL" --reference "$NON_PD_URL" \
  --bootstrap-host "$P_HOST" --bootstrap-port "$P_BOOTSTRAP_PORT" \
  --input-ids "$PROMPT_IDS_JSON" --config "$MODEL/config.json" --tokens 16
```

`PROMPT_IDS_JSON` 指向用同一分词器生成的整数数组。端点填写服务根 URL。可省略 `--reference` 做双端自检，建议至少各测一次 `--tokens 1` 和 `--tokens 16`。

## CPU 回归

使用开发环境，在 Uni-Agent 仓执行。`QWEN4_TOKENIZER_PATH` 指向已审阅的模型分词器快照，缺少时会跳过原生一致性测试。`VERL_QWEN4_ROOT` 指定锁定的 verl 目录，用于 Bash 参数展开和 Hydra 合成。测试会拦截训练命令。

```bash
export VERL_QWEN4_ROOT="$PWD/../verl-qwen4"
export QWEN4_TOKENIZER_PATH="$MODEL"
for v in "$PWD/verl" "$VERL_QWEN4_ROOT"; do
  PYTHONPATH="$v:$PWD" python3 -m pytest -q \
    tests/uni_agent/test_verl_compat.py tests/uni_agent/test_qwen4_{launch,probe,smoke,pd_service,container,watch}.py \
    tests/uni_agent/gateway/test_message_codec_qwen4.py \
    tests/uni_agent/framework/test_qwen4_routes_on_cpu.py
done
UA_TEST_RAY_INIT=1 PYTHONPATH="$VERL_QWEN4_ROOT:$PWD" python3 -m pytest -q tests/uni_agent/test_qwen4_launch.py
# 在各自仓库运行后端单元测试。verl 的异步测试依赖 pytest-asyncio。
(cd ../sglang && PYTHONPATH="$PWD/python" python3 -m pytest -q --noconftest \
  test/registered/unit/hardware_backend/npu/test_ascend_gdn_backend.py \
  test/registered/unit/disaggregation/test_pd_role_switch.py)
cd "$VERL_QWEN4_ROOT"
python3 -m pytest -q --noconftest tests/trainer/ppo/test_rollout_moe_lb_metrics_on_cpu.py \
  tests/workers/engine/test_qwen4_r3_trace_on_cpu.py \
  tests/workers/rollout/test_sglang_{npu_pd,pd_lifecycle}_on_cpu.py \
  tests/workers/rollout/rollout_sglang/test_{sglang_pd_routes,qwen4_ipc,pd_switch}_on_cpu.py \
  tests/workers/rollout/rollout_sglang/test_sglang_score_centering_on_cpu.py
```
