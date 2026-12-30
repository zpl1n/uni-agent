# Qwen4 原地重分片与 PD 切换

在独占的八张 NPU 上启动两个 SGLang Engine，每个 Engine 的四个调度进程常驻。基准使用固定 BF16 权重和真实文本 token，适合验证空闲边界的切换开销。

| 布局 | 卡 0、1 | 卡 2、3 | 卡 4、5 | 卡 6、7 |
|---|---|---|---|---|
| 一对 TP4 | P | P | D | D |
| 两对 TP2 | D | P | P | D |

TP4 时，一条请求在四张 P 卡与四张 D 卡之间传输状态。拆分后，两条同形状请求分别沿 4、5 → 0、1 和 2、3 → 6、7 传输。每次变更都在原设备上写入目标权重，两个 Engine 确认同一版本和布局后才接收新请求。两套权重存储和 Mooncake 传输缓冲均驻留，需要为每卡两套权重、KV 池和临时桶预留内存。

```bash
python examples/qwen4_rl/tp_pd_bench.py \
  --model-path "$MODEL" --sglang-root "$SGLANG_ROOT" \
  --input-ids "$PROMPT_JSON" --rounds 4 --output "$NEW_OUTPUT"
```

输入为 1 至 1024 个文本 token ID 的 JSON 数组。输出目录必须是新目录。需使用版本锁内的 SGLang 和支持 device_sdma 的 Mooncake。控制面只通过私有本机目录交换就绪记录和传输描述，状态通过 Mooncake 传输。P 侧生成首 token，D 侧导入 KV、QSA、GDN 和 PLE 状态后执行三步解码。每条输出与独立 TP4 贪心生成比较。

## 测量与校验

1. 启动、预分配和 TP4 基线随后进行一次逐参数校验往返，再预热一次无读回的往返。
2. 正式运行每个方向各四次。AllGather 按数据类型和副本布局合桶，默认每个发送桶 128 MiB。计时阶段保留源副本按桶比对，跳过逐参数目标读回和传输状态的主机校验。
3. 最后重复完整校验。校验轮对目标参数逐项读回，反向写入前还检查 TP4 参考权重。只有前后验证、各 rank 身份、每次传输和输出都通过，才发布汇总。

`steps.jsonl` 保存每步的原始证据。`summary.json` 中的 `wall_s` 从控制器发出切换指令起，到所有新 PD 配对的四个 token 返回为止，含缓存清理、重分片、同步、真实请求和控制通信。`transfer_s` 和 `pd_s` 分别取八个 rank 的阶段最大值，不应直接相加。计时不含启动、在途请求迁移、训练权重刷新或 HTTP 路由器变更。该路径用于独占 Engine RPC 验证，普通调度循环仍绑定 TP4。
