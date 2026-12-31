# 单轮 RL 内根据工具回流切换 P/D

## 运行范围

八卡四个 TP2 实例共用一个路由入口。槽 0 始终做 Prefill，槽 1、2 始终做 Decode，槽 3 可在两者之间切换。同轮切换只改变角色。训练前恢复 1P3D，训练后四个槽确认下一版策略，再开始下一轮。此路径不做 TP 重分片、在途迁移或半异步训练。

[两轮任务](pdt_tool_task.py) 沿用取余题。模型先给出候选答案，任务执行器调用本地倍数表查询，再把查询结果放入同一会话，请模型复核。两次模型调用真实执行，工具由任务固定触发，延迟按输入设为 0.5 至 1.1 秒。工具结果作为上下文，训练掩码为零。按第二次回答是否完整且正确给 0 或 1 分。这个负载适用于检查回流调度，不能代表任意 ReAct 工具分布。

两轮生成上限分别为 64 和 192 个 token。总响应容量 768 包含两次生成和中间的工具上下文。末轮达到长度上限会记录 `tool_truncated`，整批禁止进入训练，即使队列中已有全部 32 个 ID。

## 运行与策略

使用 [训练入口](container/a5.py) 的 `pd-train-cycle`。准备与 [依赖版本](sources.lock.json) 匹配的本地镜像和模型。确认八卡空闲后，每次只运行一组。下例把 `ARM` 设为预测策略。

```bash
ARM=predict
python examples/qwen4_rl/container/a5.py pd-train-cycle \
  --image "$IMAGE" --model "$MODEL" --steps 2 --pdt-policy "$ARM" \
  --profile-switch --reuse-mooncake --rollout-hccl-default \
  --compare-decode --decode-graph --run
```

| ARM | 决策依据 |
| --- | --- |
| `fixed1` | 全程 1P3D |
| `fixed2` | 首次派发前进入 2P2D，训练前恢复 |
| `backlog` | 当前已排队的请求、长度与输出估计、排空及双向切换成本 |
| `predict` | 同一成本模型，额外使用尚未返回的工具以及已完成的同类工具耗时和长度历史 |

省略 `--pdt-policy` 仍运行原单轮任务与 8 / 16 / 8 脚本。四个策略组应使用相同模型、输入、种子、并发、图模式和训练步数。固定组的初始布局与训练前恢复计入实际耗时。

## 关键接口

- [PDTFramework](pdt.py) 将轨迹 ID、实际权重版本及单一入口传给任务。训练步从 1 开始，模型版本从 0 开始。每个模型请求携带 `pdt_request`，含 `trajectory_id`、`version`、`turn_id` 和 `last_turn`。路由端在调用引擎之前移除这些字段。
- 任务通过 `pdt_event` 上报 `tool_start`、`tool_end` 或 `tool_cancel`。开始时只提供已知前缀长度和工具标识，下一轮请求入队后再观测真实增加的 token 数。等待期间也可重估决策。失败或取消会阻止该批训练。
- [PDTPolicy](pdt_policy.py) 独立跟踪请求、工具和已完成历史。默认速率和方向成本为初始估计值。可通过 rollout 自定义配置 `qwen4_pdt_policy_config` 设置 `config`、`forward_s`、`reverse_s`，或注入四槽 TP2 的 `calibration` 与对应 `concurrency`。六卡标定不适用。
- [verl 路由](https://github.com/zpl1n/verl/blob/69be9d3393a823097d2c0ea4becd90af9016c13e/verl/workers/rollout/sglang/utils/pd_switch.py) 按权重版本与布局序号核对决策。变更前关闭准入，排空后重新决策。四槽均预检，只有移动槽变更角色。提交状态不明时停止派发。
- 每步 16 题、每题 2 条轨迹，应有 64 次模型请求、32 次成功查询、32 条完整轨迹。TransferQueue 写入确认后才发送 `batch_close`，核对 ID 集合、请求终态和在途数量。缺少关闭回执时禁止交给 Train。

## 如何读结果

[验收器](container/pdt_report.py) 按版本对齐 `pdt_decision`、`pdt_switch`、`pd_pair`、`pdt_closed` 和每个训练阶段的轨迹 ID。支持无切换、重复往返和切换后尚未派发就恢复的情况。核对 `verification.json` 的 `issues` 为空、每步 `membership` 中丢失和重复入批均为零、R3 与 IPC 发布完整。`switch-profile.json` 分开记录排空和实际切换。没有切换的组没有切换耗时样本。

先看 `pdt.all_steps.trajectories_per_s`，它用成功入批的完整轨迹数除以训练步耗时总和。另报容器墙钟、分步耗时、奖励及生成长度。`forecast_switches` 仅统计预测与同一时刻积压决策不同且真正改变了布局的次数。还要检查新布局是否实际服务请求。少量冒烟轮次供功能验收，正式性能结论需平衡四组运行顺序并重复配对，同时比较较优固定组与积压组。
