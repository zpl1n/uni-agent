"""Strict, single-turn rollout adapter for the synchronous PDT experiment only."""

import time
from collections import Counter

from uni_agent._verl_compat import tensordict_utils as tu
from uni_agent.framework.entry import AgentFrameworkRolloutAdapter
from uni_agent.framework.framework import GatewayAgentFramework
from verl.trainer.ppo.v1.pdt_audit import trace_keys


class PDTAdapter(AgentFrameworkRolloutAdapter):
    def generate_sequences(self, prompts):
        # Propagate failed sessions instead of silently requesting replacement UIDs.
        return self.generate_sequences_and_wait(prompts)


class PDTFramework(GatewayAgentFramework):
    async def _run_batch_rollouts(self, prompts, *, global_steps, partition_id, num_sessions=1):
        if partition_id != "train" or len(prompts) != 16 or num_sessions != 2:
            raise ValueError("PDT expects exactly 16 training prompts with two single-turn sessions each")
        if getattr(self, "_written", None) is not None:
            raise RuntimeError("Concurrent PDT batches are unsupported")
        keys = [f"{uid}_{session}_0" for uid in tu.get(prompts, "uid") for session in range(num_sessions)]
        if len(keys) != 32 or len(set(keys)) != 32:
            raise ValueError("PDT requires unique prompt UIDs")
        trace_keys("planned", global_steps, keys)
        self._written = []
        try:
            started = time.perf_counter_ns()
            stats = await super()._run_batch_rollouts(
                prompts, global_steps=global_steps, partition_id=partition_id, num_sessions=num_sessions
            )
            elapsed_ns = time.perf_counter_ns() - started
            trace_keys("written", global_steps, self._written)
            if (
                Counter(self._written) != Counter(keys)
                or stats["num_success_outputs"] != 32
                or stats["num_failed_sessions"]
                or stats["num_unfinished_episodes"]
            ):
                raise RuntimeError(f"Incomplete or repeated PDT trajectories at step {global_steps}")
            print(
                f"UA_QWEN4_TRACE event=rollout_batch step={global_steps} rows={len(self._written)} "
                f"elapsed_ns={elapsed_ns}",
                flush=True,
            )
            return stats
        finally:
            self._written = None

    async def _write_session_trajectories_to_tq(self, **kwargs):
        # Capture actual keys only after TransferQueue acknowledged the write.
        keys = await super()._write_session_trajectories_to_tq(**kwargs)
        self._written.extend(keys)
        return keys
