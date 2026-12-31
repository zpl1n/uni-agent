"""Synchronous PDT with a single version per batch and one training row per session."""

import time
from collections import Counter

from uni_agent._verl_compat import tensordict_utils as tu
from uni_agent.framework.entry import AgentFrameworkRolloutAdapter
from uni_agent.framework.framework import GatewayAgentFramework
from verl.trainer.ppo.v1.pdt_audit import trace_keys


class PDTAdapter(AgentFrameworkRolloutAdapter):
    @classmethod
    def _build_gateway_manager(cls, *, config, llm_client):
        manager = super()._build_gateway_manager(config=config, llm_client=llm_client)
        arm = config.actor_rollout_ref.rollout.custom.get("qwen4_pdt_policy")
        if arm:
            # Keep control RPCs on the same ingress that owns the PD routing table.
            manager.pdt_registry = llm_client._load_balancer
            manager.pdt_arm = arm
        return manager

    def generate_sequences(self, prompts):
        # Propagate failed sessions instead of silently requesting replacement UIDs.
        return self.generate_sequences_and_wait(prompts)


class PDTFramework(GatewayAgentFramework):
    def _runner_tools_kwargs(self, sample_fields, *, session_index, global_steps):
        tool_args = super()._runner_tools_kwargs(sample_fields, session_index=session_index, global_steps=global_steps)
        ingress = getattr(self, "_pdt_ingress", None)
        if ingress is not None:
            tool_args["pdt"] = {
                "trajectory_id": f"{sample_fields['uid']}_{session_index}_0",
                "version": int(global_steps) - 1,
                "ingress": ingress,
            }
        return tool_args

    async def _run_batch_rollouts(self, prompts, *, global_steps, partition_id, num_sessions=1):
        if partition_id != "train" or len(prompts) != 16 or num_sessions != 2:
            raise ValueError("PDT expects exactly 16 training prompts with two sessions each")
        if getattr(self, "_written", None) is not None:
            raise RuntimeError("Concurrent PDT batches are unsupported")
        keys = [f"{uid}_{session}_0" for uid in tu.get(prompts, "uid") for session in range(num_sessions)]
        if len(keys) != 32 or len(set(keys)) != 32:
            raise ValueError("PDT requires unique prompt UIDs")
        trace_keys("planned", global_steps, keys)
        self._written = []
        try:
            arm = getattr(self.gateway_manager, "pdt_arm", None)
            if arm:
                registry = await self.gateway_manager.pdt_registry.get_server_registry.remote()
                if len(registry) != 1:
                    raise RuntimeError("PDT needs one routing ingress for the four TP2 slots")
                self._pdt_ingress = next(iter(registry.values()))
            started = time.perf_counter_ns()
            stats = await super()._run_batch_rollouts(
                prompts, global_steps=global_steps, partition_id=partition_id, num_sessions=num_sessions
            )
            trace_keys("written", global_steps, self._written)
            if (
                Counter(self._written) != Counter(keys)
                or stats["num_success_outputs"] != 32
                or stats["num_failed_sessions"]
                or stats["num_unfinished_episodes"]
            ):
                raise RuntimeError(
                    f"Incomplete or repeated PDT trajectories at step {global_steps}: "
                    f"written={len(self._written)} unique={len(set(self._written))} "
                    f"missing={len(set(keys) - set(self._written))} "
                    f"failed={stats['num_failed_sessions']} unfinished={stats['num_unfinished_episodes']}"
                )
            if arm:
                version = int(global_steps) - 1
                receipt = await self._pdt_ingress.pdt_event.remote(
                    dict(kind="batch_close", version=version, trajectory_ids=keys)
                )
                expected = dict(version=version, arm=arm, requests=64, trajectories=32, tools=32)
                if not all(receipt.get(key) == value for key, value in expected.items()):
                    raise RuntimeError("PDT batch close did not confirm all trajectories on this policy version")
            elapsed_ns = time.perf_counter_ns() - started
            print(
                f"UA_QWEN4_TRACE event=rollout_batch step={global_steps} rows={len(self._written)} "
                f"elapsed_ns={elapsed_ns}",
                flush=True,
            )
            return stats
        finally:
            self._pdt_ingress = None
            self._written = None

    async def _write_session_trajectories_to_tq(self, **kwargs):
        # Capture actual keys only after TransferQueue acknowledged the write.
        keys = await super()._write_session_trajectories_to_tq(**kwargs)
        self._written.extend(keys)
        return keys
