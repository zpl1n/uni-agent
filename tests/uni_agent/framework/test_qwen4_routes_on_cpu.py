"""Qwen4 rollout replay must survive Gateway trajectory batching into TransferQueue."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from uni_agent.framework import entry
from uni_agent.gateway.session import Trajectory

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _framework(monkeypatch, *, model_type="qwen4_moe", mode="R3", enabled=False, mask_unfinished=False):
    hf_config = SimpleNamespace(
        model_type=model_type, text_config=SimpleNamespace(num_hidden_layers=3, num_experts_per_tok=2)
    )
    monkeypatch.setattr(
        entry, "omega_conf_to_dataclass", lambda _: SimpleNamespace(hf_config=hf_config, processor=None)
    )
    agent_framework = {
        "agent_runners": {"task": {"runner_fqn": "unused.task", "dispatch_mode": "ray_task"}},
        "mask_unfinished_episode": mask_unfinished,
    }
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {},
                "actor": {"fsdp_config": {"router_replay": {"mode": mode}}},
                "rollout": {
                    "enable_rollout_routing_replay": enabled,
                    "custom": {"agent_framework": agent_framework},
                },
            }
        }
    )
    return entry.build_agent_framework(config=config, gateway_manager=None)


async def _write(framework, trajectories):
    await framework._write_session_trajectories_to_tq(
        trajectories=trajectories, sample_fields={}, uid="s", session_index=0, global_steps=1, partition_id="train"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "enabled"), [("R3", False), ("disabled", True)])
async def test_qwen4_replay_preserves_mixed_session(monkeypatch, fake_tq, mode, enabled):
    framework = _framework(monkeypatch, mode=mode, enabled=enabled, mask_unfinished=True)
    routes = np.arange(24, dtype=np.int16).reshape(4, 3, 2)
    full = torch.arange(18).reshape(3, 3, 2)
    await _write(
        framework,
        [
            Trajectory([1, 2], [3, 4, 5], [1, 0, 1], num_turns=2, routed_experts=routes),
            Trajectory([6], [7], [1], finished=False),
            Trajectory([8], [9, 10], [1, 1], routed_experts=full),
        ],
    )
    batch = fake_tq.batch_puts[0]
    assert batch["keys"] == ["s_0_0", "s_0_1", "s_0_2"]
    fields = batch["fields"]
    experts = fields["routed_experts"]
    assert experts.ndim == 4
    assert experts.offsets().tolist() == fields["input_ids"].offsets().tolist() == [0, 5, 7, 10]
    assert experts.dtype == torch.int32
    assert torch.equal(experts.values()[:4], torch.from_numpy(routes))
    assert (experts.values()[4:7] == -1).all()
    assert torch.equal(experts.values()[7:], full)
    assert fields["loss_mask"].values().tolist() == [1, 0, 1, 0, 1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_routes",
    [
        None,
        torch.ones(3, 3, dtype=torch.int32),
        torch.ones(2, 3, 2, dtype=torch.int32),
        torch.ones(5, 3, 2, dtype=torch.int32),
        torch.ones(3, 4, 2, dtype=torch.int32),
        torch.ones(3, 3, 1, dtype=torch.int32),
        torch.ones(3, 3, 2, dtype=torch.float32),
    ],
)
async def test_qwen4_rejects_incomplete_replay_before_batch_write(monkeypatch, fake_tq, bad_routes):
    framework = _framework(monkeypatch)
    with pytest.raises(ValueError, match="routed_experts"):
        await _write(
            framework,
            [
                Trajectory([1], [2], [1], routed_experts=torch.ones(1, 3, 2, dtype=torch.int32)),
                Trajectory([3, 4], [5, 6], [1, 1], routed_experts=bad_routes),
            ],
        )
    assert not fake_tq.batch_puts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_type", "mode", "enabled"),
    [("other", "R3", True), ("qwen4_moe", "disabled", False), ("qwen4_moe", "R2", False)],
)
async def test_optional_routes_remain_optional(monkeypatch, fake_tq, model_type, mode, enabled):
    framework = _framework(monkeypatch, model_type=model_type, mode=mode, enabled=enabled)
    await _write(framework, [Trajectory([1], [2], [1])])
    assert "routed_experts" not in fake_tq.batch_puts[0]["fields"]
