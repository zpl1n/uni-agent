"""Exercise the offline example with the real dataset, ReAct, Gateway and DAPO on CPU."""

from types import SimpleNamespace

import datasets
import httpx
import numpy as np
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from examples.qwen4_rl.smoke_data import write_data
from tests.uni_agent.gateway.test_message_codec_qwen4 import _Tokenizer
from tests.uni_agent.support import FakeTokenizer
from uni_agent.agents.react.model import OpenAICompatibleChatModel
from uni_agent.framework.framework import _materialize_runner, _trajectory_to_reward_dataproto
from uni_agent.framework.task_runner import score_from_runner_result
from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.gateway import _GatewayActor
from verl.experimental.reward_loop.reward_manager import DAPORewardManager
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.workers.rollout.replica import TokenOutput

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_smoke_splits(tmp_path):
    write_data(tmp_path)
    train = pq.read_table(tmp_path / "train.parquet").to_pylist()
    val = pq.read_table(tmp_path / "val.parquet").to_pylist()
    assert (len(train), len(val)) == (32, 8)
    assert len({row["prompt"][0]["content"] for row in train + val}) == 40
    for row in train + val:
        meta = row["extra_info"]["tools_kwargs"]["task"]["metadata"]
        assert row["reward_model"]["ground_truth"] == str(meta["dividend"] % meta["divisor"])
    with pytest.raises(FileExistsError):
        write_data(tmp_path)
    with pytest.raises(ValueError):
        write_data(tmp_path, train_rows=0)


@pytest.fixture
def smoke_task(tmp_path, monkeypatch):
    write_data(tmp_path, train_rows=2, val_rows=1)

    # Read the actual Parquet files in memory without writing a Hugging Face cache.
    def load_dataset(format, *, data_files):
        assert format == "parquet"
        return {"train": datasets.Dataset(pq.read_table(data_files))}

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    data = RLHFDataset(
        str(tmp_path / "train.parquet"),
        tokenizer=FakeTokenizer(),
        config=OmegaConf.create({"return_raw_chat": True, "filter_overlong_prompts_workers": None}),
    )
    sample = data[0]
    assert sample["raw_prompt"] == sample["prompt"]
    assert sample["agent_name"] == "task"
    runner = _materialize_runner(
        "examples.qwen4_rl.smoke.run_task",
        {"task_config_path": str(tmp_path / "task.yaml"), "model_name": "Qwen4-35B-A3B"},
    )
    return runner, sample


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer,stop,score",
    [(" 1\n", "completed", 1), ("2", "completed", 0), ("1 or 2", "completed", 0), ("1", "length", 0)],
)
async def test_gateway_to_reward(smoke_task, answer, stop, score, monkeypatch):
    runner, sample = smoke_task
    assert sample["reward_model"]["ground_truth"] == "1"
    monkeypatch.setenv("UNI_AGENT_GATEWAY_BIND_ADDRESS", "127.0.0.1")
    config = GatewayActorConfig(
        tokenizer=_Tokenizer(), hf_model_type="qwen4_moe", apply_chat_template_kwargs={"reasoning_effort": "off"}
    )
    ids = [*map(ord, answer), 4]  # The CPU tokenizer's <|im_end|> is 4.

    async def generate(*, prompt_ids, **kwargs):
        routes = np.ones((len(prompt_ids) + len(ids) - 1, 3, 2), dtype=np.int32)
        return TokenOutput(token_ids=ids, log_probs=[-0.5] * len(ids), routed_experts=routes, stop_reason=stop)

    gateway = _GatewayActor(config, SimpleNamespace(generate=generate))
    gateway._server_base_url = "http://test"
    session = await gateway.create_session("smoke", sampling_params={"logprobs": True})

    async def post(model, body):
        assert body == {"messages": sample["raw_prompt"], "model": "Qwen4-35B-A3B"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gateway._app)) as client:
            response = await client.post(f"{model.base_url}/chat/completions", json=body)
            return response.raise_for_status().json()

    monkeypatch.setattr(OpenAICompatibleChatModel, "_post_chat_completion", post)
    result = await runner(session=session, raw_prompt=sample["raw_prompt"], tools_kwargs=sample["tools_kwargs"])
    assert result.finished == (stop == "completed")
    (trajectory,) = await gateway.finalize_session(session.session_id)
    assert trajectory.response_ids == ids
    assert trajectory.response_logprobs == [-0.5] * len(ids)
    assert trajectory.routed_experts.shape == (len(trajectory.prompt_ids) + len(ids) - 1, 3, 2)
    manager = DAPORewardManager(OmegaConf.create({"reward": {}}), FakeTokenizer(), score_from_runner_result)
    reward = await manager.run_single(_trajectory_to_reward_dataproto(trajectory, sample, result))
    assert reward["reward_score"] == reward["reward_extra_info"]["acc"] == score


@pytest.mark.asyncio
async def test_failed_generation_is_not_scored(smoke_task, monkeypatch):
    runner, sample = smoke_task

    async def fail(*args):
        raise RuntimeError("gateway failure")

    monkeypatch.setattr(OpenAICompatibleChatModel, "_post_chat_completion", fail)
    with pytest.raises(RuntimeError, match="gateway failure"):
        await runner(
            session=SimpleNamespace(base_url="http://test/sessions/smoke/v1"),
            raw_prompt=sample["raw_prompt"],
            tools_kwargs=sample["tools_kwargs"],
        )
