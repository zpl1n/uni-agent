"""Register a sandbox-free task in every Ray worker that resolves this module's run_task."""

from uni_agent.agents.react.agent import ReActConfig
from uni_agent.framework.task_runner import run_task
from uni_agent.tasks import Task, TaskConfig, TaskResult
from uni_agent.tasks.registry import register_task

from .smoke_data import TASK_NAME

# Re-export the standard runner so the Gateway session and reward flow stay unchanged.
__all__ = ["run_task"]


class RemainderConfig(TaskConfig):
    sandbox: None = None
    agent: ReActConfig


@register_task(TASK_NAME)
class RemainderTask(Task):
    """Score only the visible, complete answer from one ReAct call to the policy."""

    config_model = RemainderConfig

    async def run(self) -> TaskResult:
        metadata = self.config.metadata
        expected = str(metadata["dividend"] % metadata["divisor"])
        result = await self.build_agent().run(sandbox=None, messages=self.config.prompt)
        # ReAct keeps a partial transcript on transport errors. Surface these as
        # failed sessions instead of training on them as incorrect answers.
        if error := result.info.get("error"):
            raise RuntimeError(f"Qwen4 smoke generation failed: {error}")
        if not result.transcript or result.transcript[-1]["role"] != "assistant":
            raise RuntimeError("Qwen4 smoke generation returned no assistant message")
        answer = result.transcript[-1]["content"].strip()
        score = float(result.finished is True and answer == expected)
        return TaskResult(reward=score, accuracy=score, finished=result.finished)
