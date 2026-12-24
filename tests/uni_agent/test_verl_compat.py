"""Check both verl package layouts without loading Ray or vLLM."""

from types import ModuleType

import pytest

from uni_agent import _verl_compat

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.mark.parametrize("new_layout", [False, True])
def test_moved_imports_are_lazy(monkeypatch, new_layout):
    tools = "verl.experimental.agent_loop.tools" if new_layout else "verl.tools"
    tensors = "verl.utils.tensor" if new_layout else "verl.utils"
    schemas = ModuleType(f"{tools}.schemas")
    schemas.OpenAIFunctionToolSchema = object()
    tu = ModuleType(f"{tensors}.tensordict_utils")
    modules = {schemas.__name__: schemas, tu.__name__: tu}
    calls = []

    def load(path):
        calls.append(path)
        if path not in modules:
            raise ModuleNotFoundError(name="verl.tools" if path == "verl.tools.schemas" else path)
        return modules[path]

    monkeypatch.setattr(_verl_compat, "import_module", load)
    assert _verl_compat.OpenAIFunctionToolSchema is schemas.OpenAIFunctionToolSchema
    assert calls == (["verl.tools.schemas", schemas.__name__] if new_layout else [schemas.__name__])
    assert _verl_compat.tensordict_utils is tu


def test_missing_dependency_is_reported_without_retry(monkeypatch):
    def load(path):
        assert path == "verl.workers.rollout.vllm_rollout.vllm_async_server"
        raise ModuleNotFoundError(name="vllm")

    monkeypatch.setattr(_verl_compat, "import_module", load)
    with pytest.raises(ModuleNotFoundError) as error:
        _ = _verl_compat.vLLMHttpServer
    assert error.value.name == "vllm"
