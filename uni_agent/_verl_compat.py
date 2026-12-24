"""Resolve verl imports across the package reorganization in verl#8978.

Keep the imports lazy so using a logger or tokenizer never loads the vLLM server.
"""

from importlib import import_module

_IMPORT_UTILS = ("verl.utils.import_utils", "verl.utils.misc.import_utils")
_VLLM_SERVER = ("verl.workers.rollout.vllm_rollout.vllm_async_server", "verl.workers.rollout.vllm.vllm_async_server")
_MODULES = {
    "load_class_from_fqn": _IMPORT_UTILS,
    "load_extern_object": _IMPORT_UTILS,
    "tq": ("verl.utils.transferqueue_utils", "verl.utils.misc.transferqueue_utils"),
    "tensordict_utils": ("verl.utils.tensordict_utils", "verl.utils.tensor.tensordict_utils"),
    "compute_position_id_with_mask": ("verl.utils.model", "verl.utils.tensor.model"),
    "is_valid_ipv6_address": ("verl.utils.net_utils", "verl.utils.distributed.net_utils"),
    "RLInsightLogger": ("verl.utils.tracking", "verl.utils.logger.tracking"),
    "RolloutTraceConfig": ("verl.utils.rollout_trace", "verl.utils.logger.rollout_trace"),
    "initialize_tools_from_config": ("verl.tools.tool_registry", "verl.experimental.agent_loop.tools.tool_registry"),
    "OpenAIFunctionToolSchema": ("verl.tools.schemas", "verl.experimental.agent_loop.tools.schemas"),
    "vLLMHttpServer": _VLLM_SERVER,
    "vLLMReplica": _VLLM_SERVER,
}


def __getattr__(name: str):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    old, new = _MODULES[name]
    try:
        module = import_module(old)
    except ModuleNotFoundError as exc:
        # Retry only if the requested module or its parent moved. Surface missing dependencies.
        if not exc.name or not (exc.name == old or old.startswith(exc.name + ".")):
            raise
        module = import_module(new)
    return module if name == "tensordict_utils" else getattr(module, name)
