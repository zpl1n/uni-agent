"""Check mounted Qwen4 tensors, model registration and runtime imports before GRPO."""

import argparse
import importlib
import json
import os
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path


def check_manifest(root, arch="3510"):
    manifest = json.loads((root / "_build_manifest.json").read_text())
    expected = {
        "sgl_cann_recipes_infer",
        "sgl_ops_transformer",
        "sgl_ops_transformer_experimental",
        "sgl_ops_transformer_dsv4",
    }
    names = {entry["name"] for entry in manifest["third_party"]}
    if arch == "2201":
        expected.remove("sgl_cann_recipes_infer")
    elif arch != "3510":
        raise ValueError(f"Unknown operator architecture {arch}")
    if manifest["arch_version"] != arch or manifest["selection_kind"] != "all" or names != expected:
        raise RuntimeError(f"Incomplete Ascend {arch} operator build at {root}")
    for item in manifest["third_party"]:
        vendor = root / "_cann/vendors" / item["vendor_directory"]
        if not (vendor / "op_api/lib/libcust_opapi.so").is_file():
            raise RuntimeError(f"Missing CANN vendor library at {vendor}")
    return {"arch": manifest["arch_version"], "operators": len(manifest["operators"]), "dependencies": sorted(names)}


def check_kernel(devices, arch="3510"):
    dist = metadata.distribution("sgl-kernel-npu")
    root = Path(dist.locate_file("sgl_kernel_npu")).resolve()
    info = check_manifest(root, arch)
    if devices:
        # Let the package register its bundled CANN vendors before the first NPU call.
        loaded = importlib.import_module("sgl_kernel_npu")
        active = Path(loaded.__file__).resolve().parent
        if active != root:
            # A3 may overlay Python/Triton sources in a temporary user site.
            native = ("_build_manifest.json", "lib/libsgl_kernel_npu.so", "_cann")
            if arch != "2201" or not all((active / path).samefile(root / path) for path in native):
                raise RuntimeError(f"Unexpected kernel import: {loaded.__file__}")
    else:
        # Python module initialization probes the device. Check the shared object separately.
        import torch
        import torch_npu  # noqa: F401

        torch.ops.load_library(str(root / "lib/libsgl_kernel_npu.so"))
    return dict(info, version=dist.version, wheel_sha256=os.getenv("UA_KERNEL_SHA256"))


def check_checkpoint(model):
    """Read the safetensors headers without materializing the model or allocating HBM."""
    from safetensors import safe_open

    mapping = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shards = set(mapping.values())
    dtypes = Counter()
    seen = set()
    ple = 0
    for name in sorted(shards):
        path = model / name
        if not path.resolve().is_relative_to(model.resolve()):
            raise ValueError(f"Shard outside checkpoint directory: {name}")
        with safe_open(path, framework="pt", device="cpu") as weights:
            for key in weights.keys():
                if mapping.get(key) != name or key in seen:
                    raise ValueError(f"Unexpected index entry for {key} in {name}")
                seen.add(key)
                tensor = weights.get_slice(key)
                dtype = tensor.get_dtype()
                dtypes[dtype] += 1
                if ".ngram_embedding.shard_" in key:
                    if dtype != "BF16" or len(tensor.get_shape()) != 2:
                        raise ValueError(f"Expected a BF16 PLE matrix for {key}")
                    ple += 1
    if seen != set(mapping) or ple != 128:
        raise ValueError(f"Missing {len(set(mapping) - seen)} tensors, found {ple} PLE matrices (expected 128)")
    return dict(tensors=len(seen), shards=len(shards), dtypes=dict(dtypes), ple_matrices=ple)


def check_devices(npu):
    count = npu.device_count()
    if count != 8 or not npu.is_available():
        print(f"NPU runtime not ready: visible devices={count}, expected 8 usable devices", flush=True)
        raise SystemExit(75)
    names = [npu.get_device_name(i) for i in range(count)]
    print(f"NPU runtime ready: {names}", flush=True)
    return names


def check_a3_training_ops():
    """Resolve the AscendC and Triton calls used by the Qwen4 training path."""
    required = {
        "fla_npu.ops.ascendc": (
            "causal_conv1d", "causal_conv1d_bwd", "chunk_gated_delta_rule_fwd", "chunk_gated_delta_rule_bwd",
        ),
        "mindspeed_ops.api.triton.utils": ("autocast_custom_bwd", "autocast_custom_fwd", "input_guard"),
        "mindspeed_ops.api.triton.l2norm": ("l2norm_fwd", "l2norm_bwd"),
    }
    for name, symbols in required.items():
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            raise RuntimeError(f"A3 Qwen4 training requires {name}. Check the FLA NPU and MindSpeed-Ops wheels.") from exc
        missing = [symbol for symbol in symbols if not callable(getattr(module, symbol, None))]
        if missing:
            raise RuntimeError(f"Missing training operators from {name}: {', '.join(missing)}")
    # The Python wrappers defer opening the native library until the first call.
    importlib.import_module("fla_npu.ops.ascendc._stable").load()
    return required


def check_imports(backend, devices):
    modules = [
        "torch",
        "torch_npu",
        "transformers",
        "ray",
        "tensordict",
        "transfer_queue",
        "verl",
        "fsdp_turbo",
        "uni_agent.framework.entry",
        "verl.trainer.main_ppo",
        "verl.workers.engine.fsdp.fsdp_turbo_impl",
    ]
    if backend == "vllm":
        modules.extend(["vllm", "vllm_ascend", "vllm_ascend.vllm_ascend_C"])
        if devices:
            modules.append("verl.workers.rollout.vllm.vllm_async_server")
    else:
        modules.extend(["sglang", "mooncake.engine", "memfabric_hybrid", "torch_memory_saver"])
        if devices:
            modules.extend(
                [
                    "sgl_kernel_npu",
                    "sglang.srt.hardware_backend.npu.attention.qsa",
                    "sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend",
                    "verl.workers.rollout.sglang.async_sglang_server",
                    "verl.workers.rollout.sglang.sglang_rollout",
                ]
            )
    versions = {}
    for module in modules:
        loaded = importlib.import_module(module)
        versions[module] = str(getattr(loaded, "__version__", None) or loaded.__file__)
        if devices and module == "torch_npu":
            # QSA imports the operator registry, which probes the SoC immediately.
            versions["devices"] = check_devices(sys.modules["torch"].npu)
    for module, folder in [("verl", "verl-qwen4"), ("fsdp_turbo", "FSDPTurbo"), ("sglang", "sglang")]:
        if module in modules and not Path(sys.modules[module].__file__).resolve().is_relative_to(Path("/ua") / folder):
            raise RuntimeError(f"Unexpected {module} import path: {sys.modules[module].__file__}")
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("vllm", "sglang"), required=True)
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", action="store_true", help="also load modules requiring live NPU hardware")
    parser.add_argument("--kernel", action="store_true", help="verify the operator wheel and load its native library")
    parser.add_argument("--kernel-arch", choices=("3510", "2201"), default="3510")
    args = parser.parse_args()
    report = {
        "backend": args.backend,
        "hardware_check": args.devices,
        "cann": str(Path("/usr/local/Ascend/cann").resolve()),
    }
    if args.kernel:
        report["kernel"] = check_kernel(args.devices, args.kernel_arch)
        if args.devices and args.kernel_arch == "2201":
            report["training_ops"] = check_a3_training_ops()
    report["imports"] = check_imports(args.backend, args.devices)
    if args.devices and args.kernel and args.kernel_arch == "2201":
        if not all("910" in name for name in report["imports"]["devices"]):
            raise RuntimeError("Expected Ascend 910 devices for the A3 operators")
    report["checkpoint"] = check_checkpoint(args.model)
    from fsdp_turbo.models.utils import get_model_by_name
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if config.model_type != "qwen4_moe" or getattr(config, "quantization_config", None):
        raise ValueError("Expected non-quantized Qwen4 MoE")
    report["turbo_model"] = get_model_by_name(config.model_type).__name__
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    question = "What is the remainder when 1234 is divided by 3? Reply with just the digit."
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True, reasoning_effort="off"
    )
    report["tokenizer"] = type(tokenizer).__name__
    report["prompt_tokens"] = len(ids)
    report["python"] = sys.version.split()[0]
    report["visible"] = os.getenv("ASCEND_RT_VISIBLE_DEVICES")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "prompt.json").write_text(json.dumps(ids))
    (args.output / "preflight.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
