"""CPU oracle for Qwen4 TP4 -> two TP2 replicas -> TP4, using indexed HF weights."""

import argparse
import importlib.util
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open


def load_resharder(root):
    if root is None:
        from sglang.srt.weight_sync.qwen4_reshard import reshard_parameter

        return reshard_parameter
    path = root / "python/sglang/srt/weight_sync/qwen4_reshard.py"
    spec = importlib.util.spec_from_file_location("qwen4_reshard", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.reshard_parameter


def indexed_sizes(root, index):
    """Read only the safetensors headers, including for excluded weights."""
    by_file = defaultdict(list)
    for key, filename in index.items():
        by_file[filename].append(key)
    sizes = {}
    for filename, keys in by_file.items():
        with (root / filename).open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length <= 100_000_000:
                raise ValueError(f"Invalid header length in {filename}")
            header = json.loads(f.read(length))
        for key in keys:
            start, end = header[key]["data_offsets"]
            sizes[key] = end - start
    return sizes


def runtime_name(key):
    return (
        key.replace("model.language_model.", "model.")
        .replace(".self_attn.", ".")
        .replace("model.visual.", "visual.")
        .replace(".attn.qkv.", ".attn.qkv_proj.")
        .replace(".mlp.experts.gate_up_proj", ".mlp.experts.w13_weight")
        .replace(".mlp.experts.down_proj", ".mlp.experts.w2_weight")
    )


def groups(index, skip_ple, excluded):
    """Pair checkpoint tensors before independently slicing their logical projections."""
    packed = {
        "qkv_proj": ("q_proj", "k_proj", "v_proj"),
        "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
        "in_proj_ba": ("in_proj_b", "in_proj_a"),
        "gate_up_proj": ("gate_proj", "up_proj"),
    }
    names, tables = {}, defaultdict(dict)
    for key in index:
        name = runtime_name(key)
        shard = re.fullmatch(r"(.+\.ngram_embedding)\.shard_(\d+)\.weight", name)
        if name.startswith(("mtp.", "model.mtp.")):
            excluded["mtp"].append(key)
        elif name.endswith((".rotary_emb.inv_freq", ".token_lookup")) or ".hashstats_" in name:
            excluded["ignored_by_loader"].append(key)
        elif shard:
            if skip_ple:
                excluded["static_ple_table"].append(key)
            else:
                tables[shard[1] + ".weight"][int(shard[2])] = key
        elif name in names:
            raise ValueError(f"Duplicate runtime tensor {name}")
        else:
            names[name] = key

    jobs = []

    def layer_order(name):
        layer = re.match(r"model\.layers\.(\d+)\.", name)
        return (int(layer[1]) if layer else -1, name)

    for name in sorted(names, key=layer_order):
        if name not in names:
            continue
        prefix, _, leaf = name.removesuffix(".weight").rpartition(".")
        for fused, pieces in packed.items():
            if leaf in pieces and name.endswith(".weight") and not name.startswith("visual."):
                keys = [names.pop(f"{prefix}.{part}.weight") for part in pieces]
                jobs.append((f"{prefix}.{fused}.weight", keys))
                break
        else:
            jobs.append((name, [names.pop(name)]))
    # Each consecutive group of four files forms an independent vocabulary interval.
    # Avoid ever materializing the entire pinned host table.
    for name, shards in sorted(tables.items()):
        if sorted(shards) != list(range(len(shards))):
            raise ValueError(f"Non-contiguous shard numbers for {name}")
        for start in range(0, len(shards), 4):
            jobs.append((name, [shards[i] for i in range(start, min(start + 4, len(shards)))]))
    return jobs


def logical_parts(name, tensors, cfg):
    """Return the logical HF projections, partition axis and replicated-KV head count."""
    weight = tensors[0]
    if name.startswith("visual."):
        if name.endswith((".attn.qkv_proj.weight", ".attn.qkv_proj.bias")):
            return weight.chunk(3, dim=0), 0, None
        if name.endswith(("linear_fc1.weight", "linear_fc1.bias", "pos_embed.weight")):
            return tensors, 0, None
        if name.endswith((".attn.proj.weight", "linear_fc2.weight")):
            return tensors, 1, None
    elif name.endswith(".qkv_proj.weight"):
        if len(tensors) != 3:
            raise ValueError("Expected separate Q (including gate), K and V")
        return tensors, 0, cfg["num_key_value_heads"]
    elif name.endswith((".linear_attn.in_proj_qkvz.weight", ".linear_attn.conv1d.weight")):
        k = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
        v = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
        return (*weight.split([k, k, v], dim=0), *tensors[1:]), 0, None
    elif name.endswith(".experts.w13_weight"):
        return weight.chunk(2, dim=1), 1, None
    elif name.endswith(".experts.w2_weight"):
        return tensors, 2, None
    elif name.endswith((".o_proj.weight", ".out_proj.weight", ".down_proj.weight")):
        return tensors, 1, None
    elif name.endswith(".ngram_embedding.weight"):
        return [torch.cat(tensors, dim=0)], 0, None
    elif name.endswith(
        (
            "embed_tokens.weight",
            "lm_head.weight",
            ".in_proj_ba.weight",
            ".gate_up_proj.weight",
            ".linear_attn.A_log",
            ".linear_attn.dt_bias",
        )
    ):
        return tensors, 0, None
    return tensors, None, None


def reference(parts, axis, kv_heads, tp, rank):
    if axis is None:
        if len(parts) != 1:
            raise ValueError("Unrecognized packed projection")
        return parts[0]
    slices = []
    for i, part in enumerate(parts):
        count = min(kv_heads, tp) if kv_heads and i else tp
        if part.size(axis) % count or tp % count:
            raise ValueError(f"Cannot partition {tuple(part.shape)} over {count} ranks")
        slices.append(part.chunk(count, dim=axis)[rank // (tp // count)])
    return torch.cat(slices, dim=axis) if len(slices) > 1 else slices[0]


def verify_one(root, index, name, keys, config, reshard):
    tensors = []
    for key in keys:
        with safe_open(root / index[key], framework="pt", device="cpu") as f:
            tensors.append(f.get_tensor(key))
    layout = logical_parts(name, tensors, config)
    for replica in range(2):
        source = [reference(*layout, 4, r).clone(memory_format=torch.contiguous_format) for r in range(4)]
        for tp in (2, 4):
            source = reshard(name, source, tp, config)
            if len(source) != tp:
                raise ValueError(f"{name}: expected TP{tp}, received {len(source)} shards")
            for rank, actual in enumerate(source):
                expected = reference(*layout, tp, rank)
                if (
                    actual.shape != expected.shape
                    or actual.dtype != expected.dtype
                    or not torch.equal(
                        actual.contiguous().reshape(-1).view(torch.uint8),
                        expected.contiguous().reshape(-1).view(torch.uint8),
                    )
                ):
                    raise ValueError(f"{name}: bitwise mismatch at replica={replica}, TP={tp}, rank={rank}")
            del expected, actual
        del source


def run(args):
    reshard = load_resharder(args.sglang_root)
    root = args.model_path
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))["text_config"]
    manifest = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))
    index = manifest["weight_map"]
    sizes = indexed_sizes(root, index)
    declared = manifest.get("metadata", {}).get("total_size")
    if declared is not None and int(declared) != sum(sizes.values()):
        raise ValueError("Index total_size disagrees with safetensors headers")
    excluded = defaultdict(list)
    jobs = groups(index, args.skip_ple_tables, excluded)
    report = {
        "indexed_tensors": len(index),
        "indexed_bytes": sum(sizes.values()),
        "excluded": {k: {"tensors": len(v), "bytes": sum(sizes[n] for n in v)} for k, v in excluded.items()},
        "verified_tensors": 0,
        "verified_bytes": 0,
        "verified_runtime_groups": 0,
        "verified_ple_intervals": 0,
        "replicas": 2,
        "tp_sequence": [4, 2, 4],
        "status": "failed",
    }
    layers = defaultdict(set)
    try:
        covered = [key for _, keys in jobs for key in keys]
        covered.extend(key for keys in excluded.values() for key in keys)
        if sorted(covered) != sorted(index):
            raise ValueError("Unaccounted or duplicated checkpoint tensors")
        for name, keys in jobs:
            try:
                verify_one(root, index, name, keys, config, reshard)
            except Exception:
                report["failed_keys"] = keys
                raise
            report["verified_tensors"] += len(keys)
            report["verified_bytes"] += sum(sizes[key] for key in keys)
            report["verified_runtime_groups"] += 1
            if name.endswith(".ngram_embedding.weight"):
                report["verified_ple_intervals"] += 1
            match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
            if match:
                layers[int(match[1])].add(match[2])
            if report["verified_runtime_groups"] % args.progress_every == 0:
                print(
                    f"{report['verified_runtime_groups']}/{len(jobs)} groups, "
                    f"{report['verified_tensors']} tensors, {report['verified_bytes']} bytes, {name}",
                    file=sys.stderr,
                    flush=True,
                )
        required = {"mlp.experts.w13_weight", "mlp.experts.w2_weight"}
        attention = {"qkv_proj.weight", "o_proj.weight"}
        linear = {
            "linear_attn." + suffix
            for suffix in (
                "in_proj_qkvz.weight",
                "in_proj_ba.weight",
                "conv1d.weight",
                "out_proj.weight",
                "dt_bias",
                "A_log",
            )
        }
        if set(layers) != set(range(config["num_hidden_layers"])) or not layers:
            raise ValueError("Incomplete layer coverage")
        for layer, names in layers.items():
            if not required <= names or not (attention <= names or linear <= names):
                raise ValueError(f"Incomplete attention or MoE coverage for layer {layer}")
        heads = {"model.embed_tokens.weight"}
        if not config.get("tie_word_embeddings"):
            heads.add("lm_head.weight")
        if not heads <= {name for name, _ in jobs}:
            raise ValueError("Missing embedding or LM head")
        report["status"] = "passed_for_verified_tensors"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        report["layers_seen"] = sorted(layers)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--sglang-root", type=Path, help="SGLang checkout to load without initializing the runtime")
    parser.add_argument("--skip-ple-tables", action="store_true")
    parser.add_argument("--progress-every", type=int, default=20)
    options = parser.parse_args()
    if options.progress_every < 1:
        parser.error("--progress-every must be positive")
    with torch.inference_mode():
        run(options)
