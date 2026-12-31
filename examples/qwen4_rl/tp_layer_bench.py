"""Compare native Qwen4 TP4 and TP2 layers on equal token histories."""

import argparse
import json
import multiprocessing
import os
import tempfile
from pathlib import Path

if __package__:
    from . import pd_service, probe_pd, tp_online_reference
else:
    import pd_service
    import probe_pd
    import tp_online_reference


def _write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        print(json.dumps(data, allow_nan=False), file=stream)


def worker(name, args, scratch, inputs):
    import torch

    torch.set_num_threads(1)
    path = scratch / name
    path.mkdir(mode=0o700)
    argv = tp_online_reference.configure(args, name)
    os.environ["QWEN4_TRACE_DIR"] = str(path)
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.test.qwen4_tp_trace import traced_scheduler

    class DiagnosticEngine(Engine):
        run_scheduler_process_func = staticmethod(traced_scheduler)

    load_plugins()
    cls = Engine if name == "tp2_b" else DiagnosticEngine
    with cls(server_args=prepare_server_args(argv)) as engine:
        for mode in args.modes:
            if name == "tp2_b" and mode != "native":
                continue
            for case, ids in inputs.items():
                label = mode + "-" + case
                if name != "tp2_b":
                    (path / "active").write_text(label, encoding="ascii")
                output = engine.generate(**probe_pd.payload_for(ids, 4), top_logprobs_num=3)
                tokens, logprobs = probe_pd.sampled(output, 4, name)
                top = output["meta_info"]["output_top_logprobs"]
                _write(args.output / f"{name}-{label}.json", dict(tokens=tokens, logprobs=logprobs, top=top))
                print("Generated", name, label, tokens, flush=True)


def analyze(args, scratch, inputs):
    import torch

    if __package__:
        from .tp_layer_report import compare
    else:
        from tp_layer_report import compare

    torch.set_num_threads(1)

    def read(name, label):
        return json.loads((args.output / f"{name}-{label}.json").read_text(encoding="utf-8"))

    def traces(name, label, step):
        width = tp_online_reference.LAYOUT[name][1]
        return [
            torch.load(scratch / name / f"{label}-{step}-{r}.pt", map_location="cpu", weights_only=True)
            for r in range(width)
        ]

    reports = {}
    for mode in args.modes:
        for case, ids in inputs.items():
            label = mode + "-" + case
            a, b = read("tp4", label), read("tp2_a", label)
            if mode == "native" and b != read("tp2_b", label):
                raise ValueError("Tracing changed the TP2 reference")
            records = []
            for step in range(4):
                if a["tokens"][:step] != b["tokens"][:step]:
                    break
                left, right = traces("tp4", label, step), traces("tp2_a", label, step)
                expected = ids if step == 0 else [a["tokens"][step - 1]]
                for ranks in (left, right):
                    actual = ranks[0]["-1.input_ids"].reshape(-1).tolist()
                    if actual != expected:
                        raise ValueError("Forward inputs differ from request")
                metrics = compare(left, right)
                routes = [r for r in metrics if r["key"].endswith(".ids")]
                if not routes or not any(r["key"].endswith(".post") for r in metrics):
                    raise ValueError("Missing router or TP reduction data")
                changed = [r for r in routes if r["bad_rows"]]
                first = next((r for r in metrics if r["bad_rows"]), None)
                records.append(
                    dict(
                        step=step,
                        metrics=metrics,
                        route_changes=sum(r["bad_rows"] for r in routes),
                        routes=sum(r["rows"] for r in routes),
                    )
                )
                if step == 0:
                    print(
                        "First",
                        label,
                        first and first["key"],
                        "first route",
                        changed[0]["key"] if changed else None,
                        flush=True,
                    )
            reports[label] = dict(tp4=a, tp2=b, steps=records)
            _write(args.output / f"layers-{label}.json", reports[label])
    _write(
        args.output / "summary.json",
        {
            k: dict(
                canonical=args.canonical,
                tp4=v["tp4"]["tokens"],
                tp2=v["tp2"]["tokens"],
                routes=[(s["route_changes"], s["routes"]) for s in v["steps"]],
            )
            for k, v in reports.items()
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("model-path", "sglang-root", "input-ids", "peer-input-ids", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["native", "reduce32", "router32", "both32"],
        choices=("native", "reduce32", "router32", "both32"),
    )
    parser.add_argument(
        "--canonical", action="store_true", help="Use four fixed BF16 partials and a fixed FP32 sum on both widths"
    )
    args = parser.parse_args()
    if args.canonical and args.modes != ["native"]:
        parser.error("Use --canonical with --modes native to isolate the fixed-partial comparison")
    os.environ["SGLANG_QWEN4_TP_CANONICAL"] = "1" if args.canonical else "0"
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES") != pd_service.DEVICES:
        parser.error("Expected eight dedicated Ascend devices")
    if args.modes[0] != "native" or len(set(args.modes)) != len(args.modes):
        parser.error("Start with native and avoid duplicate modes")
    args.output.mkdir(parents=True, exist_ok=False)
    ids = json.loads(args.input_ids.read_text())
    inputs = {"peer": json.loads(args.peer_input_ids.read_text()), "first": ids, "newline": ids + [198]}
    for prompt in inputs.values():
        probe_pd.payload_for(prompt, 4)
        if len(prompt) > 128:
            parser.error("Use short diagnostic prompts of at most 128 tokens")
    ctx = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="qwen4-tp-") as tmp:
        workers = [
            ctx.Process(target=worker, args=(name, args, Path(tmp), inputs)) for name in tp_online_reference.LAYOUT
        ]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        if any(w.exitcode for w in workers):
            raise RuntimeError("Trace worker failed")
        analyze(args, Path(tmp), inputs)
    print("Layer comparison completed", flush=True)


if __name__ == "__main__":
    main()
