"""Measure four online TP placement policies with real Qwen4 P/D and in-place resharding."""

import argparse
import json
import os
import socket
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import tp_online_evidence as evidence
    from . import tp_online_policy as policy
    from . import tp_online_queue as queue
    from . import tp_online_report as report
    from . import tp_pd_bench as pd
else:
    import tp_online_evidence as evidence
    import tp_online_policy as policy
    import tp_online_queue as queue
    import tp_online_report as report
    import tp_pd_bench as pd


def order(repeat):
    # Balance ordinal position and the preceding treatment over four rounds.
    arms = ("fixed4", "fixed2", "backlog", "predict")
    return [arms[(i + repeat) % 4] for i in (0, 1, 3, 2)]


def save(stream, row):
    print(json.dumps(row, allow_nan=False), file=stream, flush=True)


class Resident:
    def __init__(self, pipes, stream):
        self.pipes = pipes
        self.stream = stream
        self.ready = {side: pd._read(pipe, side) for side, pipe in pipes.items()}
        self.audit = evidence.Evidence(self.ready)
        self.probes = []
        print("Both engines prepared", flush=True)

    def execute(self, step):
        start = time.perf_counter()
        for pipe in self.pipes.values():
            pipe.send(step)
        engines = {side: pd._read(pipe, side) for side, pipe in self.pipes.items()}
        return engines, time.perf_counter() - start

    def probe(self, kind):
        seq = len(self.probes)
        step = dict(sequence=seq, kind=kind)
        engines, wall = self.execute(step)
        row = dict(**step, tp=2 if seq % 2 else 4, engines=engines, wall_s=wall)
        save(self.stream, row)
        self.probes.append(row)
        for side, engine in engines.items():
            baseline = self.ready[side]["baseline"]
            for item in pd.tp_inplace._rows(engine, "pd"):
                if item["tokens"] != (baseline if item["role"] == "decode" else baseline[:1]):
                    raise ValueError("Probe token mismatch")
        print(f"Step {seq} {kind} wall={wall:.4f}", flush=True)

    def dispatch(self, tp, requests, kind):
        step = dict(sequence=self.audit.sequence, target_tp=tp, requests=requests)
        engines, wall = self.execute(step)
        row = dict(
            sequence=step["sequence"],
            tp=tp,
            kind=kind,
            wall_s=wall,
            inputs=[queue.fingerprint(r["ids"]) for r in requests],
            rids=[r["rid"] for r in requests],
            budgets=[r["budget"] for r in requests],
            lengths=[len(r["ids"]) for r in requests],
            intervention=False,
        )
        save(self.stream, dict(**row, engines=engines))
        row["tokens"] = self.audit.check(step, engines, wall)
        return row


def calibrate(dispatch, ids, budget):
    """Warm each shape then keep the median for each legal width and transition."""
    records = []
    for sample in range(3):
        for tp in (4, 2):
            for width in range(1, 4 // tp + 1):
                prompt = list(ids)
                for turn in range(3):
                    waves = [
                        dict(rid=f"probe-{sample}-{tp}-{width}-{turn}-{j}", ids=prompt, budget=budget)
                        for j in range(width)
                    ]
                    event = dispatch(tp, waves, "calibrate")
                    if sample:
                        records.append(
                            dict(tp=tp, length=len(prompt), budget=budget, width=width, wall_s=event["wall_s"])
                        )
                    prompt = prompt + event["tokens"][0] + ids
            event = dispatch(8 // tp, [], "calibrate")
            if sample:
                records.append(dict(tp=8 // tp, length=0, budget=0, width=0, wall_s=event["wall_s"]))
        print("Calibration pass", sample + 1, flush=True)
    return records


def crosscheck(dispatch, ids, peer_ids):
    """Replay a newline-sensitive prompt and each template on both TP2 lanes.

    Keep cross-TP differences visible even for prompts outside the timed
    workload. A same-TP difference between lanes is a dispatch failure.
    """
    prompts = {"first": ids, "newline": ids + [198], "peer": peer_ids}

    def ask(tp, *names):
        batch = [dict(rid="check-" + k, ids=prompts[k], budget=4) for k in names]
        return dispatch(tp, batch, "diagnose")["tokens"]

    tp4 = {k: ask(4, k)[0] for k in prompts}
    dispatch(2, [], "diagnose")
    tp2 = {k: ask(2, k)[0] for k in prompts}
    for pair in (("first", "newline"), ("newline", "first"), ("first", "peer"), ("peer", "first")):
        if ask(2, *pair) != [tp2[k] for k in pair]:
            raise ValueError("TP2 singleton and swapped lanes disagree")
    dispatch(4, [], "diagnose")
    if any(ask(4, k)[0] != tp4[k] for k in prompts):
        raise ValueError("TP4 changed after the online round trip")
    matched = {k: tp4[k] == tp2[k] for k in prompts}
    print("Crosscheck", matched, flush=True)
    return dict(tp4=tp4, tp2=tp2, cross_tp_equal=matched, same_tp_stable=True)


def measure(driver, args, runs_file):
    for kind in ("baseline", "verify", "verify", "warmup", "warmup"):
        driver.probe(kind)
    audit_prompts = crosscheck(driver.dispatch, args.ids, args.peer_ids) if args.peer_ids else None
    probes = calibrate(driver.dispatch, args.ids, args.budget)
    model = policy.PairedCost(probes)
    runs = []
    for repeat in range(args.rounds):
        trace = queue.workload(args.seed + repeat, args.groups)
        # Run the optional ablation after the balanced four-arm block.
        for arm in order(repeat) + (["fixed2_pair"] if args.paired_control else []):
            if arm in ("fixed2", "fixed2_pair"):
                driver.dispatch(2, [], "placement")
            row = queue.run(arm, repeat, trace, args.ids, args.budget, model, driver.dispatch, peer_ids=args.peer_ids)
            save(runs_file, row)
            runs.append(row)
            print(
                f"Round {repeat} {arm} wall={row['wall_s']:.4f} "
                f"interventions={sum(e['intervention'] for e in row['events'])}",
                flush=True,
            )
            if arm in ("fixed2", "fixed2_pair"):
                driver.dispatch(4, [], "placement")
    for kind in ("verify", "verify"):
        driver.probe(kind)
    audit = evidence.probes(driver.probes, driver.ready)
    summary = report.summarize(runs, args.rounds, paired_control=args.paired_control)
    return dict(
        **summary,
        acceptance=audit,
        prompt_audit=audit_prompts,
        paired_control=args.paired_control,
        peer_prompt_tokens=len(args.peer_ids) if args.peer_ids else len(args.ids) + 1,
        calibration=probes,
        scope="resident_pd_tool_replay",
        seed=args.seed,
        groups=args.groups,
        budget=args.budget,
        prompt_tokens=len(args.ids),
        version="0",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "sglang-root", "input-ids", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rpc-host", default=socket.gethostbyname(socket.gethostname()))
    parser.add_argument("--peer-input-ids", type=Path, help="Second independent, fully formatted chat prompt")
    parser.add_argument("--paired-control", action="store_true", help="Add a fixed TP2 arm with predictive pairing")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=4)
    args = parser.parse_args()
    args.strided = True
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES") != pd.pd_service.DEVICES:
        parser.error("Need eight dedicated Ascend devices")
    args.ids = json.loads(args.input_ids.read_text(encoding="utf-8"))
    pd.probe_pd.payload_for(args.ids, args.budget)
    args.peer_ids = None
    if args.peer_input_ids:
        args.peer_ids = json.loads(args.peer_input_ids.read_text(encoding="utf-8"))
        pd.probe_pd.payload_for(args.peer_ids, args.budget)
        if args.peer_ids == args.ids or len(args.peer_ids) + 2 * (len(args.ids) + args.budget) > 1024:
            parser.error("Need a distinct in-range peer prompt")
    if (
        args.rounds < 1
        or args.groups < 2
        or not 2 <= args.budget <= 16
        or len(args.ids) * 3 + 2 * args.budget + 1 > 1024
    ):
        parser.error("Need positive rounds, >=2 groups, budget 2..16 and all prompts <=1024 tokens")
    args.sglang_root = args.sglang_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="qwen4-queue-") as name, ExitStack() as stack:
        root = Path(name).resolve()
        (root / "tent.json").write_text(json.dumps(pd.pd_service.tent_config(args.rpc_host)), encoding="utf-8")
        pipes = {k: stack.enter_context(pd._session(k, args, root, args.ids)) for k in pd.SIDES}
        with (
            (args.output / "steps.jsonl").open("x", encoding="utf-8") as steps,
            (args.output / "runs.jsonl").open("x", encoding="utf-8") as runs,
        ):
            summary = measure(Resident(pipes, steps), args, runs)
    with (args.output / "summary.json").open("x", encoding="utf-8") as out:
        print(json.dumps(summary, allow_nan=False, indent=2), file=out)
    print("Online PD result", summary["status"], flush=True)


if __name__ == "__main__":
    main()
