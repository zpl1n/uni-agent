"""Time resident TP4/TP2 switches through the first completed PD wave on eight NPUs."""

import argparse
import json
import os
import socket
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

if __package__:
    from . import tp_online_bench as online
    from . import tp_pd_bench as pd
else:
    import tp_online_bench as online
    import tp_pd_bench as pd


def _step(seq, tp, ids=None):
    batch = [] if ids is None else [dict(rid=f"wave-{seq}-{i}", ids=ids, budget=4) for i in range(4 // tp)]
    return dict(sequence=seq, target_tp=tp, requests=batch)


def _row(step, engines, wall):
    batch = step["requests"]
    return dict(
        sequence=step["sequence"],
        tp=step["target_tp"],
        kind="serve" if batch else "switch",
        rids=[r["rid"] for r in batch],
        inputs=[online.queue.fingerprint(r["ids"]) for r in batch],
        budgets=[r["budget"] for r in batch],
        lengths=[len(r["ids"]) for r in batch],
        engines=engines,
        wall_s=wall,
    )


def _graph_steps(engines, tp, graph):
    # Evidence.check has already checked rank roles and request IDs. Count
    # logical decode steps once per lane, while checking every physical rank.
    decoded = {}
    for engine in engines.values():
        for status in engine["pd"]:
            row = status["result"]
            count = row.get("graph_steps")
            expected = 3 if graph and row["role"] == "decode" else 0
            if type(count) is not int or count != expected:
                raise ValueError("Unexpected PD graph replay count")
            if row["role"] == "decode":
                decoded[row["rid"]] = count
    if len(decoded) != 4 // tp:
        raise ValueError("Missing decode lane")
    return sum(decoded.values())


def _sample(switch, serve, baseline, graph):
    tp = serve["tp"]
    if serve["tokens"] != [baseline] * (4 // tp):
        raise ValueError("Timed PD tokens differ from the independent TP4 baseline")
    total = pd.tp_pd_report._duration(serve["cutover_s"])
    if total < switch["wall_s"] + serve["wall_s"]:
        raise ValueError("Cutover wall time does not cover switch and first request")
    return dict(
        transfer_s=max(x["seconds"] for engine in switch["engines"].values() for x in engine["transfer"]),
        switch_s=switch["wall_s"],
        first_request_s=serve["wall_s"],
        wall_s=total,
        graph_steps=_graph_steps(serve["engines"], tp, graph),
    )


def summarize(records, ready, ids, rounds, *, graph=False):
    """Replay raw steps, including both verification pairs, before reporting timing."""
    if type(graph) is not bool or type(rounds) is not int or rounds < 1 or len(records) != 7 + 4 * rounds:
        raise ValueError("Expected seven probes and four RPCs per round")
    audit = online.evidence.Evidence(ready)
    acceptance = online.evidence.probes(records[:5] + records[-2:], ready)
    samples = {2: [], 4: []}
    for i in range(5, len(records) - 2, 2):
        tp = 8 // audit.tp
        switch, serve = records[i : i + 2]
        for row, prompt in ((switch, None), (serve, ids)):
            step = _step(audit.sequence, tp, prompt)
            engines, wall = row["engines"], row["wall_s"]
            expected = _row(step, engines, wall)
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError("Unexpected switch or first-wave request")
            tokens = audit.check(step, engines, wall)
            if row.get("tokens") != tokens:
                raise ValueError("Inconsistent dispatch evidence")
        samples[tp].append(_sample(switch, serve, ready["regular"]["baseline"], graph))
    directions = {}
    for tp, values in samples.items():
        stats = {
            k: pd.tp_pd_report._stats([v[k] for v in values])
            for k in ("transfer_s", "switch_s", "first_request_s", "wall_s")
        }
        directions[f"tp{8 // tp}_to_tp{tp}"] = dict(
            **stats,
            samples=rounds,
            requests=rounds * (4 // tp),
            graph_steps=sum(v["graph_steps"] for v in values),
            decode_steps=rounds * (4 // tp) * 3,
        )
    return dict(
        success=True,
        scope="resident_pd_first_wave",
        version="0",
        graph=graph,
        strided=True,
        ready=ready,
        rounds=rounds,
        prompt_tokens=len(ids),
        output_tokens=4,
        acceptance=acceptance,
        directions=directions,
    )


def measure(driver, ids, rounds, *, graph=False):
    for kind in ("baseline", "verify", "verify", "warmup", "warmup"):
        driver.probe(kind)
    timed = []
    for i in range(rounds):
        for tp in (2, 4):
            seq = driver.audit.sequence
            commit = _step(seq, tp)
            wave = _step(seq + 1, tp, ids)
            # Charge the actual acknowledgement check and controller gap,
            # keeping JSON serialization and evidence file I/O outside timing.
            start = time.perf_counter()
            engines, elapsed = driver.execute(commit)
            driver.audit.check(commit, engines, elapsed)
            replies, service = driver.execute(wave)
            total = time.perf_counter() - start
            switch = dict(**_row(commit, engines, elapsed), tokens=[])
            serve = dict(
                **_row(wave, replies, service), cutover_s=total, tokens=driver.audit.check(wave, replies, service)
            )
            for row in (switch, serve):
                online.save(driver.stream, row)
                timed.append(row)
            stats = _sample(switch, serve, driver.ready["regular"]["baseline"], graph)
            print(f"Round {i} TP{tp} {stats}", flush=True)
    for kind in ("verify", "verify"):
        driver.probe(kind)
    return summarize(driver.probes[:5] + timed + driver.probes[5:], driver.ready, ids, rounds, graph=graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-path", "sglang-root", "input-ids", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--graph", action="store_true", help="Require three graph replays per decoded request")
    parser.add_argument("--rpc-host", default=socket.gethostbyname(socket.gethostname()))
    args = parser.parse_args()
    args.strided = True
    if args.rounds < 1 or os.getenv("ASCEND_RT_VISIBLE_DEVICES") != pd.pd_service.DEVICES:
        parser.error("Need positive rounds and eight dedicated Ascend devices")
    ids = json.loads(args.input_ids.read_text(encoding="utf-8"))
    pd.probe_pd.payload_for(ids, 4)
    if len(ids) != 45:
        parser.error("Expected the same 45-token reference prompt in both runs")
    args.sglang_root = args.sglang_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="qwen4-graph-") as name, ExitStack() as stack:
        root = Path(name).resolve()
        (root / "tent.json").write_text(json.dumps(pd.pd_service.tent_config(args.rpc_host)), encoding="utf-8")
        pipes = {k: stack.enter_context(pd._session(k, args, root, ids)) for k in pd.SIDES}
        with (args.output / "steps.jsonl").open("x", encoding="utf-8") as stream:
            summary = measure(online.Resident(pipes, stream), ids, args.rounds, graph=args.graph)
    with (args.output / "summary.json").open("x", encoding="utf-8") as out:
        print(json.dumps(summary, indent=2, allow_nan=False), file=out)
    print("PD first-wave validation passed", flush=True)


if __name__ == "__main__":
    main()
