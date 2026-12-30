"""Paired tool-return scheduling benchmark for three TP2 replicas, or an offline event simulation."""

import argparse
import json
import math
import threading
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from pathlib import Path

if __package__:
    from . import tool_pd_calibration as calibration_pd
    from . import tool_pd_cost as cost
    from . import tool_pd_policy as policy
    from . import tool_pd_report as report
    from . import tool_pd_workload as workload
    from .longtail_workload import digest
    from .tool_pd_service import live_backend
else:
    import tool_pd_calibration as calibration_pd
    import tool_pd_cost as cost
    import tool_pd_policy as policy
    import tool_pd_report as report
    import tool_pd_workload as workload
    from longtail_workload import digest
    from tool_pd_service import live_backend


class Simulator:
    """Each engine has one FIFO; P and D overlap. No model, network or device measurements."""

    def __init__(self, cfg, version, switch_s):
        self.cfg = cfg
        self.version = version
        self.switch_s = switch_s
        self.now = 0.0
        self.prefills = 1
        self.jobs = {}
        self.free = [[0.0], [0.0, 0.0]]

    def clock(self):
        return self.now

    def sleep(self, seconds):
        deadlines = [job[0] for job in self.jobs.values()]
        self.now = min([self.now + seconds, *deadlines])
        for future, (at, event, result) in list(self.jobs.items()):
            if at > self.now:
                continue
            if not event.is_set():
                # Enter D in order of actual P completions, not HTTP submissions.
                event.set()
                slots = self.free[1]
                i = min(range(len(slots)), key=slots.__getitem__)
                slots[i] = max(slots[i], at) + (len(result["output_ids"]) - 1) / self.cfg.decode_tps
                if slots[i] > self.now:
                    self.jobs[future] = (slots[i], event, result)
                    continue
            future.set_result(result)
            del self.jobs[future]

    def switch(self, prefills):
        if self.jobs:
            raise RuntimeError("Cannot reconfigure a busy replica")
        if prefills != self.prefills:
            self.now += self.switch_s
            self.prefills = prefills
            self.free = [[self.now] * prefills, [self.now] * (3 - prefills)]

    def submit(self, key, ids, budget, prefill_done):
        slots = self.free[0]
        i = min(range(len(slots)), key=slots.__getitem__)
        slots[i] = max(slots[i], self.now) + len(ids) / self.cfg.prefill_tps
        # Deterministic stand-ins exercise the same alignment checks as the HTTP client.
        seq = digest([ids, budget])
        result = dict(
            output_ids=workload.filler(budget, seq),
            logprobs=[-0.5] * budget,
            routes_sha256=digest(["synthetic", seq]),
            version=self.version,
        )
        future = Future()
        self.jobs[future] = (slots[i], prefill_done, result)
        return future


def run_arm(
    backend,
    rows,
    arm,
    repeat,
    cfg,
    *,
    version,
    calibration,
    concurrency,
    poll_s,
    model=None,
    groups_per_batch=None,
):
    """The replay driver owns ground truth. Only dispatch-time data reaches the scheduler."""
    if model is not None and model.concurrency != concurrency:
        raise ValueError("PD calibration does not match dispatch concurrency")
    group_size = len(rows) // 2 if groups_per_batch is None else groups_per_batch
    if type(group_size) is not int or group_size < 1 or not rows or len(rows) % 2:
        raise ValueError("Expected batches of complete groups")
    if any(rows[i]["uid"] != rows[i + 1]["uid"] for i in range(0, len(rows), 2)):
        raise ValueError("Group members must be adjacent")
    initial = 2 if arm == "fixed_2p1d" else 1
    backend.switch(initial)  # Untimed initial placement for every arm.
    if hasattr(backend, "begin_arm"):
        backend.begin_arm()
    dynamic = arm in ("predict", "backlog")
    history = policy.History()
    for sample in calibration:
        history.observe(*sample)
    ready = deque()
    batches = []
    cursor = 0
    prompts = [row["input_ids"].copy() for row in rows]
    traces = [
        dict(request_id=row["request_id"], uid=row["uid"], session_id=row["session_id"], version=version, turns=[])
        for row in rows
    ]
    active, waiting = {}, {}
    decisions, changes = [], []
    drain_start = last_change = None
    drain_s = 0.0
    start = backend.clock()

    def switch(target, reason, *, intervention=False):
        nonlocal last_change
        before, old = backend.clock(), backend.prefills
        backend.switch(target)
        if backend.prefills != target:
            raise RuntimeError("Layout acknowledgement mismatch")
        last_change = backend.clock() - start
        changes.append(
            dict(
                at_s=before - start,
                old=old,
                new=target,
                elapsed_s=backend.clock() - before,
                reason=reason,
                batch_index=len(batches) - 1,
                forecast_changed=intervention,
            )
        )

    def current(index):
        return rows[index]["turns"][len(traces[index]["turns"])]

    def settle(now):
        for i, (future, event, submitted) in list(active.items()):
            if not future.done():
                continue
            out = future.result()
            step = current(i)
            ids = out["output_ids"]
            if not event.is_set() or out["version"] != version or len(ids) != step["budget"]:
                raise ValueError("Incomplete PD response or version mismatch")
            traces[i]["turns"].append(
                dict(
                    output_sha256=digest(ids),
                    logprobs=out["logprobs"],
                    version=out["version"],
                    routes_sha256=out["routes_sha256"],
                    prompt_tokens=len(prompts[i]),
                    submitted_s=submitted,
                    generated_s=now,
                )
            )
            prompts[i].extend(ids)
            # Execution times are private replay state, never passed to the policy.
            waiting[i] = (now + step["delay_s"], now, step)
            del active[i]
        for i, (due, began, step) in sorted(waiting.items(), key=lambda item: item[1][0]):
            if due > now:
                break
            del waiting[i]
            if step["tool"] is None:
                traces[i]["finished_s"] = due
                continue
            history.observe(step["tool"], due - began, step["result_tokens"])
            tokens = workload.filler(step["result_tokens"], f"{rows[i]['uid']}-{len(traces[i]['turns'])}")
            prompts[i].extend(tokens)
            ready.append(i)

    def choose(now):
        pending = [
            policy.Pending(step["tool"], began, len(prompts[i]))
            for i, (_, began, step) in waiting.items()
            if step["tool"] is not None
        ]
        if model is not None:
            # At most one wave is in flight. Only service budgets already
            # admitted by the driver can influence the remaining drain time.
            drain = 0.0
            if active:
                duration = model.latency(
                    backend.prefills,
                    sum(len(prompts[i]) for i in active) / len(active),
                    max(current(i)["budget"] for i in active),
                    len(active),
                )
                drain = max(0.0, duration - (now - max(t for _, _, t in active.values())))
            inputs = dict(
                prefills=backend.prefills,
                now=now,
                last_change=last_change,
                queue=[(len(prompts[i]), current(i)["budget"]) for i in ready],
                drain_s=drain,
                pending=pending,
                history=history,
            )
            choice = cost.decide(model, arm, cfg, **inputs)
            choice["backlog_target"] = (
                cost.decide(model, "backlog", cfg, **inputs)["target"] if arm == "predict" else choice["target"]
            )
            return choice
        # Charge a conservative remaining service estimate for paired requests already launched.
        drain = max(
            (
                (0 if event.is_set() else len(prompts[i]) / cfg.prefill_tps)
                + (current(i)["budget"] - 1) / cfg.decode_tps
                for i, (_, event, _) in active.items()
            ),
            default=0.0,
        )
        head = list(islice(ready, concurrency))
        inputs = dict(
            prefills=backend.prefills,
            now=now,
            last_change=last_change,
            p_tokens=sum(len(prompts[i]) for i in ready),
            d_tokens=sum(current(i)["budget"] - 1 for i in ready),
            drain_s=drain,
            pending=pending,
            history=history,
            head=(sum(len(prompts[i]) for i in head), sum(current(i)["budget"] - 1 for i in head)),
        )

        choice = policy.decide(arm, cfg, **inputs)
        # Use identical queue state and costs. A forecast may veto a switch as
        # well as advance it. No intervention means timing noise cannot certify a gain.
        choice["backlog_target"] = (
            policy.decide("backlog", cfg, **inputs)["target"] if arm == "predict" else choice["target"]
        )
        return choice

    while True:
        now = backend.clock() - start
        settle(now)
        if drain_start is not None and not active:
            drain_s += now - drain_start
            drain_start = None  # Recheck arrivals and the forecast before committing.
        if not (active or waiting or ready):
            if batches:
                batches[-1].update(end_s=now, end_prefills=backend.prefills)
            if cursor == len(rows):
                break
            # Reveal one ordered batch. Dwell, history and placement stay
            # live, but no future group's shape goes into the decision.
            end = min(len(rows), cursor + 2 * group_size)
            ready.extend(range(cursor, end))
            batches.append(
                dict(
                    index=len(batches),
                    start_s=now if cursor else 0.0,
                    start_prefills=backend.prefills,
                    request_ids=[rows[i]["request_id"] for i in range(cursor, end)],
                )
            )
            cursor = end
        if dynamic and drain_start is None and (ready or waiting):
            decision = choose(now)
            if (
                not decisions
                or now - decisions[-1]["at_s"] >= 1
                or decision["target"] != backend.prefills
                or decision["target"] != decisions[-1]["decision"]["target"]
                or decision["backlog_target"] != decisions[-1]["decision"]["backlog_target"]
                or len(ready) != decisions[-1]["ready"]
            ):
                decisions.append(dict(at_s=now, active=len(active), ready=len(ready), decision=decision))
            if decision["target"] != backend.prefills:
                if active:
                    drain_start = now
                else:
                    switch(
                        decision["target"], "pressure", intervention=decision["target"] != decision["backlog_target"]
                    )
                    continue
        while ready and drain_start is None and len(active) < concurrency:
            batches[-1].setdefault("first_prefills", backend.prefills)
            i = ready.popleft()
            key = f"{arm}-{repeat}-{rows[i]['request_id']}-{len(traces[i]['turns'])}"
            done = threading.Event()
            future = backend.submit(key, prompts[i].copy(), current(i)["budget"], done)
            active[i] = future, done, backend.clock() - start
        if active or waiting:
            backend.sleep(poll_s)

    if backend.prefills != initial:
        switch(initial, "restore")  # No free final layout change for either dynamic arm.
    wall = backend.clock() - start
    return dict(
        backend="sim" if isinstance(backend, Simulator) else "live",
        arm=arm,
        repeat=repeat,
        workload_sha256=digest(rows),
        version=version,
        wall_s=wall,
        drain_s=drain_s,
        switches=len(changes),
        switch_s=sum(x["elapsed_s"] for x in changes),
        changes=changes,
        decisions=decisions,
        trajectories=traces,
        batches=batches,
    )


def _order(repeat):
    # Four periods balance each arm's position and its immediate predecessor.
    return [report.ARMS[(i + repeat) % 4] for i in (0, 1, 3, 2)]


def _save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        print(json.dumps(value, indent=2, allow_nan=False), file=stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sim", "live"), default="sim")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-version", default="0")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--min-gain", type=float, default=0, help="Minimum fractional improvement for both comparisons")
    parser.add_argument("--require-gain", action="store_true", help="Exit nonzero unless the live target is met")
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--groups-per-batch", type=int, help="Keep the layout between batches within each arm")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--calibrate-pd", action="store_true", help="Measure both placements on independent probes")
    models.add_argument("--pd-profile", type=Path, help="Use a saved profile for an offline scheduling replay")
    parser.add_argument("--probe-shape", action="append", help="Independent calibration shape, e.g. 128x24")
    parser.add_argument("--probe-samples", type=int, default=3)
    parser.add_argument("--calibrate-rolling", action="store_true", help="Measure two waves with continuous refill")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--burst-delay-s", type=float, help="Tool time per call in the burst scenario (default 3)")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--scenario", choices=("mixed", "burst", "no-tools"))
    inputs.add_argument("--trace-dir", type=Path)
    parser.add_argument("--calibration-dir", type=Path)
    parser.add_argument("--concurrency", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--poll-s", type=float, default=0.02)
    parser.add_argument("--prefill-tps", type=float)
    parser.add_argument("--decode-tps", type=float)
    parser.add_argument("--switch-cost-s", type=float, help="Estimated cost including readiness checks")
    parser.add_argument("--horizon-s", type=float, default=8)
    parser.add_argument("--dwell-s", type=float, default=1)
    parser.add_argument("--margin-s", type=float, default=0.15)
    parser.add_argument("--next-decode-tokens", type=int, default=8)
    parser.add_argument("--min-samples", type=int, default=2)
    parser.add_argument("--sim-switch-s", type=float, help="Simulated actual cost, defaults to the estimate")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--sglang-root", type=Path)
    parser.add_argument("--rpc-host")
    parser.add_argument("--base-port", type=int, default=30000)
    parser.add_argument("--bootstrap-port", type=int, default=8998)
    parser.add_argument("--mf-protocol", choices=("device_urma", "device_sdma"), default="device_sdma")
    parser.add_argument("--mem-fraction-static", type=float, default=0.7)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args(argv)
    live = args.backend == "live"
    if args.groups_per_batch is not None and args.groups_per_batch < 1:
        parser.error("Expected positive groups per batch")
    if args.calibrate_pd and not live or args.pd_profile and live:
        parser.error("Measure on live services and replay saved profiles only in simulation")
    if args.probe_shape and not args.calibrate_pd or args.probe_samples < 1:
        parser.error("Probe shapes require live calibration and positive samples")
    if args.calibrate_rolling and not args.calibrate_pd:
        parser.error("Rolling measurements require live PD calibration")
    shapes = None
    if args.calibrate_pd:
        if any(v is not None for v in (args.prefill_tps, args.decode_tps, args.switch_cost_s)):
            parser.error("Calibration replaces scalar service estimates")
        try:
            shapes = [tuple(map(int, pair.split("x"))) for pair in (args.probe_shape or ("128x24", "1176x8", "2208x8"))]
        except ValueError:
            parser.error("Expected calibration shapes like 128x24")
        if len(set(shapes)) != len(shapes) or any(
            len(s) != 2 or min(s) < 1 or sum(s) > args.context_length for s in shapes
        ):
            parser.error("Invalid calibration grid for this context length")
    if args.burst_delay_s is not None and args.scenario != "burst":
        parser.error("--burst-delay-s applies to --scenario burst")
    if args.calibration_dir and not args.trace_dir:
        parser.error("A calibration directory requires an independent trace directory")
    burst_delay = 3.0 if args.burst_delay_s is None else args.burst_delay_s
    if args.repeats < 1 or not 0 < args.poll_s < math.inf or not 0 <= args.min_gain < math.inf:
        parser.error("Invalid repeats, polling interval or minimum gain")
    if not args.policy_version.strip() or args.policy_version.strip() in ("default", "None"):
        parser.error("A fixed policy version is required")
    if live and (
        not args.model
        or not args.sglang_root
        or args.sim_switch_s is not None
        or (not args.calibrate_pd and None in (args.prefill_tps, args.decode_tps, args.switch_cost_s))
    ):
        parser.error("Live runs require a model, SGLang checkout and calibration or explicit estimates")
    if not live and args.require_gain:
        parser.error("A simulation cannot certify a throughput improvement")
    defaults = policy.Config()
    cfg = policy.Config(
        **{
            name: getattr(args, name) if getattr(args, name) is not None else default
            for name, default in vars(defaults).items()
        }
    )
    sim_cost = cfg.switch_cost_s if args.sim_switch_s is None else args.sim_switch_s
    if not 0 <= sim_cost < math.inf:
        parser.error("Invalid simulated switching cost")
    rows = workload.build(
        groups=args.groups,
        seed=args.seed,
        scenario=args.scenario or "mixed",
        trace_dir=args.trace_dir,
        context_length=args.context_length,
        burst_delay_s=burst_delay,
    )
    prior = workload.calibration(args.calibration_dir, args.trace_dir)
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        backend=args.backend,
        config=asdict(cfg),
        scenario="trace" if args.trace_dir else args.scenario or "mixed",
        seed=args.seed,
        groups=len(rows) // 2,
        groups_per_batch=args.groups_per_batch or len(rows) // 2,
        calibration_shapes=shapes,
        probe_samples=args.probe_samples if args.calibrate_pd else None,
        calibrate_rolling=args.calibrate_rolling,
        burst_delay_s=burst_delay if args.scenario == "burst" else None,
        context_length=args.context_length,
        mf_protocol=args.mf_protocol if live else None,
        mem_fraction_static=args.mem_fraction_static if live else None,
        workload_sha256=digest(rows),
        prior_count=len(prior),
        prior_sha256=digest(prior),
        version=args.policy_version,
        concurrency=args.concurrency,
        poll_s=args.poll_s,
        sim_switch_s=None if live else sim_cost,
        min_gain=args.min_gain,
        order=[_order(i) for i in range(args.repeats)],
    )
    runs = []
    model = None
    profile = json.loads(args.pd_profile.read_text(encoding="utf-8")) if args.pd_profile else None
    with live_backend(args, dest) if live else nullcontext() as service:
        if live:
            service.warmup()
            if args.calibrate_pd:
                profile = calibration_pd.calibrate(
                    service,
                    shapes=shapes,
                    widths=sorted({1, min(2, args.concurrency), args.concurrency}),
                    samples=args.probe_samples,
                    rolling=args.calibrate_rolling,
                    version=args.policy_version,
                    timeout=args.timeout,
                    output=dest,
                )
        if profile is not None:
            model = cost.ServiceModel(profile, args.concurrency)
            _save(dest / "pd-profile.json", profile)
            manifest["model"] = model.summary()
            manifest["profile_sha256"] = digest(profile)
            for key in ("prefill_tps", "decode_tps", "switch_cost_s"):
                del manifest["config"][key]
            print("Calibrated 1→2 / 2→1 costs (s)", model.cost, flush=True)
        _save(dest / "plan.json", manifest)
        with (dest / "runs.jsonl").open("x", encoding="utf-8") as stream:
            for repeat, order in enumerate(manifest["order"]):
                for arm in order:
                    engine = service if live else Simulator(cfg, args.policy_version, sim_cost)
                    rec = run_arm(
                        engine,
                        rows,
                        arm,
                        repeat,
                        cfg,
                        version=args.policy_version,
                        calibration=prior,
                        concurrency=args.concurrency,
                        poll_s=args.poll_s,
                        groups_per_batch=args.groups_per_batch,
                        model=model,
                    )
                    runs.append(rec)
                    print(json.dumps(rec, allow_nan=False), file=stream, flush=True)
                    print(args.backend, repeat, arm, f"{rec['wall_s']:.3f}s", "switches", rec["switches"], flush=True)
                # Fail closed before spending another repeat on invalid evidence.
                result = report.summarize(rows, runs, min_gain=args.min_gain)
    # Only publish a verdict after the live backend's registration checks have passed.
    result["scope"] = "fixed_weight_shape_replay" if live else "synthetic_service_times"
    if result["success"] and result["forecast_changed_repeats"] <= args.repeats / 2:
        result.update(success=False, status="insufficient_forecast_effect")
    _save(dest / "summary.json", result)
    print(result["status"], json.dumps(result["comparisons"], allow_nan=False))
    if args.require_gain and not result["success"]:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    main()
