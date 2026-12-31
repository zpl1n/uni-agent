"""Attribute a single flex instance's switch latency on a shared host clock."""

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


def _ns(item, key):
    value = item.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"Invalid {key} in PD profile")
    return value


def _direction(item):
    old, new = item.get("old_role"), item.get("new_role")
    if {old, new} != {"prefill", "decode"}:
        raise ValueError("Invalid PD role transition")
    return f"{old}->{new}"


def _validate(record, tp):
    if record.get("success") is not True or type(record.get("prepare")) is not bool:
        raise ValueError("Failed or unclassified rank operation")
    if _ns(record, "rank") >= tp or not _ns(record, "pid"):
        raise ValueError("Invalid TP rank or PID")
    duration = _ns(record, "end_ns") - _ns(record, "start_ns")
    functions, counters = record.get("functions"), record.get("counters")
    if duration <= 0 or not isinstance(functions, dict) or not isinstance(counters, dict):
        raise ValueError("Incomplete PD function profile")
    for name, stats in functions.items():
        if not _ns(stats, "calls") or not _ns(stats, "self_ns") <= _ns(stats, "total_ns") <= duration:
            raise ValueError(f"Invalid timing of {name}")
    if sum(stats["self_ns"] for stats in functions.values()) != duration:
        raise ValueError("Exclusive function times do not cover the rank interval")
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in counters.values()):
        raise ValueError("Invalid PD counter")


def _aggregate(rows):
    """Mean times and counts, including zeros when a function did not run."""
    elapsed = Counter()
    functions = defaultdict(Counter)
    counters = Counter()
    for row in rows:
        start, prepared = row["start_ns"], row["prepare_end_ns"]
        committed, end = row["commit_end_ns"], row["end_ns"]
        critical = row["ranks"][row["critical_rank"]]
        # Rank 0 can return while another TP worker is still committing.
        # Only charge readiness checks after that worker has also finished.
        finished = max(committed, critical["end_ns"])
        elapsed.update(
            wall_s=max(end, finished) - start,
            controller_wall_s=end - start,
            rank_tail_s=finished - committed,
            health_wall_s=end - committed,
            prepare_s=prepared - start,
            health_s=max(0, end - finished),
            commit_s=finished - prepared,
            commit_outer_s=(critical["start_ns"] - prepared) + (finished - critical["end_ns"]),
        )
        for name, stats in critical["functions"].items():
            functions[name].update(stats)
        counters.update(critical["counters"])
    n = len(rows)
    return {
        "samples": n,
        **{key: value / n / 1e9 for key, value in elapsed.items()},
        "counters": {name: value / n for name, value in counters.items()},
        "functions": {
            name: {
                "self_s": stats["self_ns"] / n / 1e9,
                "total_s": stats["total_ns"] / n / 1e9,
                "calls": stats["calls"] / n,
                "self_pct": 100 * stats["self_ns"] / elapsed["wall_s"],
            }
            for name, stats in sorted(functions.items(), key=lambda pair: -pair[1]["self_ns"])
        },
    }


def _reuse_summary(rows):
    """Count physical regions across all rank commits, independently of critical-rank timings."""
    issues, reasons = [], Counter()
    hits = regions = size = commits = fallbacks = 0
    registers = deregisters = 0
    for row in rows:
        for record in row["prepares"] + row["ranks"]:
            label = f"epoch {row['epoch']} rank {record['rank']}"
            functions, counters = record["functions"], record["counters"]
            added = functions.get("engine.batch_register", {}).get("calls", 0)
            removed = functions.get("engine.batch_deregister", {}).get("calls", 0)
            registers += added
            deregisters += removed
            touched = (
                added
                or removed
                or any(
                    counters.get(f"{op}_{metric}")
                    for op in ("register", "deregister", "reregister")
                    for metric in ("regions", "bytes", "failures")
                )
            )
            if counters.get("join_timeouts"):
                issues.append(f"{label}: worker join timed out")
            reused = counters.get("registration_reused")
            fallback = {
                key.removeprefix("reuse_fallback_"): count
                for key, count in counters.items()
                if key.startswith("reuse_fallback_") and count
            }
            if record["prepare"]:
                if touched or fallback or reused or counters.get("reuse_regions") or counters.get("reuse_bytes"):
                    issues.append(f"{label}: preflight changed registrations")
                continue

            commits += 1
            if type(reused) is not int or reused not in (0, 1):
                issues.append(f"{label}: missing or invalid registration_reused")
            elif not reused:
                fallbacks += 1
                reasons.update(fallback or {"unknown": 1})
                issues.append(f"{label}: registration fallback ({', '.join(fallback) or 'unknown'})")
            elif touched or fallback or counters.get("engine_reused") != 1:
                issues.append(f"{label}: conflicting registration or engine reuse evidence")
            elif any(type(counters.get(k)) is not int or counters[k] <= 0 for k in ("reuse_regions", "reuse_bytes")):
                issues.append(f"{label}: missing or invalid reuse size")
            else:
                hits += 1
                regions += counters["reuse_regions"]
                size += counters["reuse_bytes"]
    return dict(
        rank_commits=commits,
        hits=hits,
        fallbacks=fallbacks,
        fallback_reasons=dict(reasons),
        reuse_regions=regions,
        reuse_bytes=size,
        batch_register_calls=registers,
        batch_deregister_calls=deregisters,
        issues=issues,
    )


def _unchanged_preflight(record):
    return record["prepare"] and record.get("old_role") == record.get("new_role") in ("decode", "prefill")


def summarize(directory: Path, epochs: list[dict], tp: int, *, expect_reuse=False) -> dict:
    """Join scheduler calls to non-overlapping controller windows using perf_counter_ns.

    Raw rank records retain nanoseconds. The per-direction shares are ratios of sums,
    with the time until both the controller and all TP ranks finish as denominator.
    """
    if type(tp) is not int or tp < 1 or not epochs:
        raise ValueError("Expected a TP group and at least one switch")
    rows, directions, pids = [], defaultdict(list), {}
    previous = None
    for epoch in epochs:
        index = _ns(epoch, "epoch")
        start, prepared = _ns(epoch, "start_ns"), _ns(epoch, "prepare_end_ns")
        committed, end = _ns(epoch, "commit_end_ns"), _ns(epoch, "end_ns")
        if not start < prepared < committed <= end:
            raise ValueError(f"Invalid controller clock at epoch {index}")
        if previous and (
            start < previous["end_ns"] or index != previous["epoch"] + 1 or epoch["old_role"] != previous["new_role"]
        ):
            raise ValueError("Overlapping or discontinuous switch sequence")
        row = {**epoch, "direction": _direction(epoch), "prepares": [], "ranks": [None] * tp}
        rows.append(row)
        directions[row["direction"]].append(row)
        previous = row

    unchanged = []
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        _validate(record, tp)
        # The training route table checks all four actors, including unchanged
        # roles at the initial weight boundary. Such checks cannot establish
        # coverage of the switching actor, even if their rank numbers match.
        if "version" in rows[0] and _unchanged_preflight(record):
            unchanged.append(record)
            continue
        rank, pid = record["rank"], record["pid"]
        if pids.setdefault(rank, pid) != pid or len(set(pids.values())) != len(pids):
            raise ValueError("TP worker identity changed or aliased")
        start, end = record["start_ns"], record["end_ns"]
        row = next((r for r in rows if r["start_ns"] <= start < r["commit_end_ns"]), None)
        if row is None or row["direction"] != _direction(record):
            raise ValueError(f"Unmatched PD rank profile {path.name}")
        if record["prepare"]:
            # Tokenizer managers may issue additional preflights inside a commit.
            row["prepares"].append(record)
        elif start < row["prepare_end_ns"] or row["ranks"][rank] is not None:
            raise ValueError(f"Early or duplicate commit at epoch {row['epoch']} rank {rank}")
        else:
            row["ranks"][rank] = record

    for index, row in enumerate(rows):
        ranks = row["ranks"]
        prepared = {r["rank"] for r in row["prepares"] if r["start_ns"] < row["prepare_end_ns"]}
        if None in ranks or len(prepared) != tp:
            raise ValueError(f"Incomplete TP coverage at epoch {row['epoch']}")
        if any(r["end_ns"] > ranks[r["rank"]]["start_ns"] for r in row["prepares"]):
            raise ValueError("Preflight overlaps or follows its rank's commit")
        if not any(r["end_ns"] <= row["commit_end_ns"] for r in ranks):
            raise ValueError("Controller response precedes every rank completion")
        row["critical_rank"] = max(range(tp), key=lambda rank: ranks[rank]["end_ns"])
        last = ranks[row["critical_rank"]]["end_ns"]
        if index + 1 < len(rows) and last > rows[index + 1]["start_ns"]:
            raise ValueError("Commit overlaps next controller window")
        if "version" not in row and last > row["end_ns"]:
            raise ValueError("Readiness completed before TP commit")
        row.update(_aggregate([row]))
    report = {"tp": tp, "epochs": rows, "directions": {name: _aggregate(group) for name, group in directions.items()}}
    if expect_reuse:
        if tp != 2:
            raise ValueError("Mooncake registration reuse requires TP2")
        evidence = rows
        if unchanged:
            # Check these for unexpected engine calls without counting any hits.
            report["unchanged_prepares"] = unchanged
            evidence = [*rows, dict(epoch="unchanged", prepares=unchanged, ranks=[])]
        report["reuse"] = _reuse_summary(evidence)
        # Keep zero-call timings directly comparable to the unoptimized control.
        for summary in [*rows, *report["directions"].values()]:
            for name in ("engine.batch_register", "engine.batch_deregister"):
                summary["functions"].setdefault(name, dict(self_s=0, total_s=0, calls=0, self_pct=0))
    return report


def _no_switches(directory, expect_reuse):
    """A closed batch may have kept 1P3D throughout. Reject stray rank commits."""
    unchanged = []
    for path in sorted(directory.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        _validate(record, tp=2)
        if not _unchanged_preflight(record):
            raise ValueError(f"Unexpected rank operation without a PDT switch: {path.name}")
        unchanged.append(record)
    report = dict(tp=2, epochs=[], directions={})
    if expect_reuse:
        if unchanged:
            report["unchanged_prepares"] = unchanged
        report["reuse"] = _reuse_summary([dict(epoch="unchanged", prepares=unchanged, ranks=[])])
    return report


def summarize_training(directory: Path, log: Path, steps: int, *, expect_reuse=False, policy=None) -> dict:
    """Join slot 3's TP2 switches per version, excluding drain and Train handoff.

    Scripted cycles always have two changes. For online policies each batch
    closure attests the number of changes, including restoration before Train.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("Expected a positive number of training steps")
    if policy is not None and policy not in ("fixed1", "fixed2", "backlog", "predict"):
        raise ValueError("Unexpected PDT policy")
    epochs, closures = {}, {}
    with log.open(encoding="utf-8", errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            line = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line)
            match = re.search(r"UA_QWEN4_TRACE\s+event=(pdt_switch|pdt_closed)\b(.*)", line)
            if not match:
                continue
            pairs = re.findall(r"\s+(\w+)=(\S+)", match[2])
            fields = dict(pairs)
            try:
                version = int(fields["version"])
                if len(fields) != len(pairs) or version not in range(steps):
                    raise ValueError("invalid version or duplicate field")
                if match[1] == "pdt_closed":
                    counts = tuple(int(fields[k]) for k in ("requests", "trajectories", "tools"))
                    if version in closures or fields["arm"] != policy or counts != (64, 32, 32):
                        raise ValueError("invalid or duplicate PDT batch closure")
                    changes = int(fields["switches"])
                    if changes < 0 or changes % 2 or {"fixed1": 0, "fixed2": 2}.get(policy, changes) != changes:
                        raise ValueError("invalid role changes before Train")
                    closures[version] = changes, int(fields["epoch"])
                    continue
                phase = int(fields["phase"])
                if phase < 1 or (version, phase) in epochs:
                    raise ValueError("unexpected or duplicate switch")
                old, new = fields["old"], fields["new"]
                roles = ("decode", "prefill") if phase % 2 else ("prefill", "decode")
                if fields["slot"] != "3" or (old, new) != roles:
                    raise ValueError("wrong slot or role transition")
                start = int(fields["start_ns"])
                end = start + int(fields["switch_ns"])
                drain = int(fields["drain_ns"])
                if drain < 0:
                    raise ValueError("negative drain time")
                epochs[version, phase] = dict(
                    version=version,
                    phase=phase,
                    old_role=old,
                    new_role=new,
                    drain_ns=drain,
                    start_ns=start,
                    prepare_end_ns=int(fields["prepare_end_ns"]),
                    commit_end_ns=end,
                    end_ns=end,
                )
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Invalid {match[1]} at line {number}: {exc}") from exc

    # Ray logs may arrive out of order. Reconstruct the global epoch from
    # contiguous per-version phases and cross-check the independent receipts.
    ordered = []
    for version in range(steps):
        if policy is not None and version not in closures:
            raise ValueError(f"Missing pdt_closed at version {version}")
        changes, epoch = closures.get(version, (2, 2 * (version + 1)))
        if epoch != len(ordered) + changes or epoch > len(epochs):
            raise ValueError(f"Inconsistent pdt_switch count at version {version}")
        for phase in range(1, changes + 1):
            if (version, phase) not in epochs:
                raise ValueError(f"Missing pdt_switch at version {version} phase {phase}")
            ordered.append(dict(epoch=len(ordered) + 1, **epochs[version, phase]))
    if len(ordered) != len(epochs):
        raise ValueError("Unexpected extra pdt_switch events")
    if not ordered:
        return _no_switches(directory, expect_reuse)
    return summarize(directory, ordered, tp=2, expect_reuse=expect_reuse)
