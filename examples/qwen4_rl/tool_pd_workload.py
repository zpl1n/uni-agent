"""Build paired token-shape replays. Tool arguments and observations never enter the workload."""

import hashlib
import json
import math
import random
from pathlib import Path


def filler(count, seed):
    rng = random.Random(seed)
    return [rng.randrange(256, 32000) for _ in range(count)]


def _positive(value):
    return type(value) is int and value > 0


def _seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _traces(directory):
    files = sorted(Path(directory).glob("*.jsonl"))
    if not files:
        raise ValueError("Expected per-episode JSONL traces")
    for path in files:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            raise ValueError("Empty trace")
        turns = []
        for i, row in enumerate(rows):
            last = i + 1 == len(rows)
            if (
                row.get("status") != ("finished" if last else "completed")
                or row.get("tool_status") not in ((None, "ok") if last else ("ok",))
                or not _positive(row.get("prompt_tokens"))
                or not _positive(row.get("completion_tokens"))
                or not _seconds(row.get("delay_s"))
            ):
                raise ValueError("Expected complete successful episodes with usage and tool timing")
            added = 0
            if not last:
                next_p = rows[i + 1].get("prompt_tokens")
                if not _positive(next_p) or not isinstance(row.get("tool"), str) or not row["tool"]:
                    raise ValueError("Missing next prompt or tool category")
                added = next_p - row["prompt_tokens"] - row["completion_tokens"]
                if added < 0:
                    raise ValueError("Context truncation cannot be represented by an append-only replay")
            # A terminal submit may take time but never causes another model request.
            turns.append(
                dict(
                    budget=row["completion_tokens"],
                    tool=None if last else row["tool"],
                    delay_s=row["delay_s"],
                    result_tokens=added,
                )
            )
        yield rows[0]["prompt_tokens"], turns


def calibration(directory, evaluation=None):
    """Optional prior from disjoint, earlier recordings; identical input files are rejected."""
    if not directory:
        return []
    if evaluation:

        def fingerprints(root):
            return {hashlib.sha256(p.read_bytes()).digest() for p in Path(root).glob("*.jsonl")}

        if fingerprints(directory) & fingerprints(evaluation):
            raise ValueError("Calibration traces overlap evaluation traces")
    samples = [
        (turn["tool"], turn["delay_s"], turn["result_tokens"])
        for _, turns in _traces(directory)
        for turn in turns
        if turn["tool"] is not None
    ]
    if not samples:
        raise ValueError("Calibration requires at least one returning tool")
    return samples


def _synthetic(groups, seed, scenario, burst_delay_s):
    if not _positive(groups) or scenario not in ("mixed", "burst", "no-tools"):
        raise ValueError("Invalid synthetic workload")
    rng = random.Random(seed)
    for i in range(groups):
        turns = []
        if scenario != "no-tools":
            for j in range(2):
                long = scenario == "burst" or (i + j) % 3 != 0
                delay = burst_delay_s if scenario == "burst" else rng.uniform(1, 6) if long else rng.uniform(0.1, 1)
                turns.append(
                    dict(
                        budget=24 if j == 0 else 8,
                        tool="search" if long else "lookup",
                        delay_s=delay,
                        result_tokens=1024 if long else 64,
                    )
                )
        turns.append(dict(budget=8, tool=None, delay_s=0.0, result_tokens=0))
        yield 128, turns


def build(*, groups=8, seed=42, scenario="mixed", trace_dir=None, context_length=8192, burst_delay_s=3.0):
    """Mirror each recorded shape into two independent sessions with one shared synthetic prompt."""
    if not _seconds(burst_delay_s):
        raise ValueError("Expected a finite nonnegative tool duration")
    rows = []
    shapes = _traces(trace_dir) if trace_dir else _synthetic(groups, seed, scenario, burst_delay_s)
    for i, (length, turns) in enumerate(shapes):
        if length + sum(t["budget"] + t["result_tokens"] for t in turns) > context_length:
            raise ValueError("Replay exceeds model context")
        uid = f"group-{i:05d}"
        ids = filler(length, f"{seed}-{uid}")
        for session in range(2):
            rows.append(
                dict(
                    uid=uid,
                    request_id=f"{uid}-{session}",
                    session_id=session,
                    input_ids=ids.copy(),
                    turns=[dict(t) for t in turns],
                )
            )
    return rows
