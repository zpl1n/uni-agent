"""Build reproducible synthetic token-ID requests for Qwen4 /generate.

Each prompt has two independent session IDs. Lengths and budgets control the
load, not the semantic difficulty. Use ignore_eos for exact-length runs.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

BUCKETS = ("short", "medium", "long")


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _triple(values, minimum):
    if len(values) != 3 or any(type(n) is not int or n < minimum for n in values):
        raise ValueError(f"Expected three integers >= {minimum} in short,medium,long order")


def build_workload(groups=16, seed=42, budgets=(16, 64, 256), prompt_lengths=(64, 128, 256), mix=(10, 4, 2)):
    """Apportion whole groups by largest remainder, then shuffle using a local RNG."""
    if type(groups) is not int or groups < 1 or type(seed) is not int:
        raise ValueError("Expected positive groups and an integer seed")
    _triple(budgets, 1)
    _triple(prompt_lengths, 1)
    _triple(mix, 0)
    if not sum(mix):
        raise ValueError("At least one mix weight must be positive")
    quotas = [divmod(groups * n, sum(mix)) for n in mix]
    counts = [count for count, _ in quotas]
    for i in sorted(range(3), key=lambda i: -quotas[i][1])[: groups - sum(counts)]:
        counts[i] += 1
    choices = [i for i, n in enumerate(counts) for _ in range(n)]
    rng = random.Random(seed)
    rng.shuffle(choices)
    rows = []
    for index, i in enumerate(choices):
        # Stay in the ordinary text vocabulary, below special and media IDs.
        ids = [rng.randrange(256, 32000) for _ in range(prompt_lengths[i])]
        uid = f"g{index:05d}-{digest([ids, budgets[i]])[:16]}"
        for session in range(2):
            rows.append(
                dict(
                    request_id=f"{uid}-{session}",
                    uid=uid,
                    session_id=session,
                    bucket=BUCKETS[i],
                    input_ids=ids.copy(),
                    max_new_tokens=budgets[i],
                )
            )
    return rows


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate_workload(rows):
    """Reject ambiguous IDs, unpaired sessions and unequal prompts within a pair."""
    if not rows:
        raise ValueError("Empty workload")
    requests = set()
    groups = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a request object")
        rid, uid, session = (row.get(k) for k in ("request_id", "uid", "session_id"))
        ids, budget, bucket = (row.get(k) for k in ("input_ids", "max_new_tokens", "bucket"))
        if any(not isinstance(k, str) or not k.strip() for k in (rid, uid)) or rid in requests:
            raise ValueError("Missing or duplicate request ID, or invalid UID")
        if type(session) is not int or session not in (0, 1) or bucket not in BUCKETS:
            raise ValueError(f"Invalid session or bucket for {rid}")
        if type(budget) is not int or budget < 1:
            raise ValueError(f"Invalid token budget for {rid}")
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError(f"Invalid input IDs for {rid}")
        requests.add(rid)
        sessions = groups.setdefault(uid, {})
        if session in sessions:
            raise ValueError(f"Duplicate session for {uid}")
        sessions[session] = ids, budget, bucket
    for uid, sessions in groups.items():
        if len(sessions) != 2 or sessions[0] != sessions[1]:
            raise ValueError(f"Expected two matching sessions for {uid}")


def load_workload(path):
    rows = read_jsonl(path)
    validate_workload(rows)
    return rows


def _csv(value):
    return tuple(int(n) for n in value.split(","))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New workload JSONL")
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budgets", type=_csv, default="16,64,256", help="Output limits for short,medium,long")
    parser.add_argument("--prompt-lengths", type=_csv, default="64,128,256", help="Input lengths for short,medium,long")
    parser.add_argument("--mix", type=_csv, default="10,4,2", help="Relative group counts for short,medium,long")
    args = parser.parse_args(argv)
    try:
        rows = build_workload(args.groups, args.seed, args.budgets, args.prompt_lengths, args.mix)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=stream)


if __name__ == "__main__":
    main()
