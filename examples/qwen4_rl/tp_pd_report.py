"""Validate both resident TP4 engines before reporting timed TP + PD transitions."""

import math
from statistics import fmean, median

_SLOTS = ("regular", "fast")
_TOLERANCE_S = 1e-3
_TRANSFER_TARGET_S = 0.5


def _integer(value, expected):
    return type(value) is int and value == expected


def _positive(value):
    return type(value) is int and value > 0


def _duration(value, *, allow_zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (not allow_zero and value == 0):
        raise ValueError("Invalid timing evidence")
    return value


def _tokens(ids, count):
    if not isinstance(ids, list) or len(ids) != count or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("Invalid greedy tokens")
    return ids


def _check_order(item, sequence, tp):
    if not isinstance(item, dict) or not _integer(item.get("sequence"), sequence) or not _integer(item.get("tp"), tp):
        raise ValueError(f"Invalid sequence or TP at transition {sequence}")


def _phase(engine, name):
    statuses = engine.get(name)
    if not isinstance(statuses, list) or len(statuses) != 4:
        raise ValueError(f"Expected four ranks for {name}")
    for status in statuses:
        if (
            not isinstance(status, dict)
            or status.get("error", True) is not None
            or not isinstance(status.get("result"), dict)
        ):
            raise ValueError(f"Failed or missing rank result for {name}")
        _duration(status.get("seconds"))
    return [s["result"] for s in statuses], max(s["seconds"] for s in statuses)


def _pids(engine, strided):
    members, _ = _phase(engine, "participants")
    for rank, member in enumerate(members):
        pair, lane = divmod(rank, 2)
        if (
            not _positive(member.get("pid"))
            or not _integer(member.get("rank"), rank)
            or not _integer(member.get("replica"), lane if strided else pair)
            or not _integer(member.get("local_rank"), pair if strided else lane)
        ):
            raise ValueError("Incorrect scheduler or TP subgroup membership")
    return tuple(member["pid"] for member in members)


def _weights(engine, tp, verify, inventory, strided):
    shards, elapsed = _phase(engine, "transfer")
    for rank, shard in enumerate(shards):
        if (
            not _integer(shard.get("source_tp"), 8 // tp)
            or not _integer(shard.get("target_tp"), tp)
            or not _integer(shard.get("target_rank"), rank // 2 if strided and tp == 2 else rank % tp)
            or shard.get("verify") is not verify
            or shard.get("verify_reference") is not (verify and tp == 4)
            or shard.get("strided", False) is not strided
        ):
            raise ValueError("Unexpected transfer direction, rank or verification mode")
        # Only count payload collectives. Verification may also compare the
        # TP2 replicas, but the reverse layout must be written from local data.
        traffic = ("gather_calls", "gather_bytes", "wire_bytes") if strided else ("gather_calls",)
        counts = {k: shard.get(k) for k in ("param_count", *traffic)}
        local = strided and tp == 4
        if (
            not _positive(shard.get("bytes_written"))
            or not _positive(counts["param_count"])
            or not all(_integer(counts[k], 0) if local else _positive(counts[k]) for k in traffic)
            or inventory.setdefault(tp, counts) != counts
        ):
            raise ValueError("Inconsistent weight inventory or AllGather calls")
        if strided:
            pipelined = shard.get("pipelined")
            if (
                type(pipelined) is not bool
                or (local and pipelined)
                or (not local and not verify and not pipelined)
                or counts["wire_bytes"] < counts["gather_bytes"]
            ):
                raise ValueError("Invalid strided transfer pipeline or payload size")
        if "elapsed_s" in shard and _duration(shard["elapsed_s"]) > engine["transfer"][rank]["seconds"] + _TOLERANCE_S:
            raise ValueError("Weight transfer exceeds rank timing")
    return elapsed


def _pd(engine, tp, slot, baseline, verify, strided):
    rows, elapsed = _phase(engine, "pd")
    for rank, row in enumerate(rows):
        second_replica = rank % 2 == 1 if strided else rank >= 2
        prefill = (slot == "regular") == (tp == 4 or second_replica)
        steps = 1 if prefill else 4
        if (
            row.get("role") != ("prefill" if prefill else "decode")
            or not _integer(row.get("prefill_steps"), int(prefill))
            or not _integer(row.get("decode_steps"), 0 if prefill else 3)
            or _tokens(row.get("tokens"), steps) != baseline[:steps]
        ):
            raise ValueError("Invalid PD role, step count or output tokens")
        if (
            not _positive(row.get("nbytes"))
            or type(row.get("checksum_verified")) is not bool
            or (verify and not prefill and not row["checksum_verified"])
        ):
            raise ValueError("Incomplete PD state transfer evidence")
        _duration(row.get("transfer_ms"), allow_zero=True)
    return rows, elapsed


def _stats(values):
    return dict(mean=fmean(values), median=median(values), min=min(values), max=max(values))


def _validate_records(records, rounds, baseline, *, strided, expected_pids=None):
    """Validate the paired probes, with optional timed transitions in between."""
    if type(strided) is not bool:
        raise ValueError("Expected a boolean strided mode")
    if type(rounds) is not int or rounds < 0 or not isinstance(records, list) or len(records) != 1 + 2 * (rounds + 3):
        raise ValueError("Expected baseline, verification, warmup, timed pairs and final verification")
    _tokens(baseline, 4)
    inventory = {}
    samples = {2: [], 4: []}
    kinds = ["baseline", "verify", "verify", "warmup", "warmup"] + ["timed"] * (2 * rounds) + ["verify", "verify"]
    for sequence, (record, kind) in enumerate(zip(records, kinds, strict=True)):
        tp = 2 if sequence % 2 else 4
        _check_order(record, sequence, tp)
        engines = record.get("engines")
        if record.get("kind") != kind or not isinstance(engines, dict) or set(engines) != set(_SLOTS):
            raise ValueError("Unexpected transition kind or engine set")
        wall = _duration(record.get("wall_s"))
        pids = []
        transfers, services, peers = [], [], []
        for slot in _SLOTS:
            engine = engines[slot]
            _check_order(engine, sequence, tp)
            pids.extend(_pids(engine, strided))
            if sequence:
                transfers.append(_weights(engine, tp, kind == "verify", inventory, strided))
            elif engine.get("transfer") != []:
                raise ValueError("Baseline must not change weights")
            rows, service = _pd(engine, tp, slot, baseline, kind in ("baseline", "verify"), strided)
            services.append(service)
            peers.append([row["nbytes"] for row in rows])
            if wall + _TOLERANCE_S < service + (transfers[-1] if transfers else 0):
                raise ValueError("Wall time does not cover engine transfer and PD phases")
        if len(set(pids)) != 8 or (expected_pids is not None and expected_pids != pids):
            raise ValueError("Duplicate or changed scheduler PID")
        expected_pids = pids
        if peers[0] != peers[1]:
            raise ValueError("PD peer byte counts differ")
        if kind == "timed":
            written = [s["result"]["bytes_written"] for e in engines.values() for s in e["transfer"]]
            samples[tp].append((wall, max(transfers), max(services), sum(peers[0]), sum(written)))
    if inventory[2]["param_count"] != inventory[4]["param_count"]:
        raise ValueError("Parameter counts differ across directions")
    return samples, inventory


def summarize(records, rounds, baseline, *, strided=False):
    """Validate every transition, excluding warmup and both verification pairs from timing."""
    if type(rounds) is not int or rounds < 1:
        raise ValueError("Expected at least one timed round")
    samples, inventory = _validate_records(records, rounds, baseline, strided=strided)

    # Sibling engines can overlap. The slowest ranks of different phases
    # need not coincide, so do not infer wall time by adding stage maxima.
    directions = {}
    for tp, values in samples.items():
        wall, transfer, pd, nbytes, written = zip(*values, strict=True)
        counts = inventory[tp]
        direction = dict(
            samples=len(values),
            wall_s=_stats(wall),
            transfer_s=_stats(transfer),
            pd_s=_stats(pd),
            pd_bytes=_stats(nbytes),
            pd_pairs_per_switch=4 // tp,
            param_count=counts["param_count"],
            weight_bytes_all_ranks=_stats(written),
            gather_calls_per_rank=counts["gather_calls"],
        )
        if strided:
            direction.update(gather_bytes_per_rank=counts["gather_bytes"], wire_bytes_per_rank=counts["wire_bytes"])
        directions[f"tp{8 // tp}_to_tp{tp}"] = direction
    result = dict(success=True, rounds=rounds, directions=directions)
    if strided:
        timings = [d["transfer_s"] for d in directions.values()]
        result.update(
            strided=True,
            transfer_target_s=_TRANSFER_TARGET_S,
            both_means_below_target=all(t["mean"] < _TRANSFER_TARGET_S for t in timings),
            all_samples_below_target=all(t["max"] < _TRANSFER_TARGET_S for t in timings),
        )
    return result
