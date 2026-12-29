"""Validate evidence of TP4 ↔ two TP2 round trips on resident Qwen4 engines."""

import sys

_LAYOUT = {"tp4": (4, 0), "tp2_a": (2, 0), "tp2_b": (2, 2)}
_OPERATIONS = (
    ("tp4", "export"),
    ("tp2_a", "restore"),
    ("tp2_b", "restore"),
    ("tp2_a", "export"),
    ("tp2_b", "export"),
    ("tp4", "restore"),
)


def _seconds(row, field):
    value = row.get(field)
    if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
        raise ValueError(f"Expected positive finite {field}")
    return float(value)


def _ids(row, field):
    ids = row.get(field)
    if not isinstance(ids, list) or len(ids) != 4 or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError(f"Expected four nonnegative token IDs in {field}")
    return ids


def _identity(row, slot):
    workers = row.get("scheduler_pids")
    if not isinstance(workers, list) or len(workers) != _LAYOUT[slot][0]:
        raise ValueError(f"Invalid scheduler_pids for {slot}")
    pids = (row.get("pid"), *workers)
    if any(type(pid) is not int or pid <= 0 for pid in pids):
        raise ValueError(f"Invalid process ID for {slot}")
    return pids


def _check_sessions(sessions):
    if not isinstance(sessions, dict) or sessions.keys() != _LAYOUT.keys():
        raise ValueError("Expected exactly tp4, tp2_a and tp2_b sessions")
    identities = {}
    seen = set()
    for slot, (tp, base) in _LAYOUT.items():
        row = sessions[slot]
        if not isinstance(row, dict) or type(row.get("tp")) is not int or row["tp"] != tp:
            raise ValueError(f"Invalid TP size for {slot}")
        if type(row.get("base_gpu_id")) is not int or row["base_gpu_id"] != base:
            raise ValueError(f"Invalid base_gpu_id for {slot}")
        _seconds(row, "startup_s")
        _ids(row, "baseline_ids")
        identities[slot] = _identity(row, slot)
        for pid in identities[slot]:
            if pid in seen:
                raise ValueError(f"Duplicate resident process ID {pid}")
            seen.add(pid)
    if sessions["tp2_a"]["baseline_ids"] != sessions["tp2_b"]["baseline_ids"]:
        raise ValueError("TP2 baseline tokens differ")
    return identities


def _check_round(row, identities, expected):
    operations = row.get("operations") if isinstance(row, dict) else None
    if not isinstance(operations, list) or len(operations) != len(_OPERATIONS):
        raise ValueError("Expected six operations per round")
    durations = []
    for op, (slot, action) in zip(operations, _OPERATIONS, strict=True):
        if not isinstance(op, dict) or (op.get("slot"), op.get("action")) != (slot, action):
            raise ValueError(f"Expected {slot}.{action}")
        if _identity(op, slot) != identities[slot]:
            raise ValueError(f"Process identity changed during {slot}.{action}")
        elapsed = _seconds(op, "rpc_s")
        if action == "restore":
            elapsed += _seconds(op, "generate_s")
            ids = _ids(op, "greedy_ids")
            if expected.setdefault(slot, ids) != ids:
                raise ValueError(f"Greedy tokens changed for {slot}")
        durations.append(elapsed)
    if expected["tp2_a"] != expected["tp2_b"]:
        raise ValueError("Restored TP2 tokens differ")

    # The two TP2 engines can run in parallel in each direction.
    export4, restore_a, restore_b, export_a, export_b, restore4 = durations
    if _seconds(row, "forward_s") + 0.001 < export4 + max(restore_a, restore_b):
        raise ValueError("forward_s does not cover TP4 export and TP2 restore plus generation")
    if _seconds(row, "reverse_s") + 0.001 < max(export_a, export_b) + restore4:
        raise ValueError("reverse_s does not cover TP2 export and TP4 restore plus generation")


def verify_resident(report):
    """Raise ValueError for missing or inconsistent process, output or timing evidence."""
    if not isinstance(report, dict) or "trained_step" not in report:
        raise ValueError("Expected a resident report with trained_step")
    version, step = report.get("version"), report["trained_step"]
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Expected a nonempty version")
    if step is not None and (type(step) is not int or step <= 0 or version != str(step)):
        raise ValueError("Expected the published training version")
    sessions = report.get("sessions")
    identities = _check_sessions(sessions)
    # Trained weights can change the initial checkpoint's greedy output.
    expected = {slot: session["baseline_ids"] for slot, session in sessions.items()} if step is None else {}
    rounds = report.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("Expected at least one resident round trip")
    for row in rounds:
        _check_round(row, identities, expected)
