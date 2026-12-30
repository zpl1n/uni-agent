"""Validate the two resident engines at each online dispatch boundary."""

if __package__:
    from . import tp_pd_report as report
else:
    import tp_pd_report as report


def _identity(ready):
    if not isinstance(ready, dict) or set(ready) != set(report._SLOTS):
        raise ValueError("Expected both engines")
    pids = {}
    baseline = None
    for slot in report._SLOTS:
        engine = ready[slot]
        ids = engine.get("pids")
        if not isinstance(ids, list | tuple) or len(ids) != 4 or not all(map(report._positive, ids)):
            raise ValueError("Expected four scheduler PIDs per engine")
        pids[slot] = tuple(ids)
        tokens = report._tokens(engine.get("baseline"), 4)
        if baseline is not None and tokens != baseline:
            raise ValueError("Standalone TP4 engines disagree")
        baseline = tokens
    if len(set(pids["regular"] + pids["fast"])) != 8:
        raise ValueError("Expected eight distinct scheduler PIDs")
    return pids, baseline


def probes(records, ready):
    """Validate the baseline, verification, warmup and final verification on the same workers."""
    pids, baseline = _identity(ready)
    report._validate_records(records, 0, baseline, strided=True, expected_pids=list(pids["regular"] + pids["fast"]))
    return dict(success=True, probes=len(records))


def _requests(batch, tp):
    if not isinstance(batch, list) or len(batch) > 4 // tp:
        raise ValueError("Invalid dispatch width")
    seen = set()
    for req in batch:
        rid, ids, budget = req.get("rid"), req.get("ids"), req.get("budget")
        if (
            not isinstance(rid, str)
            or not rid
            or not rid.isascii()
            or rid in seen
            or not isinstance(ids, list)
            or not 1 <= len(ids) <= 1024
            or type(budget) is not int
            or not 2 <= budget <= 16
        ):
            raise ValueError("Invalid online request")
        report._tokens(ids, len(ids))
        seen.add(rid)


def _tokens(rows, batch, tp):
    # For each lane, collect all ranks before comparing the first P token with D.
    outputs = [{} for _ in batch]
    for rank, pair in enumerate(zip(rows["regular"], rows["fast"], strict=True)):
        lane = rank % 2 if tp == 2 else 0
        if lane >= len(batch):
            if pair != ({"role": "idle"}, {"role": "idle"}):
                raise ValueError("Unassigned lane executed a request")
            continue
        req = batch[lane]
        if pair[0].get("nbytes") != pair[1].get("nbytes"):
            raise ValueError("PD peer byte counts differ")
        for slot, row in zip(report._SLOTS, pair, strict=True):
            prefill = (slot == "regular") == (tp == 4 or lane == 1)
            role = "prefill" if prefill else "decode"
            tokens = report._tokens(row.get("tokens"), 1 if prefill else req["budget"])
            if (
                row.get("rid") != req["rid"]
                or row.get("role") != role
                or not report._integer(row.get("prefill_steps"), int(prefill))
                or not report._integer(row.get("decode_steps"), 0 if prefill else req["budget"] - 1)
                or not report._positive(row.get("nbytes"))
                or row.get("checksum_verified") is not False
                or outputs[lane].setdefault(role, tokens) != tokens
            ):
                raise ValueError("Inconsistent online PD result")
            report._duration(row.get("transfer_ms"), allow_zero=True)
    if any(out["prefill"] != out["decode"][:1] for out in outputs):
        raise ValueError("Decode did not continue the prefill token")
    return [out["decode"] for out in outputs]


class Evidence:
    """Advance only after both engines have acknowledged the same operation."""

    def __init__(self, ready):
        self.pids, _ = _identity(ready)
        self.sequence = 0
        self.tp = 4
        self.inventory = {}

    def check(self, step, engines, wall_s):
        wall = report._duration(wall_s)
        tp = step.get("target_tp")
        batch = step.get("requests")
        if (
            not report._integer(step.get("sequence"), self.sequence)
            or not report._integer(tp, self.tp if batch else 8 // self.tp)
            or not isinstance(engines, dict)
            or set(engines) != set(self.pids)
        ):
            raise ValueError("Invalid online sequence, layout or engine set")
        _requests(batch, tp)
        rows = {}
        inventory = self.inventory.copy()
        for slot, engine in engines.items():
            report._check_order(engine, self.sequence, tp)
            if report._pids(engine, True) != self.pids[slot]:
                raise ValueError("Changed scheduler PID")
            if batch:
                if engine.get("transfer") != []:
                    raise ValueError("Unexpected weight movement while serving")
                rows[slot], elapsed = report._phase(engine, "pd")
            else:
                if engine.get("pd") != []:
                    raise ValueError("Unexpected request while switching")
                elapsed = report._weights(engine, tp, False, inventory, True)
            if wall + report._TOLERANCE_S < elapsed + max(m["seconds"] for m in engine["participants"]):
                raise ValueError("Wall time does not cover all engine phases")
        if len({shard["param_count"] for shard in inventory.values()}) > 1:
            raise ValueError("Parameter counts differ across directions")
        result = _tokens(rows, batch, tp) if batch else []
        self.inventory = inventory
        self.sequence += 1
        self.tp = tp
        return result
