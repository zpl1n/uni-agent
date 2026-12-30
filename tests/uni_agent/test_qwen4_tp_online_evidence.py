"""CPU-only acceptance tests for online dispatch and in-place TP changes."""

import pytest

from examples.qwen4_rl.tp_online_evidence import Evidence, probes
from examples.qwen4_rl.tp_pd_report import summarize

pytestmark = [pytest.mark.cpu, pytest.mark.level0]

BASE = [10, 11, 12, 13]
SLOTS = ("regular", "fast")


@pytest.fixture
def ready():
    return {side: dict(pids=list(range(1 + 4 * i, 5 + 4 * i)), baseline=BASE.copy()) for i, side in enumerate(SLOTS)}


def _status(**result):
    return dict(seconds=0.01, error=None, result=result)


def _dispatch(ready, seq, tp, *budgets, probe=None):
    batch = [dict(rid=f"task.{i}", ids=[17, i], budget=n) for i, n in enumerate(budgets)]
    step = dict(sequence=seq, target_tp=tp, requests=batch)
    engines = {}
    verify = probe == "verify"
    for side in SLOTS:
        members, transfer, pd = [], [], []
        for rank, pid in enumerate(ready[side]["pids"]):
            members.append(_status(pid=pid, rank=rank, replica=rank % 2, local_rank=rank // 2))
            if not batch or (probe and seq):
                transfer.append(
                    _status(
                        source_tp=8 // tp,
                        target_tp=tp,
                        target_rank=rank // 2 if tp == 2 else rank,
                        verify=verify,
                        verify_reference=verify and tp == 4,
                        strided=True,
                        gather_calls=int(tp == 2),
                        gather_bytes=400 if tp == 2 else 0,
                        wire_bytes=512 if tp == 2 else 0,
                        bytes_written=1000,
                        param_count=25,
                        pipelined=tp == 2 and not verify,
                    )
                )
            if not batch:
                continue
            lane = rank % 2 if tp == 2 else 0
            if lane >= len(batch):
                pd.append(_status(role="idle"))
                continue
            prefill = (side == "regular") == (tp == 4 or lane == 1)
            tokens = BASE.copy() if probe else list(range(100 * lane, 100 * lane + budgets[lane]))
            pd.append(
                _status(
                    rid=batch[lane]["rid"],
                    role="prefill" if prefill else "decode",
                    prefill_steps=int(prefill),
                    decode_steps=0 if prefill else len(tokens) - 1,
                    tokens=tokens[:1] if prefill else tokens,
                    nbytes=100 + rank,
                    checksum_verified=not prefill and (verify or probe == "baseline"),
                    transfer_ms=0.0,
                )
            )
        engines[side] = dict(sequence=seq, tp=tp, participants=members, transfer=transfer, pd=pd)
    return step, engines, 0.1


def test_variable_lanes_and_bidirectional_dispatch(ready):
    evidence = Evidence(ready)
    assert evidence.check(*_dispatch(ready, 0, 4, 2)) == [[0, 1]]
    assert evidence.check(*_dispatch(ready, 1, 2)) == []
    assert evidence.check(*_dispatch(ready, 2, 2, 3, 16)) == [[0, 1, 2], list(range(100, 116))]
    assert evidence.check(*_dispatch(ready, 3, 2, 5)) == [list(range(5))]
    assert evidence.check(*_dispatch(ready, 4, 4)) == []
    assert evidence.check(*_dispatch(ready, 5, 4, 4)) == [list(range(4))]
    assert evidence.tp == 4 and evidence.sequence == 6


@pytest.mark.parametrize(
    "field,value",
    [
        ("rid", "task.1"),
        ("prefill_steps", 1),
        ("decode_steps", False),
        ("tokens", [0, 42]),
        ("role", "prefill"),
        ("nbytes", 900),
        ("checksum_verified", True),
    ],
)
def test_reject_misrouted_or_failed_lane(ready, field, value):
    evidence = Evidence(ready)
    evidence.check(*_dispatch(ready, 0, 2))
    step, engines, wall = _dispatch(ready, 1, 2, 2, 3)
    engines["regular"]["pd"][2]["result"][field] = value
    with pytest.raises(ValueError):
        evidence.check(step, engines, wall)
    assert evidence.sequence == 1 and evidence.tp == 2


def test_refuse_unexpected_idle_lane_or_stale_prefill(ready):
    evidence = Evidence(ready)
    evidence.check(*_dispatch(ready, 0, 2))
    step, engines, wall = _dispatch(ready, 1, 2, 2)
    engines["regular"]["pd"][1]["result"].update(rid="x")
    with pytest.raises(ValueError):
        evidence.check(step, engines, wall)
    step, engines, wall = _dispatch(ready, 1, 2, 2)
    for rank in (0, 2):
        engines["fast"]["pd"][rank]["result"]["tokens"] = [99]
    with pytest.raises(ValueError):
        evidence.check(step, engines, wall)


@pytest.mark.parametrize(
    "seq,tp,budgets", [(1, 4, (2,)), (0, 4, ()), (0, 4, (2, 3)), (0, 2, (3,)), (0, 4, (1,)), (0, 4, (17,))]
)
def test_reject_illegal_operations(ready, seq, tp, budgets):
    with pytest.raises(ValueError):
        Evidence(ready).check(*_dispatch(ready, seq, tp, *budgets))


def test_reject_partial_switch_and_hidden_work(ready):
    evidence = Evidence(ready)
    step, engines, wall = _dispatch(ready, 0, 2)
    with pytest.raises(ValueError):
        evidence.check(step, engines, 0.001)
    engines["regular"]["transfer"].pop()
    with pytest.raises(ValueError):
        evidence.check(step, engines, wall)
    evidence.check(*_dispatch(ready, 0, 2))
    step, engines, wall = _dispatch(ready, 1, 4)
    engines["fast"]["transfer"][0]["result"]["gather_calls"] = 1
    with pytest.raises(ValueError):
        evidence.check(step, engines, wall)
    step, engines, wall = _dispatch(ready, 1, 2, 2)
    engines["regular"]["transfer"] = [{}]
    with pytest.raises(ValueError):
        evidence.check(step, engines, wall)
    step, engines, wall = _dispatch(ready, 1, 2, 2)
    engines["fast"]["participants"][2]["result"]["pid"] = 500
    with pytest.raises(ValueError):
        evidence.check(step, engines, wall)


def test_probes_verify_before_and_after_online_work(ready):
    records = []
    stages = ("baseline", "verify", "verify", "warmup", "warmup", "verify", "verify")
    for seq, kind in enumerate(stages):
        tp = 2 if seq % 2 else 4
        _, engines, wall = _dispatch(ready, seq, tp, *([4] * (4 // tp)), probe=kind)
        records.append(dict(sequence=seq, kind=kind, tp=tp, engines=engines, wall_s=wall))
    assert probes(records, ready) == dict(success=True, probes=7)
    with pytest.raises(ValueError):
        summarize(records, 0, BASE, strided=True)
    with pytest.raises(ValueError):
        probes(records[:-1], ready)
    ready["fast"]["pids"][1] += 20
    with pytest.raises(ValueError):
        probes(records, ready)
    ready["fast"]["pids"][1] -= 20
    records[-1]["engines"]["fast"]["pd"][2]["result"]["checksum_verified"] = False
    with pytest.raises(ValueError):
        probes(records, ready)
