"""CPU-only evidence checks for resident bidirectional weight and PD changes."""

import pytest

from examples.qwen4_rl.tp_pd_report import summarize

pytestmark = [pytest.mark.cpu, pytest.mark.level0]

_BASE = [17, 82, 9, 0]


def _status(seconds, **result):
    return dict(seconds=seconds, error=None, result=result)


def _engine(sequence, kind, slot):
    tp = 2 if sequence % 2 else 4
    members, transfer, pd = [], [], []
    for rank in range(4):
        members.append(_status(0.002, pid=1 + 4 * slot + rank, rank=rank, replica=rank // 2, local_rank=rank % 2))
        if sequence:
            transfer.append(
                _status(
                    1.0 + rank / 10 + slot / 10,
                    source_tp=8 // tp,
                    target_tp=tp,
                    target_rank=rank % tp,
                    param_count=42,
                    bytes_written=1000 + rank,
                    gather_calls=16 // tp,
                    elapsed_s=0.9,
                    verify=kind == "verify",
                    verify_reference=kind == "verify" and tp == 4,
                )
            )
        prefill = (slot == 0) if tp == 4 or rank >= 2 else (slot == 1)
        pd.append(
            _status(
                0.5 if prefill else 0.8,
                role="prefill" if prefill else "decode",
                prefill_steps=int(prefill),
                decode_steps=0 if prefill else 3,
                tokens=_BASE[:1] if prefill else _BASE.copy(),
                nbytes=2000 + rank,
                transfer_ms=0.01 if prefill else 0.0,
                checksum_verified=not prefill and kind in ("verify", "baseline"),
            )
        )
    return dict(sequence=sequence, tp=tp, participants=members, transfer=transfer, pd=pd)


@pytest.fixture
def records():
    plan = ["baseline", "verify", "verify", "warmup", "warmup", "timed", "timed", "timed", "timed", "verify", "verify"]
    return [
        dict(
            sequence=i,
            kind=kind,
            tp=2 if i % 2 else 4,
            wall_s=float(i) if kind == "timed" else 100.0,
            engines=dict(regular=_engine(i, kind, 0), fast=_engine(i, kind, 1)),
        )
        for i, kind in enumerate(plan)
    ]


def test_only_timed_pairs_contribute(records):
    result = summarize(records, 2, _BASE)
    assert result["success"] is True and result["rounds"] == 2
    forward, reverse = (result["directions"][name] for name in ("tp4_to_tp2", "tp2_to_tp4"))
    assert forward["wall_s"] == dict(mean=6.0, median=6.0, min=5.0, max=7.0)
    assert reverse["wall_s"]["median"] == 7.0
    assert forward["transfer_s"]["mean"] == pytest.approx(1.4)
    assert reverse["pd_s"]["mean"] == pytest.approx(0.8)
    assert forward["gather_calls_per_rank"] == 8 and reverse["gather_calls_per_rank"] == 4
    assert forward["pd_pairs_per_switch"] == 2 and reverse["pd_pairs_per_switch"] == 1
    assert forward["pd_bytes"]["mean"] == 8006


@pytest.mark.parametrize(
    "seq, slot, phase, rank, field, bad",
    [
        (0, "fast", "pd", 0, "checksum_verified", False),
        (1, "regular", "pd", 0, "checksum_verified", False),
        (9, "fast", "pd", 3, "checksum_verified", False),
        (5, "fast", "pd", 2, "role", "prefill"),
        (5, "regular", "pd", 0, "prefill_steps", 1),
        (6, "fast", "pd", 0, "decode_steps", 2),
        (5, "regular", "pd", 2, "tokens", [11]),
        (6, "fast", "pd", 3, "tokens", [17, 82, 9, False]),
        (6, "regular", "pd", 3, "nbytes", 1),
        (3, "regular", "pd", 1, "transfer_ms", float("nan")),
        (5, "fast", "participants", 1, "pid", 1),
        (6, "fast", "participants", 2, "pid", 33),
        (5, "regular", "participants", 1, "local_rank", 0),
        (6, "regular", "participants", 3, "replica", 0),
        (1, "regular", "transfer", 0, "verify_reference", True),
        (2, "regular", "transfer", 0, "verify_reference", False),
        (5, "fast", "transfer", 1, "verify", True),
        (10, "fast", "transfer", 3, "verify", False),
        (6, "regular", "transfer", 3, "target_rank", 1),
        (5, "regular", "transfer", 0, "source_tp", 2),
        (5, "regular", "transfer", 0, "gather_calls", 1),
        (5, "regular", "transfer", 0, "bytes_written", 0),
        (5, "regular", "transfer", 0, "param_count", True),
        (5, "regular", "transfer", 0, "elapsed_s", 8.0),
    ],
)
def test_invalid_rank_evidence(records, seq, slot, phase, rank, field, bad):
    records[seq]["engines"][slot][phase][rank]["result"][field] = bad
    with pytest.raises(ValueError):
        summarize(records, 2, _BASE)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.pop(),
        lambda r: r[1].update(kind="timed"),
        lambda r: r[1].update(tp=4),
        lambda r: r[3]["engines"]["fast"].update(sequence=2),
        lambda r: r[3]["engines"].pop("regular"),
        lambda r: r[5].update(wall_s=1.5),
        lambda r: r[6].update(wall_s=float("inf")),
        lambda r: r[0]["engines"]["fast"].update(transfer=[{}]),
        lambda r: r[3]["engines"]["fast"]["transfer"].pop(),
        lambda r: r[5]["engines"]["regular"]["pd"][1].update(error="failed"),
        lambda r: r[6]["engines"]["regular"]["participants"][0].update(seconds=-1.0),
    ],
)
def test_incomplete_or_unordered_evidence(records, mutate):
    mutate(records)
    with pytest.raises(ValueError):
        summarize(records, 2, _BASE)
