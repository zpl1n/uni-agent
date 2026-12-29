"""Verify single-engine TP transitions without launching devices."""

import json
from types import SimpleNamespace

import pytest

from examples.qwen4_rl import tp_inplace as app


def rank_rows(fn):
    return [dict(seconds=0.000001, error=None, result=fn(i)) for i in range(4)]


class Engine:
    def __init__(self):
        self.workers = [SimpleNamespace(pid=20 + i, is_alive=lambda: True) for i in range(4)]
        self._scheduler_init_result = SimpleNamespace(scheduler_procs=self.workers)
        self.calls = []
        self.rounds = 0

    def collective_rpc(self, name, action, **kwargs):
        assert name == app.RPC
        self.calls.append(action)
        identity = rank_rows(lambda i: dict(rank=i, pid=20 + i, replica=i // 2, local_rank=i % 2))
        if action == "prepare":
            return dict(prepare=identity)
        assert action == "roundtrip" and json.loads(kwargs["input_ids"]) == [1, 2]
        self.rounds += 1

        def transfer(src, dst):
            return rank_rows(
                lambda i: dict(
                    source_tp=src,
                    target_tp=dst,
                    target_rank=i % dst,
                    verify=True,
                    verify_reference=dst == 4,
                    param_count=3,
                    bytes_written=16,
                )
            )

        return dict(
            round=self.rounds,
            participants=identity,
            tp4_to_tp2=transfer(4, 2),
            tp2_to_tp4=transfer(2, 4),
            tp2_generate=rank_rows(lambda i: [10, 11, 12, 13]),
        )


@pytest.fixture
def report(monkeypatch):
    monkeypatch.setattr(app.smoke, "greedy", lambda engine, ids: [3, 4, 5, 6])
    engine = Engine()
    result = app.measure(engine, [1, 2], 2)
    assert engine.calls == ["prepare", "roundtrip", "roundtrip"]
    return json.loads(json.dumps(result))


def test_accept_only_complete_runs(report):
    app.verify(report, 2)
    with pytest.raises(ValueError):
        app.verify(report, 1)


@pytest.mark.parametrize("fault", ["replaced", "tp2", "round", "reference", "written", "short", "missing", "tp4"])
def test_fail_closed(report, fault):
    second = report["rounds"][1]
    if fault == "replaced":
        second["participants"][2]["result"]["pid"] += 3
    elif fault == "tp2":
        second["tp2_generate"][3]["result"][1] += 1
    elif fault == "round":
        second["round"] = 1
    elif fault == "reference":
        second["tp2_to_tp4"][0]["result"]["verify_reference"] = False
    elif fault == "written":
        second["tp4_to_tp2"][1]["result"]["bytes_written"] = 0
    elif fault == "short":
        second["tp4_to_tp2"][1]["seconds"] = 2.0
    elif fault == "missing":
        second["tp2_to_tp4"].pop()
    else:
        second["tp4_restored"][0] += 1
    with pytest.raises(ValueError):
        app.verify(report, 2)
