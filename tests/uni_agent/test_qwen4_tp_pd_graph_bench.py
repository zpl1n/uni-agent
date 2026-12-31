"""CPU checks for timed same-prompt PD waves and per-rank graph evidence."""

import io
import json
from types import SimpleNamespace

import pytest

from examples.qwen4_rl import tp_pd_graph_bench as bench
from tests.uni_agent.test_qwen4_tp_online_evidence import BASE, SLOTS, _dispatch

pytestmark = [pytest.mark.cpu, pytest.mark.level0]
IDS = list(range(45))


class Driver(bench.online.Resident):
    def __init__(self, graph):
        self.graph = graph
        self.ready = {
            side: dict(pids=list(range(1 + 4 * i, 5 + 4 * i)), baseline=BASE.copy()) for i, side in enumerate(SLOTS)
        }
        self.stream = io.StringIO()
        self.audit = bench.online.evidence.Evidence(self.ready)
        self.probes = []

    def execute(self, step):
        seq = step["sequence"]
        tp = step.get("target_tp", 2 if seq % 2 else 4)
        probe = step.get("kind")
        batch = step.get("requests")
        budgets = [4] * (4 // tp) if probe else [r["budget"] for r in batch]
        _, engines, wall = _dispatch(self.ready, seq, tp, *budgets, probe=probe)
        if not probe:
            if not batch:
                engines["fast"]["transfer"][3]["seconds"] = 0.03
            for engine in engines.values():
                for rank, item in enumerate(engine["pd"]):
                    row = item["result"]
                    decode = row["role"] == "decode"
                    row.update(
                        tokens=BASE.copy() if decode else BASE[:1],
                        graph_steps=3 if self.graph and decode else 0,
                        rid=batch[rank % 2 if tp == 2 else 0]["rid"],
                    )
        return engines, wall


@pytest.fixture
def replay(monkeypatch):
    def run(graph):
        times = iter([1, 1.3, 2, 2.4, 3, 3.5, 4, 4.6])
        monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(times)))
        driver = Driver(graph)
        result = bench.measure(driver, IDS, 2, graph=graph)
        return result, driver.ready, list(map(json.loads, driver.stream.getvalue().splitlines()))

    return run


@pytest.mark.parametrize("graph", [False, True])
def test_both_directions_and_controller_gap(replay, graph):
    result, ready, records = replay(graph)
    assert bench.summarize(records, ready, IDS, 2, graph=graph) == result
    assert len(records) == 15 and result["acceptance"]["probes"] == 7
    for name, wall, n in (("tp4_to_tp2", 0.4, 4), ("tp2_to_tp4", 0.5, 2)):
        d = result["directions"][name]
        assert d["wall_s"]["mean"] == pytest.approx(wall)
        assert d["switch_s"]["mean"] == d["first_request_s"]["mean"] == 0.1
        assert d["transfer_s"]["max"] == 0.03
        assert d["requests"] == n and d["decode_steps"] == n * 3
        assert d["graph_steps"] == (n * 3 if graph else 0)


@pytest.mark.parametrize(
    "bad", ["fallback", "prefill", "missing", "token", "pid", "final", "clock", "digest", "truncated"]
)
def test_reject_incomplete_or_inconsistent_replay(replay, bad):
    _, ready, records = replay(True)
    engine = records[6]["engines"]["regular"]
    row = engine["pd"][0]["result"]
    if bad == "fallback":
        row["graph_steps"] = 2
    elif bad == "prefill":
        engine["pd"][1]["result"]["graph_steps"] = 3
    elif bad == "missing":
        del row["graph_steps"]
    elif bad == "token":
        for k in (0, 2):
            engine["pd"][k]["result"]["tokens"][2] = 5
        records[6]["tokens"][0][2] = 5
    elif bad == "pid":
        engine["participants"][3]["result"]["pid"] = 1000
    elif bad == "final":
        records[-1]["engines"]["fast"]["pd"][0]["result"]["checksum_verified"] = False
    elif bad == "clock":
        records[6]["cutover_s"] = 0.19
    elif bad == "digest":
        records[6]["inputs"][0] = "wrong"
    else:
        records.pop()
    with pytest.raises(ValueError):
        bench.summarize(records, ready, IDS, 2, graph=True)
