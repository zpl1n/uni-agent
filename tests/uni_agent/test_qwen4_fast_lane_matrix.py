"""CPU tests of matched Fast lane replays, using no remote services."""

import json
from collections import Counter

import pytest

from examples.qwen4_rl import fast_lane_matrix as matrix

pytestmark = [pytest.mark.cpu, pytest.mark.level0]
ENDPOINTS = {"regular_url": "http://regular.invalid", "fast_url": "http://fast.invalid"}


def test_exact_control_groups_and_counterbalanced_order():
    workloads, schedule = matrix.build_matrix("all", repeats=2)
    assert workloads["default"] == matrix.longtail_workload.build_workload()
    assert len(workloads) == 5 and len(schedule) == 40
    assert [row["ordinal"] for row in schedule] == list(range(1, 41))
    assert {schedule[i]["arm"] for i in range(0, 16, 4)} == set(matrix.ARMS)
    for case, rows in workloads.items():
        matrix.longtail_workload.validate_workload(rows)
        arms = [row["arm"] for row in schedule if row["case"] == case]
        assert set(arms[:4]) == set(matrix.ARMS)
        assert arms[:4] == arms[4:][::-1]
    for n in (2, 3):
        low, high = (workloads[f"long{n}-tokens{limit}"] for limit in (64, 128))
        assert [row["input_ids"] for row in low] == [row["input_ids"] for row in high]
        for limit, rows in ((64, low), (128, high)):
            assert len(rows) == 16
            assert Counter(row["max_new_tokens"] for row in rows) == {8: 2 * (7 - n), 24: 2, limit: 2 * n}
            assert sum(len(row["input_ids"]) >= matrix.THRESHOLD for row in rows) == 2 * n


def test_real_dispatch_with_mock_responses(tmp_path, monkeypatch):
    observed = []
    benchmark = matrix.fast_lane_client.benchmark

    def record(rows, **kwargs):
        if observed:
            previous = json.loads((tmp_path / "summary.json").read_text())
            assert len(previous["runs"]) == len(observed)
        observed.append(kwargs)
        return benchmark(rows, **kwargs)

    def generate(url, payload, timeout):
        assert url in ENDPOINTS.values() and timeout == 12
        params = payload["sampling_params"]
        assert params["ignore_eos"] and not payload["stream"]
        count = params["max_new_tokens"]
        return {
            "output_ids": [17] * count,
            "meta_info": {
                "id": payload["rid"],
                "finish_reason": {"type": "length"},
                "weight_version": "7",
                "output_token_logprobs": [[-0.1, 17]] * count,
            },
        }

    monkeypatch.setattr(matrix.fast_lane_client, "benchmark", record)
    monkeypatch.setattr(matrix.fast_lane_client.probe_pd, "generate", generate)
    report = matrix.run_matrix(tmp_path, **ENDPOINTS, suite="all", policy_version="7", timeout=12)
    assert report["valid"] and report["complete"] and report["same_outputs"]
    assert report == json.loads((tmp_path / "summary.json").read_text())
    assert len(report["comparisons"]) == len(report["aggregates"]) == 15
    assert len(report["runs"]) == len(observed) == 20
    for run, options in zip(report["runs"], observed, strict=True):
        limit = run["fast_limit"]
        assert options["concurrency"] == 4 and options["threshold"] == 256
        if limit:
            assert options["mode"] == "rules" and options["fast_concurrency"] == limit
            assert options["regular_urls"] == [ENDPOINTS["regular_url"]]
            assert options["fast_url"] == ENDPOINTS["fast_url"]
            assert 0 < run["peak_fast_inflight"] <= limit
        else:
            assert options["mode"] == "baseline" and options["regular_urls"] == list(ENDPOINTS.values())
            assert options["fast_url"] is None and run["peak_fast_inflight"] == 0
        raw = matrix.longtail_workload.read_jsonl(tmp_path / (run["stem"] + ".jsonl"))
        curve = json.loads((tmp_path / (run["stem"] + ".json")).read_text())["timeline"]
        assert sum(run["lane_counts"].values()) == len(raw) == curve[0]["waiting"]
        assert curve[-1]["returned_output_tokens"] == run["output_tokens"]
        assert curve[-1]["completed"] == len(raw)
        assert curve[-1]["waiting"] == curve[-1]["fast_inflight"] == curve[-1]["regular_inflight"] == 0
    with pytest.raises(FileExistsError):
        matrix.run_matrix(tmp_path, **ENDPOINTS)
    assert len(observed) == 20


def _sequential(rows, **options):
    # Distinct generated tokens for Fast2. Deliberately underfill every lane.
    limit = options["fast_concurrency"] if options["mode"] == "rules" else 0
    events = []
    for i, row in enumerate(rows):
        fast = limit and row["bucket"] == "long"
        start, end = i / (1 + limit), (i + 1) / (1 + limit)
        events.append(
            dict(
                request_id=row["request_id"],
                output_ids=[int(limit == 2)] * row["max_new_tokens"],
                finish_reason="length",
                concurrency=4,
                policy_version=options["policy_version"],
                lane="fast" if fast else "regular",
                slot=0 if limit else i % 2,
                queued_s=0.0,
                start_s=start,
                end_s=end,
                ignore_eos=True,
                stages=dict(generate=dict(start_s=start, end_s=end)),
            )
        )
    return events


def test_underfilled_peak_and_divergence_are_not_throughput_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix.fast_lane_client, "benchmark", _sequential)
    report = matrix.run_matrix(tmp_path, **ENDPOINTS, suite="default", repeats=2)
    assert report["valid"] and not report["same_outputs"]
    assert len(report["comparisons"]) == 6
    by_arm = {row["arm"]: row for row in report["aggregates"]}
    for limit in (1, 2, 3):
        summary = by_arm[f"fast{limit}"]
        assert summary["paired_repeats"] == 2 and summary["compared_requests"] == 64
        assert summary["peak_fast_inflight"] == 1
        assert summary["median_output_throughput_ratio"] == pytest.approx(1 + limit)
        assert summary["different_output_requests"] == (64 if limit == 2 else 0)


def test_incomplete_replay_keeps_evidence(tmp_path, monkeypatch):
    def fail_second(rows, **kwargs):
        events = _sequential(rows, **kwargs)
        if kwargs["mode"] == "rules":
            events[-1].update(error="timeout", finish_reason="error", output_ids=[])
        return events

    monkeypatch.setattr(matrix.fast_lane_client, "benchmark", fail_second)
    with pytest.raises(RuntimeError, match="Invalid matrix run"):
        matrix.run_matrix(tmp_path, **ENDPOINTS)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert not report["valid"] and not report["complete"] and report["same_outputs"] is None
    assert [r["valid"] for r in report["runs"]] == [True, False]
    assert not report["aggregates"]
    path = tmp_path / (report["runs"][1]["stem"] + ".jsonl")
    assert matrix.longtail_workload.read_jsonl(path)[-1]["error"] == "timeout"


@pytest.mark.parametrize("options", [dict(repeats=0), dict(suite="other"), dict(timeout=float("nan"))])
def test_reject_invalid_config(tmp_path, options):
    with pytest.raises(ValueError):
        matrix.run_matrix(tmp_path, **ENDPOINTS, **options)
    assert not list(tmp_path.iterdir())


def test_reject_same_engine(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        matrix.run_matrix(tmp_path, regular_url="http://a.invalid", fast_url="http://a.invalid/generate")
