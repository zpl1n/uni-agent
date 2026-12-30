"""Deterministic client-clock tests for live PD calibration."""

import json
from collections import Counter
from concurrent.futures import Future

import pytest

from examples.qwen4_rl.tool_pd_calibration import calibrate


class FakeService:
    def __init__(self, defect=None):
        self.now = 0.0
        self.prefills = 1
        self.defect = defect
        self.switches = []
        self.jobs = []
        self.waves = []
        self.keys = set()

    def clock(self):
        return self.now

    def switch(self, target):
        assert not self.jobs
        assert target != self.prefills
        durations = (1.0, 1.5, 0.25, 0.5, 0.125, 0.375)
        self.now += durations[len(self.switches)]
        self.switches.append(target)
        if self.defect != "switch":
            self.prefills = target

    def submit(self, key, ids, budget, prefill_done):
        assert key not in self.keys
        self.keys.add(key)
        if not self.jobs:
            self.waves.append([])
        self.waves[-1].append((self.now, ids, budget))
        index = len(self.jobs)
        # The first Prefill submitted is the last to return. The final
        # completion is deliberately between two driver polling ticks.
        future = Future()
        self.jobs.append(
            (self.now + 0.04 - index * 0.005, self.now + 0.091 + index * 0.002, future, prefill_done, budget)
        )
        return future

    def sleep(self, seconds):
        end = self.now + seconds
        if self.defect != "timeout":
            for job in list(self.jobs):
                p_at, d_at, future, event, budget = job
                if not event.is_set() and self.defect != "missing_p" and p_at <= end:
                    self.now = p_at
                    event.set()
                if d_at <= end:
                    self.now = d_at
                    if self.defect == "error":
                        future.set_exception(RuntimeError("HTTP failed"))
                    else:
                        future.set_result(
                            dict(
                                version="wrong" if self.defect == "version" else "7",
                                output_ids=[1] * (budget - int(self.defect == "short")),
                            )
                        )
                    self.jobs.remove(job)
        self.now = end


def run(service, output, **changes):
    options = dict(
        shapes=[(64, 24), (128, 8)],
        widths=(1, 2, 4),
        samples=2,
        version="7",
        timeout=2,
        output=output,
    )
    options.update(changes)
    return calibrate(service, **options)


def test_paired_calibration_excludes_cold_switches_and_prepares_once(tmp_path):
    service = FakeService()
    report = run(service, tmp_path)
    assert service.prefills == 1
    assert service.switches == [2, 1, 2, 1, 2, 1]
    assert [(s["old"], s["new"]) for s in report["switches"]] == [(1, 2), (2, 1)] * 2
    assert [s["elapsed_s"] for s in report["switches"]] == pytest.approx([0.25, 0.5, 0.125, 0.375])
    rows = report["probes"]
    assert [json.loads(line) for line in (tmp_path / "probes.jsonl").read_text().splitlines()] == rows
    assert len(rows) == len(service.waves) == 28
    assert Counter((r["prefills"], r["sample"]) for r in rows) == {
        (p, sample): (2 if sample == -1 else 6) for p in (1, 2) for sample in (-1, 0, 1)
    }
    paired = {}
    for r, wave in zip(rows, service.waves, strict=True):
        width = r["batch"]
        assert width == len(wave)
        if r["sample"] < 0:
            assert width == 4
        assert len({at for at, _, _ in wave}) == 1
        assert all(len(ids) == r["prompt_tokens"] and budget == r["budget"] for _, ids, budget in wave)
        prompts = [tuple(ids) for _, ids, _ in wave]
        assert len(set(prompts)) == width
        key = (r["sample"], r["prompt_tokens"], r["budget"], width)
        assert paired.setdefault(key, prompts) == prompts
        expected = [0.04 - i * 0.005 for i in range(width)]
        assert r["prefill_done_s"] == pytest.approx(expected)
        assert r["first_p_s"] == pytest.approx(min(expected))
        assert r["last_p_s"] == r["p_span_s"] == pytest.approx(max(expected))
        assert r["wall_s"] == pytest.approx(0.091 + (width - 1) * 0.002)
        assert r["d_span_s"] == pytest.approx(r["wall_s"] - min(expected))


class RollingService(FakeService):
    def submit(self, key, ids, budget, prefill_done):
        assert len(self.jobs) < 4
        future = super().submit(key, ids, budget, prefill_done)
        # Request 3 completes first. Waiting on request 0 would waste a slot.
        if "-rolling-" in key:
            p, _, f, event, m = self.jobs[-1]
            ordinal = len(self.waves[-1]) - 1
            delay = 0.16 - ordinal * 0.03 if ordinal < 4 else 0.11
            self.jobs[-1] = (p, self.now + delay, f, event, m)
        return future


def test_rolling_probes_refill_completed_slots_in_fifo_order(tmp_path):
    service = RollingService()
    rows = run(service, tmp_path, rolling=True)["probes"]
    assert rows == [json.loads(line) for line in (tmp_path / "probes.jsonl").read_text().splitlines()]
    assert len(rows) == len(service.waves) == 36
    paired = {}
    for row, wave in zip(rows, service.waves, strict=True):
        if row["batch"] <= 4:
            assert "concurrency" not in row
            continue
        assert row["batch"] == len(wave) == 8 and row["concurrency"] == 4
        assert row["sample"] >= 0 and len(row["prefill_done_s"]) == 8
        start = wave[0][0]
        offsets = [at - start for at, _, _ in wave]
        assert offsets[:4] == [0.0] * 4
        for at, due in zip(offsets[4:], (0.07, 0.10, 0.13, 0.16), strict=True):
            assert due - 1e-9 <= at <= due + 0.005 + 1e-9
        assert row["wall_s"] == pytest.approx(offsets[-1] + 0.11)
        prompts = [tuple(ids) for _, ids, _ in wave]
        key = row["sample"], row["prompt_tokens"], row["budget"]
        assert paired.setdefault(key, prompts) == prompts
    assert len(paired) == 4


@pytest.mark.parametrize("defect", ["missing_p", "short", "version", "error", "timeout"])
def test_rolling_refill_failure_never_publishes_partial_probe(tmp_path, defect):
    class BrokenRefill(RollingService):
        def submit(self, key, ids, budget, prefill_done):
            if "-rolling-" in key and key.endswith("-4"):
                self.defect = defect
            return super().submit(key, ids, budget, prefill_done)

    service = BrokenRefill()
    with pytest.raises((RuntimeError, ValueError, TimeoutError)):
        run(service, tmp_path, rolling=True)
    assert service.switches == [2, 1]
    rows = [json.loads(line) for line in (tmp_path / "probes.jsonl").read_text().splitlines()]
    assert rows and not any("concurrency" in row for row in rows)


@pytest.mark.parametrize("defect", ["timeout", "version", "short", "missing_p", "switch", "error"])
def test_failed_calibration_stops_without_reconfiguring_inflight_requests(tmp_path, defect):
    service = FakeService(defect)
    with pytest.raises((RuntimeError, ValueError, TimeoutError)):
        run(service, tmp_path)
    assert service.switches == ([2] if defect == "switch" else [2, 1])
    assert not (tmp_path / "probes.jsonl").read_text()


@pytest.mark.parametrize(
    "options",
    [
        dict(shapes=[]),
        dict(shapes=[(1, 0)]),
        dict(widths=[1, 1]),
        dict(widths=[5]),
        dict(rolling="False"),
        dict(samples=0),
        dict(timeout=float("nan")),
        dict(version="default"),
    ],
)
def test_bad_inputs_never_start_a_probe(tmp_path, options):
    service = FakeService()
    with pytest.raises(ValueError):
        run(service, tmp_path, **options)
    assert not service.switches and not service.waves


def test_wrong_initial_layout_and_existing_results_are_rejected(tmp_path):
    service = FakeService()
    service.prefills = 2
    with pytest.raises(ValueError):
        run(service, tmp_path)
    service.prefills = 1
    path = tmp_path / "probes.jsonl"
    path.write_text("prior result")
    with pytest.raises(FileExistsError):
        run(service, tmp_path)
    assert path.read_text() == "prior result"
    assert not service.switches
