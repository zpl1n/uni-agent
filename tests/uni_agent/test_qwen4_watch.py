"""Check shared A5 job admission and PID ownership without touching a device."""

from unittest.mock import Mock

import pytest

from examples.qwen4_rl.container import watch

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _report(active=None):
    active = active or {}
    lines = [f"| {i}      | Ascend950DT      | OK            | 400.0 |" for i in range(8)]
    lines += ["+=======================+", "| NPU ID | Process id | Process name | Memory | NA |"]
    for i in range(8):
        if i in active:
            lines.extend(f"| {i}              | {pid}     | rayvLLMHttpSe  | 301  | NA |" for pid in active[i])
        else:
            lines.append(f"| No running processes found in NPU {i} |")
    return "\n".join(lines)


def test_idle_and_busy_cards():
    assert watch.processes(_report()) == set()
    assert watch.processes(_report({7: [5001]})) == {5001}
    assert watch.processes(_report({0: [5001, 5002], 4: [5001], 7: [5003]})) == {5001, 5002, 5003}
    assert watch.processes(_report({i: [1000 + i] for i in range(8)})) == set(range(1000, 1008))


@pytest.mark.parametrize(
    "report",
    [
        "",
        "npu-smi query failed",
        _report().split("\n", 1)[1],
        _report().rsplit("\n", 1)[0],
        _report().replace("OK", "Warning", 1),
        _report().replace("Ascend950DT", "Ascend910B", 1),
        _report({3: ["N/A"]}),
        _report({2: [5001]}) + "\n| No running processes found in NPU 2 |",
    ],
    ids=["empty", "error", "missing-device", "truncated", "unhealthy", "wrong-soc", "bad-pid", "contradictory"],
)
def test_unknown_reports_never_count_as_idle(report):
    with pytest.raises(ValueError):
        watch.processes(report)


@pytest.mark.parametrize("interruption", [None, {5001}])
def test_busy_or_unknown_sample_restarts_idle_window(interruption):
    window = watch.IdleWindow(required=3)
    assert [window.observe(set()) for _ in range(2)] == [False, False]
    assert window.observe(interruption) is False
    assert [window.observe(set()) for _ in range(3)] == [False, False, True]
    assert window.observe(interruption) is False
    assert window.observe(set()) is False


def test_only_known_container_pids_are_ours():
    active = watch.processes(_report({0: [5001, 5004], 1: [5001], 7: [5003]}))
    assert watch.foreign_pids(active, set()) == active
    assert watch.foreign_pids(active, {5001, 555555}) == {5004, 5003}
    assert watch.foreign_pids(active, active) == set()


@pytest.mark.parametrize("second,expected", [(set(), set()), ({123}, {123}), ({999}, {999}), (None, None)])
def test_recheck_only_previously_owned_exited_process(monkeypatch, second, expected):
    monkeypatch.setattr(watch, "sample", Mock(side_effect=[{123}, second]))
    monkeypatch.setattr(watch, "query", Mock(return_value="PID\n111"))
    monkeypatch.setattr(watch.Path, "exists", lambda path: False)
    other, _ = watch.process_snapshot("owned", {123, 111})
    assert other == expected
    assert watch.sample.call_count == 2


@pytest.mark.parametrize("previous,alive", [(set(), False), ({123}, True)])
def test_live_or_unrecognized_pid_yields_immediately(monkeypatch, previous, alive):
    monkeypatch.setattr(watch, "sample", Mock(return_value={123}))
    monkeypatch.setattr(watch, "query", Mock(return_value="PID\n111"))
    monkeypatch.setattr(watch.Path, "exists", lambda path: alive)
    other, _ = watch.process_snapshot("owned", previous)
    assert other == {123}
    assert watch.sample.call_count == 1


@pytest.mark.parametrize("status", [0, 1, None])
def test_job_exit_during_telemetry_timeout(monkeypatch, status):
    job = Mock(returncode=None)
    job.poll.side_effect = lambda: job.returncode

    def finish(code):
        job.returncode = code

    def snapshot(cid, previous, read):
        finish(status)
        return None, set()

    monkeypatch.setattr(watch, "sample", lambda: set())
    monkeypatch.setattr(watch, "owned_container", lambda path, name: "owned")
    monkeypatch.setattr(watch, "process_snapshot", snapshot)
    monkeypatch.setattr(watch.subprocess, "Popen", Mock(return_value=job))
    stop = Mock(side_effect=lambda *args, **kwargs: finish(143))
    monkeypatch.setattr(watch.subprocess, "run", stop)

    result = watch.run_guarded(["docker", "run", "--name", "test"], None, float("inf"))
    if status is None:
        assert result == (143, True)
        stop.assert_called_once_with(["docker", "stop", "-t", "15", "owned"], check=True, timeout=60)
    else:
        assert result == (status, False)
        stop.assert_not_called()
