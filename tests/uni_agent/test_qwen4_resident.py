"""Unit checks for the persistent three-engine TP experiment."""

from types import SimpleNamespace

import pytest

from examples.qwen4_rl import tp_resident as resident


def test_launch_contract(tmp_path, monkeypatch):
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    args = SimpleNamespace(model_path=tmp_path, sglang_root=tmp_path)
    ports = set()
    for slot, (tp, base) in resident.LAYOUTS.items():
        env, argv = resident.engine_args(slot, args, tmp_path)
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3"

        def option(key):
            return int(argv[argv.index(key) + 1])

        assert (option("--tp-size"), option("--base-gpu-id")) == (tp, base)
        assert option("--context-length") <= option("--max-total-tokens") <= 8192
        ports.update({option("--port"), option("--nccl-port")})
    assert len(ports) == 6


@pytest.mark.parametrize("trained,first", [(False, True), (True, True), (True, False)])
def test_exchange_order_and_reference(tmp_path, trained, first):
    calls = []

    class Pipe:
        def __init__(self, slot):
            self.slot = slot

        def send(self, cmd):
            self.cmd = cmd
            calls.append((self.slot, cmd))

        def recv(self):
            if self.slot == "tp2_a":
                assert calls[-1][0] == "tp2_b"
                assert calls[-1][1]["action"] == self.cmd["action"]
            return {"slot": self.slot, "action": self.cmd["action"]}

    pipes = {s: Pipe(s) for s in resident.LAYOUTS}
    row = resident.run_round(pipes, tmp_path, tmp_path / "trained" if trained else None, first)
    assert len(row["operations"]) == 6
    assert [slot for slot, _ in calls] == ["tp4", "tp2_a", "tp2_b", "tp2_a", "tp2_b", "tp4"]
    for slot, cmd in calls[1:3]:
        assert cmd["verify_reference"]
        assert cmd.get("require_changed", False) == (trained and first)
        if trained:
            assert cmd["reference_path"] == str(tmp_path / "trained" / slot)
    reverse = calls[-1][1]
    assert reverse["verify_reference"] and not reverse["require_changed"]
    assert reverse["reference_path"] == calls[0][1]["path"]
    assert (reverse["path"], reverse["replica_path"]) == tuple(c[1]["path"] for c in calls[3:5])


def test_dead_scheduler_rejected():
    dead = SimpleNamespace(pid=24, is_alive=lambda: False)
    engine = SimpleNamespace(_scheduler_init_result=SimpleNamespace(scheduler_procs=[dead]))
    with pytest.raises(RuntimeError, match="scheduler exited"):
        resident.identity(engine)
