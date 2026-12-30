"""CPU checks for the three-engine tool benchmark. All HTTP and process operations are fake."""

import base64
import hashlib
import json
import threading
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.qwen4_rl import tool_pd_service as tool


@pytest.fixture
def deployment(monkeypatch, tmp_path):
    args = SimpleNamespace(model=tmp_path, sglang_root=tmp_path, rpc_host="192.0.2.5", policy_version="7")
    run = SimpleNamespace(args=args, output=tmp_path, calls=[], switches=[], ready=[], defect=None)
    run.p_gate = threading.Event()
    run.d_gate = threading.Event()
    run.p_gate.set()
    run.d_gate.set()
    run.d_entered = threading.Event()

    @contextmanager
    def running(services, roles, directory, timeout):
        assert tuple(services) == tuple(roles) == ("prefill", "decode", "flex")
        assert (directory / "tent.json").is_file()
        run.services = services
        run.root = directory
        yield {name: SimpleNamespace(pid=i + 1) for i, name in enumerate(roles)}

    def switch(service, target, prepare, timeout):
        assert service is run.services["flex"]
        run.switches.append((target, prepare))
        return {"success": True, "old_role": service["role"], "new_role": target}

    def generate(url, payload, timeout):
        slot = next(s for s in run.services if run.services[s]["url"] == url)
        role = run.services[slot]["role"]
        is_p = role == "prefill"
        run.calls.append((slot, role, payload))
        if not is_p:
            run.d_entered.set()
            if run.defect == "http":
                raise OSError("decode failed")
        if not (run.p_gate if is_p else run.d_gate).wait(timeout=5):
            raise TimeoutError("Test gate was not released")
        prompt = len(payload["input_ids"])
        budget = payload["sampling_params"]["max_new_tokens"]
        assert payload["routed_experts_start_len"] == (0 if is_p else prompt)
        assert payload["bootstrap_host"] == "127.0.0.1"
        if is_p:
            assert payload["bootstrap_port"] == run.services[slot]["bootstrap"]
        rows = prompt if is_p else budget - 1
        raw = (b"p" if is_p else b"d") * (8 * rows)
        meta = {
            "id": payload["rid"],
            "weight_version": "7",
            "finish_reason": {"type": "length"},
            "prompt_tokens": prompt,
            "routed_experts": base64.b64encode(raw).decode(),
            "output_token_logprobs": [[-0.25, 2, None]] * (1 if is_p else budget),
        }
        if is_p and run.defect == "handoff":
            meta["output_token_logprobs"] = [[-0.25, 5, None]]
        if is_p and run.defect == "version":
            meta["weight_version"] = "6"
        if not is_p and run.defect == "mixed":
            meta["prefill_weight_versions"] = [{"version": "6"}]
        if not is_p and run.defect == "routes":
            meta["routed_experts"] = ""
        if not is_p and run.defect == "id":
            meta["id"] = "wrong"
        if not is_p and run.defect == "abort":
            meta["finish_reason"] = {"type": "abort"}
        return {"meta_info": meta}

    def inputs(options):
        assert options.switch_mode == "rebalance"
        text = {"vocab_size": 100, "num_hidden_layers": 2, "num_experts_per_tok": 1}
        return json.loads(options.input_ids.read_text()), text

    monkeypatch.setattr(tool.pd_service, "inputs", inputs)
    monkeypatch.setattr(tool.pd_service, "running", running)
    monkeypatch.setattr(tool.pd_service, "check_alive", Mock())
    monkeypatch.setattr(tool.pd_service, "switch_request", switch)
    monkeypatch.setattr(
        tool.pd_service, "wait_switch_ready", lambda *args: run.ready.append(run.services["flex"]["role"])
    )
    monkeypatch.setattr(tool.probe_pd, "generate", generate)
    run.profile = Mock(return_value={"reuse": {"issues": []}})
    monkeypatch.setattr(tool.pd_profile, "summarize", run.profile)
    return run


def test_private_tp2_warmup_and_switches(deployment):
    run = deployment
    with tool.live_backend(run.args, run.output) as backend:
        assert backend.prefills == 1
        secrets = set()
        for i, (slot, service) in enumerate(run.services.items()):
            env, cmd = service["env"], service["cmd"]
            secrets.add(env["SGLANG_ADMIN_API_KEY"])
            assert env["SGLANG_ADMIN_API_KEY"] not in str(cmd)
            assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
            assert env["SGLANG_NPU_QSA_BATCH_INVARIANT"] == "1"
            assert (env.get(tool.pd_service.REUSE_ENV) == "1") == (slot == "flex")
            assert cmd[cmd.index("--tp-size") + 1] == "2"
            assert cmd[cmd.index("--base-gpu-id") + 1] == str(2 * i)
            assert cmd[cmd.index("--prefill-max-requests") + 1] == "1"
            assert cmd[cmd.index("--weight-version") + 1] == "7"
            assert "--disable-overlap-schedule" in cmd and "--enable-pd-role-switch" in cmd
        assert len(secrets) == 3
        backend.warmup()
        assert backend.prefills == 1
        room = backend._room
        backend.begin_arm()
        assert not any(backend._last.values()) and backend._room == room
        assert run.ready == ["prefill", "decode"]
        assert run.switches == [(role, flag) for role in run.ready for flag in (True, False)]
        assert len(run.calls) == 12
        assert Counter(slot for slot, role, _ in run.calls if role == "prefill") == {"prefill": 5, "flex": 1}
        assert Counter(slot for slot, role, _ in run.calls if role == "decode") == {"decode": 4, "flex": 2}
        assert len({(p["bootstrap_room"], p["rid"]) for _, _, p in run.calls}) == 6
        result = backend.submit("test", [3, 5], 3, threading.Event()).result(timeout=3)
        assert result == {
            "version": "7",
            "output_ids": [2] * 3,
            "logprobs": [-0.25] * 3,
            "routes_sha256": hashlib.sha256(b"p" * 16 + b"d" * 16).hexdigest(),
        }
    run.profile.assert_called_once()
    assert run.profile.call_args.kwargs == {"tp": 2, "expect_reuse": True}
    for file in run.root.rglob("*"):
        if file.is_file():
            assert all(key not in file.read_text() for key in secrets)


def test_nonblocking_pair_drains_before_switch(deployment):
    run = deployment
    run.d_gate.clear()
    with tool.live_backend(run.args, run.output) as backend:
        try:
            events = [threading.Event() for _ in range(4)]
            receipts = [backend.submit(str(i), [1], 1, event) for i, event in enumerate(events)]
            assert run.d_entered.wait(2) and all(event.wait(2) for event in events)
            assert not any(f.done() or f.cancel() for f in receipts)
            with pytest.raises(RuntimeError, match="in flight"):
                backend.begin_arm()
            with pytest.raises(RuntimeError, match="Drain"):
                backend.switch(2)
            with pytest.raises(RuntimeError, match="four"):
                backend.submit("extra", [2], 2, threading.Event())
        finally:
            run.d_gate.set()
        for receipt in receipts:
            assert receipt.result(timeout=3)["output_ids"] == [2]
        backend.switch(2)
        assert backend.prefills == 2
        assert Counter(slot for slot, role, _ in run.calls if role == "decode") == {"decode": 2, "flex": 2}


def test_decode_failure_still_waits_for_prefill(deployment):
    run = deployment
    run.defect = "http"
    run.p_gate.clear()
    with pytest.raises(RuntimeError, match="HTTP request"):
        with tool.live_backend(run.args, run.output) as backend:
            event = threading.Event()
            try:
                receipt = backend.submit("test", [1], 2, event)
                assert run.d_entered.wait(2)
                assert not event.is_set() and not receipt.done()
                with pytest.raises(RuntimeError, match="Drain"):
                    backend.switch(2)
            finally:
                run.p_gate.set()
            receipt.result(timeout=3)
    assert event.is_set()


@pytest.mark.parametrize("defect", ["version", "mixed", "routes", "handoff", "id", "abort"])
def test_reject_malformed_replies(deployment, defect):
    run = deployment
    run.defect = defect
    with pytest.raises(ValueError):
        with tool.live_backend(run.args, run.output) as backend:
            backend.submit("test", [2, 3], 3, threading.Event()).result(timeout=3)


def test_refuse_registration_fallback(deployment):
    run = deployment
    run.profile.return_value = {"reuse": {"issues": ["fallback"]}}
    with pytest.raises(RuntimeError, match="fallback"):
        with tool.live_backend(run.args, run.output) as backend:
            backend.switch(2)


@pytest.mark.parametrize("bad", [dict(base_port=8998), dict(bootstrap_port=65535), dict(rpc_host="127.0.0.1")])
def test_invalid_ports_or_interface_not_launched(deployment, bad):
    run = deployment
    vars(run.args).update(bad)
    with pytest.raises(ValueError):
        with tool.live_backend(run.args, run.output):
            pytest.fail("Invalid startup settings must fail before launching")
    assert not hasattr(run, "services")
