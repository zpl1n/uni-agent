"""Standalone SGLang PD launch, readiness, cleanup and replay checks on CPU."""

import base64
import io
import json
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from examples.qwen4_rl import pd_service as pd

pytestmark = [pytest.mark.cpu, pytest.mark.level0]
ARGS = ["--model", "/workspace/model", "--input-ids", "/workspace/prompt.json", "--rpc-host", "192.0.2.10"]
SWITCH_PROBE = "health_generate?wait_for_probe=true"


def test_preview_does_not_touch_devices_or_read_model(monkeypatch, capsys):
    launch = Mock()
    monkeypatch.setattr(pd.subprocess, "Popen", launch)
    pd.main(ARGS)
    plan = json.loads(capsys.readouterr().out)
    assert plan["tokens"] == [1, 16]
    assert "--mem-fraction-static" not in plan["services"]["reference"]["cmd"]
    assert plan["tent"]["policy"][0]["transports"] == ["memfabric"]
    assert not plan["tent"]["transports"]["tcp"]["enable"]
    assert plan["tent"]["rpc_server_hostname"] == ARGS[-1]
    for role, service in plan["services"].items():
        cmd, env = service["cmd"], service["env"]
        assert cmd[cmd.index("--base-gpu-id") + 1] == ("4" if role == "decode" else "0")
        assert cmd[cmd.index("--tp-size") + 1] == "4"
        assert cmd[cmd.index("--dtype") + 1] == "bfloat16"
        assert {"--enable-return-routed-experts", "--skip-tokenizer-init", "--disable-radix-cache"} <= set(cmd)
        assert "--language-model-only" not in cmd
        assert "--quantization" not in cmd and "--speculative-algorithm" not in cmd
        assert env["ASCEND_RT_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
        assert env["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] == "0"
        assert env["SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT"] == "on"
        if role == "reference":
            assert "--disaggregation-mode" not in cmd and "MC_USE_TENT" not in env
        else:
            assert cmd[cmd.index("--disaggregation-mode") + 1] == role
            assert cmd[cmd.index("--disaggregation-transfer-backend") + 1] == "mooncake"
            assert env["MC_USE_TENT"] == "1" and env["ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE"] == "true"
            assert env["SGLANG_MOONCAKE_SEND_AUX_TCP"] == "0"
            assert env["MF_PROTOCOL"] == "device_urma" and env["MC_TENT_CONF"].endswith("tent.json")
    launch.assert_not_called()


@pytest.mark.parametrize(
    "extra",
    [["--tokens", "0"], ["--rpc-host", "0.0.0.0"], ["--bootstrap-port", "30001"], ["--max-logprob-diff", "nan"]],
)
def test_invalid_plan_rejected(extra):
    with pytest.raises(SystemExit, match="2"):
        pd.main([*ARGS, *extra])


@pytest.mark.parametrize(
    "mode,tp,roles", [("swap", 4, ["prefill", "decode"]), ("rebalance", 2, ["prefill", "decode", "flex"])]
)
def test_switch_plan_uses_disjoint_devices_and_bootstrap_ports(mode, tp, roles, capsys):
    pd.main([*ARGS, "--switch-mode", mode])
    services = json.loads(capsys.readouterr().out)["services"]
    assert list(services) == ["reference", *roles]
    assert "--enable-pd-role-switch" not in services["reference"]["cmd"]
    for i, name in enumerate(roles):
        service = services[name]
        cmd = service["cmd"]
        assert int(cmd[cmd.index("--base-gpu-id") + 1]) == i * tp
        assert int(cmd[cmd.index("--tp-size") + 1]) == tp
        assert int(cmd[cmd.index("--disaggregation-bootstrap-port") + 1]) == 8998 + i
        assert "--enable-pd-role-switch" in cmd
        assert service["role"] == ("prefill" if name == "prefill" else "decode")


@pytest.mark.parametrize("extra", [
    ["--bootstrap-port", "65534"], ["--bootstrap-port", "29998"], ["--base-port", "65533"],
    ["--switch-cycles", "0"], ["--reference-only"],
])
def test_switch_plan_rejects_conflicting_options(extra):
    with pytest.raises(SystemExit):
        pd.main([*ARGS, "--switch-mode", "rebalance", *extra])


def test_preflight_rejects_wrong_devices_and_quantization(tmp_path, monkeypatch):
    args = SimpleNamespace(sglang_root=tmp_path, model=tmp_path)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
    with pytest.raises(ValueError, match="ASCEND_RT_VISIBLE_DEVICES"):
        pd.inputs(args)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", pd.DEVICES)
    (tmp_path / "python/sglang").mkdir(parents=True)
    (tmp_path / "python/sglang/launch_server.py").touch()
    config = {"model_type": "qwen4_moe", "text_config": {"quantization_config": {"quant_method": "fp8"}}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Quantized"):
        pd.inputs(args)


@pytest.fixture
def supervisor(tmp_path, monkeypatch):
    children = {role: Mock(pid=100 + i) for i, role in enumerate((*pd.ROLES, "flex"))}
    signals = Mock()
    monkeypatch.setattr(pd, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(pd, "signal", SimpleNamespace(SIGTERM=15, SIGKILL=9, signal=Mock()))
    monkeypatch.setattr(pd.os, "killpg", signals, raising=False)
    for key in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT"):
        monkeypatch.setattr(pd.os, key, 1, raising=False)
    monkeypatch.setattr(pd.os, "waitid", Mock(return_value=None), raising=False)
    clock = SimpleNamespace(
        sleep=Mock(), monotonic=Mock(side_effect=range(100)), perf_counter_ns=Mock(side_effect=range(100))
    )
    monkeypatch.setattr(pd, "time", clock)
    monkeypatch.setenv("MC_FORCE_TCP", "true")
    monkeypatch.setattr(pd, "inputs", lambda args: ([10, 11], {"num_hidden_layers": 2, "num_experts_per_tok": 1}))
    names = {}

    def spawn(cmd, *, env, cwd, stdout, stderr, start_new_session):
        assert start_new_session and "MC_FORCE_TCP" not in env
        assert env["PYTHONPATH"].split(pd.os.pathsep)[0].endswith("python")
        role = cmd[cmd.index("--disaggregation-mode") + 1] if "--disaggregation-mode" in cmd else "reference"
        if role != "reference":
            children["reference"].wait.assert_called_once()
            assert env["MC_TENT_CONF"] == str(cwd / "tent.json")
            assert (cwd / "tent.json").is_file()
        name = cmd[cmd.index("--served-model-name") + 1]
        port = cmd[cmd.index("--port") + 1]
        names[f"http://127.0.0.1:{port}"] = (role, name)
        return children["flex" if name.endswith("-flex") else role]

    def get(url, timeout):
        base, path = url.rsplit("/", 1)
        role, name = names[base]
        if path in ("health", SWITCH_PROBE):
            response = io.BytesIO()
            response.status = 200
            return response
        assert path == "model_info"
        data = {"served_model_name": name, "disaggregation_mode": "null" if role == "reference" else role}
        response = io.BytesIO(json.dumps(data).encode())
        response.status = 200
        return response

    opener = Mock()
    opener.open.side_effect = get
    monkeypatch.setattr(pd.urllib.request, "build_opener", Mock(return_value=opener))
    monkeypatch.setattr(pd.subprocess, "Popen", Mock(side_effect=spawn))
    return SimpleNamespace(
        argv=[*ARGS, "--run", "--log-dir", str(tmp_path)],
        signals=signals,
        children=children,
        names=names,
        opener=opener,
    )


@pytest.mark.parametrize("defect", [None, "routes", "logprob"])
def test_local_reference_replayed_after_releasing_devices(tmp_path, monkeypatch, supervisor, defect):
    requests = {}

    def generate(url, payload, timeout):
        role, _ = supervisor.names[url]
        tokens = payload["sampling_params"]["max_new_tokens"]
        requests[role, tokens] = payload
        rows = {"reference": tokens + 1, "prefill": 2, "decode": tokens - 1}[role]
        bad_row = defect == "routes" and role == "prefill"
        logprob = -0.5 if defect == "logprob" and role == "reference" else -0.3
        return {
            "meta_info": {
                "output_token_logprobs": [[logprob, 1, None]] * (1 if role == "prefill" else tokens),
                "finish_reason": {"type": "length"},
                "routed_experts": base64.b64encode((b"x" if bad_row else b"a") * (rows * 8)).decode(),
            }
        }

    monkeypatch.setattr(pd.probe_pd, "generate", generate)
    if defect:
        with pytest.raises(ValueError, match=defect):
            pd.main([*supervisor.argv, "--max-logprob-diff", "0.01"])
    else:
        pd.main(supervisor.argv)
        directory = next(tmp_path.iterdir())
        for tokens in (1, 16):
            assert "bootstrap_room" not in requests["reference", tokens]
            assert requests["prefill", tokens]["bootstrap_room"] == requests["decode", tokens]["bootstrap_room"]
            result = json.loads((directory / f"result-{tokens}.json").read_text())
            assert result["routes_equal"] and result["handoff_compared"] and result["max_logprob_diff"] == 0
    assert supervisor.signals.call_args_list == [
        call(100, 15),
        call(100, 9),
        call(101, 15),
        call(102, 15),
        call(101, 9),
        call(102, 9),
    ]
    for role in pd.ROLES:
        supervisor.children[role].wait.assert_called_once()


@pytest.mark.parametrize("failure", ["timeout", "exit", "foreign"])
def test_failed_readiness_never_generates(monkeypatch, supervisor, failure):
    generate = Mock()
    monkeypatch.setattr(pd.probe_pd, "generate", generate)
    if failure == "timeout":
        supervisor.opener.open.side_effect = ConnectionRefusedError
    elif failure == "exit":
        pd.os.waitid.return_value = SimpleNamespace(si_status=1)
    else:
        health = io.BytesIO()
        health.status = 200
        supervisor.opener.open.side_effect = [health, io.BytesIO(b'{"served_model_name":"other"}')]
    with pytest.raises(TimeoutError if failure == "timeout" else RuntimeError):
        pd.main([*supervisor.argv, "--startup-timeout", "2"])
    generate.assert_not_called()
    assert supervisor.signals.call_args_list == [call(100, 15), call(100, 9)]
    supervisor.children["reference"].wait.assert_called_once()


def test_partial_launch_stops_only_owned_group(tmp_path, supervisor):
    pd.subprocess.Popen.side_effect = [supervisor.children["prefill"], OSError("decode failed")]
    services = {role: {"cmd": ["fake"], "env": {}} for role in ("prefill", "decode")}
    with pytest.raises(OSError, match="decode failed"), pd.running(services, ("prefill", "decode"), tmp_path, 10):
        pytest.fail("Unexpected readiness")
    assert supervisor.signals.call_args_list == [call(101, 15), call(101, 9)]
    supervisor.children["prefill"].wait.assert_called_once()


def test_reference_only_requires_no_mooncake_address(tmp_path, monkeypatch, supervisor):
    output = {
        "meta_info": {
            "finish_reason": {"type": "length"},
            "output_token_logprobs": [[-0.3, 42, None]],
            "routed_experts": base64.b64encode(b"x" * 16).decode(),
        }
    }
    monkeypatch.setattr(pd.probe_pd, "generate", Mock(return_value=output))
    pd.main([*ARGS[:4], "--run", "--reference-only", "--tokens", "1", "--log-dir", str(tmp_path)])
    pd.subprocess.Popen.assert_called_once()
    assert supervisor.signals.call_args_list == [call(100, 15), call(100, 9)]
    assert not list(tmp_path.glob("*/tent.json"))


@pytest.mark.parametrize("mode", ["swap", "rebalance"])
def test_switches_round_trip_without_restarting_children(monkeypatch, supervisor, tmp_path, mode):
    pairs, calls = [], []
    keys = {}
    original = supervisor.opener.open.side_effect
    spawn = pd.subprocess.Popen.side_effect

    def launch(cmd, **kwargs):
        if "--enable-pd-role-switch" in cmd:
            key = kwargs["env"]["SGLANG_ADMIN_API_KEY"]
            assert key and key not in cmd and key not in keys.values()
            keys[cmd[cmd.index("--served-model-name") + 1]] = key
        return spawn(cmd, **kwargs)

    pd.subprocess.Popen.side_effect = launch

    def respond(req, timeout):
        if isinstance(req, str):
            if req.endswith("/health") or req.endswith("/" + SWITCH_PROBE):
                assert req.endswith("/" + (SWITCH_PROBE if calls else "health"))
            return original(req, timeout)
        url, path = req.full_url.rsplit("/", 1)
        assert path == "pd_role_switch"
        old, name = supervisor.names[url]
        assert req.get_header("Authorization") == f"Bearer {keys[name]}"
        body = json.loads(req.data)
        target = body["new_role"]
        calls.append((body["prepare_only"], old, target))
        if not body["prepare_only"]:
            supervisor.names[url] = (target, name)
        return io.BytesIO(json.dumps({"success": True, "old_role": old, "new_role": target}).encode())

    def probe(args, *unused, **kwargs):
        assert supervisor.names[args.prefill][0] == "prefill"
        assert supervisor.names[args.decode][0] == "decode"
        pairs.append((int(args.prefill[-1]), int(args.decode[-1]), args.bootstrap_port))
        return {"routes_equal": True, "max_logprob_diff": 0}

    monkeypatch.setattr(pd.probe_pd, "generate", Mock(return_value={}))
    monkeypatch.setattr(pd.probe_pd, "sampled", Mock())
    monkeypatch.setattr(pd.probe_pd, "routes", Mock())
    monkeypatch.setattr(pd.probe_pd, "probe", probe)
    supervisor.opener.open.side_effect = respond
    pd.main([*supervisor.argv, "--tokens", "1", "--switch-mode", mode])
    for path in tmp_path.rglob("*.json*"):
        assert not any(key in path.read_text() for key in keys.values())
    primary = (1, 2, 8998)
    if mode == "swap":
        assert pairs == [primary, (2, 1, 8999), primary]
        assert [c[0] for c in calls] == [True, True, False, False] * 2
        assert pd.subprocess.Popen.call_count == 3
    else:
        assert pairs == [primary, (1, 3, 8998), primary, (3, 2, 9000), primary, (1, 3, 8998)]
        assert [c[0] for c in calls] == [True, False] * 2
        assert pd.subprocess.Popen.call_count == 4
    assert len(list(tmp_path.glob("*/result-*.json"))) == len(pairs)


def test_switch_readiness_probes_all_live_slots_concurrently(monkeypatch):
    roles = {"prefill": "prefill", "decode": "decode", "flex": "prefill"}
    children = {slot: Mock() for slot in roles}
    services = {
        slot: {"url": f"http://{slot}", "name": f"run-{slot}", "role": role}
        for slot, role in {**roles, "reference": "null"}.items()
    }
    barrier = threading.Barrier(len(children), timeout=5)
    probes = []
    events = []

    def build(handler):
        assert isinstance(handler, pd.urllib.request.ProxyHandler) and handler.proxies == {}
        requests = []
        probes.append(requests)

        def get(url, timeout):
            _, slot, path = url.rsplit("/", 2)
            assert slot in children and 0 < timeout <= 10
            requests.append((slot, path))
            events.append(slot)
            if path == SWITCH_PROBE:
                barrier.wait()
                response = io.BytesIO()
            else:
                assert path == "model_info"
                info = dict(served_model_name=f"run-{slot}", disaggregation_mode=roles[slot])
                response = io.BytesIO(json.dumps(info).encode())
            response.status = 200
            return response

        return SimpleNamespace(open=get)

    def alive(group):
        assert group is children
        events.append("alive")

    monkeypatch.setattr(pd.urllib.request, "build_opener", build)
    monkeypatch.setattr(pd, "check_alive", alive)
    pd.wait_switch_ready(children, services, 10)
    assert events[0] == events[-1] == "alive"
    assert sorted(probes) == sorted([[(s, SWITCH_PROBE), (s, "model_info")] for s in children])


@pytest.mark.parametrize("fault", ["status", "connection", "timeout", "overrun", "name", "role", "exit"])
def test_switch_readiness_fails_without_retry(monkeypatch, fault):
    children = {"flex": Mock()}
    services = {"flex": dict(name="run-flex", role="prefill", url="http://flex")}
    calls = []
    now = 0.0

    def get(url, timeout):
        nonlocal now
        path = url.rsplit("/", 1)[1]
        calls.append(path)
        if path == SWITCH_PROBE:
            if fault == "connection":
                raise ConnectionRefusedError()
            now = 11.0 if fault == "timeout" else 3.0
            response = io.BytesIO()
            response.status = 503 if fault == "status" else 200
            return response
        assert path == "model_info"
        assert 0 < timeout <= 7  # The first GET consumed three seconds of the shared budget.
        if fault == "overrun":
            now = 11.0
        info = dict(
            served_model_name="other" if fault == "name" else "run-flex",
            disaggregation_mode="decode" if fault == "role" else "prefill",
        )
        response = io.BytesIO(json.dumps(info).encode())
        response.status = 200
        return response

    def alive(group):
        if fault == "exit" and "model_info" in calls:
            raise RuntimeError("flex exited")

    monkeypatch.setattr(pd, "check_alive", alive)
    monkeypatch.setattr(pd, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(pd.urllib.request, "build_opener", lambda *args: SimpleNamespace(open=get))
    expected = TimeoutError if fault in ("timeout", "overrun") else (RuntimeError, OSError)
    with pytest.raises(expected):
        pd.wait_switch_ready(children, services, 10)
    assert calls == ([SWITCH_PROBE] if fault in ("status", "connection", "timeout") else [SWITCH_PROBE, "model_info"])


def test_profile_switch_boundaries(monkeypatch, tmp_path):
    monkeypatch.setattr(pd, "check_alive", Mock())
    monkeypatch.setattr(pd, "wait_ready", Mock(side_effect=AssertionError("startup probe during switch")))

    def ready(children, services, timeout):
        assert services["flex"]["role"] == "prefill"
        assert pd.time.perf_counter_ns.call_count == 3  # Commit recorded, readiness window still open.

    monkeypatch.setattr(pd, "wait_switch_ready", Mock(side_effect=ready))
    reply = dict(success=True, old_role="decode", new_role="prefill")
    monkeypatch.setattr(pd, "switch_request", Mock(return_value=reply))
    monkeypatch.setattr(pd.time, "perf_counter_ns", Mock(side_effect=[10, 21, 55, 62]))
    samples = []
    elapsed = pd.switch_roles(
        {"flex": Mock(pid=88)}, {"flex": {"role": "decode"}}, {"flex": "prefill"}, tmp_path, 1, 20, timings=samples
    )
    pd.wait_switch_ready.assert_called_once()
    assert elapsed == 52 / 1e9
    assert samples == [dict(epoch=1, old_role="decode", new_role="prefill",
                            start_ns=10, prepare_end_ns=21, commit_end_ns=55, end_ns=62)]


def test_switch_rejection_fails_closed(monkeypatch, tmp_path):
    children = {"p": Mock(pid=81), "d": Mock(pid=82)}
    services = {"p": {"role": "prefill"}, "d": {"role": "decode"}}
    request = Mock(side_effect=[{}, RuntimeError("busy")])
    monkeypatch.setattr(pd, "check_alive", Mock())
    monkeypatch.setattr(pd, "switch_request", request)
    with pytest.raises(RuntimeError, match="busy"):
        pd.switch_roles(children, services, {"p": "decode", "d": "prefill"}, tmp_path, 1, 120)
    assert all(call.args[2] is True for call in request.call_args_list)
    assert services["p"]["role"] == "prefill"


def test_reference_retry_revalidates_cached_evidence(monkeypatch, tmp_path):
    monkeypatch.setenv("UA_PD_REFERENCE_DIR", str(tmp_path))
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"w": "model.bin"}}))
    (model / "model.bin").write_bytes(b"data")
    (model / "config.json").write_text("{}")
    args = SimpleNamespace(tokens=[1], switch_mode="swap", model=model)
    command = ["--served-model-name", "attempt-1", "--tp-size", "4"]
    service = {"cmd": command}
    cache = pd.reference_path(args, [3], service)
    command[1] = "attempt-2"
    assert pd.reference_path(args, [3], service) == cache
    assert pd.reference_path(args, [4], service) != cache
    command[-1] = "2"
    assert pd.reference_path(args, [3], service) != cache
    command[-1] = "4"
    output = {"meta_info": {"output_token_logprobs": [[-0.1, 7, None]], "finish_reason": {"type": "length"},
                            "routed_experts": base64.b64encode(b"abcd").decode()}}
    cache.write_text(json.dumps({1: output}))
    text = {"num_hidden_layers": 1, "num_experts_per_tok": 1}
    assert pd.reference_outputs(args, [3], text, {"reference": service}, tmp_path) == {1: output}
    output["meta_info"]["routed_experts"] = ""
    cache.write_text(json.dumps({1: output}))
    with pytest.raises(ValueError, match="expert rows"):
        pd.reference_outputs(args, [3], text, {"reference": service}, tmp_path)
    (model / "model.bin").write_bytes(b"new checkpoint")
    assert pd.reference_path(args, [3], service) != cache
    args.switch_mode = None
    assert pd.reference_path(args, [3], service) is None


def test_static_memory_fraction_applies_to_every_role(capsys):
    pd.main([*ARGS, "--switch-mode", "rebalance", "--mem-fraction-static", "0.93", "--mf-protocol", "device_sdma"])
    services = json.loads(capsys.readouterr().out)["services"]
    assert set(services) == {"reference", "prefill", "decode", "flex"}
    for name, service in services.items():
        cmd = service["cmd"]
        assert cmd[cmd.index("--mem-fraction-static") + 1] == "0.93"
        if name != "reference":
            assert service["env"]["MF_PROTOCOL"] == "device_sdma"


@pytest.mark.parametrize("value", ["0", "1", "-1", "nan", "inf"])
def test_invalid_static_memory_fraction(value):
    with pytest.raises(SystemExit):
        pd.main([*ARGS, "--mem-fraction-static", value])
