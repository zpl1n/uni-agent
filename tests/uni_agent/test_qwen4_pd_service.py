"""Standalone SGLang PD launch, readiness, cleanup and replay checks on CPU."""

import base64
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from examples.qwen4_rl import pd_service as pd

pytestmark = [pytest.mark.cpu, pytest.mark.level0]
ARGS = ["--model", "/workspace/model", "--input-ids", "/workspace/prompt.json", "--rpc-host", "192.0.2.10"]


def test_preview_does_not_touch_devices_or_read_model(monkeypatch, capsys):
    launch = Mock()
    monkeypatch.setattr(pd.subprocess, "Popen", launch)
    pd.main(ARGS)
    plan = json.loads(capsys.readouterr().out)
    assert plan["tokens"] == [1, 16]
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
    children = {role: Mock(pid=100 + i) for i, role in enumerate(pd.ROLES)}
    signals = Mock()
    monkeypatch.setattr(pd, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(pd, "signal", SimpleNamespace(SIGTERM=15, SIGKILL=9, signal=Mock()))
    monkeypatch.setattr(pd.os, "killpg", signals, raising=False)
    for key in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT"):
        monkeypatch.setattr(pd.os, key, 1, raising=False)
    monkeypatch.setattr(pd.os, "waitid", Mock(return_value=None), raising=False)
    monkeypatch.setattr(pd, "time", SimpleNamespace(sleep=Mock(), monotonic=Mock(side_effect=range(100))))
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
        return children[role]

    def get(url, timeout):
        base, path = url.rsplit("/", 1)
        role, name = names[base]
        if path == "health":
            response = io.BytesIO()
            response.status = 200
            return response
        assert path == "model_info"
        data = {"served_model_name": name, "disaggregation_mode": "null" if role == "reference" else role}
        return io.BytesIO(json.dumps(data).encode())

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
    for child in supervisor.children.values():
        child.wait.assert_called_once()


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
