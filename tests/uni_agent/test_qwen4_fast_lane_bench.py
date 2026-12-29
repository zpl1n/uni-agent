"""Exercise both service layouts and a finite windowed recipe without NPU dependencies."""

import base64
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from examples.qwen4_rl import fast_lane_bench as bench
from examples.qwen4_rl import launch

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


@pytest.mark.parametrize("fault", ["none", "routes", "tokens", "logprob"])
def test_single_request_parity(monkeypatch, fault):
    def response(url, body, timeout):
        assert timeout == 10 and body["return_routed_experts"] and body["return_logprob"]
        corrupt = url == "fast"
        token = 13 if corrupt and fault == "tokens" else 12
        prob = -1.25 if corrupt and fault == "logprob" else -1.0
        routes = b"abcd" if corrupt and fault == "routes" else b"1234"
        return {
            "output_ids": [token],
            "meta_info": {
                "finish_reason": {"type": "length"},
                "output_token_logprobs": [[prob, token]],
                "routed_experts": base64.b64encode(routes).decode(),
            },
        }

    monkeypatch.setattr(bench.pd_service.probe_pd, "generate", response)
    args = SimpleNamespace(timeout=10)
    services = {name: {"url": name} for name in ("regular", "fast")}
    inputs = [{"input_ids": [3], "request_id": "sample", "max_new_tokens": 1}]
    config = {"num_hidden_layers": 1, "num_experts_per_tok": 1}
    if fault == "none":
        result = bench.verify_isolated(args, services, inputs, config)
        assert result[0]["routes_equal"] and result[0]["max_logprob_diff"] == 0
    else:
        with pytest.raises(ValueError, match="Isolated Fast"):
            bench.verify_isolated(args, services, inputs, config)


@pytest.mark.parametrize("layout,count,native", [("dual", 4, False), ("dual", 4, True), ("pd-fast", 8, False)])
def test_layout_and_abba(tmp_path, monkeypatch, layout, count, native):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": {"vocab_size": 32000}}))
    (tmp_path / "model.safetensors.index.json").touch()
    pkg = tmp_path / "python" / "sglang"
    pkg.mkdir(parents=True)
    (pkg / "launch_server.py").touch()
    devices = ",".join(map(str, range(count)))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", devices)
    seen, order = {}, []

    def running(services, *args):
        seen.update(services)
        return nullcontext({})

    def benchmark(workload, **kw):
        mode = kw["mode"]
        order.append(mode)
        urls = kw["regular_urls"]
        if layout == "dual":
            assert len(urls) == (2 if mode == "baseline" else 1)
            assert "prefill_url" not in kw
        else:
            assert kw["bootstrap_port"] == 8998
            assert kw["prefill_url"] == seen["prefill"]["url"]
            assert urls == [seen[key]["url"] for key in ("decode", "decode2")]
        if mode == "rules":
            assert kw["fast_url"] == seen["fast"]["url"]
            assert kw["fast_url"] not in urls
        assert kw["concurrency"] == 4 and kw["ignore_eos"]
        return [
            dict(
                request_id=row["request_id"],
                policy_version=0,
                start_s=0,
                end_s=1,
                lane="fast" if mode == "rules" and len(row["input_ids"]) >= 256 else "regular",
                output_ids=[1] * row["max_new_tokens"],
                finish_reason="length",
                ignore_eos=True,
                concurrency=4,
            )
            for row in workload
        ]

    monkeypatch.setattr(bench.pd_service, "running", running)
    monkeypatch.setattr(bench.fast_lane_client, "benchmark", benchmark)
    output = tmp_path / "run"
    args = [
        "--layout",
        layout,
        "--model",
        str(tmp_path),
        "--sglang-root",
        str(tmp_path),
        "--output",
        str(output),
        "--rpc-host",
        "127.0.0.1",
    ]
    if native:
        args.append("--native-batching")
    bench.main(args)
    assert order == ["rules", "baseline", "rules", "rules", "baseline"]
    assert len(seen) == count // 2 and seen["fast"]["role"] == "null"
    for i, spec in enumerate(seen.values()):
        cmd = spec["cmd"]
        assert spec["env"]["ASCEND_RT_VISIBLE_DEVICES"] == devices
        assert cmd[cmd.index("--tp-size") + 1] == "2"
        assert cmd[cmd.index("--base-gpu-id") + 1] == str(2 * i)
        assert cmd[cmd.index("--max-running-requests") + 1] == "4"
        if layout == "dual" and not native:
            assert cmd[cmd.index("--prefill-max-requests") + 1] == "1"
            assert "--disable-overlap-schedule" in cmd
            assert spec["env"]["SGLANG_NPU_QSA_BATCH_INVARIANT"] == "1"
        else:
            assert "--prefill-max-requests" not in cmd
            assert "SGLANG_NPU_QSA_BATCH_INVARIANT" not in spec["env"]
    paired = json.loads((output / "comparison.json").read_text())["pairs"]
    assert len(paired) == 2 and all(p["same_outputs"] and p["compared_requests"] == 32 for p in paired)
    with pytest.raises(FileExistsError):
        bench.main(args)
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    with pytest.raises(ValueError, match="dedicated"):
        bench.main(args)


def test_windowed_smoke_is_nonblocking_opt_in(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["launch.py", "--smoke-dir", "data", "--steps", "3", "--window-groups", "20"])
    launch.main()
    cmd = capsys.readouterr().out
    assert "trainer.v1.trainer_mode=colocate_async" in cmd and "trainer_mode=sync" not in cmd
    assert "custom_sampler.name=WindowedFIFO" in cmd and "sampler_kwargs.total_groups=48" in cmd
    assert "watermark_batches=1.25" in cmd and "max_off_policy_strategy=wait" in cmd
    assert "AgentFrameworkRolloutAdapter" in cmd and "PDTAdapter" not in cmd
    assert "ROLLOUT_N=2" in cmd and "TRAIN_BATCH_SIZE=16" in cmd


@pytest.mark.parametrize("extra", [["--pd"], ["--backend", "vllm"], ["--window-groups", "15"], ["--steps", "1"]])
def test_reject_mixed_windowed_configs(monkeypatch, extra):
    argv = ["launch.py", "--smoke-dir", "data", "--steps", "3", "--window-groups", "20", *extra]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        launch.main()


@pytest.mark.parametrize("success", [True, False])
def test_state_transfer_uses_two_mixed_engines(tmp_path, monkeypatch, success):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": {"vocab_size": 32000}}))
    (tmp_path / "model.safetensors.index.json").touch()
    pkg = tmp_path / "python" / "sglang"
    pkg.mkdir(parents=True)
    (pkg / "launch_server.py").touch()
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3")
    output = tmp_path / "transfer"
    seen = []

    def running(services, *args):
        for lane in ("regular", "fast"):
            service = services[lane]
            env, cmd = service["env"], service["cmd"]
            assert env["SGLANG_QWEN4_HANDOFF_SLOT"] == lane
            assert env["SGLANG_QWEN4_HANDOFF_DIR"] == str(output / "handoff")
            assert env["SGLANG_QWEN4_TRANSFER_CHECKSUM"] == "1"
            assert env["MF_PROTOCOL"] == "device_sdma" and (output / "tent.json").is_file()
            assert cmd[cmd.index("--weight-version") + 1] == "17"
            assert "--disaggregation-mode" not in cmd and "--disable-overlap-schedule" in cmd
        return nullcontext({})

    def handoffs(directory, endpoints, workload, config, **kwargs):
        assert set(endpoints) == {"regular", "fast"} and directory == output
        assert kwargs["state_dir"].is_dir() and kwargs["policy_version"] == "17"
        seen.append(kwargs["recovery"])
        return {"cross": {"committed": 18 if success else 17, "cases": 18}}

    monkeypatch.setattr(bench.pd_service, "running", running)
    monkeypatch.setattr(bench, "measure", lambda *args: seen.append(args[-2]))
    monkeypatch.setattr(bench.fast_lane_study, "handoffs", handoffs)
    argv = [
        "--layout",
        "dual",
        "--model",
        str(tmp_path),
        "--sglang-root",
        str(tmp_path),
        "--output",
        str(output),
        "--rpc-host",
        "127.0.0.1",
        "--mf-protocol",
        "device_sdma",
        "--state-transfer",
        "--policy-version",
        "17",
    ]
    with pytest.raises(SystemExit):
        bench.main([*argv, "--native-batching"])
    with nullcontext() if success else pytest.raises(RuntimeError, match="State handoff"):
        bench.main(argv)
    assert seen == ["warmup", "state_transfer"]
