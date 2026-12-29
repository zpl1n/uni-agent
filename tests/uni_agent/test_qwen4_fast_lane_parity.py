"""Exercise the SGLang parity probe over loopback, with synthetic R3 and timing metadata."""

import base64
import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import count

import pytest

from examples.qwen4_rl import fast_lane_parity as parity
from examples.qwen4_rl.longtail_workload import build_workload

pytestmark = [pytest.mark.cpu, pytest.mark.level0]

CONFIG = {"num_hidden_layers": 2, "num_experts_per_tok": 2}
WORKLOAD = build_workload(groups=3, prompt_lengths=(2, 3, 4), mix=(1, 0, 2))


def _reply(prompt, rid, size, version="v1", stamp=None, perturb=None):
    ids = list(range(11, 11 + size))
    probs = [-0.5] * size
    routes = [1, 2, 3, 4] * (len(prompt) + size - 1)
    if perturb == "same":
        ids[0] += 10
        routes[3] = 17
        routes[-1] = 12
    if perturb == "mixed":
        ids[2] += 10
        probs[1] -= 0.125
        routes[len(prompt) * 4] = 8
        routes[(len(prompt) + 2) * 4] = 9
    meta = dict(
        id=rid,
        weight_version=version,
        prompt_tokens=len(prompt),
        completion_tokens=size,
        output_token_logprobs=[[p, i, None] for p, i in zip(probs, ids, strict=True)],
        finish_reason={"type": "length"},
        routed_experts=base64.b64encode(struct.pack(f"<{len(routes)}i", *routes)).decode(),
        forward_entry_time=stamp,
        e2e_latency=0.01,
    )
    return {"meta_info": meta, "output_ids": ids}


def test_wire_protocol_and_divergence():
    calls = []
    stamps = count(1)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            _, lane, action = self.path.split("/")
            assert action == "generate"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            prompts, rids = body["input_ids"], body["rid"]
            if isinstance(rids, list):
                assert len(rids) == len(prompts) == 2
                shape = "same" if len(prompts[0]) == len(prompts[1]) else "mixed"
                # Return the peer first to ensure response identity is checked.
                result = [
                    _reply(prompts[1], rids[1], 4, stamp=1),
                    _reply(prompts[0], rids[0], 4, stamp=1, perturb=shape if lane == "fast" else None),
                ]
            else:
                # Separate timestamps even if both HTTP requests were in flight.
                result = _reply(prompts, rids, 4, stamp=next(stamps))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            result = parity.run(
                {"regular": base + "/regular", "fast": base + "/fast/generate"},
                WORKLOAD,
                CONFIG,
                tokens=4,
                transport="both",
                timeout=5,
            )
        finally:
            server.shutdown()
            thread.join()
    assert result["completed"] and not result["consistent"]
    assert len(result["cases"]) == 20 and len(calls) == 28
    assert result["prompts"]["primary"]["sha256"] != result["prompts"]["same"]["sha256"]
    assert all(body["sampling_params"] == {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True} for body in calls)
    assert all(body["return_logprob"] and body["return_routed_experts"] and not body["stream"] for body in calls)
    cases = {row["case"]: row for row in result["cases"]}
    assert cases["fast/same/batch/0"]["responses"][0]["output_ids"] == [21, 12, 13, 14]
    parallel = cases["fast/mixed/parallel/1"]
    assert parallel["batch_evidence"]["same_decode_batch"] is None
    assert parallel["batch_evidence"]["same_prefill_batch"] is False
    assert parallel["batch_evidence"]["http_overlap_s"] >= 0
    assert all(http["http_end_s"] >= http["http_start_s"] >= 0 for http in parallel["http"])
    checks = {(s["case"], s["control"]): s for s in result["summary"]}
    assert checks["fast/single/single/1", "local_single"]["consistent"]
    assert checks["fast/same/parallel/0", "other_instance"]["consistent"]
    first = checks["fast/same/batch/0", "local_single"]
    assert first["first_token_mismatch"] and first["same_prefill_batch"]
    assert first["first_token_diff_index"] == first["first_route_row"] == 0
    assert first["first_token_diff_ids"] == [11, 21]
    assert first["prompt_route_mismatch_rows"] == first["diverged_output_route_mismatch_rows"] == 1
    assert first["max_shared_prefix_logprob_diff"] is None
    assert first["first_route_detail"] == dict(region="prompt", layer=1, slot=1, reference_expert=4, actual_expert=17)
    mixed = checks["fast/mixed/batch/1", "other_instance"]
    assert mixed["reference_same_prefill_batch"] is True
    assert mixed["first_token_diff_index"] == 2 and not mixed["first_token_mismatch"]
    assert mixed["max_shared_prefix_logprob_diff"] == 0.125
    assert mixed["first_route_row"] == 4 and mixed["first_route_detail"]["region"] == "shared_output"
    assert mixed["shared_output_route_mismatch_rows"] == mixed["diverged_output_route_mismatch_rows"] == 1
    assert mixed["prompt_route_mismatch_rows"] == 0
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("failure", [None, "r3", "duplicate", "version", "unsupported"])
def test_missing_timestamps_and_incomplete_cases(monkeypatch, failure):
    def mock_generate(endpoint, payload, timeout):
        prompts, rids = payload["input_ids"], payload["rid"]
        if not isinstance(rids, list):
            return _reply(prompts, rids, 16)
        records = [_reply(prompt, rid, 16) for prompt, rid in zip(prompts, rids, strict=True)]
        if endpoint.endswith("/b"):
            meta = records[1]["meta_info"]
            if failure == "r3":
                meta["routed_experts"] = ""
            if failure == "duplicate":
                meta["id"] = rids[0]
            if failure == "version":
                meta["weight_version"] = "stale"
            if failure == "unsupported":
                raise OSError("service error")
        return records

    monkeypatch.setattr(parity.probe_pd, "generate", mock_generate)
    result = parity.run(
        ["http://localhost/a", "http://localhost/b"], WORKLOAD, CONFIG, request_id=WORKLOAD[0]["request_id"]
    )
    assert result["completed"] == result["consistent"] == (failure is None)
    assert len(result["cases"]) == 12
    assert result["prompts"]["primary"]["request_id"] == WORKLOAD[0]["request_id"]
    assert all(row["same_prefill_batch"] is None for row in result["summary"])
    if failure == "version":
        assert sorted(result["weight_versions"]) == ["stale", "v1"]
    elif failure:
        assert len(result["errors"]) == 4
        assert all("error" in case for case in result["cases"] if case["case"] in result["errors"])


def test_shared_expert_set_vs_order():
    result = {"prompt_tokens": 1, "output_ids": [8, 9], "output_logprobs": [-1, -1], "route_rows": 2}
    a = struct.pack("<8i", 1, 2, 3, 4, 5, 6, 7, 8)
    b = struct.pack("<8i", 2, 1, 3, 4, 5, 6, 7, 9)
    diff = parity._diff((result, a), (result, b), 16, 2)
    assert diff["shared_input_reordered_expert_sets"] == 1
    assert diff["shared_input_changed_expert_sets"] == 1
    assert diff["first_shared_expert_set_change"] == {"row": 1, "layer": 1}


def test_only_diverged_route_rows_and_lp_threshold():
    prompt = [100, 101]
    a, b = [_reply(prompt, str(i), 4) for i in range(2)]

    def compare():
        return parity._diff(parity._capture(a, 2, 4, 16), parity._capture(b, 2, 4, 16), 16, 2)

    b["meta_info"]["output_token_logprobs"][0][0] += 0.01
    assert not compare()["consistent"]
    b["output_ids"][2] = b["meta_info"]["output_token_logprobs"][2][1] = 9
    raw = base64.b64decode(b["meta_info"]["routed_experts"])
    b["meta_info"]["routed_experts"] = base64.b64encode(raw[:-4] + struct.pack("<i", 7)).decode()
    diff = compare()
    assert diff["first_route_detail"]["region"] == "diverged_output"
    assert diff["first_route_row"] == 4
    assert diff["shared_output_route_mismatch_rows"] == 0
    assert diff["diverged_output_route_mismatch_rows"] == 1


def test_retraction_is_inconclusive():
    records = [{"forward_entry_time": 1.5}, {"forward_entry_time": 1.5, "num_retractions": 1}]
    assert parity._evidence(records, [{}])["same_prefill_batch"] is None


@pytest.mark.parametrize("perturb", ["none", "logprob", "route", "argmax"])
def test_fixed_prefix_per_row_and_engine(monkeypatch, perturb):
    prompts = parity._prompts(WORKLOAD, None)
    prompt_ids = [p["input_ids"] for p in prompts]
    calls = []

    def serve(url, body, timeout):
        batch = isinstance(body["rid"], list)
        inputs = body["input_ids"] if batch else [body["input_ids"]]
        rids = body["rid"] if batch else [body["rid"]]
        params = body["sampling_params"] if batch else [body["sampling_params"]]
        lane = url.rsplit("/", 1)[-1]
        replies = []
        for i, (prompt, rid, param) in enumerate(zip(inputs, rids, params, strict=True)):
            assert param["max_new_tokens"] == 4
            prefix = param.get("custom_params", {}).get("qwen4_replay_prefix")
            expected = [11 + prompt_ids.index(prompt), 12, 13 if lane == "a" else 15]
            if batch:
                assert prefix == expected
            if prefix is not None:
                assert len(prefix) == 3
            reply = _reply(prompt, rid, 4, version=lane, stamp=1)
            meta = reply["meta_info"]
            reply["output_ids"][:3] = prefix or expected
            if batch and i == 1 and lane == "b" and prompt == prompt_ids[0]:
                if perturb == "logprob":
                    meta["output_token_logprobs"][1][0] -= 0.2
                elif perturb == "route":
                    raw = base64.b64decode(meta["routed_experts"])
                    meta["routed_experts"] = base64.b64encode(raw[:-4] + struct.pack("<i", 15)).decode()
                elif perturb == "argmax":
                    reply["output_ids"][3] += 1
            for token, pair in zip(reply["output_ids"], meta["output_token_logprobs"], strict=True):
                pair[1] = token
            replies.append(reply)
        if batch:
            calls.append([prompt_ids.index(p) for p in inputs])
            return replies[::-1]
        return replies[0]

    monkeypatch.setattr(parity.probe_pd, "generate", serve)
    result = parity.run(
        {"a": "http://localhost/a", "b": "http://localhost/b"},
        WORKLOAD,
        CONFIG,
        fixed_prefix=True,
        tokens=4,
        repeats=1,
        transport="both",
    )
    assert result["completed"] and result["forced_tokens"] == 3
    assert result["instances"]["a"]["consistent"]
    assert result["instances"]["b"]["consistent"] == result["consistent"] == (perturb == "none")
    assert calls == [[0, 1], [1, 0], [0, 2], [2, 0]] * 2
    assert len(result["cases"]) == 22 and len(result["summary"]) == 14
    checks = [s for s in result["summary"] if s["instance"] == "b" and s["primary_position"] == 1]
    assert len(checks) == 2
    for row in checks:
        assert row["free_token_equal"] == (perturb != "argmax")
        assert row["first_token_diff_index"] == (3 if perturb == "argmax" else None)
        assert row["max_forced_logprob_diff"] == pytest.approx(0.2 if perturb == "logprob" else 0)
        assert row["first_logprob_violation_index"] == (1 if perturb == "logprob" else None)
        assert row["first_route_row"] == (6 if perturb == "route" else None)
        assert row["consistent"] == (perturb == "none")
    json.dumps(result, allow_nan=False)


def test_fixed_prefix_rejects_ignored_replay(monkeypatch):
    def serve(url, body, timeout):
        return _reply(body["input_ids"], body["rid"], 2)

    monkeypatch.setattr(parity.probe_pd, "generate", serve)
    kwargs = dict(endpoints=["http://regular"], workload=WORKLOAD, text_config=CONFIG, fixed_prefix=True, repeats=1)
    result = parity.run(**kwargs, tokens=2)
    assert not result["completed"] and not result["consistent"]
    assert result["errors"] == ["instance_0/preflight/single/0"]
    assert not result["summary"]
    for invalid in (1, 258):
        with pytest.raises(ValueError, match="2..257"):
            parity.run(**kwargs, tokens=invalid)


@pytest.mark.parametrize("failure", [None, "non_primary", "duplicate", "version"])
def test_unforced_batch_sweep(monkeypatch, failure):
    workload = build_workload(groups=4, prompt_lengths=(2, 3, 4), mix=(1, 1, 2))
    primary, same, mixed = parity._prompts(workload, None)
    fourth = next(row for row in workload if len(row["input_ids"]) == 3)
    ordered = [r["input_ids"] for r in (primary, same, mixed, fourth)]
    calls = []

    def serve(url, body, timeout):
        assert body["sampling_params"] == {"max_new_tokens": 4, "temperature": 0, "ignore_eos": True}
        batch = isinstance(body["rid"], list)
        prompts = body["input_ids"] if batch else [body["input_ids"]]
        rids = body["rid"] if batch else [body["rid"]]
        calls.append([ordered.index(p) for p in prompts])
        lane = url.rsplit("/", 1)[-1]
        replies = []
        for p, rid in zip(prompts, rids, strict=True):
            reply = _reply(p, rid, 4, stamp=1, version=lane)
            meta = reply["meta_info"]
            token = 50 + ordered.index(p) + int(lane == "b") * 10
            reply["output_ids"][0] = meta["output_token_logprobs"][0][1] = token
            replies.append(reply)
        if len(replies) == 4 and lane == "b":
            if failure == "non_primary":
                meta["output_token_logprobs"][1][0] -= 0.25
                reply["output_ids"][2] = meta["output_token_logprobs"][2][1] = 300
                raw = base64.b64decode(meta["routed_experts"])
                meta["routed_experts"] = base64.b64encode(struct.pack("<i", 99) + raw[4:]).decode()
            elif failure == "duplicate":
                meta["id"] = rids[0]
            elif failure == "version":
                meta["weight_version"] = "stale"
        return replies[::-1] if batch else replies[0]

    monkeypatch.setattr(parity.probe_pd, "generate", serve)
    result = parity.run(
        {"a": "http://localhost/a", "b": "http://localhost/b"}, workload, CONFIG, tokens=4, repeats=1, batch_sweep=True
    )
    assert calls == [[0], [1], [2], [3], [0, 1], [2, 0], [0, 2, 1], [0, 1, 2, 3]] * 2
    assert result["batch_sweep"] and not result["fixed_prefix"] and result["forced_tokens"] == 0
    assert result["instances"]["a"]["consistent"]
    assert result["completed"] == (failure in (None, "non_primary"))
    assert result["consistent"] == (failure is None)
    assert len(result["summary"]) == (18 if failure == "duplicate" else 22)
    assert all(r["same_prefill_batch"] for r in result["summary"])
    assert len({r["rid"] for r in result["summary"]}) == len(result["summary"])
    if failure == "non_primary":
        (bad,) = [r for r in result["summary"] if not r["consistent"]]
        assert bad["instance"] == "b" and bad["batch_size"] == 4 and bad["position"] == 3
        assert bad["request_id"] == fourth["request_id"]
        assert bad["first_logprob_diff_index"] == 1 and bad["first_token_diff_index"] == 2
        assert bad["first_route_row"] == 0
    json.dumps(result, allow_nan=False)


def test_batch_sweep_local_and_exclusive(monkeypatch):
    def serve(url, body, timeout):
        if isinstance(body["rid"], list):
            return [_reply(p, rid, 2) for p, rid in zip(body["input_ids"], body["rid"], strict=True)]
        return _reply(body["input_ids"], body["rid"], 2)

    monkeypatch.setattr(parity.probe_pd, "generate", serve)
    kwargs = dict(
        endpoints=["http://regular"], workload=WORKLOAD, text_config=CONFIG, batch_sweep=True, repeats=1, tokens=2
    )
    assert parity.run(**kwargs)["consistent"]
    for params in (dict(fixed_prefix=True), dict(transport="parallel")):
        with pytest.raises(ValueError, match="batch sweep"):
            parity.run(**kwargs, **params)
