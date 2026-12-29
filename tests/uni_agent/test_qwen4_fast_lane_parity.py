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
