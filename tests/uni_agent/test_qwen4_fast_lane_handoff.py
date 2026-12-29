"""Greedy prefix replay, route boundaries and exactly-once receipt checks without SGLang hardware."""

import base64
import json
import struct
from concurrent.futures import ThreadPoolExecutor

import pytest

from examples.qwen4_rl import fast_lane_handoff as relay
from examples.qwen4_rl.longtail_workload import digest

pytestmark = [pytest.mark.cpu, pytest.mark.level0]

PROMPT = [11, 17, 23]
CONFIG = {"num_hidden_layers": 2, "num_experts_per_tok": 3}
REGULAR = "http://regular"
FAST = "http://fast"


def generate(inputs, count):
    # Every output depends on all previous tokens, so omitting/duplicating the boundary changes the continuation.
    history = inputs.copy()
    for _ in range(count):
        history.append((sum(history) + len(history)) % 101)
    return history[len(inputs) :]


@pytest.fixture
def engine(monkeypatch):
    calls = []

    def serve(url, payload, timeout):
        calls.append((url, payload))
        prompt = payload["input_ids"]
        params = payload["sampling_params"]
        assert params["temperature"] == 0 and params["ignore_eos"]
        assert payload["return_logprob"] and payload["return_routed_experts"] and not payload["stream"]
        tokens = generate(prompt, params["max_new_tokens"])
        history = prompt + tokens
        rows = [struct.pack("<6i", *(token + 1000 * i + j for j in range(6))) for i, token in enumerate(history[:-1])]
        meta = dict(
            id=payload["rid"],
            finish_reason={"type": "length"},
            prompt_tokens=len(prompt),
            completion_tokens=len(tokens),
            output_token_logprobs=[[-0.001 * (len(prompt) + i), token, None] for i, token in enumerate(tokens)],
            routed_experts=base64.b64encode(b"".join(rows[payload["routed_experts_start_len"] :])).decode(),
            weight_version="w42",
        )
        return {"meta_info": meta, "output_ids": tokens}

    monkeypatch.setattr(relay.probe_pd, "generate", serve)
    return calls


def run(**options):
    return relay.run_handoff(REGULAR, FAST + "/generate", PROMPT, CONFIG, **{"tokens": 6, "split": 2, **options})


@pytest.mark.parametrize("direction", ["regular_to_fast", "fast_to_regular"])
@pytest.mark.parametrize("split", [1, 2, 5])
def test_exact_boundary_and_reverse(engine, direction, split):
    result = run(direction=direction, split=split, policy_version="w42")
    json.dumps(result, allow_nan=False)
    assert result["success"] and result["committed"] and result["version_verified"]
    assert not result["control"]
    assert result["tokens_equal"] and result["routes_equal"] and result["max_logprob_diff"] == 0
    assert result["output_ids"] == generate(PROMPT, 6)
    assert result["route_rows"] == len(PROMPT) + 6 - 1
    assert result["first_token_diff"] is result["first_route_diff"] is None
    assert result["relay_s"] >= result["handoff_gap_s"] >= 0
    source, target = (REGULAR, FAST) if direction == "regular_to_fast" else (FAST, REGULAR)
    assert [url for url, _ in engine] == [source, source, target]
    assert len({payload["rid"] for _, payload in engine}) == 3
    assert [payload["sampling_params"]["max_new_tokens"] for _, payload in engine] == [6, split, 6 - split]
    assert engine[-1][1]["input_ids"] == PROMPT + generate(PROMPT, split)
    assert engine[-1][1]["routed_experts_start_len"] == len(PROMPT) + split - 1
    stages = result["stages"]
    assert stages["target"]["route_rows"] == 6 - split
    assert stages["source"]["route_rows"] == len(PROMPT) + split - 1
    assert stages["reference"]["end_s"] <= stages["source"]["start_s"]
    assert stages["source"]["end_s"] <= stages["target"]["start_s"]
    assert result["recovery"] == "prefill" and result["replay_tokens"] == 0
    assert result["extra_prompt_tokens"] == len(PROMPT) + split
    assert result["extra_output_tokens"] == 0
    assert result["extra_forward_tokens"] == len(PROMPT) + split - 1
    assert result["extra_uncached_forward_tokens"] is None
    assert all("custom_params" not in payload["sampling_params"] for _, payload in engine)


@pytest.mark.parametrize("lane, url", [("regular", REGULAR), ("fast", FAST)])
def test_same_engine_reprefill_control(engine, lane, url):
    result = run(direction=f"{lane}_to_{lane}")
    assert result["success"] and result["control"]
    assert [endpoint for endpoint, _ in engine] == [url, url, url]
    assert len({body["rid"] for _, body in engine}) == 3
    generated = generate(PROMPT, 6)
    stages = result["stages"]
    assert stages["reference"]["output_sha256"] == result["output_sha256"] == digest(generated)
    assert stages["source"]["output_sha256"] == digest(generated[:2])
    assert stages["target"]["output_sha256"] == digest(generated[2:])
    assert stages["reference"]["routes_sha256"] == result["routes_sha256"]
    with pytest.raises(ValueError, match="distinct"):
        relay.run_handoff(url, url + "/generate", PROMPT, CONFIG, tokens=6, split=2, direction=f"{lane}_to_{lane}")
    assert len(engine) == 3


def mutate(monkeypatch, edit, stage="target"):
    original = relay.probe_pd.generate

    def altered(url, payload, timeout):
        output = original(url, payload, timeout)
        if payload["rid"].endswith("-" + stage):
            edit(output, output["meta_info"])
        return output

    monkeypatch.setattr(relay.probe_pd, "generate", altered)


@pytest.mark.parametrize("direction", ["regular_to_fast", "fast_to_regular", "regular_to_regular", "fast_to_fast"])
@pytest.mark.parametrize("split", [1, 2, 5, 256])
def test_decode_replay_keeps_source_and_cuts_target_at_boundary(engine, monkeypatch, split, direction):
    n = max(6, split + 1)
    seam = len(PROMPT) + split - 1

    def perturb_discarded_head(output, meta):
        for pair in meta["output_token_logprobs"][:split]:
            pair[0] = -12.5
        data = bytearray(base64.b64decode(meta["routed_experts"]))
        data[: seam * 24] = bytes(seam * 24)
        meta["routed_experts"] = base64.b64encode(data).decode()

    mutate(monkeypatch, perturb_discarded_head)
    result = run(recovery="decode_replay", tokens=n, split=split, direction=direction, policy_version="w42")
    assert result["success"] and result["committed"] and result["version_verified"]
    assert result["recovery"] == "decode_replay" and result["replay_tokens"] == split
    assert result["replay_prefix_equal"] and result["first_replay_diff"] is None
    assert result["output_ids"] == generate(PROMPT, n)
    assert result["output_logprobs"] == [-0.001 * (len(PROMPT) + i) for i in range(n)]
    assert result["route_rows"] == len(PROMPT) + n - 1 and result["routes_equal"]
    assert result["relay_output_tokens"] == n + split and result["extra_output_tokens"] == split
    assert result["relay_prompt_tokens"] == 2 * len(PROMPT) and result["extra_prompt_tokens"] == len(PROMPT)
    assert result["extra_forward_tokens"] == seam
    assert result["relay_forward_tokens"] == seam + len(PROMPT) + n - 1
    assert [body["input_ids"] for _, body in engine] == [PROMPT] * 3
    assert [body["sampling_params"]["max_new_tokens"] for _, body in engine] == [n, split, n]
    assert all("custom_params" not in body["sampling_params"] for _, body in engine[:2])
    target = engine[2][1]
    assert target["sampling_params"]["custom_params"] == {"qwen4_replay_prefix": generate(PROMPT, split)}
    assert target["routed_experts_start_len"] == 0
    stages = result["stages"]
    dst = stages["target"]
    assert dst["weight_version"] == "w42" and dst["echoed_prefix_sha256"] == stages["source"]["output_sha256"]
    assert dst["output_tokens"] == n and dst["used_output_tokens"] == n - split
    assert dst["route_rows"] == len(PROMPT) + n - 1
    assert dst["used_route_start"] == seam and dst["used_route_rows"] == n - split
    assert dst["used_output_sha256"] == digest(generate(PROMPT, n)[split:])
    assert dst["routes_sha256"] != result["routes_sha256"] == stages["reference"]["routes_sha256"]
    json.dumps(result, allow_nan=False)


def test_decode_replay_rejects_wrong_echo_without_publishing(engine, monkeypatch):
    def wrong_echo(output, meta):
        output["output_ids"][1] += 1
        meta["output_token_logprobs"][1][1] += 1

    mutate(monkeypatch, wrong_echo)
    options = dict(recovery="decode_replay", ledger=relay.HandoffLedger(), request_id="bad-echo")
    result = run(**options)
    assert not result["success"] and not result["committed"]
    assert result["failure_stage"] == "target" and result["replay_prefix_equal"] is False
    assert result["first_replay_diff"] == 1 and result["extra_output_tokens"] == 2
    assert "output_ids" not in result and "output_logprobs" not in result
    assert result == run(**options) and len(engine) == 3
    with pytest.raises(ValueError, match="reused"):
        run(**{**options, "recovery": "prefill"})


def test_decode_replay_tracks_uncached_work_and_tail_logprobs(engine, monkeypatch):
    def perturb_tail(output, meta):
        meta["output_token_logprobs"][2][0] += 0.5
        meta["cached_tokens"] = 2

    mutate(monkeypatch, lambda out, meta: meta.update(cached_tokens=1), "reference")
    mutate(monkeypatch, lambda out, meta: meta.update(cached_tokens=0), "source")
    mutate(monkeypatch, perturb_tail)
    result = run(recovery="decode_replay")
    assert result["failure_stage"] == "compare" and not result["committed"]
    assert result["first_logprob_violation"] == 2 and result["max_logprob_diff"] == pytest.approx(0.5)
    assert result["extra_uncached_forward_tokens"] == result["extra_forward_tokens"] - 1


@pytest.mark.parametrize(
    "defect",
    [
        {"weight_version": "other"},
        {"weight_versions": [{"version": "other"}]},
        {"prefill_weight_versions": [{"version": "stale"}]},
        {"completion_tokens": 4},
        {"routed_experts": base64.b64encode(bytes(4 * 24)).decode()},
    ],
)
def test_decode_replay_validates_the_entire_target(engine, monkeypatch, defect):
    mutate(monkeypatch, lambda out, meta: meta.update(defect))
    result = run(recovery="decode_replay")
    assert not result["success"] and not result["committed"] and result["failure_stage"] == "target"
    assert len(engine) == 3 and "output_ids" not in result


def test_recovery_validation_is_local(engine):
    with pytest.raises(ValueError, match="256"):
        run(recovery="decode_replay", split=257, tokens=258)
    with pytest.raises(ValueError, match="recovery"):
        run(recovery="unknown")
    assert not engine
    assert run(split=257, tokens=258)["success"]


@pytest.mark.parametrize("recovery", ["prefill", "decode_replay"])
def test_route_corruption_at_seam_is_not_masked_by_reprefill(engine, monkeypatch, recovery):
    def corrupt(output, meta):
        data = bytearray(base64.b64decode(meta["routed_experts"]))
        row = len(PROMPT) + 2 - 1 if recovery == "decode_replay" else 0
        struct.pack_into("<i", data, row * 24 + 4 * 5, 555)
        meta["routed_experts"] = base64.b64encode(data).decode()

    mutate(monkeypatch, corrupt)
    result = run(recovery=recovery)
    assert result["tokens_equal"] and not result["success"] and not result["routes_equal"]
    assert result["first_route_diff"] == len(PROMPT) + 2 - 1
    assert result["route_mismatch"]["layer"] == 1
    assert result["route_mismatch"]["slot"] == 2
    assert result["route_mismatch"]["actual"] == 555
    assert result["routes_sha256"] != result["stages"]["reference"]["routes_sha256"]
    assert result["output_sha256"] == result["stages"]["reference"]["output_sha256"]


def test_token_mismatch_reports_first_global_output_index(engine, monkeypatch):
    def corrupt(output, meta):
        output["output_ids"][1] += 1
        meta["output_token_logprobs"][1][1] += 1

    mutate(monkeypatch, corrupt)
    result = run()
    assert result["first_token_diff"] == 3
    assert not result["tokens_equal"] and not result["committed"]
    assert result["output_sha256"] != result["stages"]["reference"]["output_sha256"]
    assert result["stages"]["target"]["output_sha256"] != digest(generate(PROMPT, 6)[2:])
    assert "output_ids" not in result


@pytest.mark.parametrize("tolerance, passed", [(1e-4, True), (1e-5, False)])
def test_logprob_tolerance_is_explicit(engine, monkeypatch, tolerance, passed):
    def perturb(output, meta):
        meta["output_token_logprobs"][0][0] += 5e-5

    mutate(monkeypatch, perturb)
    result = run(max_logprob_diff=tolerance)
    assert result["success"] is passed and result["logprobs_within_tolerance"] is passed
    assert result["first_logprob_diff"] == 2
    assert result["max_logprob_diff"] == pytest.approx(5e-5)
    assert result["first_logprob_violation"] == (None if passed else 2)


@pytest.mark.parametrize(
    "defect",
    [
        {"weight_version": "w43"},
        {"weight_versions": [{"version": "w40", "start": 0, "end": 1}]},
        {"prefill_weight_versions": [{"version": "w41", "start": 0, "end": 1}]},
        {"id": "other-request"},
        {"finish_reason": {"type": "stop"}},
        {"completion_tokens": 1},
        {"routed_experts": ""},
    ],
)
def test_reject_bad_source_before_contacting_target(engine, monkeypatch, defect):
    mutate(monkeypatch, lambda out, meta: meta.update(defect), "source")
    result = run()
    assert not result["success"] and not result["committed"]
    assert result["failure_stage"] == "source" and result["error"]
    assert result["stages"]["source"]["output_sha256"] == digest(generate(PROMPT, 2))
    assert [url for url, _ in engine] == [REGULAR, REGULAR]


def test_default_version_is_unverified(engine, monkeypatch):
    for phase in ("reference", "source", "target"):
        mutate(monkeypatch, lambda out, meta: meta.update(weight_version="default"), phase)
    result = run()
    assert result["success"] and not result["version_verified"]
    assert result["stages"]["target"]["weight_version"] is None
    assert run(policy_version="w42")["failure_stage"] == "reference"


def test_duplicate_concurrent_calls_share_one_receipt(engine):
    options = dict(ledger=relay.HandoffLedger(), request_id="example")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: run(**options), range(4)))
    assert all(row == results[0] and row["success"] for row in results)
    results[0]["output_ids"].clear()
    assert run(**options)["output_ids"] == generate(PROMPT, 6)
    with pytest.raises(ValueError, match="reused"):
        run(**options, split=3)
    assert len(engine) == 3


def test_uncertain_post_cannot_trigger_duplicate_generation(engine, monkeypatch):
    def lose_response(output, meta):
        raise TimeoutError("Ambiguous target response")

    mutate(monkeypatch, lose_response)
    options = dict(ledger=relay.HandoffLedger(), request_id="example")
    result = run(**options)
    assert result == run(**options)
    assert result["failure_stage"] == "target" and not result["committed"]
    assert result["stages"]["target"]["output_sha256"] is None
    assert "output_ids" not in result and len(engine) == 3
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("split", [0, -1, True, 6, 7])
def test_invalid_boundary_is_local(engine, split):
    with pytest.raises(ValueError, match="split"):
        run(split=split)
    assert not engine


@pytest.mark.parametrize("fault", [None, "version", "prefill", "decode", "rank", "missing", "failed"])
def test_native_handoff_requires_two_decode_receipts(tmp_path, engine, monkeypatch, fault):
    original = relay.probe_pd.generate

    def serve(url, payload, timeout):
        result = original(url, payload, timeout)
        custom = payload["sampling_params"].get("custom_params")
        if not custom:
            return result
        item = custom["qwen4_handoff"]
        assert item["version"] == "w42"
        nonce = item["id"]
        assert payload["rid"].startswith(nonce)
        for rank in range(2):
            root = tmp_path / f"{nonce}.{rank}"
            doc = dict(id=nonce, rank=rank)
            if item["op"] == "export":
                doc.update(transport={"nbytes": 512, "sha256": "verified"})
                (tmp_path / f"{root.name}.ready.json").write_text(json.dumps(doc))
                continue
            assert item["op"] == "resume" and payload["routed_experts_start_len"] == 4
            doc.update(
                source_rid=nonce + "-source",
                checksum_verified=True,
                target_rid=nonce + "-target",
                version="w42",
                source="regular",
                target="fast",
                committed_tokens=4,
                prefill_steps=0,
                decode_steps=4,
                nbytes=512,
                transfer_ms=1,
                export_ms=2,
                import_ms=3,
            )
            if rank == 1 and fault:
                if fault == "failed":
                    (tmp_path / f"{root.name}.failed.json").write_text("{}")
                    continue
                if fault == "missing":
                    continue
                doc.update(
                    {
                        "version": {"version": "w41"},
                        "prefill": {"prefill_steps": 1},
                        "decode": {"decode_steps": 5},
                        "rank": {"rank": 0},
                    }[fault]
                )
            (tmp_path / f"{root.name}.ack.json").write_text(json.dumps(doc))
        return result

    monkeypatch.setattr(relay.probe_pd, "generate", serve)
    opts = dict(
        recovery="state_transfer",
        state_dir=tmp_path,
        timeout=0.02,
        request_id="transfer",
        ledger=relay.HandoffLedger(),
        policy_version="w42",
    )
    result = run(**opts)
    assert run(**opts) == result
    assert len(engine) == 3 and result["committed"] == (fault is None)
    if fault:
        assert result["failure_stage"] == "ack" and not result["success"]
        return
    assert result["extra_forward_tokens"] == 0 and result["transfer_bytes"] == 1024
    assert result["target_prefill_steps"] == result["replay_tokens"] == 0
    assert result["target_decode_steps"] == result["restored_tokens"] == 4
    assert result["checksum_verified"] and result["acknowledged_ranks"] == 2


def test_state_transfer_rejects_unsafe_configuration(tmp_path, engine):
    for args in (
        {},
        {"state_dir": tmp_path},
        {"policy_version": "0"},
        {"policy_version": "0", "state_dir": tmp_path, "direction": "fast_to_fast"},
    ):
        with pytest.raises(ValueError, match="State transfer"):
            run(recovery="state_transfer", **args)
    assert not engine
