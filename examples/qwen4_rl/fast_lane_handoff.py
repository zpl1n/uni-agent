"""Check a greedy, fixed-boundary handoff between two mixed SGLang engines.

The destination can prefill the prefix, replay it in Decode, or restore
both ranks' KV and recurrent state and consume only the pending token.
"""

import hashlib
import json
import math
import secrets
import struct
import threading
import time
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path

if __package__:
    from . import probe_pd
    from .fast_lane_client import _base
    from .longtail_workload import digest
else:
    import probe_pd
    from fast_lane_client import _base
    from longtail_workload import digest


class HandoffLedger:
    """Single-flight, process-local receipts for one benchmark, including failures."""

    def __init__(self):
        self._lock = threading.Lock()
        self._receipts = {}

    def once(self, request_id, fingerprint, run):
        with self._lock:
            owner = request_id not in self._receipts
            if owner:
                self._receipts[request_id] = (fingerprint, Future())
            original, receipt = self._receipts[request_id]
            if original != fingerprint:
                raise ValueError("Handoff ID reused with a different request")
        if owner:
            try:
                receipt.set_result(run())
            except BaseException as exc:
                receipt.set_exception(exc)
                raise
        # A caller must not be able to mutate a later retry's receipt.
        return deepcopy(receipt.result())


_default_ledger = HandoffLedger()


def _version(value):
    if value is None or value == "default":
        return None
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError("Malformed weight version")
    return str(value)


def _account_relay(report):
    """Count the two completed requests separately from the direct reference.

    Each request's last output has no forward pass. Logical positions exclude
    padding and include cache hits. Never assume an unreported cache hit count.
    """
    stages = report["stages"]
    reference, source, target = (stages[name] for name in ("reference", "source", "target"))
    prompts = source["prompt_tokens"] + target["prompt_tokens"]
    outputs = source["output_tokens"] + target["output_tokens"]
    forwards = source["forward_tokens"] + target["forward_tokens"]
    report.update(
        relay_prompt_tokens=prompts,
        relay_output_tokens=outputs,
        relay_forward_tokens=forwards,
        extra_prompt_tokens=prompts - reference["prompt_tokens"],
        extra_output_tokens=outputs - reference["output_tokens"],
        extra_forward_tokens=forwards - reference["forward_tokens"],
        extra_uncached_forward_tokens=None,
    )
    if all("uncached_forward_tokens" in stage for stage in stages.values()):
        report["extra_uncached_forward_tokens"] = (
            source["uncached_forward_tokens"] + target["uncached_forward_tokens"] - reference["uncached_forward_tokens"]
        )


def _compare(report, reference, head, tail, row_bytes, topk, tolerance):
    expected, expected_lp, expected_routes = reference
    ids, lp, routes = (a + b for a, b in zip(head, tail, strict=True))
    first_token = next((i for i, (a, b) in enumerate(zip(expected, ids, strict=True)) if a != b), None)
    errors = [abs(a - b) for a, b in zip(expected_lp, lp, strict=True)]
    if not all(map(math.isfinite, errors)):
        raise ValueError("Non-finite logprob differences")
    first_route = None
    if expected_routes != routes:
        offset = next(i for i, (a, b) in enumerate(zip(expected_routes, routes, strict=True)) if a != b)
        first_route, byte = divmod(offset, row_bytes)
        layer, slot = divmod(byte // 4, topk)
        report["route_mismatch"] = {
            "layer": layer,
            "slot": slot,
            "reference": struct.unpack_from("<i", expected_routes, offset - offset % 4)[0],
            "actual": struct.unpack_from("<i", routes, offset - offset % 4)[0],
        }
    report.update(
        generated_tokens=len(ids),
        output_sha256=digest(ids),
        routes_sha256=hashlib.sha256(routes).hexdigest(),
        route_rows=len(routes) // row_bytes,
        tokens_equal=first_token is None,
        routes_equal=first_route is None,
        logprobs_within_tolerance=max(errors) <= tolerance,
        first_token_diff=first_token,
        first_route_diff=first_route,
        first_logprob_diff=next((i for i, error in enumerate(errors) if error), None),
        first_logprob_violation=next((i for i, error in enumerate(errors) if error > tolerance), None),
        max_logprob_diff=max(errors),
    )
    if first_token is not None:
        report["token_mismatch"] = dict(reference=expected[first_token], actual=ids[first_token])
    if first_token is not None or first_route is not None or max(errors) > tolerance:
        raise ValueError("Handoff differs from the direct reference")
    report.update(output_ids=ids, output_logprobs=lp, committed=True, success=True)


def _await_ranks(root, nonce, kind, timeout):
    end = time.monotonic() + timeout
    records = []
    for rank in range(2):
        path = root / f"{nonce}.{rank}.{kind}.json"
        while not path.exists():
            if (root / f"{nonce}.{rank}.failed.json").exists():
                raise ValueError("State transfer failed on a TP rank")
            if time.monotonic() >= end:
                raise ValueError(f"Missing TP rank {rank} {kind} receipt")
            time.sleep(0.005)
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["id"] != nonce or record["rank"] != rank:
            raise ValueError("Mismatched transfer receipt")
        records.append(record)
    return records


def _verify_state(report, ready, acks):
    source, target = (report["stages"][key] for key in ("source", "target"))
    for record, ack in zip(ready, acks, strict=True):
        if (
            ack["source_rid"] != source["rid"]
            or bool(record["transport"].get("sha256")) != ack["checksum_verified"]
            or ack["target_rid"] != target["rid"]
            or ack["source"] != source["lane"]
            or ack["target"] != target["lane"]
            or ack["version"] != report["policy_version"]
            or ack["committed_tokens"] != source["forward_tokens"]
            or ack["prefill_steps"] != 0
            or ack["decode_steps"] != target["requested_tokens"]
            or not 0 < ack["nbytes"] == record["transport"]["nbytes"]
        ):
            raise ValueError("Invalid Decode-only state handoff")
    report.update(
        transfer_bytes=sum(x["nbytes"] for x in acks),
        transfer_ms=max(x["transfer_ms"] for x in acks),
        export_ms=max(x["export_ms"] for x in acks),
        import_ms=max(x["import_ms"] for x in acks),
        checksum_verified=all(x["checksum_verified"] for x in acks),
        restored_tokens=source["forward_tokens"],
        target_prefill_steps=0,
        target_decode_steps=target["requested_tokens"],
        acknowledged_ranks=len(acks),
    )
    target["forward_tokens"] = target["uncached_forward_tokens"] = target["requested_tokens"]
    _account_relay(report)


def run_handoff(
    regular_url,
    fast_url,
    ids,
    text_config,
    *,
    tokens,
    split,
    direction="regular_to_fast",
    recovery="prefill",
    request_id=None,
    policy_version=None,
    timeout=300.0,
    max_logprob_diff=1e-5,
    ledger=None,
    state_dir=None,
):
    """Run a full reference on the source and compare it with a two-segment run.

    regular_to_regular and fast_to_fast repeat recovery on the source to
    isolate the numerical effects of segmentation from changing engines.
    decode_replay requires a replay-capable server. Its echoed prefix must
    match the source, whose tokens, logprobs and routes remain authoritative.
    Retrying a logical ID on the same ledger returns its original result without
    sending new HTTP requests, even after a timeout. IDs must be unique per case.
    Unknown versions are reported as unverified. Pin policy_version to require
    each server to return the same explicit version.
    """
    urls = {"regular": _base(regular_url), "fast": _base(fast_url)}
    if len(set(urls.values())) != 2 or direction not in (
        "regular_to_fast",
        "fast_to_regular",
        "regular_to_regular",
        "fast_to_fast",
    ):
        raise ValueError("Expected two distinct mixed engines and a valid direction")
    source, target = direction.split("_to_")
    if type(tokens) is not int or type(split) is not int or not 0 < split < tokens:
        raise ValueError("Expected 0 < split < tokens")
    if recovery not in ("prefill", "decode_replay", "state_transfer"):
        raise ValueError("Expected recovery prefill, decode_replay or state_transfer")
    transfer = recovery == "state_transfer"
    if transfer:
        if source == target or _version(policy_version) in (None, "None") or state_dir is None:
            raise ValueError("State transfer requires separate engines, a version and a receipt directory")
        state_dir = Path(state_dir)
        if not state_dir.is_dir():
            raise ValueError("State directory missing")
    replay = recovery == "decode_replay"
    if replay and split > 256:
        raise ValueError("decode_replay supports at most 256 source tokens")
    if any(type(n) not in (float, int) or not math.isfinite(n) for n in (timeout, max_logprob_diff)):
        raise ValueError("Expected finite timeout and tolerance")
    if timeout <= 0 or max_logprob_diff < 0:
        raise ValueError("Expected positive timeout and non-negative tolerance")
    if request_id is None:
        request_id = secrets.token_hex(16)
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("Expected a non-empty handoff ID")
    layers, topk = text_config["num_hidden_layers"], text_config["num_experts_per_tok"]
    if any(type(n) is not int or n < 1 for n in (layers, topk)):
        raise ValueError("Invalid R3 dimensions")
    row_bytes = 4 * layers * topk
    probe_pd.payload_for(ids, tokens)
    prompt = ids.copy()
    pinned = _version(policy_version)
    identity = [urls, prompt, layers, topk, tokens, split, direction, recovery, pinned, max_logprob_diff]
    if transfer:
        identity.append(str(state_dir.resolve()))
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).digest()

    def run():
        stages = {}
        report = dict(
            request_id=request_id,
            direction=direction,
            recovery=recovery,
            replay_tokens=split if replay else 0,
            replay_prefix_equal=None,
            first_replay_diff=None,
            control=source == target,
            prompt_tokens=len(prompt),
            tokens=tokens,
            split=split,
            policy_version=pinned,
            version_verified=False,
            stages=stages,
            success=False,
            committed=False,
            output_sha256=None,
            routes_sha256=None,
            tokens_equal=None,
            routes_equal=None,
            max_logprob_diff=None,
            logprob_tolerance=max_logprob_diff,
            first_token_diff=None,
            first_route_diff=None,
            first_logprob_diff=None,
            error=None,
        )
        nonce = secrets.token_hex(16)
        epoch = time.perf_counter()

        def segment(name, lane, inputs, budget, start_row=0, replay_prefix=None):
            payload = probe_pd.payload_for(inputs, budget)
            if replay_prefix is not None:
                payload["sampling_params"]["custom_params"] = {"qwen4_replay_prefix": replay_prefix.copy()}
            if transfer and name != "reference":
                op = "export" if name == "source" else "resume"
                payload["sampling_params"]["custom_params"] = {"qwen4_handoff": dict(id=nonce, op=op, version=pinned)}
            rid = f"{nonce}-{name}"
            payload.update(rid=rid, routed_experts_start_len=start_row)
            stage = stages[name] = dict(
                lane=lane,
                rid=rid,
                prompt_tokens=len(inputs),
                requested_tokens=budget,
                route_start=start_row,
                output_sha256=None,
                routes_sha256=None,
            )
            stage["start_s"] = time.perf_counter() - epoch
            try:
                output = probe_pd.generate(urls[lane], payload, timeout)
            finally:
                stage["end_s"] = time.perf_counter() - epoch
                stage["elapsed_s"] = stage["end_s"] - stage["start_s"]
            # Keep diagnostic fingerprints even if validation rejects this stage.
            observed = output.get("output_ids")
            if isinstance(observed, list) and all(type(i) is int and i >= 0 for i in observed):
                stage["output_sha256"] = digest(observed)
            meta = output["meta_info"]
            if meta.get("id") != rid:
                raise ValueError(f"{name} response request ID mismatch")
            version = stage["weight_version"] = _version(meta.get("weight_version"))
            if (pinned is not None and version != pinned) or version != stages["reference"]["weight_version"]:
                raise ValueError(f"{name} weight version mismatch")
            for key in ("weight_versions", "prefill_weight_versions"):
                if any(_version(span["version"]) != version for span in meta.get(key) or []):
                    raise ValueError(f"{name} mixed weight versions")
            generated, probs = probe_pd.sampled(output, budget, name)
            if any(type(token) is not int or token < 0 for token in generated):
                raise ValueError(f"{name} invalid token IDs")
            if stage["output_sha256"] is None:
                stage["output_sha256"] = digest(generated)
            if meta.get("completion_tokens", budget) != budget or meta.get("prompt_tokens", len(inputs)) != len(inputs):
                raise ValueError(f"{name} token count mismatch")
            stage.update(output_tokens=len(generated), forward_tokens=len(inputs) + len(generated) - 1)
            cached = meta.get("cached_tokens")
            if type(cached) is int and 0 <= cached <= len(inputs):
                stage["cached_tokens"] = cached
                if not meta.get("num_retractions"):
                    stage["uncached_forward_tokens"] = stage["forward_tokens"] - cached
            if name == "target":
                _account_relay(report)
            if replay_prefix is not None:
                echoed = generated[:split]
                stage["echoed_prefix_sha256"] = digest(echoed)
                report["replay_prefix_equal"] = echoed == replay_prefix
                if echoed != replay_prefix:
                    report["first_replay_diff"] = next(
                        i for i, (a, b) in enumerate(zip(echoed, replay_prefix, strict=True)) if a != b
                    )
                    raise ValueError("Target did not echo the source replay prefix")
            rows = len(inputs) + budget - 1 - start_row
            routes = probe_pd.routes(output, rows, row_bytes, name)
            stage.update(route_rows=rows, routes_sha256=hashlib.sha256(routes).hexdigest())
            if replay_prefix is not None:
                # SGLang caps routed_experts_start_len at prompt length. Fetch
                # all rows and keep the row consuming the final source token.
                generated, probs = generated[split:], probs[split:]
                start_row = len(inputs) + split - 1
                routes = routes[start_row * row_bytes :]
            stage.update(
                used_output_tokens=len(generated),
                used_route_start=start_row,
                used_route_rows=len(routes) // row_bytes,
                used_output_sha256=digest(generated),
                used_routes_sha256=hashlib.sha256(routes).hexdigest(),
            )
            return generated, probs, routes

        phase = "reference"
        try:
            reference = segment(phase, source, prompt, tokens)
            phase = "source"
            head = segment(phase, source, prompt, split)
            if transfer:
                phase = "export"
                ready = _await_ranks(state_dir, nonce, "ready", timeout)
            phase = "target"
            if replay:
                tail = segment(phase, target, prompt, tokens, replay_prefix=head[0])
            else:
                prefix = prompt + head[0]
                # The source sampled its last token but never forwarded it. Its
                # expert row belongs to the target's first generation step.
                tail = segment(phase, target, prefix, tokens - split, start_row=len(prefix) - 1)
            if transfer:
                phase = "ack"
                _verify_state(report, ready, _await_ranks(state_dir, nonce, "ack", timeout))
            phase = "compare"
            report["version_verified"] = stages["reference"]["weight_version"] is not None
            _compare(report, reference, head, tail, row_bytes, topk, max_logprob_diff)
        except Exception as exc:
            # Do not replay an ambiguous POST or publish the source segment alone.
            report["failure_stage"] = phase
            report["error"] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
        if "target" in stages:
            report["relay_s"] = stages["target"]["end_s"] - stages["source"]["start_s"]
            report["handoff_gap_s"] = stages["target"]["start_s"] - stages["source"]["end_s"]
        return report

    return (_default_ledger if ledger is None else ledger).once(request_id, fingerprint, run)
