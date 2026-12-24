"""Check existing SGLang Qwen4 servers with paired /generate requests, without Ray."""

import argparse
import base64
import json
import math
import secrets
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def generate(endpoint, payload, timeout):
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    # Direct calls to the workers must not go through a router or outbound proxy.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


def routes(output, expected, row_bytes, role):
    encoded = output["meta_info"].get("routed_experts")
    raw = base64.b64decode(encoded or "", validate=True)
    if len(raw) != expected * row_bytes:
        raise ValueError(f"{role} expected {expected} expert rows of {row_bytes} bytes, got {len(raw)} bytes")
    return raw


def sampled(output, expected, role):
    meta = output["meta_info"]
    pairs = meta.get("output_token_logprobs") or []
    if len(pairs) != expected or meta.get("finish_reason", {}).get("type") != "length":
        raise ValueError(f"{role} did not return {expected} sampled token logprobs")
    if any(p[0] is None or not math.isfinite(p[0]) for p in pairs):
        raise ValueError(f"{role} returned invalid logprobs")
    ids = [p[1] for p in pairs]
    if "output_ids" in output and output["output_ids"] != ids:
        raise ValueError(f"{role} logprob token IDs disagree with output_ids")
    return ids, [p[0] for p in pairs]


def payload_for(ids, tokens):
    if not ids or not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("Expected a JSON array of prompt token IDs")
    if tokens < 1:
        raise ValueError("Invalid token count")
    return {
        "input_ids": ids,
        "sampling_params": {"temperature": 0, "max_new_tokens": tokens, "ignore_eos": True},
        "return_logprob": True,
        "return_routed_experts": True,
        "routed_experts_start_len": 0,
        "stream": False,
    }


def probe(args, ids, text_config, *, reference_output=None):
    """Compare with a live reference or one captured before the PD workers acquired its devices."""
    payload = payload_for(ids, args.tokens)
    if not 0 < args.bootstrap_port < 65536:
        raise ValueError("Invalid bootstrap port")
    row_bytes = 4 * text_config["num_hidden_layers"] * text_config["num_experts_per_tok"]
    paired = {
        **payload,
        "bootstrap_room": secrets.randbits(63),
        "bootstrap_host": args.bootstrap_host,
        "bootstrap_port": args.bootstrap_port,
    }
    with ThreadPoolExecutor(max_workers=2) as pool:
        p = pool.submit(generate, args.prefill, paired, args.timeout)
        d = pool.submit(generate, args.decode, {**paired, "routed_experts_start_len": len(ids)}, args.timeout)
        prefill, decode = p.result(), d.result()
    ids_d, lp_d = sampled(decode, args.tokens, "decode")
    first = prefill["meta_info"].get("output_token_logprobs") or []
    if first and (first[0][1] != ids_d[0] or not math.isclose(first[0][0], lp_d[0], abs_tol=1e-5)):
        raise ValueError("Prefill and decode disagree on the handoff token or logprob")
    prefix = routes(prefill, len(ids), row_bytes, "prefill")
    suffix = routes(decode, args.tokens - 1, row_bytes, "decode")
    result = {
        "prompt_tokens": len(ids),
        "generated_tokens": len(ids_d),
        "handoff_compared": bool(first),
        "prefill_route_rows": len(prefix) // row_bytes,
        "decode_route_rows": len(suffix) // row_bytes,
    }
    if reference_output is None and args.reference:
        reference_output = generate(args.reference, payload, args.timeout)
    if reference_output is not None:
        reference = reference_output
        ids_ref, lp_ref = sampled(reference, args.tokens, "reference")
        if ids_ref != ids_d:
            raise ValueError("PD and reference generated different token IDs")
        ref = routes(reference, len(ids) + args.tokens - 1, row_bytes, "reference")
        result["routes_equal"] = prefix + suffix == ref
        result["max_logprob_diff"] = max(abs(x - y) for x, y in zip(lp_d, lp_ref, strict=True))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill", required=True, help="prefill server base URL")
    parser.add_argument("--decode", required=True, help="decode server base URL")
    parser.add_argument("--bootstrap-host", required=True, help="prefill host reachable by decode")
    parser.add_argument("--bootstrap-port", required=True, type=int)
    parser.add_argument("--input-ids", required=True, type=Path, help="JSON array of text token IDs")
    parser.add_argument("--config", required=True, type=Path, help="checkpoint config.json")
    parser.add_argument("--reference", help="optional non-PD server with the same weights")
    parser.add_argument("--tokens", default=16, type=int)
    parser.add_argument("--timeout", default=120, type=float)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["model_type"] != "qwen4_moe":
        parser.error("Expected qwen4_moe")
    result = probe(args, json.loads(args.input_ids.read_text(encoding="utf-8")), config["text_config"])
    print(json.dumps(result, indent=2))
    if result.get("routes_equal") is False:
        raise SystemExit("PD expert routes differ from the reference")


if __name__ == "__main__":
    main()
