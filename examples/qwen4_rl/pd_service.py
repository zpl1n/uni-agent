"""Compare standalone SGLang TP4 and 1P4 + 1D4 on eight dedicated Ascend 950DT devices."""

import argparse
import ipaddress
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager, suppress
from pathlib import Path

if __package__:
    from . import probe_pd
else:
    import probe_pd


LOOPBACK = "127.0.0.1"
DEVICES = "0,1,2,3,4,5,6,7"
ROLES = ("reference", "prefill", "decode")


def tent_config(host):
    """Use the same MemFabric-only TENT policy on both services, with per-rank RPC ports."""
    disabled = ("ascend_direct", "rdma", "tcp", "shm", "gds", "hp_tcp", "fabric", "mnnvl", "nvlink")
    return {
        "metadata_type": "p2p",
        "rpc_server_hostname": host,
        "rpc_server_port": 0,
        "log_level": "info",
        "transports": {"memfabric": {"enable": True}, **{name: {"enable": False} for name in disabled}},
        "policy": [{"name": "default_memory", "segment_type": "memory", "transports": ["memfabric"]}],
    }


def plan(args, directory):
    services = {}
    for offset, role in enumerate(ROLES[:1] if args.reference_only else ROLES):
        name = f"{directory.name}-{role}"
        port = args.base_port + offset
        env = {
            "ASCEND_RT_VISIBLE_DEVICES": DEVICES,
            "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "0",
            # Match the updatable ND weights used by the RL servers.
            "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT": "on",
            "PYTHONPATH": str(args.sglang_root / "python"),
        }
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "sglang.launch_server",
            "--model-path",
            str(args.model),
            "--trust-remote-code",
            # Qwen4 PD rejects --language-model-only. Keep the same loader for
            # the reference and both roles, with text-only token ID requests.
            "--skip-tokenizer-init",
            "--host",
            LOOPBACK,
            "--port",
            str(port),
            "--served-model-name",
            name,
            "--device",
            "npu",
            "--tp-size",
            "4",
            "--base-gpu-id",
            "4" if role == "decode" else "0",
            "--dtype",
            "bfloat16",
            "--qsa-indexer-dtype",
            "bfloat16",
            "--enable-fp32-lm-head",
            "--enable-return-routed-experts",
            "--disable-radix-cache",
            "--random-seed",
            "1",
            "--disable-prefill-cuda-graph",
            "--disable-decode-cuda-graph",
            "--context-length",
            str(args.context_length),
            "--max-running-requests",
            "4",
        ]
        if role != "reference":
            env.update(
                SGLANG_HOST_IP=args.rpc_host,
                SGLANG_MOONCAKE_TRANSFER_ENGINE="te",
                SGLANG_MOONCAKE_SEND_AUX_TCP="0",
                ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE="true",
                MC_USE_TENT="1",
                MC_TENT_CONF=str(directory / "tent.json"),
                MF_PROTOCOL="device_urma",
                MF_TRANSFER_TIMEOUT="10000",
                # Use the rank's physical ID in the full 0..7 namespace.
                ASCEND_NPU_PHY_ID="-1",
            )
            cmd.extend(
                [
                    "--disaggregation-mode",
                    role,
                    "--disaggregation-transfer-backend",
                    "mooncake",
                    "--disaggregation-bootstrap-port",
                    str(args.bootstrap_port),
                ]
            )
        services[role] = {"cmd": cmd, "env": env, "name": name, "url": f"http://{LOOPBACK}:{port}"}
    return services


def inputs(args):
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != DEVICES:
        raise ValueError(f"Run in a dedicated container with ASCEND_RT_VISIBLE_DEVICES={DEVICES}")
    launcher = args.sglang_root / "python/sglang/launch_server.py"
    if not launcher.is_file():
        raise ValueError(f"Missing locked SGLang source at {launcher}")
    config = json.loads((args.model / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", {})
    if config.get("model_type") != "qwen4_moe" or not text:
        raise ValueError("Expected a Qwen4 MoE checkpoint with text_config")
    if any(c.get("quantization_config") or c.get("compression_config") for c in (config, text)):
        raise ValueError("Quantized checkpoints are unsupported")
    index = json.loads((args.model / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if not shards or not all((args.model / shard).is_file() for shard in shards):
        raise ValueError("Missing model weight shards")
    ids = json.loads(args.input_ids.read_text(encoding="utf-8"))
    probe_pd.payload_for(ids, max(args.tokens))
    if max(ids) >= text["vocab_size"] or len(ids) + max(args.tokens) > args.context_length:
        raise ValueError("Prompt exceeds the vocabulary or requested context length")
    ports = [args.base_port]
    if not args.reference_only:
        ports += [args.base_port + 1, args.base_port + 2, args.bootstrap_port]
        with socket.socket() as sock:
            sock.bind((args.rpc_host, 0))
    for port in ports:
        with socket.socket() as sock:
            sock.bind((LOOPBACK, port))
    return ids, text


def check_alive(children):
    # Keep the leader PID reserved until group cleanup, even if a worker crashed.
    for role, child in children.items():
        status = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if status is not None:
            raise RuntimeError(f"{role} exited (status {status.si_status}), see {role}.log")


def wait_ready(children, services, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout
    pending = set(children)
    while pending:
        check_alive(children)
        for role in tuple(pending):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Not ready after {timeout}s: {sorted(pending)}")
            service = services[role]
            try:
                with opener.open(service["url"] + "/health", timeout=min(remaining, 2)) as response:
                    if response.status != 200:
                        continue
                with opener.open(service["url"] + "/model_info", timeout=min(remaining, 2)) as response:
                    info = json.load(response)
            except OSError:
                continue
            expected = "null" if role == "reference" else role
            if info.get("served_model_name") != service["name"] or info.get("disaggregation_mode") != expected:
                raise RuntimeError(f"Unexpected service on {service['url']} for {role}")
            pending.remove(role)
        if pending:
            time.sleep(1)
    check_alive(children)


@contextmanager
def running(services, roles, directory, timeout):
    children = {}
    try:
        for role in roles:
            service = services[role]
            env = {**os.environ, **service["env"]}
            if os.getenv("PYTHONPATH"):
                env["PYTHONPATH"] += os.pathsep + os.environ["PYTHONPATH"]
            for key in ("MC_FORCE_TCP", "MF_DATA_OP_TYPE", "SGLANG_MF_SPLIT_PROTOCOLS", "MOONCAKE_PROTOCOL"):
                env.pop(key, None)
            with (directory / f"{role}.log").open("xb") as log:
                children[role] = subprocess.Popen(
                    service["cmd"], env=env, cwd=directory, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            print(f"{role} pid={children[role].pid} log={log.name}", flush=True)
        wait_ready(children, services, timeout)
        yield children
        check_alive(children)
    finally:
        # Each server owns a fresh session including its TP workers. Never target
        # a name, port, container, parent process group or system-wide PID list.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for child in children.values():
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, sig)
            if children and sig == signal.SIGTERM:
                time.sleep(5)
        for child in children.values():
            child.wait(timeout=30)


def run(args):
    ids, text = inputs(args)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="qwen4-pd-", dir=args.log_dir)).resolve()
    print(f"Run directory: {directory}", flush=True)
    services = plan(args, directory)
    (directory / "services.json").write_text(json.dumps(services, indent=2), encoding="utf-8")
    references = {}
    with running(services, ("reference",), directory, args.startup_timeout) as children:
        for tokens in args.tokens:
            check_alive(children)
            output = probe_pd.generate(services["reference"]["url"], probe_pd.payload_for(ids, tokens), args.timeout)
            probe_pd.sampled(output, tokens, "reference")
            row_bytes = 4 * text["num_hidden_layers"] * text["num_experts_per_tok"]
            probe_pd.routes(output, len(ids) + tokens - 1, row_bytes, "reference")
            references[tokens] = output
            print(f"reference verified, generated_tokens={tokens}", flush=True)
    if args.reference_only:
        return
    (directory / "tent.json").write_text(json.dumps(tent_config(args.rpc_host), indent=2), encoding="utf-8")
    with running(services, ("prefill", "decode"), directory, args.startup_timeout) as children:
        for tokens, reference in references.items():
            check_alive(children)
            request = argparse.Namespace(
                prefill=services["prefill"]["url"],
                decode=services["decode"]["url"],
                bootstrap_host=LOOPBACK,
                bootstrap_port=args.bootstrap_port,
                timeout=args.timeout,
                tokens=tokens,
            )
            result = probe_pd.probe(request, ids, text, reference_output=reference)
            (directory / f"result-{tokens}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result), flush=True)
            if not result["routes_equal"]:
                raise ValueError("PD expert routes differ from the reference")
            if args.max_logprob_diff is not None and result["max_logprob_diff"] > args.max_logprob_diff:
                raise ValueError("PD logprob difference exceeds --max-logprob-diff")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview the two phases without reading inputs (default)")
    mode.add_argument("--run", action="store_true", help="use the reserved eight NPUs and a trusted checkpoint")
    parser.add_argument("--reference-only", action="store_true", help="stop after the non-PD TP4 check")
    parser.add_argument("--sglang-root", type=Path, default=Path(__file__).resolve().parents[3] / "sglang")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True, help="JSON array of text token IDs")
    parser.add_argument("--rpc-host", help="local IPv4 address reachable by all MemFabric ranks")
    parser.add_argument("--log-dir", type=Path, default=Path("pd-logs"))
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--context-length", default=8192, type=int)
    parser.add_argument("--base-port", default=30000, type=int, help="first of three consecutive HTTP ports")
    parser.add_argument("--bootstrap-port", default=8998, type=int)
    parser.add_argument("--startup-timeout", default=1800, type=int)
    parser.add_argument("--timeout", default=300, type=int, help="timeout per /generate request")
    parser.add_argument("--max-logprob-diff", type=float, help="fail if exceeded, otherwise report only")
    args = parser.parse_args(argv)
    if min(*args.tokens, args.context_length, args.timeout, args.startup_timeout) < 1:
        parser.error("Token counts, context length and timeouts must be positive")
    if not 0 < args.base_port <= 65533 or not 0 < args.bootstrap_port <= 65535:
        parser.error("Invalid port")
    if args.max_logprob_diff is not None and not (0 <= args.max_logprob_diff < math.inf):
        parser.error("Invalid logprob tolerance")
    if not args.reference_only:
        if args.bootstrap_port in range(args.base_port, args.base_port + 3):
            parser.error("Bootstrap and HTTP ports must differ")
        try:
            host = ipaddress.IPv4Address(args.rpc_host)
            if host.is_unspecified or host.is_multicast or host.is_loopback:
                raise ValueError
        except ValueError:
            parser.error("Specify a local non-loopback IPv4 address with --rpc-host")
    if not args.run:
        preview = {
            "services": plan(args, args.log_dir / "<run>"),
            "tokens": args.tokens,
            "input_ids": str(args.input_ids),
        }
        if not args.reference_only:
            preview["tent"] = tent_config(args.rpc_host)
        print(json.dumps(preview, indent=2))
        return
    if not sys.platform.startswith("linux"):
        parser.error("--run requires Linux and dedicated Ascend devices")
    args.model = args.model.resolve()
    args.sglang_root = args.sglang_root.resolve()

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        run(args)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
