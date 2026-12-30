"""Compare SGLang reference, static PD and in-process PD role switches on Ascend."""

import argparse
import hashlib
import ipaddress
import json
import math
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

if __package__:
    from . import probe_pd
else:
    import probe_pd


LOOPBACK = "127.0.0.1"
DEVICES = "0,1,2,3,4,5,6,7"
ROLES = ("reference", "prefill", "decode")
REUSE_ENV = "SGLANG_PD_MOONCAKE_REUSE"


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


def slots(args):
    if args.reference_only:
        return ROLES[:1]
    return (*ROLES, "flex") if args.switch_mode == "rebalance" else ROLES


def bootstrap(args, index):
    # A switchable decoder also owns a local bootstrap server from startup.
    return args.bootstrap_port + (index - 1 if args.switch_mode else 0)


def plan(args, directory, *, fast_lane_layout=None):
    services = {}
    tp = 2 if args.switch_mode == "rebalance" or fast_lane_layout else 4
    if fast_lane_layout is None:
        layout = [(slot, "decode" if slot == "flex" else slot, max(0, i - 1)) for i, slot in enumerate(slots(args))]
    elif fast_lane_layout == "dual":
        layout = [("regular", "reference", 0), ("fast", "reference", 1)]
    elif fast_lane_layout == "pd-fast":
        layout = [
            ("prefill", "prefill", 0),
            ("decode", "decode", 1),
            ("decode2", "decode", 2),
            ("fast", "reference", 3),
        ]
    else:
        raise ValueError(f"Unsupported service layout {fast_lane_layout!r}")
    for offset, (slot, role, device_group) in enumerate(layout):
        name = f"{directory.name}-{slot}"
        port = args.base_port + offset
        env = {
            "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3" if fast_lane_layout == "dual" else DEVICES,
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
            str(tp),
            "--base-gpu-id",
            str(device_group * tp),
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
        fraction = getattr(args, "mem_fraction_static", None)
        if fraction is not None:
            cmd.extend(("--mem-fraction-static", str(fraction)))
        if fast_lane_layout == "dual" and not getattr(args, "native_batching", False):
            # Packed prompt lengths can change the residual stream. Admit one
            # prompt at a time, while keeping concurrent decode on both TP2s.
            cmd.extend(("--prefill-max-requests", "1", "--disable-overlap-schedule"))
            env["SGLANG_NPU_QSA_BATCH_INVARIANT"] = "1"
        state_dir = getattr(args, "state_dir", None)
        if state_dir is not None:
            if fast_lane_layout != "dual" or getattr(args, "native_batching", False):
                raise ValueError("State handoff requires the isolated dual layout")
            env.update(SGLANG_QWEN4_HANDOFF_DIR=str(state_dir), SGLANG_QWEN4_HANDOFF_SLOT=slot)
        if role != "reference" or state_dir is not None:
            env.update(
                SGLANG_HOST_IP=args.rpc_host,
                SGLANG_MOONCAKE_TRANSFER_ENGINE="te",
                SGLANG_MOONCAKE_SEND_AUX_TCP="0",
                ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE="true",
                MC_USE_TENT="1",
                MC_TENT_CONF=str(directory / "tent.json"),
                MF_PROTOCOL=getattr(args, "mf_protocol", "device_urma"),
                MF_TRANSFER_TIMEOUT="10000",
                # Use the rank's physical ID in the full 0..7 namespace.
                ASCEND_NPU_PHY_ID="-1",
            )
        if role != "reference":
            cmd.extend(
                [
                    "--disaggregation-mode",
                    role,
                    "--disaggregation-transfer-backend",
                    "mooncake",
                    "--disaggregation-bootstrap-port",
                    str(bootstrap(args, offset)),
                ]
            )
            if args.switch_mode:
                cmd.append("--enable-pd-role-switch")
            if slot == "flex" and getattr(args, "profile_switch", False) and os.getenv(REUSE_ENV) == "1":
                env[REUSE_ENV] = "1"
        services[slot] = {
            "cmd": cmd,
            "env": env,
            "name": name,
            "url": f"http://{LOOPBACK}:{port}",
            "role": "null" if role == "reference" else role,
            "bootstrap": None if role == "reference" else bootstrap(args, offset),
        }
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
    ports = set(range(args.base_port, args.base_port + len(slots(args))))
    if not args.reference_only:
        ports.update(bootstrap(args, i) for i in range(1, len(slots(args))))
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
            expected = service["role"]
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
            # A controller-level opt-in must not reach the reference or the two fixed roles.
            if REUSE_ENV not in service["env"]:
                env.pop(REUSE_ENV, None)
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


def switch_request(service, target, prepare, timeout):
    body = json.dumps({"new_role": target, "prepare_only": prepare}).encode()
    req = urllib.request.Request(
        service["url"] + "/pd_role_switch",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {service['env']['SGLANG_ADMIN_API_KEY']}",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as response:
            result = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{service['name']} rejected switch: {exc.read(1024)!r}") from exc
    if (
        result.get("success") is not True
        or result.get("old_role") != service["role"]
        or result.get("new_role") != target
    ):
        raise RuntimeError(f"Unexpected PD role switch response: {result}")
    return result


def wait_switch_ready(children, services, timeout):
    """Validate each drained replica after commit, including both unchanged roles."""
    deadline = time.monotonic() + timeout

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError(f"PD readiness timed out after {timeout}s")
        return seconds

    def probe(slot):
        service = services[slot]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        # Never retry an ambiguous generation. The server waits for this
        # particular probe, even if a different scheduler message arrives.
        url = service["url"]
        with opener.open(url + "/health_generate?wait_for_probe=true", timeout=remaining()) as response:
            if response.status != 200:
                raise RuntimeError(f"Failed PD health probe for {slot}")
        with opener.open(url + "/model_info", timeout=remaining()) as response:
            if response.status != 200:
                raise RuntimeError(f"Failed PD model info for {slot}")
            info = json.load(response)
        if info.get("served_model_name") != service["name"] or info.get("disaggregation_mode") != service["role"]:
            raise RuntimeError(f"Unexpected service on {url} for {slot}")

    check_alive(children)
    with ThreadPoolExecutor(max_workers=len(children)) as pool:
        list(pool.map(probe, children))
    check_alive(children)
    remaining()


def switch_roles(children, services, changes, directory, epoch, timeout, *, timings=None):
    # Only called between completed paired probes. Preflight all participants
    # before the first mutation. On any failure the supervisor closes this run.
    started = time.perf_counter_ns()
    boundaries = []
    for prepare in (True, False):
        for slot, target in changes.items():
            check_alive(children)
            reply = switch_request(services[slot], target, prepare, timeout)
            event = {"epoch": epoch, "slot": slot, "pid": children[slot].pid, "prepare": prepare, **reply}
            with (directory / "switches.jsonl").open("a", encoding="utf-8") as log:
                print(json.dumps(event), file=log)
            if not prepare:
                services[slot]["role"] = target
        boundaries.append(time.perf_counter_ns())
    wait_switch_ready(children, services, timeout)
    ended = time.perf_counter_ns()
    if timings is not None:
        # Only rebalance profiles a single flex process. Paired probes have
        # completed before the timer starts, so no active-request drain here.
        timings.append(dict(
            epoch=epoch, old_role=reply["old_role"], new_role=reply["new_role"],
            start_ns=started, prepare_end_ns=boundaries[0], commit_end_ns=boundaries[1], end_ns=ended,
        ))
    return (ended - started) / 1e9


def verify_topology(args, children, services, directory, ids, text, references, epoch, elapsed):
    pools = {role: [s for s in children if services[s]["role"] == role] for role in ("prefill", "decode")}
    if not all(pools.values()):
        raise RuntimeError(f"Incomplete PD topology: {pools}")
    print(json.dumps({"epoch": epoch, "slots": pools, "switch_seconds": elapsed}), flush=True)
    for p in pools["prefill"]:
        for d in pools["decode"]:
            for tokens, reference in references.items():
                check_alive(children)
                request = argparse.Namespace(
                    prefill=services[p]["url"],
                    decode=services[d]["url"],
                    bootstrap_host=LOOPBACK,
                    bootstrap_port=services[p]["bootstrap"],
                    timeout=args.timeout,
                    tokens=tokens,
                )
                result = probe_pd.probe(request, ids, text, reference_output=reference)
                result.update(epoch=epoch, prefill=p, decode=d, p_pid=children[p].pid, d_pid=children[d].pid)
                tag = f"{epoch}-{p}-{d}-" if args.switch_mode else ""
                path = directory / f"result-{tag}{tokens}.json"
                path.write_text(json.dumps(result, indent=2), encoding="utf-8")
                print(json.dumps(result), flush=True)
                if not result["routes_equal"]:
                    raise ValueError("PD expert routes differ from the reference")
                if args.max_logprob_diff is not None and result["max_logprob_diff"] > args.max_logprob_diff:
                    raise ValueError("PD logprob difference exceeds --max-logprob-diff")


def reference_path(args, ids, service):
    """Key a private retry cache by the exact prompt, launch options, pins and checkpoint metadata."""
    directory = os.environ.get("UA_PD_REFERENCE_DIR")
    if not directory or not args.switch_mode:
        return None
    model = args.model
    index = model / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    files = []
    for name in sorted(shards):
        stat = (model / name).stat()
        files.append((name, stat.st_size, stat.st_mtime_ns, stat.st_ino))
    cmd = list(service["cmd"])
    cmd[cmd.index("--served-model-name") + 1] = "<attempt>"
    key = hashlib.sha256(json.dumps([cmd, ids, args.tokens, files]).encode())
    for path in (model / "config.json", index, Path(__file__).with_name("sources.lock.json"), Path(__file__)):
        key.update(path.read_bytes())
    return Path(directory) / (key.hexdigest() + ".json")


def reference_outputs(args, ids, text, services, directory):
    service = services["reference"]
    cache = reference_path(args, ids, service)
    row_bytes = 4 * text["num_hidden_layers"] * text["num_experts_per_tok"]

    def validate(output, tokens):
        probe_pd.sampled(output, tokens, "reference")
        probe_pd.routes(output, len(ids) + tokens - 1, row_bytes, "reference")

    if cache is not None and cache.is_file():
        cached = json.loads(cache.read_text(encoding="utf-8"))
        for tokens in args.tokens:
            validate(cached[str(tokens)], tokens)
        print(f"Reusing verified reference from this watcher: {cache.name}", flush=True)
        return {tokens: cached[str(tokens)] for tokens in args.tokens}

    references = {}
    with running(services, ("reference",), directory, args.startup_timeout) as children:
        for tokens in args.tokens:
            check_alive(children)
            output = probe_pd.generate(service["url"], probe_pd.payload_for(ids, tokens), args.timeout)
            validate(output, tokens)
            references[tokens] = output
            print(f"reference verified, generated_tokens={tokens}", flush=True)
        if cache is not None:
            partial = cache.with_suffix(".partial")
            partial.write_text(json.dumps(references), encoding="utf-8")
            partial.replace(cache)
    return references


def run(args):
    ids, text = inputs(args)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="qwen4-pd-", dir=args.log_dir)).resolve()
    print(f"Run directory: {directory}", flush=True)
    services = plan(args, directory)
    (directory / "services.json").write_text(json.dumps(services, indent=2), encoding="utf-8")
    references = reference_outputs(args, ids, text, services, directory)
    if args.reference_only:
        return
    (directory / "tent.json").write_text(json.dumps(tent_config(args.rpc_host), indent=2), encoding="utf-8")
    if args.switch_mode:
        # Generate per-worker credentials only after saving the public plan.
        # SGLang reads this environment variable without a secret in argv.
        for slot in slots(args)[1:]:
            services[slot]["env"]["SGLANG_ADMIN_API_KEY"] = secrets.token_urlsafe(32)
    timings = None
    if getattr(args, "profile_switch", False):
        timings = []
        profiles = directory / "switch-profiles"
        profiles.mkdir(mode=0o700)
        services["flex"]["env"]["SGLANG_PD_SWITCH_PROFILE_DIR"] = str(profiles)
    with running(services, slots(args)[1:], directory, args.startup_timeout) as children:
        verify_topology(args, children, services, directory, ids, text, references, 0, 0)
        if args.switch_mode:
            moving = ("flex",) if args.switch_mode == "rebalance" else ("prefill", "decode")
            opposite = {"prefill": "decode", "decode": "prefill"}
            for epoch in range(1, 2 * args.switch_cycles + 1):
                changes = {slot: opposite[services[slot]["role"]] for slot in moving}
                elapsed = switch_roles(children, services, changes, directory, epoch, args.timeout, timings=timings)
                if timings is not None:
                    # Keep the controller windows if the next paired request times out.
                    # Only publish the full report after all probes have passed.
                    (directory / "switch-epochs.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
                verify_topology(args, children, services, directory, ids, text, references, epoch, elapsed)
    if timings is not None:
        if __package__:
            from .pd_profile import summarize
        else:
            from pd_profile import summarize
        reuse = services["flex"]["env"].get(REUSE_ENV) == "1"
        report = summarize(profiles, timings, tp=2, expect_reuse=reuse)
        (directory / "switch-profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if reuse:
            print(json.dumps({"reuse": report["reuse"]}), flush=True)
            if report["reuse"]["issues"]:
                raise ValueError("Mooncake reuse verification failed: " + "; ".join(report["reuse"]["issues"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview the two phases without reading inputs (default)")
    mode.add_argument("--run", action="store_true", help="use the reserved eight NPUs and a trusted checkpoint")
    parser.add_argument("--reference-only", action="store_true", help="stop after the non-PD TP4 check")
    parser.add_argument(
        "--switch-mode", choices=("swap", "rebalance"), help="swap two TP4 roles or rebalance three TP2 instances"
    )
    parser.add_argument("--switch-cycles", type=int, default=1, help="number of round trips")
    parser.add_argument("--profile-switch", action="store_true", help="Collect function timings for the flex TP2 ranks")
    parser.add_argument("--sglang-root", type=Path, default=Path(__file__).resolve().parents[3] / "sglang")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input-ids", type=Path, required=True, help="JSON array of text token IDs")
    parser.add_argument("--rpc-host", help="local IPv4 address reachable by all MemFabric ranks")
    parser.add_argument("--mf-protocol", choices=("device_urma", "device_sdma"), default="device_urma")
    parser.add_argument("--log-dir", type=Path, default=Path("pd-logs"))
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 16])
    parser.add_argument("--context-length", default=8192, type=int)
    parser.add_argument("--mem-fraction-static", type=float, help="same static memory fraction for all roles")
    parser.add_argument("--base-port", default=30000, type=int, help="first consecutive HTTP port")
    parser.add_argument("--bootstrap-port", default=8998, type=int)
    parser.add_argument("--startup-timeout", default=1800, type=int)
    parser.add_argument("--timeout", default=300, type=int, help="timeout per /generate request")
    parser.add_argument("--max-logprob-diff", type=float, help="fail if exceeded, otherwise report only")
    args = parser.parse_args(argv)
    if args.profile_switch and (args.switch_mode != "rebalance" or args.reference_only):
        parser.error("--profile-switch requires --switch-mode rebalance")
    if os.getenv(REUSE_ENV) == "1" and not args.profile_switch:
        parser.error(f"{REUSE_ENV}=1 requires --profile-switch")
    if args.mem_fraction_static is not None and not 0 < args.mem_fraction_static < 1:
        parser.error("--mem-fraction-static must be between 0 and 1")
    if min(*args.tokens, args.context_length, args.timeout, args.startup_timeout) < 1:
        parser.error("Token counts, context length and timeouts must be positive")
    if args.switch_cycles < 1 or (args.switch_cycles != 1 and not args.switch_mode):
        parser.error("Positive --switch-cycles requires --switch-mode")
    if args.reference_only and args.switch_mode:
        parser.error("--reference-only and --switch-mode are mutually exclusive")
    last_http = args.base_port + len(slots(args)) - 1
    last_bootstrap = bootstrap(args, len(slots(args)) - 1)
    if args.base_port < 1 or last_http > 65535 or args.bootstrap_port < 1 or last_bootstrap > 65535:
        parser.error("Invalid port")
    if args.max_logprob_diff is not None and not (0 <= args.max_logprob_diff < math.inf):
        parser.error("Invalid logprob tolerance")
    if not args.reference_only:
        if args.bootstrap_port <= last_http and last_bootstrap >= args.base_port:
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
