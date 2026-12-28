"""Isolate rank-local NPU weight IPC from the subsequent TP collective."""

import argparse
import os
import socket
from datetime import timedelta
from multiprocessing import get_context
from time import monotonic


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def worker(rank, channel, ports, args):
    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401

    from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions, register_sgl_tp_rank
    from sglang.srt.utils.serialization import MultiprocessingSerializer

    source = rank < 4
    device = rank % 4
    index = 0 if source else 1 + device // 2
    world = 4 if source else 2
    local = device % world
    torch.npu.set_device(device)
    register_sgl_tp_rank(device)
    monkey_patch_torch_reductions()
    label = f"group={index} rank={local} device={device}"
    print(label, "init", os.environ.get("HCCL_OP_EXPANSION_MODE", "default"), flush=True)
    dist.init_process_group(
        "hccl",
        init_method=f"tcp://127.0.0.1:{ports[index]}",
        rank=local,
        world_size=world,
        timeout=timedelta(seconds=120),
    )

    def collective(phase):
        for size in (1, 262144, 4194304):
            print(label, phase, "all_reduce", size, flush=True)
            x = torch.full((size,), local + 1, dtype=torch.bfloat16, device=f"npu:{device}")
            dist.all_reduce(x)
            torch.npu.synchronize()
            if not bool((x == world * (world + 1) // 2).all().item()):
                raise RuntimeError(f"Bad reduction at {label} {phase} {size}")
        print(label, phase, "passed", flush=True)

    if source or args.prewarm:
        collective("initial")
    for step in range(args.buckets):
        expected = device + step + 1
        if source:
            value = torch.full((1 << 24,), expected, dtype=torch.bfloat16, device=f"npu:{device}")
            torch.npu.synchronize()
            channel.send_bytes(MultiprocessingSerializer.serialize(value))
            if not channel.poll(180) or channel.recv() != step:
                raise RuntimeError("No IPC acknowledgement")
            del value
        else:
            if not channel.poll(180):
                raise TimeoutError("No IPC bucket")
            value = MultiprocessingSerializer.deserialize(channel.recv_bytes())
            if value.device.index != device or torch.npu.current_device() != device:
                raise RuntimeError(f"IPC bucket opened on a different device at {label}")
            copy = value.clone()
            torch.npu.synchronize()
            del value
            channel.send(step)
            if not bool((copy == expected).all().item()):
                raise RuntimeError(f"Incorrect IPC contents at {label} bucket {step}")
            del copy
    print(label, "ipc passed", args.buckets, flush=True)
    if not source:
        collective("after_ipc")
        channel.send("done")
    elif not channel.poll(180) or channel.recv() != "done":
        raise TimeoutError("Receiver did not complete its TP collective")
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prewarm", action="store_true")
    parser.add_argument("--buckets", type=int, default=16)
    args = parser.parse_args()
    if os.getenv("ASCEND_RT_VISIBLE_DEVICES") != "0,1,2,3" or args.buckets not in range(1, 128):
        parser.error("Expected four private visible NPUs in order and 1..127 buckets")
    # Multiple process groups on the same card must not bind the same HCCL port.
    os.environ.setdefault("HCCL_HOST_SOCKET_PORT_RANGE", "auto")
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    ctx = get_context("spawn")
    ports = set()
    while len(ports) < 3:
        ports.add(port())
    channels = list(zip(*(ctx.Pipe() for _ in range(4)), strict=True))
    children = []
    deadline = monotonic() + 420
    try:
        for rank in range(8):
            child = ctx.Process(target=worker, args=(rank, channels[rank // 4][rank % 4], sorted(ports), args))
            child.start()
            children.append(child)
        for pair in channels:
            for end in pair:
                end.close()
        while any(p.is_alive() for p in children):
            if monotonic() > deadline or any(p.exitcode not in (None, 0) for p in children):
                raise RuntimeError(f"IPC probe failed or timed out, exit codes {[p.exitcode for p in children]}")
            for p in children:
                p.join(0.25)
        if any(p.exitcode != 0 for p in children):
            raise RuntimeError("One or more probe ranks failed")
    finally:
        for p in children:
            if p.is_alive():
                p.terminate()
            p.join(5)
    print("All producer and consumer groups passed", flush=True)


if __name__ == "__main__":
    main()
