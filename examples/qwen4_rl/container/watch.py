"""Wait for eight idle A5 devices and yield only the job started by this invocation."""

import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

CARDS = set(range(8))


def processes(report):
    """Parse the 950DT host process table. Empty and partial reports are unsafe."""
    health = re.findall(r"\|\s*(\d+)\s*\|\s*Ascend950DT\s*\|\s*OK\s*\|", report)
    if len(health) != len(CARDS) or set(map(int, health)) != CARDS:
        raise ValueError("Expected healthy Ascend950DT devices 0..7")
    parts = re.split(r"\|\s*NPU ID\s*\|\s*Process id\s*\|[^\n]*", report, flags=re.IGNORECASE)
    if len(parts) != 2:
        raise ValueError("Missing process table")
    empty, busy, pids = set(), set(), set()
    for line in parts[1].splitlines():
        line = line.strip()
        if not line or line.startswith("+"):
            continue
        if match := re.fullmatch(r"\|\s*No running processes found in NPU\s+(\d+)\s*\|", line):
            empty.add(int(match[1]))
        elif match := re.match(r"^\|\s*(\d+)\s*\|\s*([1-9]\d*)\s*\|", line):
            busy.add(int(match[1]))
            pids.add(int(match[2]))
        else:
            raise ValueError("Unknown NPU process row")
    if empty & busy or empty | busy != CARDS:
        raise ValueError("Inconsistent NPU process table")
    return pids


class IdleWindow:
    def __init__(self, required=3):
        self.required = required
        self.count = 0

    def observe(self, pids):
        self.count = self.count + 1 if pids == set() else 0
        return self.count >= self.required


def foreign_pids(active, ours):
    return active - ours


def query(*args):
    return subprocess.check_output(args, text=True, timeout=15, stderr=subprocess.PIPE).strip()


def sample():
    try:
        return processes(query("npu-smi", "info"))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        note(f"NPU state unknown: {exc}")
        return None


def note(message):
    print(datetime.now().isoformat(timespec="seconds"), message, flush=True)


def wait_idle(deadline, interval=10):
    window = IdleWindow()
    previous = None
    while time.time() < deadline:
        pids = sample()
        count = -1 if pids is None else len(pids)
        if count != previous:
            note(f"NPU processes={count}")
            previous = count
        if window.observe(pids):
            return
        time.sleep(interval)
    raise TimeoutError("Allocation window ended")


def owned_container(cidfile, name):
    """Read Docker's private cidfile and verify both immutable ID and unique name."""
    if not cidfile.is_file():
        return None
    cid = cidfile.read_text().strip()
    if not re.fullmatch("[a-f0-9]{64}", cid):
        return None
    identity = query("docker", "inspect", "--format", "{{.Id}} {{.Name}}", cid)
    if identity != f"{cid} /{name}":
        raise RuntimeError("Refusing to manage a container with a different identity")
    return cid


def run_guarded(cmd, log, deadline, interval=8):
    """Return (exit status, yielded). Never signal a host PID, a container name or a PID group."""
    name = cmd[cmd.index("--name") + 1]
    with tempfile.TemporaryDirectory(prefix="ua-npu-") as tmp:
        cidfile = Path(tmp) / "cid"
        args = [*cmd[:2], "--cidfile", str(cidfile), *cmd[2:]]
        if time.time() >= deadline or sample() != set():
            return 75, True
        job = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
        yielded = False
        cid = None
        try:
            while job.poll() is None:
                try:
                    cid = owned_container(cidfile, name)
                    if cid:
                        active = sample()
                        ours = {int(pid) for pid in query("docker", "top", cid, "-eo", "pid").split()[1:]}
                        other = foreign_pids(active, ours) if active is not None else None
                        if other is None or other or time.time() >= deadline:
                            note(f"Yielding own container {cid} due to external workload, telemetry loss or deadline")
                            yielded = True
                            break
                except subprocess.CalledProcessError:
                    # Docker --rm may remove a completed container before the client exits.
                    try:
                        job.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        raise
                    break
                try:
                    job.wait(timeout=interval if cid else 1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if job.poll() is None:
                verified = owned_container(cidfile, name)
                if verified:
                    subprocess.run(["docker", "stop", "-t", "15", verified], check=True, timeout=60)
            job.wait(timeout=60)
        return job.returncode, yielded
