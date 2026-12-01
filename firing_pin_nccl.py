#!/usr/bin/env python3
"""
Firing Pin — Collective Smoke Test
Runs one small all-reduce across every rank of the job before training starts,
so a broken interconnect fails in seconds with a reason instead of hanging the
real job until its NCCL timeout.

Launch it exactly the way you launch training:

    srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=gpu \\
        --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 firing_pin_nccl.py

    # or one SLURM task per GPU (needs MASTER_ADDR / MASTER_PORT exported)
    srun python3 firing_pin_nccl.py

Exits 0 when every rank agrees, 1 when a check fails, 2 when a rank times out.
"""

import argparse
import json
import os
import socket
import sys
import textwrap
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Optional


EXIT_OK, EXIT_FAIL, EXIT_TIMEOUT = 0, 1, 2


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class DistEnv:
    rank:        int
    world_size:  int
    local_rank:  int
    master_addr: Optional[str]
    master_port: Optional[str]
    launcher:    str            # "torchrun" | "slurm"


@dataclass
class RankInfo:
    rank:       int
    local_rank: int
    host:       str
    device:     str             # "cuda:0" / "cpu"
    gpu_name:   str = ""
    gpu_uuid:   str = ""


@dataclass
class Report:
    ok:         bool = True
    world_size: int = 0
    backend:    str = ""
    hosts:      dict = field(default_factory=dict)   # host -> ranks
    problems:   list = field(default_factory=list)
    timings:    dict = field(default_factory=dict)

    def fail(self, message: str):
        self.ok = False
        self.problems.append(message)


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class EnvError(Exception):
    pass


def resolve_env(environ) -> DistEnv:
    """Read rank / world size from torchrun's variables, else from SLURM's."""
    def num(name):
        try:
            return int(environ[name])
        except (KeyError, ValueError):
            return None

    if num("RANK") is not None and num("WORLD_SIZE") is not None:
        rank, world, local, launcher = num("RANK"), num("WORLD_SIZE"), num("LOCAL_RANK"), "torchrun"
        if local is None:
            raise EnvError("RANK and WORLD_SIZE are set but LOCAL_RANK isn't.")
    elif num("SLURM_PROCID") is not None and num("SLURM_NTASKS") is not None:
        rank, world, local, launcher = (num("SLURM_PROCID"), num("SLURM_NTASKS"),
                                        num("SLURM_LOCALID") or 0, "slurm")
    else:
        raise EnvError("No RANK/WORLD_SIZE (torchrun) or SLURM_PROCID/SLURM_NTASKS (srun) "
                       "found. Launch this with torchrun or srun, the same way as training.")

    if not 0 <= rank < world:
        raise EnvError(f"RANK={rank} is outside WORLD_SIZE={world}.")

    addr, port = environ.get("MASTER_ADDR"), environ.get("MASTER_PORT")
    if launcher == "slurm" and not (addr and port):
        raise EnvError("Running under srun without torchrun needs MASTER_ADDR and MASTER_PORT "
                       "exported in the batch script.")
    return DistEnv(rank, world, local, addr, port, launcher)


# ---------------------------------------------------------------------------
# Watchdog
# ---------------------------------------------------------------------------

STAGE_HINTS = {
    "init": (
        "Not every rank reached init_process_group. Check that every node started "
        "(multi-node SLURM jobs need srun), that MASTER_ADDR resolves from every node, "
        "and that MASTER_PORT isn't blocked."
    ),
    "all_reduce": (
        "Ranks connected but the all-reduce never finished: usually the network NCCL "
        "picked. Rerun with NCCL_DEBUG=INFO and check NCCL_SOCKET_IFNAME / NCCL_IB_HCA."
    ),
}


class Watchdog:
    """Hard deadline per stage. NCCL hangs instead of raising, so a timer that
    kills the process is the only way to turn a hang into a report."""

    def __init__(self, seconds: float, who: str, on_timeout=None):
        self.seconds, self.who = seconds, who
        self.stage = "start"
        self._timer: Optional[threading.Timer] = None
        self._on_timeout = on_timeout or self._default_timeout

    def enter(self, stage: str):
        self.cancel()
        self.stage = stage
        self._timer = threading.Timer(self.seconds, self._on_timeout, args=(stage,))
        self._timer.daemon = True
        self._timer.start()

    def cancel(self):
        if self._timer:
            self._timer.cancel()

    def _default_timeout(self, stage: str):
        hint = STAGE_HINTS.get(stage, "")
        print(f"[firing-pin] {self.who}: timed out after {self.seconds:.0f}s in {stage}. {hint}",
              file=sys.stderr, flush=True)
        os._exit(EXIT_TIMEOUT)


# ---------------------------------------------------------------------------
# Analysis (pure, unit-tested)
# ---------------------------------------------------------------------------

def bus_bandwidth(nbytes: int, seconds: float, world_size: int) -> tuple[float, float]:
    """(algorithm, bus) bandwidth in GB/s for an all-reduce, nccl-tests style.
    Bus bandwidth scales by 2(n-1)/n so it's comparable to link speed."""
    if seconds <= 0:
        return 0.0, 0.0
    alg = nbytes / seconds / 1e9
    return alg, alg * 2 * (world_size - 1) / world_size


def check_topology(infos: list[RankInfo], expect_world_size: Optional[int],
                   report: Report):
    """Compare what every rank reported about itself."""
    by_host: dict[str, list[RankInfo]] = defaultdict(list)
    for info in sorted(infos, key=lambda i: i.rank):
        by_host[info.host].append(info)
    report.hosts = {h: [i.rank for i in ranks] for h, ranks in by_host.items()}

    if expect_world_size is not None and len(infos) != expect_world_size:
        report.fail(f"Expected {expect_world_size} ranks but {len(infos)} joined.")

    sizes = Counter(len(r) for r in by_host.values())
    if len(sizes) > 1:
        detail = ", ".join(f"{h}: {len(r)}" for h, r in by_host.items())
        report.fail(f"Nodes run different numbers of ranks ({detail}).")

    for host, ranks in by_host.items():
        locals_ = sorted(i.local_rank for i in ranks)
        if locals_ != list(range(len(ranks))):
            report.fail(f"{host}: local ranks are {locals_}, expected 0..{len(ranks) - 1}.")
        gpus = [i.gpu_uuid or i.device for i in ranks if i.device != "cpu"]
        dupes = [g for g, n in Counter(gpus).items() if n > 1]
        if dupes:
            report.fail(f"{host}: {len(dupes)} GPU(s) shared by more than one rank. "
                        "NCCL refuses to run two ranks on one GPU.")


# ---------------------------------------------------------------------------
# The test itself
# ---------------------------------------------------------------------------

def describe_self(env: DistEnv, device) -> RankInfo:
    import torch
    info = RankInfo(env.rank, env.local_rank, socket.gethostname(), str(device))
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.gpu_name = props.name
        info.gpu_uuid = str(getattr(props, "uuid", ""))
    return info


def run(args, env: DistEnv, watchdog: Watchdog) -> Report:
    import torch
    import torch.distributed as dist

    report = Report(world_size=env.world_size, backend=args.backend)

    if args.backend == "nccl":
        n = torch.cuda.device_count()
        if env.local_rank >= n:
            report.fail(f"rank {env.rank}: LOCAL_RANK={env.local_rank} but this node has "
                        f"{n} visible GPU(s).")
            return report
        torch.cuda.set_device(env.local_rank)
        device = torch.device("cuda", env.local_rank)
    else:
        device = torch.device("cpu")

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def barrier():
        if device.type == "cuda":
            dist.barrier(device_ids=[env.local_rank])
        else:
            dist.barrier()

    watchdog.enter("init")
    t0 = time.perf_counter()
    dist.init_process_group(
        backend=args.backend,
        init_method="env://" if env.launcher == "torchrun" else
                    f"tcp://{env.master_addr}:{env.master_port}",
        rank=env.rank,
        world_size=env.world_size,
        timeout=timedelta(seconds=args.timeout),
    )
    report.timings["init_s"] = round(time.perf_counter() - t0, 3)

    try:
        # 1. Correctness: sum of (rank + 1) over all ranks.
        watchdog.enter("all_reduce")
        t0 = time.perf_counter()
        x = torch.full((1024,), float(env.rank + 1), device=device)
        dist.all_reduce(x)
        sync()
        report.timings["first_all_reduce_s"] = round(time.perf_counter() - t0, 3)
        expected = env.world_size * (env.world_size + 1) / 2
        if not torch.all(x == expected):
            report.fail(f"rank {env.rank}: all-reduce returned {x[0].item()}, "
                        f"expected {expected}.")

        # 2. Who is where.
        infos: list = [None] * env.world_size
        dist.all_gather_object(infos, describe_self(env, device))

        # 3. Bandwidth, timed on the slowest rank.
        if args.size_mb > 0:
            buf = torch.ones(int(args.size_mb * 2**20) // 4, dtype=torch.float32, device=device)
            dist.all_reduce(buf)            # warm-up: builds NCCL channels
            sync()
            barrier()
            t0 = time.perf_counter()
            for _ in range(args.iters):
                dist.all_reduce(buf)
            sync()
            elapsed = torch.tensor([(time.perf_counter() - t0) / args.iters],
                                   dtype=torch.float64, device=device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            alg, bus = bus_bandwidth(buf.numel() * 4, elapsed.item(), env.world_size)
            report.timings.update(size_mb=args.size_mb, avg_ms=round(elapsed.item() * 1e3, 3),
                                  algbw_gbps=round(alg, 2), busbw_gbps=round(bus, 2))

        watchdog.enter("teardown")
        # Collect each rank's own failures on rank 0.
        problems: list = [None] * env.world_size
        dist.all_gather_object(problems, report.problems)
        report.problems = [p for rank_problems in problems for p in rank_problems]
        report.ok = not report.problems
        # Every rank has the same gathered data, so every rank reaches the
        # same verdict and exits with the same code.
        check_topology([i for i in infos if i], args.expect_world_size, report)
        barrier()
    finally:
        watchdog.cancel()
        dist.destroy_process_group()
    return report


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def format_terminal(report: Report) -> str:
    lines = ["", "🔫 Firing Pin — collective smoke test", "─" * 60]
    where = f" on {len(report.hosts)} node(s)" if report.hosts else ""
    lines.append(f"  {report.world_size} rank(s){where}, backend {report.backend}")
    for host, ranks in report.hosts.items():
        lines.append(f"    {host}: ranks {ranks[0]}-{ranks[-1]}" if len(ranks) > 1
                     else f"    {host}: rank {ranks[0]}")
    t = report.timings
    if "init_s" in t:
        lines.append(f"  init {t['init_s']}s, first all-reduce {t.get('first_all_reduce_s')}s")
    if "busbw_gbps" in t:
        lines.append(f"  {t['size_mb']} MB all-reduce: {t['avg_ms']} ms, "
                     f"bus bandwidth {t['busbw_gbps']} GB/s")
    for p in report.problems:
        lines.append(f"  ✗ {p}")
    lines.append("─" * 60)
    lines.append("✓ All ranks agree. Clear to launch." if report.ok else
                 f"✗ {len(report.problems)} problem(s). Don't launch yet.")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Firing Pin — all-reduce smoke test across every rank of a job",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=gpu \\
                  --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 firing_pin_nccl.py
              torchrun --nproc_per_node=2 firing_pin_nccl.py --backend gloo   # CPU dry run
        """),
    )
    parser.add_argument("--backend", default="nccl", choices=["nccl", "gloo"],
                        help="nccl for GPUs (default); gloo runs on CPU for a dry run")
    parser.add_argument("--timeout", type=float, default=120,
                        help="seconds each stage may take before the rank gives up (default 120)")
    parser.add_argument("--size-mb", type=float, default=64,
                        help="all-reduce size for the bandwidth number; 0 skips it (default 64)")
    parser.add_argument("--iters", type=int, default=5, help="timed iterations (default 5)")
    parser.add_argument("--expect-world-size", type=int, metavar="N",
                        help="fail unless exactly N ranks join")
    parser.add_argument("--json", action="store_true", help="Output as JSON (rank 0)")
    args = parser.parse_args(argv)

    try:
        env = resolve_env(os.environ)
    except EnvError as e:
        print(f"[firing-pin] {e}", file=sys.stderr)
        return EXIT_FAIL

    # Make NCCL collective timeouts raise instead of hanging forever.
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    who = f"rank {env.rank} on {socket.gethostname()}"
    report = run(args, env, Watchdog(args.timeout, who))

    if env.rank == 0:
        print(json.dumps(asdict(report), indent=2) if args.json else format_terminal(report))
    elif report.problems and not report.hosts:
        # Failed before rank 0 could collect it (e.g. bad LOCAL_RANK).
        print(f"[firing-pin] {who}: " + "; ".join(report.problems), file=sys.stderr)
    return EXIT_OK if report.ok else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
