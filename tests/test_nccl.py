import importlib.util
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import firing_pin_nccl as fn

SCRIPT = Path(__file__).resolve().parent.parent / "firing_pin_nccl.py"
HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="needs torch")


# --- environment ---------------------------------------------------------------

def test_env_from_torchrun():
    env = fn.resolve_env({"RANK": "5", "WORLD_SIZE": "8", "LOCAL_RANK": "1",
                          "MASTER_ADDR": "n0", "MASTER_PORT": "29500"})
    assert (env.rank, env.world_size, env.local_rank, env.launcher) == (5, 8, 1, "torchrun")


def test_env_from_srun():
    env = fn.resolve_env({"SLURM_PROCID": "3", "SLURM_NTASKS": "8", "SLURM_LOCALID": "3",
                          "MASTER_ADDR": "n0", "MASTER_PORT": "29500"})
    assert (env.rank, env.world_size, env.local_rank, env.launcher) == (3, 8, 3, "slurm")


@pytest.mark.parametrize("environ, msg", [
    ({}, "Launch this with torchrun or srun"),
    ({"SLURM_PROCID": "0", "SLURM_NTASKS": "2"}, "MASTER_ADDR"),
    ({"RANK": "4", "WORLD_SIZE": "4", "LOCAL_RANK": "0"}, "outside WORLD_SIZE"),
    ({"RANK": "0", "WORLD_SIZE": "4"}, "LOCAL_RANK"),
])
def test_env_errors(environ, msg):
    with pytest.raises(fn.EnvError, match=msg):
        fn.resolve_env(environ)


# --- analysis ------------------------------------------------------------------

def test_bus_bandwidth_matches_nccl_tests():
    # 1 GB in 0.1 s across 8 ranks: algbw 10 GB/s, busbw 10 * 2*7/8 = 17.5
    alg, bus = fn.bus_bandwidth(10**9, 0.1, 8)
    assert alg == pytest.approx(10.0)
    assert bus == pytest.approx(17.5)


def infos(layout, gpus=None):
    """layout: {host: n_ranks} -> RankInfo list with sequential ranks."""
    out, rank = [], 0
    for host, n in layout.items():
        for local in range(n):
            out.append(fn.RankInfo(rank, local, host, f"cuda:{local}", gpu_uuid=f"{host}-{local}"))
            rank += 1
    return out


def test_topology_ok():
    report = fn.Report()
    fn.check_topology(infos({"n0": 4, "n1": 4}), 8, report)
    assert report.ok and report.hosts == {"n0": [0, 1, 2, 3], "n1": [4, 5, 6, 7]}


def test_topology_uneven_nodes_and_world_size():
    report = fn.Report()
    fn.check_topology(infos({"n0": 4, "n1": 2}), 8, report)
    assert not report.ok
    assert any("Expected 8 ranks but 6" in p for p in report.problems)
    assert any("different numbers of ranks" in p for p in report.problems)


def test_topology_shared_gpu():
    ranks = infos({"n0": 2})
    ranks[1].gpu_uuid = ranks[0].gpu_uuid
    report = fn.Report()
    fn.check_topology(ranks, None, report)
    assert any("shared by more than one rank" in p for p in report.problems)


def test_watchdog_fires_with_stage():
    fired = threading.Event()
    seen = []
    dog = fn.Watchdog(0.05, "rank 0", on_timeout=lambda stage: (seen.append(stage), fired.set()))
    dog.enter("init")
    assert fired.wait(2)
    assert seen == ["init"]


def test_watchdog_cancel():
    seen = []
    dog = fn.Watchdog(0.05, "rank 0", on_timeout=seen.append)
    dog.enter("init")
    dog.cancel()
    threading.Event().wait(0.15)
    assert seen == []


# --- real multi-process runs on CPU (gloo) -------------------------------------

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(world, *args, ranks=None, timeout=60):
    """Start `ranks` of a `world`-rank job as separate processes, torchrun-style."""
    port = free_port()
    procs = []
    for rank in (range(world) if ranks is None else ranks):
        env = dict(os.environ, RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                   MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
        procs.append(subprocess.Popen(
            [sys.executable, str(SCRIPT), "--backend", "gloo", *args],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
    return [(p.wait(timeout), *p.communicate()) for p in procs]


@needs_torch
def test_gloo_four_ranks_pass():
    results = launch(4, "--size-mb", "1", "--json")
    assert [code for code, _, _ in results] == [0, 0, 0, 0], results
    report = json.loads(results[0][1])
    assert report["ok"] and report["world_size"] == 4
    assert report["timings"]["busbw_gbps"] > 0


@needs_torch
def test_gloo_expect_world_size_mismatch_fails():
    results = launch(2, "--size-mb", "0", "--expect-world-size", "4")
    assert [code for code, _, _ in results] == [1, 1]
    assert "Expected 4 ranks but 2 joined" in results[0][1]


@needs_torch
def test_missing_rank_times_out_in_init():
    # Rank 1 of 2 never starts: the classic "only one node launched" hang.
    (code, _, err), = launch(2, "--timeout", "3", ranks=[0])
    assert code == fn.EXIT_TIMEOUT
    assert "in init" in err and "srun" in err


@needs_torch
def test_under_torchrun():
    port = free_port()
    proc = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=2",
         "--rdzv_backend=c10d", f"--rdzv_endpoint=127.0.0.1:{port}",
         str(SCRIPT), "--backend", "gloo", "--size-mb", "1"],
        capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "All ranks agree" in proc.stdout


def test_terminal_report_before_any_rank_joined():
    report = fn.Report(world_size=2, backend="nccl")
    report.fail("rank 0: LOCAL_RANK=0 but this node has 0 visible GPU(s).")
    out = fn.format_terminal(report)
    assert "0 node(s)" not in out and "Don't launch yet" in out
