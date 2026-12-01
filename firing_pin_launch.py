#!/usr/bin/env python3
"""
Firing Pin — Launch Config Validator
Reads a SLURM batch script and the torchrun / srun lines inside it, works out
the world size the job will actually get, and flags rank and GPU-count
mismatches before you submit.

Usage:
    ./firing_pin_launch.py job.sbatch
    ./firing_pin_launch.py job.sbatch --json
"""

import argparse
import ast
import operator
import re
import shlex
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from firing_pin import CheckResult, format_json, format_terminal


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

LAUNCHER_MODULES = {"torch.distributed.run", "torch.distributed.launch"}

# torchrun options that take no value. Everything else written as
# "--opt value" consumes the next token.
TORCHRUN_FLAGS = {"standalone", "no_python", "module", "m", "run_path"}


@dataclass
class Launcher:
    """One torchrun (or bare srun python) command found in the job."""
    kind:          str              # "torchrun" | "srun"
    line:          int
    srun:          bool             # wrapped in srun?
    srun_opts:     dict = field(default_factory=dict)
    opts:          dict = field(default_factory=dict)   # torchrun options, underscores
    deprecated:    bool = False     # torch.distributed.launch


@dataclass
class LaunchSpec:
    """Resources the scheduler will hand the job, plus how it's launched."""
    source:         str             # "slurm" | "k8s"
    nodes:          Optional[int] = None
    ntasks:         Optional[int] = None
    tasks_per_node: Optional[int] = None
    gpus_per_node:  Optional[int] = None
    env:            dict = field(default_factory=dict)    # exported / pod env vars
    env_lines:      dict = field(default_factory=dict)    # var -> line
    launchers:      list[Launcher] = field(default_factory=list)
    # Rendezvous info supplied by the platform itself (e.g. PyTorchJob
    # operator) rather than by the launch command.
    platform_rendezvous: bool = False


# ---------------------------------------------------------------------------
# Shell variable expansion
# ---------------------------------------------------------------------------

# Variables that differ per node or per task. Using one of these for
# node_rank / RANK is correct; we only need to know they aren't constants.
PER_PROCESS_VARS = {
    "SLURM_NODEID", "SLURM_PROCID", "SLURM_LOCALID",
    "JOB_COMPLETION_INDEX", "NODE_RANK", "RANK", "LOCAL_RANK",
}
PER_PROCESS = "__PER_PROCESS__"  # no shell metacharacters, survives shlex

_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}|\$(\w+)")
_ARITH = re.compile(r"\$\(\((.+?)\)\)")
_ARITH_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
              ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv,
              ast.Div: operator.floordiv}


def _eval_int(expr: str) -> Optional[int]:
    """Evaluate a bash $(( )) expression made of ints and + - * /."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITH_OPS:
            return _ARITH_OPS[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError(expr)
    try:
        return ev(ast.parse(expr.strip(), mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def expand(text: str, variables: dict[str, str]) -> str:
    """Expand $VAR, ${VAR}, ${VAR:-default} and $((arith)) where known.
    Unknown variables are left as written."""
    def var(m):
        name = m.group(1) or m.group(3)
        if name in variables:
            return variables[name]
        if m.group(2) is not None:
            return m.group(2)
        return m.group(0)

    def arith(m):
        inner = re.sub(r"\$?\{?(\w+)\}?",
                       lambda v: variables.get(v.group(1), v.group(0)), m.group(1))
        val = _eval_int(inner)
        return str(val) if val is not None else m.group(0)

    return _VAR.sub(var, _ARITH.sub(arith, text))


def as_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# SLURM batch script parsing
# ---------------------------------------------------------------------------

SBATCH_SHORT = {"N": "nodes", "n": "ntasks", "G": "gpus"}


def parse_slurm_opts(tokens: list[str]) -> tuple[dict[str, str], int]:
    """Parse sbatch/srun options into {long_name: value}.
    Returns the options and the index of the first non-option token."""
    opts: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("--"):
            name, eq, val = tok[2:].partition("=")
            if not eq and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                val, i = tokens[i + 1], i + 1
            opts[name] = val
        elif tok.startswith("-") and len(tok) >= 2 and tok[1] in SBATCH_SHORT:
            val = tok[2:]
            if not val and i + 1 < len(tokens):
                val, i = tokens[i + 1], i + 1
            opts[SBATCH_SHORT[tok[1]]] = val
        elif tok.startswith("-"):
            pass    # short option we don't track, e.g. -l
        else:
            break   # first positional: the command srun runs
        i += 1
    return opts, i


def parse_gres_gpus(gres: str) -> Optional[int]:
    """--gres value: 'gpu:4', 'gpu:a100:4', 'gpu' (= 1), 'nvme,gpu:2'."""
    for part in gres.split(","):
        fields = part.split(":")
        if fields[0] == "gpu":
            return int(fields[-1]) if fields[-1].isdigit() else 1
    return None


def parse_gpu_count(value: str) -> Optional[int]:
    """--gpus / --gpus-per-node / --gpus-per-task value: '4' or 'a100:4'."""
    last = value.split(":")[-1]
    return int(last) if last.isdigit() else None


def logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations. Returns (first_line_number, text)."""
    out, buf, start = [], [], None
    for n, raw in enumerate(text.splitlines(), 1):
        if start is None:
            start = n
        if raw.rstrip().endswith("\\"):
            buf.append(raw.rstrip()[:-1])
            continue
        buf.append(raw)
        out.append((start, " ".join(buf)))
        buf, start = [], None
    if buf:
        out.append((start, " ".join(buf)))
    return out


def split_commands(text: str) -> list[list[str]]:
    """Tokenize a shell line and split it on ; && || | into commands."""
    lex = shlex.shlex(text, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    lex.commenters = "#"
    try:
        tokens = list(lex)
    except ValueError:      # unbalanced quotes; give up on this line
        return []
    commands, cur = [], []
    for tok in tokens:
        if tok in {";", "&&", "||", "|", "&"}:
            if cur:
                commands.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        commands.append(cur)
    return commands


_ASSIGN = re.compile(
    r"""^(?:export\s+)?([A-Za-z_]\w*)=("[^"]*"|'[^']*'|\$\(.*\)|\S*)$""")


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1]
    return value


def _slurm_env(spec: LaunchSpec) -> dict[str, str]:
    """The SLURM_* variables a batch script can rely on, from its #SBATCH lines."""
    env = {name: PER_PROCESS for name in PER_PROCESS_VARS}
    known = {
        "SLURM_NNODES": spec.nodes, "SLURM_JOB_NUM_NODES": spec.nodes,
        "SLURM_NTASKS": spec.ntasks, "SLURM_NPROCS": spec.ntasks,
        "SLURM_NTASKS_PER_NODE": spec.tasks_per_node,
        "SLURM_GPUS_ON_NODE": spec.gpus_per_node,
        "SLURM_GPUS_PER_NODE": spec.gpus_per_node,
    }
    env.update({k: str(v) for k, v in known.items() if v is not None})
    return env


def parse_slurm_script(text: str) -> LaunchSpec:
    spec = LaunchSpec(source="slurm")
    sbatch: dict[str, str] = {}
    lines = logical_lines(text)

    # sbatch stops reading #SBATCH directives at the first command line.
    for _, line in lines:
        stripped = line.strip()
        if stripped.startswith("#SBATCH"):
            opts, _ = parse_slurm_opts(shlex.split(stripped[len("#SBATCH"):],
                                                   comments=True))
            sbatch.update(opts)
        elif stripped and not stripped.startswith("#"):
            break

    spec.nodes = as_int(sbatch.get("nodes"))
    spec.ntasks = as_int(sbatch.get("ntasks"))
    spec.tasks_per_node = as_int(sbatch.get("ntasks-per-node"))
    if spec.tasks_per_node is None:
        if spec.ntasks and spec.nodes:
            spec.tasks_per_node = spec.ntasks // spec.nodes
        elif spec.ntasks is None:
            spec.tasks_per_node = 1   # sbatch default: one task per node
    if spec.nodes is None and spec.ntasks is None:
        spec.nodes = 1

    gpn = None
    if "gpus-per-node" in sbatch:
        gpn = parse_gpu_count(sbatch["gpus-per-node"])
    elif "gres" in sbatch:
        gpn = parse_gres_gpus(sbatch["gres"])
    elif "gpus" in sbatch and spec.nodes:
        total = parse_gpu_count(sbatch["gpus"])
        gpn = total // spec.nodes if total else None
    elif "gpus-per-task" in sbatch and spec.tasks_per_node:
        per_task = parse_gpu_count(sbatch["gpus-per-task"])
        gpn = per_task * spec.tasks_per_node if per_task else None
    spec.gpus_per_node = gpn

    variables = _slurm_env(spec)
    for lineno, line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        expanded = expand(stripped, variables)
        # Match assignments on the raw line: values like $(scontrol ...) don't
        # tokenize cleanly, and we only need to know the variable is set.
        m = _ASSIGN.match(expanded)
        if m:
            name, value = m.group(1), _unquote(m.group(2))
            variables[name] = value
            spec.env[name] = value
            spec.env_lines[name] = lineno
            continue
        for cmd in split_commands(expanded):
            launcher = parse_launch_command(cmd, lineno)
            if launcher:
                spec.launchers.append(launcher)
    return spec


# ---------------------------------------------------------------------------
# Launch command parsing (shared by SLURM and Kubernetes)
# ---------------------------------------------------------------------------

def parse_torchrun_opts(tokens: list[str]) -> dict[str, str]:
    opts: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("-"):
            break   # training script
        name, eq, val = tok.lstrip("-").partition("=")
        name = name.replace("-", "_")
        if not eq and name not in TORCHRUN_FLAGS and i + 1 < len(tokens):
            val, i = tokens[i + 1], i + 1
        opts[name] = val
        i += 1
    return opts


def parse_launch_command(cmd: list[str], lineno: int) -> Optional[Launcher]:
    """Recognise [srun ...] torchrun ... / python -m torch.distributed.run ...
    / srun ... python train.py."""
    srun_opts: dict[str, str] = {}
    wrapped = False
    rest = cmd
    while rest and re.match(r"^[A-Za-z_]\w*=", rest[0]):
        rest = rest[1:]     # NCCL_DEBUG=INFO srun ...
    if rest and rest[0] == "srun":
        wrapped = True
        srun_opts, end = parse_slurm_opts(rest[1:])
        rest = rest[1 + end:]
    # srun bash -c "torchrun ...": look inside the quoted command.
    if len(rest) >= 3 and Path(rest[0]).name in ("bash", "sh") and rest[1] == "-c":
        for inner in split_commands(rest[2]):
            launcher = parse_launch_command(inner, lineno)
            if launcher:
                launcher.srun, launcher.srun_opts = wrapped, srun_opts
                return launcher
        return None

    for i, tok in enumerate(rest):
        base = Path(tok).name
        if base == "torchrun":
            return Launcher("torchrun", lineno, wrapped, srun_opts,
                            parse_torchrun_opts(rest[i + 1:]))
        if tok == "-m" and i + 1 < len(rest) and rest[i + 1] in LAUNCHER_MODULES:
            return Launcher("torchrun", lineno, wrapped, srun_opts,
                            parse_torchrun_opts(rest[i + 2:]),
                            deprecated=rest[i + 1] == "torch.distributed.launch")
    if wrapped and any(Path(t).name.startswith("python") for t in rest[:1]):
        return Launcher("srun", lineno, True, srun_opts)
    return None


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def _nnodes_range(value: Optional[str]) -> Optional[tuple[int, int]]:
    """torchrun --nnodes is 'N' or 'MIN:MAX'."""
    if value is None:
        return None
    lo, _, hi = value.partition(":")
    lo_i, hi_i = as_int(lo), as_int(hi or lo)
    return (lo_i, hi_i) if lo_i is not None and hi_i is not None else None


def _nproc(value: Optional[str], gpus: Optional[int]) -> Optional[int]:
    if value in ("gpu", "auto"):
        return gpus
    return as_int(value) if value is not None else 1


def check_launch(spec: LaunchSpec) -> CheckResult:
    result = CheckResult()
    if not spec.launchers:
        result.add(
            rule_id="FPL000", severity="WARNING", line=None,
            title="No torchrun or srun launch command found",
            problem=("Firing Pin couldn't find a torchrun, python -m torch.distributed.run "
                     "or srun python command, so it can't work out the world size."),
            fix="Launch with torchrun (or srun python ...) directly in the job file.",
        )
        _check_env_overrides(spec, None, result)
        return result

    for launcher in spec.launchers:
        world = _check_launcher(spec, launcher, result)
        _check_env_overrides(spec, world, result, launcher)
    return result


def _check_launcher(spec: LaunchSpec, launcher: Launcher, result: CheckResult) -> Optional[int]:
    """Run the per-command checks; return the world size the command yields."""
    line = launcher.line
    gpus = spec.gpus_per_node
    nodes = as_int(launcher.srun_opts.get("nodes")) or spec.nodes
    tasks_per_node = as_int(launcher.srun_opts.get("ntasks-per-node"))
    if tasks_per_node is None:
        srun_ntasks = as_int(launcher.srun_opts.get("ntasks"))
        tasks_per_node = (srun_ntasks // nodes if srun_ntasks and nodes
                          else spec.tasks_per_node)

    if launcher.kind == "srun":
        # srun python train.py: one rank per SLURM task.
        if gpus is not None and tasks_per_node and tasks_per_node > gpus:
            result.add(
                rule_id="FPL002", severity="ERROR", line=line,
                title=f"{tasks_per_node} tasks per node but only {gpus} GPU(s) per node",
                problem=("srun starts one rank per task, so ranks will share GPUs or "
                         "fail with 'invalid device ordinal'."),
                fix=f"Set #SBATCH --ntasks-per-node={gpus} (one task per GPU).",
            )
        return nodes * tasks_per_node if nodes and tasks_per_node else None

    opts = launcher.opts
    nproc = _nproc(opts.get("nproc_per_node"), gpus)
    nnodes = _nnodes_range(opts.get("nnodes", "1"))
    multi_node = bool(nodes and nodes > 1) or bool(nnodes and nnodes[1] > 1)

    if launcher.deprecated:
        result.add(
            rule_id="FPL009", severity="WARNING", line=line,
            title="torch.distributed.launch is deprecated",
            problem="It passes --local-rank as an argument instead of setting LOCAL_RANK.",
            fix="Replace `python -m torch.distributed.launch` with `torchrun`.",
        )

    # FPL001 — torchrun --nnodes vs nodes actually allocated
    if nodes and nnodes is None:
        result.add(
            rule_id="FPL001", severity="WARNING", line=line,
            title=f"Can't resolve --nnodes={opts.get('nnodes')}",
            problem="The value isn't a number or a SLURM variable Firing Pin can resolve.",
            fix=f"Use --nnodes=$SLURM_NNODES (the job has {nodes} node(s)).",
        )
    elif nodes and nnodes and not nnodes[0] <= nodes <= nnodes[1]:
        want = f"{nnodes[0]}" if nnodes[0] == nnodes[1] else f"{nnodes[0]}:{nnodes[1]}"
        result.add(
            rule_id="FPL001", severity="ERROR", line=line,
            title=f"torchrun expects {want} node(s) but the job gets {nodes}",
            problem=("Rendezvous waits for --nnodes nodes to join. With the wrong count, "
                     "the job either hangs until the rendezvous timeout or starts with "
                     "nodes left out."),
            fix="Use --nnodes=$SLURM_NNODES so the two can't drift apart.",
        )

    # FPL002 — processes per node vs GPUs per node
    if gpus is not None and nproc is not None:
        if nproc > gpus:
            result.add(
                rule_id="FPL002", severity="ERROR", line=line,
                title=f"--nproc_per_node={nproc} but only {gpus} GPU(s) per node",
                problem=("Ranks past the last GPU fail with 'invalid device ordinal', or "
                         "two ranks share a GPU and NCCL refuses to run."),
                fix=f"Use --nproc_per_node={gpus} (or --nproc_per_node=gpu).",
            )
        elif nproc < gpus:
            result.add(
                rule_id="FPL002", severity="WARNING", line=line,
                title=f"--nproc_per_node={nproc} leaves {gpus - nproc} of {gpus} GPU(s) idle",
                problem="The job pays for GPUs no rank will use.",
                fix=f"Use --nproc_per_node={gpus}, or request fewer GPUs.",
            )

    if spec.source == "slurm" and nodes and nodes > 1:
        # FPL003 — the batch script body only runs on the first node
        if not launcher.srun:
            result.add(
                rule_id="FPL003", severity="ERROR", line=line,
                title=f"torchrun isn't started with srun, so only 1 of {nodes} nodes runs it",
                problem=("The body of a batch script runs on the first node only. Without "
                         "srun, the other nodes never start torchrun and rendezvous hangs."),
                fix="Prefix the command: srun --ntasks-per-node=1 torchrun ...",
            )
        # FPL004 — srun starts N torchruns per node, each spawning nproc ranks
        elif tasks_per_node and tasks_per_node > 1:
            result.add(
                rule_id="FPL004", severity="ERROR", line=line,
                title=f"srun starts {tasks_per_node} torchrun copies per node",
                problem=(f"Each torchrun spawns {nproc} rank(s), so every node runs "
                         f"{tasks_per_node * (nproc or 1)} processes and the world size "
                         f"is {tasks_per_node}x what torchrun was told."),
                fix="Use srun --ntasks-per-node=1 torchrun ... (torchrun does the per-GPU fan-out).",
            )

    # FPL006 — rendezvous on multi-node jobs
    if multi_node and not spec.platform_rendezvous:
        has_endpoint = any(k in opts for k in ("rdzv_endpoint", "master_addr")) \
            or "MASTER_ADDR" in spec.env
        if "standalone" in opts:
            result.add(
                rule_id="FPL006", severity="ERROR", line=line,
                title="--standalone on a multi-node job",
                problem="--standalone starts a private rendezvous on each node, so nodes never meet.",
                fix="Drop --standalone and pass --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500.",
            )
        elif not has_endpoint:
            result.add(
                rule_id="FPL006", severity="ERROR", line=line,
                title="No rendezvous endpoint on a multi-node job",
                problem=("Without --rdzv_endpoint or --master_addr each node looks for the "
                         "rendezvous on its own localhost and waits forever for the others."),
                fix=textwrap.dedent("""\
                    export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
                    srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=gpu \\
                        --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 train.py"""),
            )
        node_rank = opts.get("node_rank")
        if node_rank is not None and node_rank != PER_PROCESS and as_int(node_rank) is not None:
            result.add(
                rule_id="FPL007", severity="ERROR", line=line,
                title=f"--node_rank={node_rank} is the same on every node",
                problem=("Every node claims the same node rank, so ranks collide and "
                         "rendezvous fails."),
                fix="Use --node_rank=$SLURM_NODEID, or drop it and use --rdzv_backend=c10d.",
            )

    if nnodes and nproc and nnodes[0] == nnodes[1]:
        return nnodes[0] * nproc
    return None


def _check_env_overrides(spec: LaunchSpec, world: Optional[int], result: CheckResult,
                         launcher: Optional[Launcher] = None):
    """FPL005 — WORLD_SIZE / RANK hard-coded in the job file."""
    torchrun = launcher is not None and launcher.kind == "torchrun"
    multi = bool(spec.nodes and spec.nodes > 1)
    ws = spec.env.get("WORLD_SIZE")
    if ws is not None and world is not None and as_int(ws) is not None and int(ws) != world:
        result.add(
            rule_id="FPL005", severity="WARNING" if torchrun else "ERROR",
            line=spec.env_lines.get("WORLD_SIZE"),
            title=f"WORLD_SIZE={ws} but the launch gives {world} rank(s)",
            problem=("torchrun overwrites WORLD_SIZE for its workers, so anything that reads "
                     "this value outside them sees the wrong number."
                     if torchrun else
                     "init_process_group waits for WORLD_SIZE ranks that will never all exist."),
            fix="Don't hard-code it. Let torchrun set it, or derive it from SLURM_NTASKS.",
        )
    rank = spec.env.get("RANK")
    if multi and rank is not None and rank != PER_PROCESS and as_int(rank) is not None:
        result.add(
            rule_id="FPL005", severity="ERROR", line=spec.env_lines.get("RANK"),
            title=f"RANK={rank} is exported for the whole job",
            problem="Every node and process inherits the same RANK, so they collide.",
            fix="Remove it. torchrun sets RANK per process (or use $SLURM_PROCID with srun).",
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def load_spec(path: Path) -> LaunchSpec:
    return parse_slurm_script(path.read_text())


def summarize(spec: LaunchSpec) -> str:
    parts = [f"{spec.nodes or '?'} node(s)", f"{spec.gpus_per_node or '?'} GPU(s)/node"]
    for l in spec.launchers:
        parts.append(f"line {l.line}: {'srun ' if l.srun else ''}{l.kind}")
    return "  ·  ".join(parts)


def main():
    parser = argparse.ArgumentParser(
        description="Firing Pin — multi-node launch config validator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              ./firing_pin_launch.py job.sbatch
              ./firing_pin_launch.py job.sbatch --json
        """),
    )
    parser.add_argument("file", type=Path, help="SLURM batch script")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    if not args.file.exists():
        print(f"Error: file not found: {args.file}", file=sys.stderr)
        sys.exit(1)

    spec = load_spec(args.file)
    result = check_launch(spec)
    if args.json:
        print(format_json(args.file, result))
    else:
        print(f"\n{summarize(spec)}")
        print(format_terminal(args.file, result))
    sys.exit(0)


if __name__ == "__main__":
    main()
