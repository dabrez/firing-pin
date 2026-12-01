#!/usr/bin/env python3
"""
Firing Pin v0.2 — Environment Probe
Run this on the cluster node before submitting your training job.

Usage:
    python3 firing_pin_env.py
    python3 firing_pin_env.py --model-size 7b
    python3 firing_pin_env.py --model-size 13b --dtype 4bit --training
    python3 firing_pin_env.py --json
"""

import os
import sys
import json
import subprocess
import argparse
import textwrap
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class Probe:
    name:    str
    status:  str           # "OK" | "WARN" | "ERROR" | "INFO" | "MISSING"
    message: str
    detail:  Optional[str] = None
    fix:     Optional[str] = None


@dataclass
class Section:
    title:  str
    probes: list[Probe] = field(default_factory=list)

    def add(self, **kwargs):
        self.probes.append(Probe(**kwargs))

    @property
    def errors(self):
        return [p for p in self.probes if p.status == "ERROR"]

    @property
    def warnings(self):
        return [p for p in self.probes if p.status == "WARN"]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def run_cmd(cmd: list[str]) -> tuple[int, str]:
    """Run a subprocess, return (returncode, combined stdout+stderr)."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return r.returncode, (r.stdout + r.stderr).strip()
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return -1, str(e)


def parse_size(s: str) -> Optional[int]:
    """Parse '7b', '13B', '70b' into a parameter count (int)."""
    s = s.lower().strip()
    if s.endswith("b"):
        try:
            return int(float(s[:-1]) * 1_000_000_000)
        except ValueError:
            pass
    return None


def gib(n_bytes: float) -> str:
    return f"{n_bytes / (1024 ** 3):.1f} GiB"


# ---------------------------------------------------------------------------
# Probe: system
# ---------------------------------------------------------------------------

def probe_system(section: Section):
    import platform
    section.add(
        name    = "Python",
        status  = "INFO",
        message = f"Python {platform.python_version()}  ({platform.architecture()[0]}, {platform.system()})",
    )

    try:
        import torch
        section.add(
            name    = "PyTorch",
            status  = "INFO",
            message = f"PyTorch {torch.__version__}",
        )
    except ImportError:
        section.add(
            name    = "PyTorch",
            status  = "ERROR",
            message = "torch is not installed",
            fix     = "pip install torch --index-url https://download.pytorch.org/whl/cu121",
        )


# ---------------------------------------------------------------------------
# Probe: CUDA / driver
# ---------------------------------------------------------------------------

def probe_cuda(section: Section):
    try:
        import torch
    except ImportError:
        section.add(name="CUDA", status="ERROR",
                    message="torch not installed — cannot probe CUDA")
        return

    if not torch.cuda.is_available():
        section.add(
            name    = "CUDA available",
            status  = "ERROR",
            message = "torch.cuda.is_available() → False",
            fix     = textwrap.dedent("""\
                Common causes:
                  1. torch installed without CUDA support
                       pip install torch --index-url https://download.pytorch.org/whl/cu121
                  2. CUDA driver not installed or version too old
                  3. No GPU allocated to this process (check CUDA_VISIBLE_DEVICES)"""),
        )
        return

    section.add(name="CUDA available", status="OK",
                message="torch.cuda.is_available() → True")

    # PyTorch's compiled CUDA version
    pt_cuda = torch.version.cuda or "unknown"

    # System CUDA from nvcc
    rc, nvcc_out = run_cmd(["nvcc", "--version"])
    sys_cuda = "unknown"
    if rc == 0:
        for line in nvcc_out.splitlines():
            if "release" in line:
                # "Cuda compilation tools, release 12.1, V12.1.105"
                after = line.split("release", 1)[1]
                sys_cuda = after.split(",")[0].strip()
                break

    # Driver version from nvidia-smi
    rc2, smi_out = run_cmd(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    )
    driver = smi_out.splitlines()[0].strip() if rc2 == 0 and smi_out else "unknown"

    section.add(
        name    = "NVIDIA driver",
        status  = "OK" if driver != "unknown" else "WARN",
        message = f"version {driver}",
    )

    # CUDA version mismatch check
    if sys_cuda != "unknown" and pt_cuda != "unknown":
        pt_major  = pt_cuda.split(".")[0]
        sys_major = sys_cuda.split(".")[0]
        if pt_major == sys_major:
            section.add(
                name    = "CUDA version",
                status  = "OK",
                message = f"PyTorch CUDA {pt_cuda}  matches system CUDA {sys_cuda}",
            )
        else:
            section.add(
                name    = "CUDA version",
                status  = "ERROR",
                message = f"PyTorch built for CUDA {pt_cuda}  but system has CUDA {sys_cuda}",
                fix     = textwrap.dedent(f"""\
                    Install the PyTorch wheel that matches your system CUDA:
                        pip install torch --index-url \\
                            https://download.pytorch.org/whl/cu{sys_cuda.replace('.','')[:3]}"""),
            )
    else:
        section.add(
            name    = "CUDA version",
            status  = "INFO",
            message = f"PyTorch CUDA build: {pt_cuda}  |  system nvcc: {sys_cuda}",
        )

    # cuDNN
    cudnn_ver = torch.backends.cudnn.version()
    if cudnn_ver:
        section.add(
            name    = "cuDNN",
            status  = "OK",
            message = f"cuDNN {cudnn_ver}  (enabled: {torch.backends.cudnn.enabled})",
        )

    # GPU inventory
    n = torch.cuda.device_count()
    section.add(
        name    = "GPUs detected",
        status  = "OK" if n > 0 else "ERROR",
        message = f"{n} GPU(s)",
    )
    for i in range(n):
        props    = torch.cuda.get_device_properties(i)
        vram_gib = props.total_memory / (1024 ** 3)
        cc       = f"{props.major}.{props.minor}"
        is_ampere_plus = props.major >= 8
        section.add(
            name    = f"GPU {i}",
            status  = "INFO",
            message = f"{props.name}  {vram_gib:.0f} GiB VRAM  compute {cc}",
            detail  = (
                "Ampere+ — BF16 native, flash-attn and NF4 QLoRA fully supported"
                if is_ampere_plus
                else "Pre-Ampere — use FP16 (not BF16); flash-attn unavailable"
            ),
        )

    # CUDA_VISIBLE_DEVICES
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        section.add(
            name    = "CUDA_VISIBLE_DEVICES",
            status  = "INFO",
            message = cvd,
        )


# ---------------------------------------------------------------------------
# Probe: packages
# ---------------------------------------------------------------------------

def probe_packages(section: Section):

    def _check(pkg_name: str, import_name: Optional[str] = None,
                required: bool = False, note: str = ""):
        imp = import_name or pkg_name
        try:
            mod = __import__(imp)
            ver = getattr(mod, "__version__", "?")
            section.add(
                name    = pkg_name,
                status  = "OK",
                message = f"{pkg_name} {ver}" + (f"  ({note})" if note else ""),
            )
            return mod
        except ImportError:
            section.add(
                name    = pkg_name,
                status  = "ERROR" if required else "WARN",
                message = f"not installed" + (f" — {note}" if note else ""),
                fix     = f"pip install {pkg_name}",
            )
            return None

    _check("transformers",       required=True)
    _check("peft",               required=False, note="required for LoRA/QLoRA")
    _check("accelerate",         required=False)
    _check("trl",                required=False, note="needed for SFTTrainer")
    _check("datasets",           required=False)

    # bitsandbytes needs extra: verify CUDA ops actually work
    try:
        import bitsandbytes as bnb
        ver     = bnb.__version__
        cuda_ok = False
        try:
            import torch
            if torch.cuda.is_available():
                from bitsandbytes.functional import quantize_blockwise
                x = torch.randn(64, dtype=torch.float32).cuda()
                quantize_blockwise(x)
                cuda_ok = True
        except Exception:
            pass

        if cuda_ok:
            section.add(
                name    = "bitsandbytes",
                status  = "OK",
                message = f"bitsandbytes {ver}  (CUDA ops verified)",
            )
        else:
            section.add(
                name    = "bitsandbytes",
                status  = "WARN",
                message = f"bitsandbytes {ver}  — CUDA ops unavailable (will silently use CPU)",
                fix     = textwrap.dedent("""\
                    Reinstall with CUDA support:
                        pip install bitsandbytes --upgrade
                    Then verify: python -c "import bitsandbytes as bnb; print(bnb.__version__)" """),
            )
    except ImportError:
        section.add(
            name    = "bitsandbytes",
            status  = "MISSING",
            message = "not installed  (required for QLoRA / 4-bit quantization)",
            fix     = "pip install bitsandbytes",
        )

    # flash-attn: silent miss is the killer
    try:
        import flash_attn
        section.add(
            name    = "flash-attn",
            status  = "OK",
            message = f"flash-attn {flash_attn.__version__}",
        )
    except ImportError:
        section.add(
            name    = "flash-attn",
            status  = "WARN",
            message = "not installed  — attention is 2-3x slower on Ampere+ GPUs",
            fix     = "pip install flash-attn --no-build-isolation  (Ampere+ GPU required)",
        )

    # xformers: optional, lower priority
    try:
        import xformers
        section.add(
            name    = "xformers",
            status  = "OK",
            message = f"xformers {xformers.__version__}",
        )
    except ImportError:
        section.add(
            name    = "xformers",
            status  = "INFO",
            message = "not installed  (optional, alternative to flash-attn)",
        )


def slurm_gpu_count(environ) -> Optional[int]:
    """GPUs SLURM gave this node: SLURM_GPUS_ON_NODE is a count,
    SLURM_STEP_GPUS / SLURM_JOB_GPUS are comma-separated GPU indices."""
    count = environ.get("SLURM_GPUS_ON_NODE")
    if count and count.isdigit():
        return int(count)
    for var in ("SLURM_STEP_GPUS", "SLURM_JOB_GPUS"):
        ids = environ.get(var)
        if ids:
            return len([i for i in ids.split(",") if i.strip()])
    return None


# ---------------------------------------------------------------------------
# Probe: multi-GPU / distributed
# ---------------------------------------------------------------------------

def probe_multi_gpu(section: Section):
    try:
        import torch
    except ImportError:
        section.add(name="Multi-GPU", status="ERROR",
                    message="torch not installed")
        return

    # NCCL
    if torch.distributed.is_nccl_available():
        section.add(name="NCCL", status="OK", message="NCCL backend available")
    else:
        section.add(
            name    = "NCCL",
            status  = "WARN",
            message = "NCCL not available — DDP and FSDP will not work",
            fix     = "Reinstall PyTorch with NCCL or check your cluster's NCCL module.",
        )

    # SLURM awareness
    slurm_job = os.environ.get("SLURM_JOB_ID")
    if slurm_job:
        section.add(name="SLURM job", status="INFO",
                    message=f"Running inside SLURM job {slurm_job}")

        # Compare allocated vs visible GPU count
        slurm_gpus = slurm_gpu_count(os.environ)
        actual_gpus = torch.cuda.device_count()

        if slurm_gpus is not None and slurm_gpus != actual_gpus:
            section.add(
                name    = "SLURM GPU count",
                status  = "WARN",
                message = (f"SLURM allocated {slurm_gpus} GPU(s) "
                           f"but torch sees {actual_gpus}"),
                fix     = "Check #SBATCH --gres=gpu:N and CUDA_VISIBLE_DEVICES.",
            )
        elif slurm_gpus is not None:
            section.add(
                name    = "SLURM GPU count",
                status  = "OK",
                message = f"{slurm_gpus} GPU(s) allocated by SLURM, {actual_gpus} visible to torch",
            )

        # Multi-node env vars
        master_addr = os.environ.get("MASTER_ADDR")
        master_port = os.environ.get("MASTER_PORT")
        n_nodes     = os.environ.get("SLURM_NNODES", "1")

        if int(n_nodes) > 1:
            if not master_addr or not master_port:
                section.add(
                    name    = "Distributed env vars",
                    status  = "WARN",
                    message = "Multi-node job but MASTER_ADDR / MASTER_PORT not set",
                    fix     = textwrap.dedent("""\
                        Add to your SLURM script:
                            export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
                            export MASTER_PORT=29500"""),
                )
            else:
                section.add(
                    name    = "Distributed env vars",
                    status  = "OK",
                    message = f"MASTER_ADDR={master_addr}  MASTER_PORT={master_port}",
                )
    else:
        section.add(name="SLURM", status="INFO",
                    message="Not inside a SLURM job")


# ---------------------------------------------------------------------------
# Probe: memory budget
# ---------------------------------------------------------------------------

DTYPE_BYTES = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "8bit": 1.0,
    "4bit": 0.5,
}


def vram_fix_hint(params: int, bytes_per_param: float) -> str:
    """Suggestions for a job whose memory estimate exceeds the node's VRAM."""
    options = []
    weight_savings = params * (bytes_per_param - DTYPE_BYTES["4bit"])
    if weight_savings > 0:
        # Only suggest QLoRA when the job isn't already 4-bit.
        options.append(f"Use 4-bit QLoRA:  saves ~{gib(weight_savings)} on weights alone")
    options += [
        "Reduce batch size or sequence length (activations are proportional)",
        "Enable gradient checkpointing (trades compute for activation memory)",
        "Request more GPUs or use a smaller base model",
    ]
    return "Options to reduce VRAM:\n" + "\n".join(f"  - {o}" for o in options)


def probe_memory_budget(section: Section, model_size_str: str,
                        dtype: str, training: bool):
    params = parse_size(model_size_str)
    if params is None:
        section.add(
            name    = "Model size",
            status  = "ERROR",
            message = f"Cannot parse '{model_size_str}'. Use e.g. 7b, 13b, 70b.",
        )
        return

    bpp = DTYPE_BYTES.get(dtype)
    if bpp is None:
        section.add(
            name    = "dtype",
            status  = "ERROR",
            message = f"Unknown dtype '{dtype}'. Use fp32, fp16, bf16, 8bit, or 4bit.",
        )
        return

    weights_bytes = params * bpp

    # LoRA adapters: ~1% of params in BF16 when using QLoRA
    lora_bytes = 0
    if dtype in ("4bit", "8bit"):
        lora_bytes = params * 0.01 * 2   # 1% of params, BF16

    # Optimizer states (only for trainable params)
    # AdamW FP32: master weight (4) + grad (4) + m (4) + v (4) = 16 bytes/param
    optim_bytes = 0
    if training:
        trainable = (params * 0.01) if dtype in ("4bit", "8bit") else params
        optim_bytes = trainable * 16

    # Activation memory: rough rule of thumb ~12% of param count, BF16
    # Scales with seq_len and batch; this is a floor estimate at bs=1, seq=512
    activation_bytes = params * 0.12 * 2

    total_bytes = weights_bytes + lora_bytes + optim_bytes + activation_bytes

    section.add(
        name    = "Parameters",
        status  = "INFO",
        message = f"{params / 1e9:.1f}B",
    )
    section.add(
        name    = f"Weights ({dtype})",
        status  = "INFO",
        message = gib(weights_bytes),
    )
    if lora_bytes:
        section.add(
            name    = "LoRA adapters (BF16, ~1% of params)",
            status  = "INFO",
            message = gib(lora_bytes),
        )
    if training:
        section.add(
            name    = "Optimizer states (AdamW FP32)",
            status  = "INFO",
            message = gib(optim_bytes),
        )
        section.add(
            name    = "Activations (bs=1, seq=512 estimate)",
            status  = "INFO",
            message = gib(activation_bytes),
        )

    section.add(
        name    = "Estimated total",
        status  = "INFO",
        message = gib(total_bytes),
    )

    # Compare against available VRAM
    try:
        import torch
        if not torch.cuda.is_available():
            return

        n = torch.cuda.device_count()
        per_gpu = [
            torch.cuda.get_device_properties(i).total_memory
            for i in range(n)
        ]
        total_vram = sum(per_gpu)
        headroom   = total_vram - total_bytes

        if headroom >= 0:
            section.add(
                name    = "Fit check",
                status  = "OK",
                message = (
                    f"Fits across {n} GPU(s)  —  {gib(headroom)} headroom "
                    f"(total VRAM {gib(total_vram)})"
                ),
            )
        else:
            section.add(
                name    = "Fit check",
                status  = "ERROR",
                message = (
                    f"Estimated {gib(total_bytes)} EXCEEDS available VRAM "
                    f"{gib(total_vram)} by {gib(-headroom)}"
                ),
                fix     = vram_fix_hint(params, bpp),
            )

        # Per-GPU breakdown if model doesn't fit on one
        if n > 1 and total_bytes > per_gpu[0]:
            section.add(
                name    = "Sharding needed",
                status  = "INFO",
                message = (
                    f"Model won't fit on a single GPU ({gib(per_gpu[0])})  —  "
                    f"use device_map=\"auto\" or FSDP"
                ),
            )

    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

STATUS_COLOR = {
    "OK":      "\033[92m",
    "WARN":    "\033[93m",
    "ERROR":   "\033[91m",
    "INFO":    "\033[96m",
    "MISSING": "\033[91m",
}
STATUS_ICON = {
    "OK":      "✓",
    "WARN":    "⚠",
    "ERROR":   "✗",
    "INFO":    "●",
    "MISSING": "✗",
}
RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"


def format_terminal(sections: list[Section]) -> str:
    lines = []
    lines.append(f"\n{BOLD}🔫 Firing Pin v0.2 — Environment Probe{RESET}")
    lines.append(DIM + "─" * 60 + RESET)

    total_errors = sum(len(s.errors) for s in sections)
    total_warns  = sum(len(s.warnings) for s in sections)

    for section in sections:
        lines.append(f"\n{BOLD}{section.title}{RESET}")
        for p in section.probes:
            color = STATUS_COLOR.get(p.status, "")
            icon  = STATUS_ICON.get(p.status, "?")
            lines.append(f"  {color}{icon}{RESET}  {p.message}")
            if p.detail:
                lines.append(f"     {DIM}{p.detail}{RESET}")
            if p.fix and p.status in ("ERROR", "WARN", "MISSING"):
                lines.append(f"     {BOLD}Fix:{RESET}")
                for l in p.fix.splitlines():
                    lines.append(f"       {l}")

    lines.append("\n" + DIM + "─" * 60 + RESET)
    if total_errors == 0 and total_warns == 0:
        lines.append(f"{BOLD}\033[92m✓ Environment looks good. Clear to launch.{RESET}\n")
    else:
        parts = []
        if total_errors:
            parts.append(f"\033[91m{total_errors} error{'s' if total_errors != 1 else ''}\033[0m")
        if total_warns:
            parts.append(f"\033[93m{total_warns} warning{'s' if total_warns != 1 else ''}\033[0m")
        lines.append(f"{BOLD}Summary:{RESET} {', '.join(parts)}\n")

    return "\n".join(lines)


def format_json(sections: list[Section]) -> str:
    return json.dumps(
        {
            "sections": [
                {
                    "title":    s.title,
                    "errors":   len(s.errors),
                    "warnings": len(s.warnings),
                    "probes": [
                        {
                            "name":    p.name,
                            "status":  p.status,
                            "message": p.message,
                            "detail":  p.detail,
                            "fix":     p.fix,
                        }
                        for p in s.probes
                    ],
                }
                for s in sections
            ]
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Firing Pin — environment probe for GPU training nodes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python3 firing_pin_env.py
              python3 firing_pin_env.py --model-size 7b
              python3 firing_pin_env.py --model-size 13b --dtype 4bit --training
              python3 firing_pin_env.py --json
        """),
    )
    parser.add_argument(
        "--model-size", metavar="SIZE",
        help="Parameter count for memory budget estimate (e.g. 1b, 7b, 13b, 70b)",
    )
    parser.add_argument(
        "--dtype", default="4bit",
        choices=["fp32", "fp16", "bf16", "8bit", "4bit"],
        help="Weight dtype for memory estimate (default: 4bit)",
    )
    parser.add_argument(
        "--training", action="store_true",
        help="Include optimizer states and gradient memory in estimate",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Output as JSON instead of human-readable",
    )
    args = parser.parse_args()

    sections: list[Section] = []

    sys_section = Section("SYSTEM")
    probe_system(sys_section)
    sections.append(sys_section)

    cuda_section = Section("CUDA / DRIVER")
    probe_cuda(cuda_section)
    sections.append(cuda_section)

    pkg_section = Section("PACKAGES")
    probe_packages(pkg_section)
    sections.append(pkg_section)

    mgpu_section = Section("MULTI-GPU / DISTRIBUTED")
    probe_multi_gpu(mgpu_section)
    sections.append(mgpu_section)

    if args.model_size:
        label = (
            f"MEMORY BUDGET  "
            f"({args.model_size.upper()}, {args.dtype}"
            f"{', +training states' if args.training else ''})"
        )
        mem_section = Section(label)
        probe_memory_budget(mem_section, args.model_size, args.dtype, args.training)
        sections.append(mem_section)

    if args.json:
        print(format_json(sections))
    else:
        print(format_terminal(sections))

    sys.exit(0)


if __name__ == "__main__":
    main()
