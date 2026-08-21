#!/usr/bin/env python3
"""
Firing Pin v0.2 — Kubernetes Job Validator
Parses k8s Job/Deployment/Pod YAML, queries live GPU inventory via kubectl,
estimates model VRAM from a training script, and flags OOM before it happens.

Usage:
    ./firing_pin_k8s.py job.yaml
    ./firing_pin_k8s.py job.yaml train.py
    ./firing_pin_k8s.py job.yaml train.py --json
"""

import ast
import argparse
import json
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


try:
    import yaml as _yaml
    _YAML_OK = True
except ImportError:
    _YAML_OK = False


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class Probe:
    name:    str
    status:  str           # "OK" | "WARN" | "ERROR" | "INFO"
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


@dataclass
class GPUNode:
    name:        str
    gpu_count:   int    # allocatable GPU count on this node
    vram_mib:    int    # VRAM per GPU in MiB, 0 = unknown
    gpu_product: str    # e.g. "A100-SXM4-80GB"
    labels:      dict   # raw node labels for selector matching


@dataclass
class K8sWorkload:
    kind:          str
    name:          str
    gpu_limit:     Optional[int]
    gpu_request:   Optional[int]
    node_selector: dict
    command:       list
    args:          list


@dataclass
class ModelEstimate:
    model_name:  str
    param_b:     float
    dtype:       str
    is_training: bool
    use_lora:    bool
    vram_gb:     float


# ---------------------------------------------------------------------------
# Known model sizes (parameter billions)
# ---------------------------------------------------------------------------

KNOWN_MODELS: dict[str, float] = {
    # Llama 2
    "llama-2-7b": 7.0, "llama-2-13b": 13.0, "llama-2-70b": 70.0,
    # Llama 3 / 3.1 / 3.2 / 3.3
    "llama-3-8b": 8.0, "llama-3-70b": 70.0,
    "llama-3.1-8b": 8.0, "llama-3.1-70b": 70.0, "llama-3.1-405b": 405.0,
    "llama-3.2-1b": 1.0, "llama-3.2-3b": 3.0, "llama-3.2-11b": 11.0, "llama-3.2-90b": 90.0,
    "llama-3.3-70b": 70.0,
    # Mistral / Mixtral
    "mistral-7b": 7.0, "mixtral-8x7b": 56.0, "mixtral-8x22b": 141.0,
    "mistral-nemo": 12.0, "mistral-small": 22.0, "mistral-large": 123.0,
    # Falcon
    "falcon-7b": 7.0, "falcon-40b": 40.0, "falcon-180b": 180.0,
    # OPT
    "opt-1.3b": 1.3, "opt-2.7b": 2.7, "opt-6.7b": 6.7,
    "opt-13b": 13.0, "opt-30b": 30.0, "opt-66b": 66.0, "opt-175b": 175.0,
    # GPT-NeoX / Pythia
    "gpt-neox-20b": 20.0,
    "pythia-1b": 1.0, "pythia-2.8b": 2.8, "pythia-6.9b": 6.9, "pythia-12b": 12.0,
    # Bloom
    "bloom-7b1": 7.1, "bloom-176b": 176.0, "bloom": 176.0,
    # CodeLlama
    "codellama-7b": 7.0, "codellama-13b": 13.0, "codellama-34b": 34.0, "codellama-70b": 70.0,
    # Gemma / Gemma 2
    "gemma-2b": 2.0, "gemma-7b": 7.0,
    "gemma-2-2b": 2.0, "gemma-2-9b": 9.0, "gemma-2-27b": 27.0,
    # Phi
    "phi-1": 1.3, "phi-1.5": 1.3, "phi-2": 2.7,
    "phi-3-mini": 3.8, "phi-3-small": 7.0, "phi-3-medium": 14.0, "phi-3.5-moe": 16.0,
    # Qwen / Qwen2 / Qwen2.5
    "qwen-7b": 7.0, "qwen-14b": 14.0, "qwen-72b": 72.0,
    "qwen2-0.5b": 0.5, "qwen2-1.5b": 1.5, "qwen2-7b": 7.0, "qwen2-72b": 72.0,
    "qwen2.5-0.5b": 0.5, "qwen2.5-1.5b": 1.5, "qwen2.5-3b": 3.0,
    "qwen2.5-7b": 7.0, "qwen2.5-14b": 14.0, "qwen2.5-32b": 32.0, "qwen2.5-72b": 72.0,
    # DeepSeek
    "deepseek-7b": 7.0, "deepseek-67b": 67.0,
    "deepseek-v2": 236.0, "deepseek-v3": 671.0, "deepseek-r1": 671.0,
    # Yi
    "yi-6b": 6.0, "yi-9b": 9.0, "yi-34b": 34.0,
    # Command R
    "command-r": 35.0, "command-r-plus": 104.0,
    # StarCoder
    "starcoder": 15.5, "starcoder2-3b": 3.0, "starcoder2-7b": 7.0, "starcoder2-15b": 15.0,
    # Vicuna
    "vicuna-7b": 7.0, "vicuna-13b": 13.0, "vicuna-33b": 33.0,
}

_DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "8bit": 1.0, "4bit": 0.5,
}


# ---------------------------------------------------------------------------
# VRAM estimation
# ---------------------------------------------------------------------------

def estimate_vram(param_b: float, dtype: str, is_training: bool, use_lora: bool) -> float:
    """Return estimated VRAM in GiB. param_b is parameter count in billions."""
    bpp = _DTYPE_BYTES.get(dtype, 2.0)
    weights_gb = param_b * bpp  # billions × bytes/param ≈ GiB

    if is_training:
        if use_lora:
            adapter_b = param_b * 0.01          # ~1% of params as LoRA adapters
            optim_gb  = adapter_b * 16           # AdamW FP32: 16 bytes/param
            grad_gb   = adapter_b * 4            # FP32 gradients for adapters
        else:
            optim_gb = param_b * 16              # full AdamW: 16 bytes/param
            grad_gb  = param_b * bpp
        activation_gb = param_b * 0.24           # ~12% of params at BF16, bs=1 seq=512
        return weights_gb + optim_gb + grad_gb + activation_gb

    return weights_gb * 1.1                      # inference: weights + ~10% overhead


def fmt_gib(gb: float) -> str:
    return f"{gb:.1f} GiB"


# ---------------------------------------------------------------------------
# Kubernetes YAML parsing
# ---------------------------------------------------------------------------

def _parse_gpu_int(val) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(str(val))
    except (ValueError, TypeError):
        return None


def parse_k8s_yaml(path: Path) -> list[K8sWorkload]:
    """Parse a manifest file into K8sWorkload objects. Handles multi-doc YAMLs."""
    text = path.read_text()
    docs = list(_yaml.safe_load_all(text))
    workloads = []

    for doc in docs:
        if not isinstance(doc, dict):
            continue
        kind = doc.get("kind", "")
        name = doc.get("metadata", {}).get("name", "<unnamed>")

        if kind not in ("Job", "Deployment", "Pod", "StatefulSet", "DaemonSet"):
            continue

        if kind == "Pod":
            pod_spec = doc.get("spec", {})
        else:
            pod_spec = doc.get("spec", {}).get("template", {}).get("spec", {})

        node_selector = pod_spec.get("nodeSelector", {})
        containers    = pod_spec.get("containers", []) + pod_spec.get("initContainers", [])

        total_limit   = 0
        total_request = 0
        any_gpu       = False
        all_command: list[str] = []
        all_args:    list[str] = []

        for c in containers:
            resources = c.get("resources", {})
            lim = _parse_gpu_int(resources.get("limits",   {}).get("nvidia.com/gpu"))
            req = _parse_gpu_int(resources.get("requests", {}).get("nvidia.com/gpu"))
            if lim is not None:
                total_limit += lim
                any_gpu = True
            if req is not None:
                total_request += req

            cmd = c.get("command", [])
            arg = c.get("args", [])
            all_command.extend(cmd if isinstance(cmd, list) else [str(cmd)])
            all_args.extend(arg if isinstance(arg, list) else [str(arg)])

        workloads.append(K8sWorkload(
            kind          = kind,
            name          = name,
            gpu_limit     = total_limit   if any_gpu          else None,
            gpu_request   = total_request if total_request > 0 else None,
            node_selector = node_selector,
            command       = all_command,
            args          = all_args,
        ))

    return workloads


# ---------------------------------------------------------------------------
# kubectl GPU inventory
# ---------------------------------------------------------------------------

def query_gpu_nodes() -> tuple[list[GPUNode], Optional[str]]:
    """
    Query live GPU node inventory via kubectl.
    Returns (nodes, error_string). error_string is None on success.
    """
    try:
        r = subprocess.run(
            ["kubectl", "get", "nodes", "-o", "json"],
            capture_output=True, text=True, timeout=15,
        )
    except FileNotFoundError:
        return [], "kubectl not found — install kubectl and point KUBECONFIG at your cluster"
    except subprocess.TimeoutExpired:
        return [], "kubectl timed out after 15 s"

    if r.returncode != 0:
        stderr = (r.stderr or r.stdout or "").strip()
        first_line = stderr.splitlines()[0] if stderr else "unknown error"
        return [], f"kubectl get nodes failed: {first_line}"

    try:
        data = json.loads(r.stdout)
    except json.JSONDecodeError as e:
        return [], f"Could not parse kubectl JSON output: {e}"

    nodes = []
    for item in data.get("items", []):
        labels    = item.get("metadata", {}).get("labels", {})
        alloc     = item.get("status",   {}).get("allocatable", {})
        node_name = item.get("metadata", {}).get("name", "unknown")

        try:
            gpu_count = int(alloc.get("nvidia.com/gpu", "0"))
        except ValueError:
            gpu_count = 0

        if gpu_count == 0:
            continue  # CPU-only node, skip

        # VRAM: GPU Operator sets nvidia.com/gpu.memory in MiB
        vram_mib    = 0
        gpu_product = labels.get("nvidia.com/gpu.product", "")

        mem_label = labels.get("nvidia.com/gpu.memory", "")
        if mem_label:
            try:
                vram_mib = int(mem_label)
            except ValueError:
                pass

        # Fallback: parse "80GB" from product name
        if vram_mib == 0 and gpu_product:
            m = re.search(r"(\d+)GB", gpu_product, re.IGNORECASE)
            if m:
                vram_mib = int(m.group(1)) * 1024

        nodes.append(GPUNode(
            name        = node_name,
            gpu_count   = gpu_count,
            vram_mib    = vram_mib,
            gpu_product = gpu_product,
            labels      = labels,
        ))

    return nodes, None


# ---------------------------------------------------------------------------
# Training script analysis
# ---------------------------------------------------------------------------

def _resolve_variable(tree: ast.AST, var_name: str) -> Optional[str]:
    """Try to find the string value of a variable assigned elsewhere in the file."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == var_name:
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return node.value.value
    return None


def detect_model_name(tree: ast.AST) -> Optional[str]:
    """Return the first model name string found in a from_pretrained() call."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_fp = (
            (isinstance(fn, ast.Attribute) and fn.attr == "from_pretrained")
            or (isinstance(fn, ast.Name) and fn.id == "from_pretrained")
        )
        if not is_fp:
            continue

        # Skip tokenizer / processor calls
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
            cls = fn.value.id
            if "Tokenizer" in cls or "Processor" in cls or "Feature" in cls:
                continue

        # First positional arg
        if node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                return arg.value
            if isinstance(arg, ast.Name):
                return _resolve_variable(tree, arg.id)

        # Keyword: pretrained_model_name_or_path or model
        for kw in node.keywords:
            if kw.arg in ("pretrained_model_name_or_path", "model"):
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    return kw.value.value

    return None


def infer_param_billions(model_name: str) -> Optional[float]:
    """Infer parameter count in billions from a model name string."""
    name = model_name.lower()
    if "/" in name:
        name = name.split("/", 1)[1]    # strip org prefix

    for key, params in KNOWN_MODELS.items():
        if key in name:
            return params

    # Regex fallback: "70b", "7.3b", etc.
    m = re.search(r"(\d+(?:\.\d+)?)b", name)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    return None


def detect_dtype(tree: ast.AST) -> str:
    """Detect weight dtype from the script. Returns a key into _DTYPE_BYTES."""
    src = ast.unparse(tree)
    if "load_in_4bit=True" in src:
        return "4bit"
    if "load_in_8bit=True" in src:
        return "8bit"

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for kw in node.keywords:
            if kw.arg != "torch_dtype":
                continue
            val = kw.value
            if isinstance(val, ast.Attribute):
                attr = val.attr.lower()
                if "bfloat16" in attr:
                    return "bf16"
                if "float16" in attr or "half" in attr:
                    return "fp16"
                if "float32" in attr:
                    return "fp32"

    return "fp32"   # worst-case default


def detect_training(tree: ast.AST) -> bool:
    src = ast.unparse(tree)
    return any(ind in src for ind in (
        "Trainer", "SFTTrainer", "TrainingArguments",
        "optimizer.step", "loss.backward", "train_dataset", ".train()",
    ))


def detect_lora(tree: ast.AST) -> bool:
    src = ast.unparse(tree)
    return "LoraConfig" in src or "get_peft_model" in src


def analyze_script(path: Path) -> tuple[Optional[str], str, bool, bool]:
    """
    Parse a Python training script.
    Returns (model_name, dtype, is_training, use_lora).
    """
    try:
        tree = ast.parse(path.read_text())
    except (SyntaxError, OSError):
        return None, "fp32", False, False

    return (
        detect_model_name(tree),
        detect_dtype(tree),
        detect_training(tree),
        detect_lora(tree),
    )


def model_name_from_k8s_args(command: list[str], args: list[str]) -> Optional[str]:
    """Look for --model / --model_name_or_path style flags in k8s command/args."""
    tokens = list(command) + list(args)
    flags = {
        "--model", "--model_name", "--model_name_or_path",
        "--model-name", "--model-name-or-path", "--base_model", "--base-model",
    }
    for i, tok in enumerate(tokens):
        if tok in flags and i + 1 < len(tokens):
            return tokens[i + 1]
        for flag in flags:
            if tok.startswith(flag + "="):
                return tok.split("=", 1)[1]
    return None


def find_script_in_args(command: list[str], args: list[str]) -> Optional[Path]:
    """Try to extract a .py file path from k8s command/args."""
    for tok in list(command) + list(args):
        if tok.endswith(".py"):
            p = Path(tok)
            if p.exists():
                return p
    return None


# ---------------------------------------------------------------------------
# Check helpers
# ---------------------------------------------------------------------------

def check_manifest(workload: K8sWorkload, section: Section):
    """K8S001: GPU resource declarations."""
    if workload.gpu_limit is None:
        section.add(
            name    = "K8S001  GPU limit",
            status  = "ERROR",
            message = f"{workload.kind}/{workload.name}: no nvidia.com/gpu limit set",
            fix     = textwrap.dedent("""\
                Add a resource limit so the scheduler assigns dedicated GPUs:

                    resources:
                      limits:
                        nvidia.com/gpu: "1"
                      requests:
                        nvidia.com/gpu: "1"

                Without this the pod may land on a CPU-only node and crash immediately."""),
        )
    else:
        section.add(
            name    = "K8S001  GPU limit",
            status  = "OK",
            message = f"{workload.kind}/{workload.name}: requests {workload.gpu_limit} GPU(s)",
        )

    if (workload.gpu_limit is not None
            and workload.gpu_request is not None
            and workload.gpu_limit != workload.gpu_request):
        section.add(
            name    = "K8S001a GPU limit vs request",
            status  = "WARN",
            message = (
                f"limit={workload.gpu_limit} != request={workload.gpu_request} "
                f"— GPU allocation is unpredictable when they differ"
            ),
            fix     = "Set limits == requests for GPU resources.",
        )


def filter_nodes_by_selector(
    workload:  K8sWorkload,
    gpu_nodes: list[GPUNode],
    section:   Section,
) -> list[GPUNode]:
    """K8S002: Report GPU inventory and filter by nodeSelector. Returns matching nodes."""
    if not gpu_nodes:
        section.add(
            name    = "K8S002  GPU nodes",
            status  = "WARN",
            message = "No GPU nodes found in cluster",
            fix     = "kubectl get nodes -l nvidia.com/gpu",
        )
        return []

    selector = workload.node_selector
    matching = (
        [n for n in gpu_nodes if all(n.labels.get(k) == v for k, v in selector.items())]
        if selector else gpu_nodes
    )

    if not matching:
        section.add(
            name    = "K8S002  GPU nodes",
            status  = "ERROR",
            message = (
                f"nodeSelector {selector} matches 0 of {len(gpu_nodes)} GPU node(s) "
                f"— job will be stuck Pending"
            ),
            fix     = "kubectl get nodes --show-labels  # verify selector keys/values",
        )
        return []

    # One INFO line per distinct GPU product
    products: dict[str, list[GPUNode]] = {}
    for n in matching:
        products.setdefault(n.gpu_product or "unknown", []).append(n)

    for product, nodes in products.items():
        vram_gib = nodes[0].vram_mib / 1024 if nodes[0].vram_mib else 0
        section.add(
            name    = "K8S002  GPU nodes",
            status  = "INFO",
            message = (
                f"{len(nodes)} node(s)  ·  {product}  "
                f"·  {nodes[0].gpu_count} GPU(s)/node"
                + (f"  ·  {vram_gib:.0f} GiB/GPU" if vram_gib else "  ·  VRAM unknown")
            ),
        )

    return matching


def check_vram_fit(
    workload:  K8sWorkload,
    matching:  list[GPUNode],
    estimate:  ModelEstimate,
    section:   Section,
):
    """K8S003: Compare VRAM estimate against each distinct GPU type in matching nodes."""
    n_gpus = workload.gpu_limit or 1
    seen: set[str] = set()

    for node in matching:
        product = node.gpu_product or "unknown"
        if product in seen:
            continue
        seen.add(product)

        if node.vram_mib == 0:
            section.add(
                name    = "K8S003  VRAM fit",
                status  = "WARN",
                message = (
                    f"{product}: VRAM per GPU unknown — install the NVIDIA GPU Operator "
                    f"or add a nvidia.com/gpu.memory node label"
                ),
            )
            continue

        per_gpu_gib   = node.vram_mib / 1024
        total_vram    = per_gpu_gib * n_gpus
        headroom      = total_vram - estimate.vram_gb

        if headroom < 0:
            weights_current = estimate.param_b * _DTYPE_BYTES.get(estimate.dtype, 2.0)
            weights_4bit    = estimate.param_b * 0.5
            section.add(
                name    = "K8S003  VRAM fit",
                status  = "ERROR",
                message = (
                    f"{product}:  need ~{fmt_gib(estimate.vram_gb)}  but  "
                    f"{n_gpus} × {per_gpu_gib:.0f} GiB = {fmt_gib(total_vram)}  →  "
                    f"{fmt_gib(-headroom)} SHORT"
                ),
                fix     = textwrap.dedent(f"""\
                    Options to close the {fmt_gib(-headroom)} gap:
                      - Request more GPUs (currently {n_gpus}): raise nvidia.com/gpu limit
                      - Switch to 4-bit QLoRA: weights {fmt_gib(weights_current)} → {fmt_gib(weights_4bit)}
                      - Use a smaller model (detected: {estimate.param_b:.0f}B params)
                      - Enable gradient checkpointing to cut activation memory"""),
            )
        elif headroom < total_vram * 0.15:
            section.add(
                name    = "K8S003  VRAM fit",
                status  = "WARN",
                message = (
                    f"{product}:  fits  ({fmt_gib(estimate.vram_gb)} / {fmt_gib(total_vram)})  "
                    f"but only {fmt_gib(headroom)} headroom — likely to OOM under real batch load"
                ),
            )
        else:
            section.add(
                name    = "K8S003  VRAM fit",
                status  = "OK",
                message = (
                    f"{product}:  fits  ({fmt_gib(estimate.vram_gb)} of {fmt_gib(total_vram)})  "
                    f"·  {fmt_gib(headroom)} headroom"
                ),
            )


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def build_manifest_section(workload: K8sWorkload) -> Section:
    s = Section(f"MANIFEST  {workload.kind}/{workload.name}")
    check_manifest(workload, s)
    return s


def build_inventory_section(
    workload:    K8sWorkload,
    gpu_nodes:   list[GPUNode],
    kubectl_err: Optional[str],
) -> tuple[Section, list[GPUNode]]:
    s = Section("GPU INVENTORY  (live kubectl)")

    if kubectl_err:
        s.add(
            name    = "kubectl",
            status  = "WARN",
            message = kubectl_err,
            fix     = "Ensure kubectl is installed and KUBECONFIG points at the target cluster.",
        )
        return s, []

    matching = filter_nodes_by_selector(workload, gpu_nodes, s)
    return s, matching


def build_estimate_section(
    workload:    K8sWorkload,
    script_path: Optional[Path],
    matching:    list[GPUNode],
) -> Section:
    s = Section("MODEL VRAM ESTIMATE")

    model_name:  Optional[str] = None
    dtype:       str  = "fp32"
    is_training: bool = True
    use_lora:    bool = False

    if script_path and script_path.exists():
        model_name, dtype, is_training, use_lora = analyze_script(script_path)
        s.add(name="Script", status="INFO", message=str(script_path))

    if model_name is None:
        model_name = model_name_from_k8s_args(workload.command, workload.args)

    if model_name is None:
        s.add(
            name    = "Model name",
            status  = "WARN",
            message = (
                "Cannot detect model name — pass the training script as an argument "
                "or include --model <name> in the k8s command/args"
            ),
        )
        return s

    param_b = infer_param_billions(model_name)
    if param_b is None:
        s.add(
            name    = "Model size",
            status  = "WARN",
            message = (
                f'"{model_name}" — cannot infer parameter count. '
                f'Model name should contain a size hint like "7b" or "70b".'
            ),
        )
        return s

    vram_gb  = estimate_vram(param_b, dtype, is_training, use_lora)
    estimate = ModelEstimate(
        model_name  = model_name,
        param_b     = param_b,
        dtype       = dtype,
        is_training = is_training,
        use_lora    = use_lora,
        vram_gb     = vram_gb,
    )

    s.add(name="Model",      status="INFO", message=model_name)
    s.add(name="Parameters", status="INFO", message=f"{param_b:.1f}B")
    s.add(name="dtype",      status="INFO", message=dtype)
    s.add(
        name    = "Mode",
        status  = "INFO",
        message = ("training" if is_training else "inference")
                  + (" + LoRA" if use_lora else ""),
    )
    s.add(name="Est. VRAM",  status="INFO", message=fmt_gib(vram_gb))

    if matching:
        check_vram_fit(workload, matching, estimate, s)
    else:
        s.add(
            name    = "VRAM fit",
            status  = "INFO",
            message = "Skipped — no GPU node inventory available",
        )

    return s


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

_STATUS_COLOR = {
    "OK":    "\033[92m",
    "WARN":  "\033[93m",
    "ERROR": "\033[91m",
    "INFO":  "\033[96m",
}
_STATUS_ICON = {"OK": "✓", "WARN": "⚠", "ERROR": "✗", "INFO": "●"}
RESET = "\033[0m"
BOLD  = "\033[1m"
DIM   = "\033[2m"


def format_terminal(sections: list[Section]) -> str:
    lines = [
        f"\n{BOLD}\U0001f52b Firing Pin v0.2 — Kubernetes Validator{RESET}",
        DIM + "─" * 60 + RESET,
    ]

    total_errors = sum(len(s.errors) for s in sections)
    total_warns  = sum(len(s.warnings) for s in sections)

    for section in sections:
        lines.append(f"\n{BOLD}{section.title}{RESET}")
        for p in section.probes:
            color = _STATUS_COLOR.get(p.status, "")
            icon  = _STATUS_ICON.get(p.status, "?")
            lines.append(f"  {color}{icon}{RESET}  {p.message}")
            if p.detail:
                lines.append(f"     {DIM}{p.detail}{RESET}")
            if p.fix and p.status in ("ERROR", "WARN"):
                lines.append(f"     {BOLD}Fix:{RESET}")
                for ln in p.fix.splitlines():
                    lines.append(f"       {ln}")

    lines.append("\n" + DIM + "─" * 60 + RESET)
    if total_errors == 0 and total_warns == 0:
        lines.append(f"{BOLD}\033[92m✓ Clear to launch.{RESET}\n")
    else:
        parts = []
        if total_errors:
            parts.append(f"\033[91m{total_errors} error{'s' if total_errors != 1 else ''}\033[0m")
        if total_warns:
            parts.append(f"\033[93m{total_warns} warning{'s' if total_warns != 1 else ''}\033[0m")
        lines.append(f"{BOLD}Summary:{RESET} {', '.join(parts)}\n")

    return "\n".join(lines)


def format_json(sections: list[Section]) -> str:
    return json.dumps({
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
        ],
    }, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Firing Pin — Kubernetes ML job pre-flight validator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              ./firing_pin_k8s.py job.yaml
              ./firing_pin_k8s.py job.yaml train.py
              ./firing_pin_k8s.py job.yaml train.py --json
              ./firing_pin_k8s.py deployment.yaml configmap.yaml train.py
        """),
    )
    parser.add_argument(
        "files", nargs="+", type=Path,
        help="K8s YAML manifest(s) and optionally a Python training script",
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    args = parser.parse_args()

    if not _YAML_OK:
        print("Error: PyYAML is required.  pip install pyyaml", file=sys.stderr)
        sys.exit(1)

    yaml_paths   = [p for p in args.files if p.suffix in {".yaml", ".yml"}]
    script_paths = [p for p in args.files if p.suffix == ".py"]

    if not yaml_paths:
        print("Error: no YAML file provided.", file=sys.stderr)
        sys.exit(1)

    workloads: list[K8sWorkload] = []
    for yp in yaml_paths:
        if not yp.exists():
            print(f"Error: file not found: {yp}", file=sys.stderr)
            sys.exit(1)
        workloads.extend(parse_k8s_yaml(yp))

    if not workloads:
        print(
            "No Job/Deployment/Pod/StatefulSet/DaemonSet found in the provided YAML(s).",
            file=sys.stderr,
        )
        sys.exit(1)

    gpu_nodes, kubectl_err = query_gpu_nodes()
    script_path = script_paths[0] if script_paths else None

    all_sections: list[Section] = []
    for workload in workloads:
        all_sections.append(build_manifest_section(workload))

        inv_section, matching = build_inventory_section(workload, gpu_nodes, kubectl_err)
        all_sections.append(inv_section)

        all_sections.append(build_estimate_section(workload, script_path, matching))

    if args.json:
        print(format_json(all_sections))
    else:
        print(format_terminal(all_sections))

    sys.exit(0)


if __name__ == "__main__":
    main()
