#!/usr/bin/env python3
"""
Firing Pin v0.2
Pre-flight validator for PyTorch/HuggingFace training jobs.
Feed it your script or notebook before you put it on the cluster.

Usage:
    ./firing_pin.py train.py
    ./firing_pin.py notebook.ipynb
    ./firing_pin.py train.py --json
"""

import ast
import sys
import json
import argparse
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class Violation:
    rule_id:  str
    severity: str          # "ERROR" | "WARNING"
    line:     Optional[int]
    title:    str
    problem:  str
    fix:      str


@dataclass
class CheckResult:
    violations: list[Violation] = field(default_factory=list)

    def add(self, **kwargs):
        self.violations.append(Violation(**kwargs))

    @property
    def errors(self):
        return [v for v in self.violations if v.severity == "ERROR"]

    @property
    def warnings(self):
        return [v for v in self.violations if v.severity == "WARNING"]


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------

def get_kwarg(call: ast.Call, name: str) -> Optional[ast.expr]:
    """Return the AST node for a keyword argument in a Call node, or None."""
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def get_string_value(node: ast.expr) -> Optional[str]:
    """Extract a string literal value from an AST node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def get_bool_value(node: ast.expr) -> Optional[bool]:
    """Extract a bool literal value from an AST node."""
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    return None


def is_name_or_attr(node: ast.expr, *names: str) -> bool:
    """Check if a node is one of the given names (handles bare names and attr access)."""
    if isinstance(node, ast.Name):
        return node.id in names
    if isinstance(node, ast.Attribute):
        return node.attr in names
    return False


def find_calls(tree: ast.AST, func_names: set[str]) -> list[ast.Call]:
    """Find all Call nodes whose function name matches any of func_names."""
    results = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in func_names:
            results.append(node)
        elif isinstance(fn, ast.Attribute) and fn.attr in func_names:
            results.append(node)
    return results


def names_in_scope(tree: ast.AST) -> set[str]:
    """Collect all names assigned or imported anywhere in the tree."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return names


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def is_tokenizer_call(call: ast.Call) -> bool:
    """Heuristic: skip from_pretrained calls on Tokenizer classes."""
    fn = call.func
    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
        if "Tokenizer" in fn.value.id:
            return True
    return False


def check_fp32_model_load(tree: ast.AST, result: CheckResult):
    """
    FP001 — from_pretrained() called without torch_dtype.
    Default is FP32 which doubles weight memory vs BF16.
    """
    for call in find_calls(tree, {"from_pretrained"}):
        if is_tokenizer_call(call):
            continue
        dtype_kwarg = get_kwarg(call, "torch_dtype")
        if dtype_kwarg is None:
            result.add(
                rule_id  = "FP001",
                severity = "ERROR",
                line     = call.lineno,
                title    = "Model loaded in FP32 (torch_dtype not set)",
                problem  = (
                    "from_pretrained() defaults to FP32 when torch_dtype is omitted. "
                    "For a 7B model that's ~28 GB just for weights — likely more than "
                    "your entire node budget."
                ),
                fix      = textwrap.dedent("""\
                    Add torch_dtype=torch.bfloat16 (preferred on Ampere+) or torch.float16:

                        model = AutoModelForCausalLM.from_pretrained(
                            model_name,
                            torch_dtype=torch.bfloat16,
                            device_map="auto",
                        )

                    For 7B+ models also add a BitsAndBytesConfig (see FP002)."""),
            )


def check_missing_qlora(tree: ast.AST, result: CheckResult):
    """
    FP002 — from_pretrained() called without quantization_config.
    Flag when there's no BitsAndBytesConfig anywhere in the file.
    """
    all_names = names_in_scope(tree)
    has_bnb   = (
        "BitsAndBytesConfig" in all_names
        or any(
            isinstance(n, ast.ImportFrom) and "BitsAndBytesConfig" in
            [a.name for a in n.names]
            for n in ast.walk(tree)
        )
    )
    if has_bnb:
        return  # they've at least set it up

    pretrained_calls = find_calls(tree, {"from_pretrained"})
    if not pretrained_calls:
        return

    # Only fire if there's an obvious model load (not just a tokenizer)
    model_loads = [
        c for c in pretrained_calls
        if any(
            kw.arg == "quantization_config" for kw in c.keywords
        ) is False
    ]

    if model_loads:
        result.add(
            rule_id  = "FP002",
            severity = "WARNING",
            line     = model_loads[0].lineno,
            title    = "No QLoRA quantization config found",
            problem  = (
                "BitsAndBytesConfig is not used anywhere in this file. "
                "Without 4-bit quantization, fine-tuning a 7B model needs ~60 GB "
                "of VRAM (weights + optimizer states). With QLoRA it fits in 16 GB."
            ),
            fix      = textwrap.dedent("""\
                Add a BitsAndBytesConfig and pass it to from_pretrained:

                    from transformers import BitsAndBytesConfig

                    bnb_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                    )

                    model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        quantization_config=bnb_config,
                        device_map="auto",
                        torch_dtype=torch.bfloat16,
                    )"""),
        )


def check_padding_max_length(tree: ast.AST, result: CheckResult):
    """
    FP003 — padding="max_length" passed to tokenizer outside SFTTrainer.
    Wastes memory by padding every sample to the maximum length unconditionally.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        padding_kw = get_kwarg(node, "padding")
        if padding_kw is None:
            continue
        val = get_string_value(padding_kw)
        if val == "max_length":
            result.add(
                rule_id  = "FP003",
                severity = "WARNING",
                line     = node.lineno,
                title    = 'padding="max_length" pads every sample to full sequence length',
                problem  = (
                    'padding="max_length" forces every sample to max_seq_length tokens '
                    "regardless of actual content. On a dataset of short examples this "
                    "can inflate activation memory 3-5x for zero benefit."
                ),
                fix      = textwrap.dedent("""\
                    If you're using SFTTrainer, remove manual tokenization entirely —
                    SFTTrainer handles it with dynamic padding automatically:

                        trainer = SFTTrainer(
                            model=model,
                            train_dataset=raw_dataset,   # NOT pre-tokenized
                            dataset_text_field="text",
                            max_seq_length=128,
                            ...
                        )

                    If you need manual tokenization, use padding=True (dynamic):

                        tokenizer(text, truncation=True, padding=True)"""),
            )


def check_remove_unused_columns(tree: ast.AST, result: CheckResult):
    """
    FP004 — remove_unused_columns=False in TrainingArguments.
    Keeps dead dataset columns in memory throughout training.
    """
    for call in find_calls(tree, {"TrainingArguments"}):
        kw = get_kwarg(call, "remove_unused_columns")
        if kw is not None and get_bool_value(kw) is False:
            result.add(
                rule_id  = "FP004",
                severity = "WARNING",
                line     = call.lineno,
                title    = "remove_unused_columns=False keeps dead columns in GPU memory",
                problem  = (
                    "Setting remove_unused_columns=False tells the Trainer to keep ALL "
                    "dataset columns in memory during training, including ones the model "
                    "never uses. On large datasets this is pure waste."
                ),
                fix      = textwrap.dedent("""\
                    Remove the argument entirely (default is True) or set it explicitly:

                        training_args = TrainingArguments(
                            ...
                            # remove_unused_columns=False  <-- delete this line
                        )

                    If you genuinely need a custom column, preprocess it into
                    input_ids/attention_mask/labels before training instead."""),
            )


def check_fp16_bf16_conflict(tree: ast.AST, result: CheckResult):
    """
    FP005 — fp16=True alongside bfloat16 quantization or torch_dtype=bfloat16.
    Mixed precision dtype conflict causes silent precision loss.
    """
    training_args_calls = find_calls(tree, {"TrainingArguments"})
    for call in training_args_calls:
        fp16_kw = get_kwarg(call, "fp16")
        bf16_kw = get_kwarg(call, "bf16")

        fp16_on = fp16_kw is not None and get_bool_value(fp16_kw) is True
        bf16_on = bf16_kw is not None and get_bool_value(bf16_kw) is True

        if fp16_on and bf16_on:
            result.add(
                rule_id  = "FP005",
                severity = "ERROR",
                line     = call.lineno,
                title    = "fp16=True and bf16=True are mutually exclusive",
                problem  = (
                    "Both fp16 and bf16 are enabled in TrainingArguments. "
                    "These are mutually exclusive — the Trainer will raise an error "
                    "or silently use the wrong dtype."
                ),
                fix      = textwrap.dedent("""\
                    On Ampere GPUs (A100, A30, RTX 3090+) prefer bf16 — it has a wider
                    dynamic range and doesn't need loss scaling:

                        training_args = TrainingArguments(
                            fp16=False,   # or just omit it
                            bf16=True,
                            ...
                        )

                    On older GPUs (V100, T4) use fp16=True, bf16=False."""),
            )
        elif fp16_on:
            # Check if the file also uses bfloat16 anywhere (e.g. bnb_config)
            src = ast.unparse(tree)
            if "bfloat16" in src or "BitsAndBytesConfig" in src:
                result.add(
                    rule_id  = "FP005",
                    severity = "WARNING",
                    line     = call.lineno,
                    title    = "fp16=True with bfloat16 quantization may cause dtype mismatch",
                    problem  = (
                        "fp16=True is set in TrainingArguments but bfloat16 is used "
                        "elsewhere (likely in BitsAndBytesConfig or torch_dtype). "
                        "Mismatched dtypes cause silent precision loss and can destabilize training."
                    ),
                    fix      = textwrap.dedent("""\
                        Switch TrainingArguments to bf16 to match your quantization config:

                            training_args = TrainingArguments(
                                fp16=False,
                                bf16=True,
                                ...
                            )"""),
                )


def check_use_cache_with_gradient_checkpointing(tree: ast.AST, result: CheckResult):
    """
    FP006 — gradient_checkpointing enabled without disabling use_cache.
    KV cache and gradient checkpointing are incompatible; HF will warn but not error.
    """
    src = ast.unparse(tree)
    has_grad_ckpt = (
        "gradient_checkpointing_enable" in src
        or "gradient_checkpointing=True" in src
    )
    has_use_cache_false = "use_cache = False" in src or "use_cache=False" in src

    if has_grad_ckpt and not has_use_cache_false:
        # Find the line of gradient_checkpointing_enable for reporting
        line = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "gradient_checkpointing_enable":
                    line = node.lineno
                    break

        result.add(
            rule_id  = "FP006",
            severity = "WARNING",
            line     = line,
            title    = "gradient_checkpointing enabled but use_cache not disabled",
            problem  = (
                "gradient_checkpointing and the KV cache (use_cache=True) are "
                "incompatible. HuggingFace will emit a warning and disable the cache "
                "anyway, but being explicit avoids confusion and the warning spam."
            ),
            fix      = textwrap.dedent("""\
                Disable use_cache explicitly after loading the model:

                    model.gradient_checkpointing_enable()
                    model.config.use_cache = False   # <-- add this line"""),
        )


def check_no_device_map(tree: ast.AST, result: CheckResult):
    """
    FP007 — from_pretrained() without device_map on a multi-GPU node.
    Without device_map, the whole model lands on cuda:0 and OOMs instantly.
    Skip if merge_and_unload is present — intentional for adapter merging.
    """
    src = ast.unparse(tree)
    if "merge_and_unload" in src:
        return  # merge pattern intentionally loads without device_map

    for call in find_calls(tree, {"from_pretrained"}):
        if is_tokenizer_call(call):
            continue
        if get_kwarg(call, "device_map") is None:
            result.add(
                rule_id  = "FP007",
                severity = "WARNING",
                line     = call.lineno,
                title    = "device_map not set — model may load entirely onto cuda:0",
                problem  = (
                    "Without device_map, HuggingFace loads the entire model onto a single "
                    "GPU. On a multi-GPU node this wastes all other GPUs. On a single-GPU "
                    "node it can OOM immediately if the model is large."
                ),
                fix      = textwrap.dedent("""\
                    Add device_map=\"auto\" to let HuggingFace shard across available GPUs:

                        model = AutoModelForCausalLM.from_pretrained(
                            model_name,
                            device_map="auto",
                            ...
                        )"""),
            )


def check_dataloader_num_workers(tree: ast.AST, result: CheckResult):
    """
    FP008 — DataLoader called with num_workers=0 (explicit).
    Leaves the GPU starved waiting on a single CPU core for batches.
    """
    for call in find_calls(tree, {"DataLoader"}):
        kw = get_kwarg(call, "num_workers")
        if kw is None:
            continue
        if isinstance(kw, ast.Constant) and kw.value == 0:
            result.add(
                rule_id  = "FP008",
                severity = "WARNING",
                line     = call.lineno,
                title    = "DataLoader num_workers=0 — GPU will stall waiting on CPU",
                problem  = (
                    "num_workers=0 runs data loading on the main process, blocking the "
                    "training loop while batches are prepared. The GPU sits idle between "
                    "every step. Even num_workers=2 typically eliminates the bottleneck."
                ),
                fix      = textwrap.dedent("""\
                    Set num_workers to at least 2, and add pin_memory=True when using CUDA:

                        DataLoader(
                            dataset,
                            batch_size=32,
                            num_workers=4,    # rule of thumb: 4 per GPU
                            pin_memory=True,  # faster CPU→GPU transfer
                        )"""),
            )


def check_torch_load_weights_only(tree: ast.AST, result: CheckResult):
    """
    FP009 — torch.load() without weights_only=True.
    Unpickling arbitrary files is a code-execution vector and will be deprecated.
    """
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        # Match torch.load(...)
        is_torch_load = (
            isinstance(fn, ast.Attribute)
            and fn.attr == "load"
            and isinstance(fn.value, ast.Name)
            and fn.value.id == "torch"
        )
        if not is_torch_load:
            continue
        kw = get_kwarg(node, "weights_only")
        if kw is None or get_bool_value(kw) is not True:
            result.add(
                rule_id  = "FP009",
                severity = "WARNING",
                line     = node.lineno,
                title    = "torch.load() without weights_only=True",
                problem  = (
                    "torch.load() uses pickle by default, which can execute arbitrary code "
                    "in a malicious checkpoint. PyTorch will make weights_only=True the "
                    "default in a future release; omitting it today triggers a FutureWarning "
                    "and is a security risk when loading third-party checkpoints."
                ),
                fix      = textwrap.dedent("""\
                    Pass weights_only=True for any checkpoint that contains only tensors:

                        state_dict = torch.load("checkpoint.pt", weights_only=True)

                    If your checkpoint contains non-tensor objects (custom classes, etc.),
                    you must load from a source you trust explicitly."""),
            )


def check_qlora_prepare_missing(tree: ast.AST, result: CheckResult):
    """
    FP010 — BitsAndBytesConfig used but prepare_model_for_kbit_training() not called.
    Without it, layer norms stay in the wrong dtype and LoRA adapters may not train.
    """
    src = ast.unparse(tree)
    has_bnb = "BitsAndBytesConfig" in src
    has_prepare = "prepare_model_for_kbit_training" in src

    if has_bnb and not has_prepare:
        # Find the line of from_pretrained to anchor the report
        line = None
        for call in find_calls(tree, {"from_pretrained"}):
            if not is_tokenizer_call(call):
                line = call.lineno
                break

        result.add(
            rule_id  = "FP010",
            severity = "ERROR",
            line     = line,
            title    = "BitsAndBytesConfig used but prepare_model_for_kbit_training() not called",
            problem  = (
                "When loading a model with 4-bit quantization, layer norms and output "
                "embeddings are kept in FP32. prepare_model_for_kbit_training() casts "
                "them to the correct dtype and enables gradient checkpointing safely. "
                "Without it, LoRA adapters may not receive gradients at all."
            ),
            fix      = textwrap.dedent("""\
                Call prepare_model_for_kbit_training immediately after from_pretrained:

                    from peft import prepare_model_for_kbit_training

                    model = AutoModelForCausalLM.from_pretrained(
                        model_name,
                        quantization_config=bnb_config,
                        device_map="auto",
                    )
                    model = prepare_model_for_kbit_training(model)  # <-- required
                    model = get_peft_model(model, lora_config)"""),
        )


def check_no_manual_seed(tree: ast.AST, result: CheckResult):
    """
    FP011 — No torch.manual_seed() anywhere in the file.
    Without a fixed seed, runs are non-reproducible across restarts.
    """
    src = ast.unparse(tree)
    # Accept torch.manual_seed, set_seed (HF), pl.seed_everything, etc.
    has_seed = (
        "manual_seed" in src
        or "set_seed" in src
        or "seed_everything" in src
        or "random.seed" in src
    )
    if not has_seed:
        result.add(
            rule_id  = "FP011",
            severity = "WARNING",
            line     = None,
            title    = "No random seed set — runs are non-reproducible",
            problem  = (
                "No call to torch.manual_seed() (or equivalent) was found. Without a "
                "fixed seed, weight initialization, dropout, and data shuffling differ "
                "every run, making it impossible to reproduce results or bisect regressions."
            ),
            fix      = textwrap.dedent("""\
                Set seeds at the top of your script before any model or data code:

                    import torch, random, numpy as np

                    SEED = 42
                    torch.manual_seed(SEED)
                    torch.cuda.manual_seed_all(SEED)
                    random.seed(SEED)
                    np.random.seed(SEED)

                    # HuggingFace convenience wrapper (does all of the above):
                    from transformers import set_seed
                    set_seed(42)"""),
        )


def check_eval_without_no_grad(tree: ast.AST, result: CheckResult):
    """
    FP012 — model.eval() present but torch.no_grad() absent.
    eval() disables dropout/BN but does NOT stop gradient tracking — VRAM is wasted.
    """
    src = ast.unparse(tree)
    has_eval = ".eval()" in src
    has_no_grad = "no_grad" in src or "inference_mode" in src

    if has_eval and not has_no_grad:
        # Find the line of the .eval() call
        line = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "eval":
                    line = node.lineno
                    break

        result.add(
            rule_id  = "FP012",
            severity = "WARNING",
            line     = line,
            title    = "model.eval() called but torch.no_grad() is missing",
            problem  = (
                "model.eval() switches BatchNorm and Dropout to inference mode but does "
                "not stop PyTorch from building the computation graph. Every forward pass "
                "still allocates gradient buffers, wasting VRAM and slowing inference. "
                "For a 7B model this can cost 10–20 GB of unnecessary allocations."
            ),
            fix      = textwrap.dedent("""\
                Wrap evaluation or inference code in a no_grad context:

                    model.eval()
                    with torch.no_grad():          # or torch.inference_mode()
                        outputs = model(**inputs)

                    # torch.inference_mode() is strictly faster — prefer it for inference."""),
        )


def _reads_global_rank(node: ast.AST) -> bool:
    """True if the expression reads the global rank: os.environ["RANK"],
    os.getenv("RANK"), os.environ.get("RANK") or dist.get_rank()."""
    for n in ast.walk(node):
        if isinstance(n, ast.Subscript) and get_string_value(n.slice) == "RANK":
            return True
        if isinstance(n, ast.Call):
            fn = n.func
            if (isinstance(fn, ast.Attribute) and fn.attr in ("getenv", "get")
                    and n.args and get_string_value(n.args[0]) == "RANK"):
                return True
            if isinstance(fn, (ast.Attribute, ast.Name)) and is_name_or_attr(fn, "get_rank") \
                    and not n.args:
                return True
    return False


def check_device_from_global_rank(tree: ast.AST, result: CheckResult):
    """
    FP013 — GPU index taken from the global rank instead of LOCAL_RANK.
    Works on one node, then fails with 'invalid device ordinal' on the second.
    """
    # Names assigned from the global rank, e.g. rank = int(os.environ["RANK"])
    rank_names = {
        t.id
        for n in ast.walk(tree) if isinstance(n, ast.Assign) and _reads_global_rank(n.value)
        for t in n.targets if isinstance(t, ast.Name)
    }

    def uses_rank(expr: ast.AST) -> bool:
        return _reads_global_rank(expr) or any(
            isinstance(n, ast.Name) and n.id in rank_names for n in ast.walk(expr))

    for call in find_calls(tree, {"set_device", "device", "to", "cuda"}):
        fn = call.func
        if isinstance(fn, ast.Attribute) and fn.attr == "device" and not (
                isinstance(fn.value, ast.Name) and fn.value.id == "torch"):
            continue    # only torch.device(...)
        args = list(call.args) + [kw.value for kw in call.keywords if kw.arg == "device"]
        if not any(uses_rank(a) for a in args):
            continue
        result.add(
            rule_id  = "FP013",
            severity = "ERROR",
            line     = call.lineno,
            title    = "GPU picked by global RANK instead of LOCAL_RANK",
            problem  = (
                "RANK counts processes across all nodes, so on the second node it runs "
                "past the GPUs that node has (rank 8 on a 4-GPU node) and CUDA fails with "
                "'invalid device ordinal'. It works on one node, which is why it slips "
                "through testing."
            ),
            fix      = textwrap.dedent("""\
                Index GPUs by the process's rank on its own node:

                    local_rank = int(os.environ["LOCAL_RANK"])
                    torch.cuda.set_device(local_rank)
                    model.to(f"cuda:{local_rank}")"""),
        )


# ---------------------------------------------------------------------------
# Rule registry
# ---------------------------------------------------------------------------

RULES = [
    check_fp32_model_load,
    check_missing_qlora,
    check_padding_max_length,
    check_remove_unused_columns,
    check_fp16_bf16_conflict,
    check_use_cache_with_gradient_checkpointing,
    check_no_device_map,
    check_dataloader_num_workers,
    check_torch_load_weights_only,
    check_qlora_prepare_missing,
    check_no_manual_seed,
    check_eval_without_no_grad,
    check_device_from_global_rank,
]


# ---------------------------------------------------------------------------
# Source extraction
# ---------------------------------------------------------------------------

def strip_ipython_magics(source: str) -> str:
    """
    Remove IPython magic lines (%pip, %conda, !cmd, %%magic) so the
    remaining source is valid Python that ast.parse can handle.
    """
    cleaned = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            cleaned.append(f"# [magic removed] {line}")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def extract_source_from_notebook(path: Path) -> str:
    """Concatenate all code cells from a .ipynb file into a single source string."""
    with open(path) as f:
        nb = json.load(f)
    lines = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            lines.append("".join(cell["source"]))
    raw = "\n".join(lines)
    return strip_ipython_magics(raw)


def extract_source(path: Path) -> str:
    if path.suffix == ".ipynb":
        return extract_source_from_notebook(path)
    return strip_ipython_magics(path.read_text())


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_checks(source: str) -> CheckResult:
    result = CheckResult()
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        result.add(
            rule_id  = "FP000",
            severity = "ERROR",
            line     = e.lineno,
            title    = "Syntax error — file could not be parsed",
            problem  = str(e),
            fix      = "Fix the syntax error above before running Firing Pin.",
        )
        return result

    for rule in RULES:
        rule(tree, result)

    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

SEVERITY_COLOR = {
    "ERROR":   "\033[91m",   # red
    "WARNING": "\033[93m",   # yellow
}
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
CYAN   = "\033[96m"
DIM    = "\033[2m"


def format_terminal(path: Path, result: CheckResult) -> str:
    lines = []
    lines.append(f"\n{BOLD}🔫 Firing Pin v0.2{RESET}  —  {path}")
    lines.append(DIM + "─" * 60 + RESET)

    if not result.violations:
        lines.append(f"\n{GREEN}{BOLD}✓ All checks passed. Clear to launch.{RESET}\n")
        return "\n".join(lines)

    for v in result.violations:
        color  = SEVERITY_COLOR.get(v.severity, "")
        loc    = f"line {v.line}" if v.line else "file"
        lines.append(f"\n{color}{BOLD}[{v.rule_id}] {v.severity}{RESET}  {DIM}{loc}{RESET}")
        lines.append(f"{BOLD}{v.title}{RESET}")
        lines.append(f"\n  {CYAN}Problem:{RESET}")
        for l in textwrap.wrap(v.problem, width=72):
            lines.append(f"    {l}")
        lines.append(f"\n  {CYAN}Fix:{RESET}")
        for l in v.fix.splitlines():
            lines.append(f"    {l}")
        lines.append(DIM + "  " + "─" * 56 + RESET)

    e = len(result.errors)
    w = len(result.warnings)
    summary_parts = []
    if e:
        summary_parts.append(f"\033[91m{e} error{'s' if e != 1 else ''}\033[0m")
    if w:
        summary_parts.append(f"\033[93m{w} warning{'s' if w != 1 else ''}\033[0m")
    lines.append(f"\n{BOLD}Summary:{RESET} {', '.join(summary_parts)} found in {path.name}\n")

    return "\n".join(lines)


def format_json(path: Path, result: CheckResult) -> str:
    return json.dumps({
        "file": str(path),
        "errors":   len(result.errors),
        "warnings": len(result.warnings),
        "violations": [
            {
                "rule_id":  v.rule_id,
                "severity": v.severity,
                "line":     v.line,
                "title":    v.title,
                "problem":  v.problem,
                "fix":      v.fix,
            }
            for v in result.violations
        ],
    }, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Firing Pin — pre-flight validator for GPU training jobs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              ./firing_pin.py train.py
              ./firing_pin.py notebook.ipynb
              ./firing_pin.py train.py --json
        """),
    )
    parser.add_argument("file", type=Path, help="Python script or Jupyter notebook to validate")
    parser.add_argument("--json", action="store_true", help="Output as JSON instead of human-readable")
    args = parser.parse_args()

    if not args.file.exists():
        print(f"Error: file not found: {args.file}", file=sys.stderr)
        sys.exit(1)

    if args.file.suffix not in {".py", ".ipynb"}:
        print(f"Error: unsupported file type '{args.file.suffix}'. Use .py or .ipynb", file=sys.stderr)
        sys.exit(1)

    source = extract_source(args.file)
    result = run_checks(source)

    if args.json:
        print(format_json(args.file, result))
    else:
        print(format_terminal(args.file, result))

    # Advisory only — always exit 0
    sys.exit(0)


if __name__ == "__main__":
    main()
