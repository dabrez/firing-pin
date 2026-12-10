import json
import textwrap

import pytest

import firing_pin as fp

CLEAN = textwrap.dedent("""\
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from peft import prepare_model_for_kbit_training

    set_seed(42)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B")
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.1-8B",
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
""")


def rule_ids(source):
    return {v.rule_id for v in fp.run_checks(source).violations}


def test_clean_script_passes():
    assert rule_ids(CLEAN) == set()


@pytest.mark.parametrize("rule, snippet", [
    ("FP001", 'm = AutoModel.from_pretrained("gpt2", device_map="auto")'),
    ("FP002", 'm = AutoModel.from_pretrained("gpt2", torch_dtype=torch.bfloat16)'),
    ("FP003", 'tok(text, padding="max_length")'),
    ("FP004", "TrainingArguments(remove_unused_columns=False)"),
    ("FP005", "TrainingArguments(fp16=True, bf16=True)"),
    ("FP006", "model.gradient_checkpointing_enable()"),
    ("FP007", 'm = AutoModel.from_pretrained("gpt2", torch_dtype=torch.bfloat16)'),
    ("FP008", "DataLoader(ds, num_workers=0)"),
    ("FP009", 'torch.load("ckpt.pt")'),
    ("FP010", "cfg = BitsAndBytesConfig(load_in_4bit=True)"),
    ("FP011", "x = 1"),
    ("FP012", "model.eval()\nout = model(x)"),
])
def test_rule_fires(rule, snippet):
    assert rule in rule_ids(snippet)


@pytest.mark.parametrize("rule, snippet", [
    ("FP001", 'tok = AutoTokenizer.from_pretrained("gpt2")'),
    ("FP008", "DataLoader(ds, num_workers=4)"),
    ("FP009", 'torch.load("ckpt.pt", weights_only=True)'),
    ("FP012", "model.eval()\nwith torch.no_grad():\n    out = model(x)"),
])
def test_rule_quiet(rule, snippet):
    assert rule not in rule_ids(snippet)


def test_fp16_with_bf16_quantization_is_a_warning():
    src = "cfg = BitsAndBytesConfig(bnb_4bit_compute_dtype=torch.bfloat16)\nTrainingArguments(fp16=True)"
    hits = [v for v in fp.run_checks(src).violations if v.rule_id == "FP005"]
    assert [v.severity for v in hits] == ["WARNING"]


def test_syntax_error_reported_not_raised():
    result = fp.run_checks("def broken(:\n")
    assert [v.rule_id for v in result.violations] == ["FP000"]


def test_notebook_cells_and_magics(tmp_path):
    nb = {"cells": [
        {"cell_type": "markdown", "source": ["# notes"]},
        {"cell_type": "code", "source": ["%pip install peft\n", "!nvidia-smi\n"]},
        {"cell_type": "code", "source": ['torch.load("x.pt")\n']},
    ]}
    path = tmp_path / "train.ipynb"
    path.write_text(json.dumps(nb))

    source = fp.extract_source(path)
    assert "# notes" not in source
    assert "FP009" in rule_ids(source)


def test_json_output_shape(tmp_path):
    out = json.loads(fp.format_json(tmp_path / "t.py", fp.run_checks('torch.load("x")')))
    assert out["warnings"] >= 1
    assert {"rule_id", "severity", "line", "title", "problem", "fix"} <= out["violations"][0].keys()


@pytest.mark.parametrize("snippet", [
    'rank = int(os.environ["RANK"])\ntorch.cuda.set_device(rank)',
    'torch.cuda.set_device(int(os.getenv("RANK")))',
    'model.to(dist.get_rank())',
    'device = torch.device(f"cuda:{int(os.environ.get(\'RANK\', 0))}")',
    'model.cuda(dist.get_rank())',
])
def test_fp013_device_from_global_rank(snippet):
    assert "FP013" in rule_ids(snippet)


@pytest.mark.parametrize("snippet", [
    'local_rank = int(os.environ["LOCAL_RANK"])\ntorch.cuda.set_device(local_rank)',
    'rank = dist.get_rank()\nif rank == 0:\n    model.to("cuda")',
    'x.to(torch.bfloat16)',
])
def test_fp013_quiet_on_local_rank(snippet):
    assert "FP013" not in rule_ids(snippet)
