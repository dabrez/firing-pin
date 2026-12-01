# Firing Pin

Pre-flight checks for PyTorch / Hugging Face training jobs. Run it before you
submit to the cluster, so a job that was never going to work fails in seconds
on your laptop instead of after an hour in the queue.

Firing Pin has two parts:

| Tool | Runs on | What it catches |
|---|---|---|
| `firing_pin.py` | anywhere, reads your script | Fine-tuning mistakes in the training code itself (FP32 loads, missing QLoRA setup, dtype conflicts, …) |
| `firing_pin_env.py` | the GPU node | Broken CUDA/PyTorch installs, missing packages, SLURM GPU mismatches, models that won't fit in VRAM |

Each is a single file of standard-library Python. The node probe also imports
the `torch` your job already uses.

## Script linter

```
./firing_pin.py train.py
./firing_pin.py notebook.ipynb
./firing_pin.py train.py --json
```

The linter parses the script (or every code cell of a notebook, with IPython
magics stripped) with `ast` and never runs it.

| Rule | Severity | Flags |
|---|---|---|
| FP000 | error | File doesn't parse |
| FP001 | error | `from_pretrained()` without `torch_dtype` (loads FP32) |
| FP002 | warning | No `BitsAndBytesConfig` anywhere in the file |
| FP003 | warning | `padding="max_length"` |
| FP004 | warning | `remove_unused_columns=False` |
| FP005 | error / warning | `fp16` and `bf16` both on, or `fp16` alongside bfloat16 quantization |
| FP006 | warning | Gradient checkpointing without `use_cache = False` |
| FP007 | warning | `from_pretrained()` without `device_map` |
| FP008 | warning | `DataLoader(num_workers=0)` |
| FP009 | warning | `torch.load()` without `weights_only=True` |
| FP010 | error | 4-bit config without `prepare_model_for_kbit_training()` |
| FP011 | warning | No random seed set |
| FP012 | warning | `model.eval()` with no `no_grad` / `inference_mode` |

## Node probe

Run on the node the job will use, inside the allocation if you're on SLURM:

```
python3 firing_pin_env.py
python3 firing_pin_env.py --model-size 13b --dtype 4bit --training
python3 firing_pin_env.py --json
```

It reports the Python/PyTorch/CUDA/cuDNN versions and checks they agree, lists
each GPU, checks the fine-tuning packages (and that bitsandbytes' CUDA kernels
actually run), and checks that NCCL is available. Inside a SLURM job it compares
the GPUs SLURM allocated with the GPUs PyTorch can see, and on multi-node jobs
checks that `MASTER_ADDR` / `MASTER_PORT` are set.

With `--model-size`, it estimates weights + LoRA adapters + AdamW states +
activations and compares the total with the node's VRAM.

## Limits

- The linter is heuristic. Several rules match on source text, so a rule can
  fire on a comment or miss a pattern spread across modules.
- The memory estimate is a floor (batch size 1, sequence length 512), not a
  profile.
- Both tools are advisory and exit 0.

## Tests

```
python3 -m pytest
```

The tests run without a GPU: the probe tests swap in a fake `torch` module.
