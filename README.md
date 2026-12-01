# Firing Pin

Pre-flight checks for PyTorch / Hugging Face training jobs. Run it before you
submit to the cluster, so a job that was never going to work fails in seconds
on your laptop instead of after an hour in the queue.

| Tool | Runs on | What it catches |
|---|---|---|
| `firing_pin.py` | anywhere, reads your script | Fine-tuning mistakes in the training code itself (FP32 loads, missing QLoRA setup, dtype conflicts, …) |
| `firing_pin_launch.py` | anywhere, reads your job file | Multi-node launch mistakes: world size, rank and GPU-count mismatches between the scheduler (`#SBATCH`, or a Kubernetes Job) and `torchrun` |
| `firing_pin_env.py` | the GPU node | Broken CUDA/PyTorch installs, missing packages, SLURM GPU mismatches, models that won't fit in VRAM |
| `firing_pin_nccl.py` | every rank of the job | Nodes that can't reach each other: one real all-reduce across all ranks, with a timeout instead of a hang |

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
| FP013 | error | GPU chosen by global `RANK` / `get_rank()` instead of `LOCAL_RANK` (breaks on the second node) |

## Launch config checker

```
./firing_pin_launch.py job.sbatch
./firing_pin_launch.py job.yaml        # Kubernetes Job or Kubeflow PyTorchJob
./firing_pin_launch.py job.sbatch --json
```

Reads the `#SBATCH` header (stopping at the first command, as `sbatch` does),
expands the SLURM variables and `$((...))` arithmetic it can resolve, and finds
each `torchrun`, `python -m torch.distributed.run` or `srun python` line. From
that it works out how many nodes, processes and GPUs the job really gets.

| Rule | Severity | Flags |
|---|---|---|
| FPL000 | warning | No launch command found |
| FPL001 | error | `torchrun --nnodes` doesn't match the nodes allocated |
| FPL002 | error / warning | More processes per node than GPUs (error), or GPUs left idle (warning) |
| FPL003 | error | Multi-node job runs `torchrun` without `srun`, so only the first node starts it |
| FPL004 | error | `srun` starts several `torchrun` copies per node, multiplying the world size |
| FPL005 | error / warning | `WORLD_SIZE` or `RANK` hard-coded in the job file |
| FPL006 | error | Multi-node job with no rendezvous endpoint, or with `--standalone` |
| FPL007 | error | Constant `--node_rank` on a multi-node job |
| FPL009 | warning | Deprecated `torch.distributed.launch` |
| FPK001 | error | Multi-pod Job that isn't `completionMode: Indexed`, or whose `completions` and `parallelism` differ |
| FPK002 | error / warning | Indexed Job pods can't resolve each other: no `subdomain`, the Service isn't headless, or it isn't in the file |
| FPK003 | error | PyTorchJob Master and Worker ask for different GPU counts |

### Kubernetes (Nautilus and other clusters)

YAML manifests go through the same checks, with each pod counted as a node and
its `nvidia.com/gpu` limit as the GPUs per node. Firing Pin reads:

- `batch/v1` Jobs (Indexed Jobs for multi-node): pod count from `parallelism`, the container's `env`, and its `command` / `args`,
  including `$(VAR)` substitution and `bash -c` scripts. Env vars set with
  `valueFrom` (like the job completion index) count as per-pod values.
- Kubeflow `PyTorchJob`s, where the training operator supplies the rendezvous,
  `--nnodes` and `nprocPerNode`.

Multi-document files are fine; a headless Service in the same file is matched to
the Job's `subdomain`. It reads the manifest only and doesn't contact the
cluster. Needs PyYAML.

`examples/` has broken and fixed versions of a two-node job for each scheduler:

```
./firing_pin_launch.py examples/multinode_broken.sbatch   # 6 errors
./firing_pin_launch.py examples/multinode_good.sbatch     # clean
./firing_pin_launch.py examples/indexed_job_broken.yaml   # 5 errors
./firing_pin_launch.py examples/indexed_job_good.yaml     # clean
```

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

## Collective smoke test

`firing_pin_env.py` only checks that NCCL is installed. `firing_pin_nccl.py`
checks that it works across your nodes: launch it exactly the way you launch
training, as the step before it.

```
srun torchrun --nnodes=$SLURM_NNODES --nproc_per_node=gpu \
    --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 \
    firing_pin_nccl.py --expect-world-size 8 || exit 1

srun torchrun ... train.py
```

It also runs under plain `srun python3 firing_pin_nccl.py` (one task per GPU,
with `MASTER_ADDR` / `MASTER_PORT` exported). Each rank:

1. joins the process group,
2. all-reduces `rank + 1` and checks every rank got `n(n+1)/2`,
3. reports its host, local rank and GPU, so rank 0 can spot uneven nodes, gaps
   in local ranks, or two ranks on one GPU,
4. times a 64 MB all-reduce (`--size-mb`, `0` to skip) and reports bus
   bandwidth the way nccl-tests does, `algbw × 2(n-1)/n`.

NCCL hangs rather than failing, so every stage runs under a watchdog
(`--timeout`, default 120 s). A rank that waits too long prints which stage it
was stuck in, with the usual causes, and exits 2. Exit codes: 0 pass, 1 a check
failed, 2 timeout. `--backend gloo` runs the same test on CPU, which is how the
test suite exercises it.

## Limits

- The launch checker reads the job file, not the cluster. It can't tell
  whether a partition really has the GPUs you asked for, and values it can't
  resolve (say `--nnodes=$(my_script)`) are reported rather than guessed.
  Kubernetes line numbers are found by text search and can point at the
  wrong line in files with several similar workloads.
- The linter is heuristic. Several rules match on source text, so a rule can
  fire on a comment or miss a pattern spread across modules.
- The collective test is tested on CPU with gloo across local processes. The
  NCCL path is the same code with `cuda` tensors, but it needs a real
  multi-GPU, multi-node allocation to exercise fully.
- The memory estimate is a floor (batch size 1, sequence length 512), not a
  profile.
- Both tools are advisory and exit 0.

## Tests

```
python3 -m pytest
```

The tests run without a GPU: the probe tests swap in a fake `torch` module,
and the collective tests run 2 to 4 gloo processes on CPU (skipped if `torch`
isn't installed).
