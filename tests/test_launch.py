import textwrap
from pathlib import Path

import pytest

import firing_pin_launch as fl

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def check(script):
    spec = fl.parse_slurm_script(textwrap.dedent(script))
    return spec, fl.check_launch(spec)


def ids(result, severity=None):
    return sorted(v.rule_id for v in result.violations
                  if severity is None or v.severity == severity)


HEADER = """\
    #!/bin/bash
    #SBATCH --nodes=2
    #SBATCH --ntasks-per-node=1
    #SBATCH --gres=gpu:a100:4
    export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
    """


# --- parsing -----------------------------------------------------------------

def test_reads_sbatch_resources():
    spec, _ = check(HEADER + "srun torchrun --nnodes=2 --nproc_per_node=4 train.py\n")
    assert (spec.nodes, spec.tasks_per_node, spec.gpus_per_node) == (2, 1, 4)
    assert "MASTER_ADDR" in spec.env


@pytest.mark.parametrize("directive, gpus", [
    ("--gres=gpu:8", 8),
    ("--gres=gpu", 1),
    ("--gpus-per-node=a100:2", 2),
    ("-N 2 --gpus=8", 4),
])
def test_gpu_directives(directive, gpus):
    spec = fl.parse_slurm_script(f"#SBATCH -N 2\n#SBATCH {directive}\nhostname\n")
    assert spec.gpus_per_node == gpus


def test_sbatch_lines_after_first_command_are_ignored():
    spec = fl.parse_slurm_script("#SBATCH --nodes=2\necho hi\n#SBATCH --nodes=8\n")
    assert spec.nodes == 2


def test_expands_variables_and_arithmetic():
    spec, _ = check(HEADER + textwrap.dedent("""\
        GPUS=4
        NPROC=$((GPUS * 1))
        srun torchrun --nnodes=${SLURM_NNODES} --nproc-per-node=$NPROC \\
            --rdzv_endpoint=$MASTER_ADDR:29500 train.py
        """))
    (launcher,) = spec.launchers
    assert launcher.srun
    assert launcher.opts["nnodes"] == "2"
    assert launcher.opts["nproc_per_node"] == "4"


def test_python_m_torch_distributed_and_bash_c():
    spec, result = check(HEADER + 'srun bash -c "python -m torch.distributed.launch '
                                  '--nnodes 2 --nproc_per_node 4 --master_addr $MASTER_ADDR train.py"\n')
    (launcher,) = spec.launchers
    assert launcher.srun and launcher.deprecated
    assert ids(result) == ["FPL009"]


# --- checks ------------------------------------------------------------------

def test_good_example_is_clean():
    spec = fl.load_spec(EXAMPLES / "multinode_good.sbatch")
    assert ids(fl.check_launch(spec)) == []


def test_broken_example_flags_everything():
    spec = fl.load_spec(EXAMPLES / "multinode_broken.sbatch")
    assert ids(fl.check_launch(spec), "ERROR") == [
        "FPL001", "FPL002", "FPL003", "FPL005", "FPL006", "FPL007"]


def test_nnodes_mismatch():
    _, result = check(HEADER + "srun torchrun --nnodes=4 --nproc_per_node=4 "
                               "--rdzv_endpoint=$MASTER_ADDR:29500 train.py\n")
    assert ids(result) == ["FPL001"]


def test_elastic_nnodes_range_accepts_allocation():
    _, result = check(HEADER + "srun torchrun --nnodes=1:4 --nproc_per_node=4 "
                               "--rdzv_endpoint=$MASTER_ADDR:29500 train.py\n")
    assert ids(result) == []


def test_idle_gpus_is_a_warning():
    _, result = check(HEADER + "srun torchrun --nnodes=2 --nproc_per_node=2 "
                               "--rdzv_endpoint=$MASTER_ADDR:29500 train.py\n")
    assert ids(result, "WARNING") == ["FPL002"]
    assert ids(result, "ERROR") == []


def test_nproc_gpu_keyword_means_all_gpus():
    _, result = check(HEADER + "srun torchrun --nnodes=2 --nproc_per_node=gpu "
                               "--rdzv_endpoint=$MASTER_ADDR:29500 train.py\n")
    assert ids(result) == []


def test_srun_with_many_tasks_per_node_multiplies_world_size():
    _, result = check(HEADER + "srun --ntasks-per-node=4 torchrun --nnodes=2 --nproc_per_node=4 "
                               "--rdzv_endpoint=$MASTER_ADDR:29500 train.py\n")
    assert ids(result) == ["FPL004"]


def test_standalone_on_multi_node():
    _, result = check(HEADER + "srun torchrun --standalone --nnodes=2 --nproc_per_node=4 train.py\n")
    assert ids(result) == ["FPL006"]


def test_node_rank_from_slurm_is_fine():
    _, result = check(HEADER + "srun torchrun --nnodes=2 --nproc_per_node=4 --node_rank=$SLURM_NODEID "
                               "--master_addr=$MASTER_ADDR --master_port=29500 train.py\n")
    assert ids(result) == []


def test_srun_python_one_task_per_gpu():
    ok = """\
        #SBATCH --nodes=2
        #SBATCH --ntasks-per-node=4
        #SBATCH --gpus-per-node=4
        srun python train.py
        """
    bad = ok.replace("ntasks-per-node=4", "ntasks-per-node=8")
    assert ids(check(ok)[1]) == []
    assert ids(check(bad)[1]) == ["FPL002"]


def test_world_size_override():
    _, result = check(HEADER + "export WORLD_SIZE=4\n"
                               "srun torchrun --nnodes=2 --nproc_per_node=4 "
                               "--rdzv_endpoint=$MASTER_ADDR:29500 train.py\n")
    # torchrun overwrites it for workers, so it's a warning, not an error.
    assert ids(result, "WARNING") == ["FPL005"]


def test_single_node_needs_no_srun_or_endpoint():
    _, result = check("#SBATCH --gres=gpu:2\ntorchrun --standalone --nproc_per_node=2 train.py\n")
    assert ids(result) == []


def test_no_launcher():
    _, result = check("#SBATCH --nodes=1\npython train.py\n")
    assert ids(result) == ["FPL000"]


def test_env_prefix_before_srun():
    spec, _ = check(HEADER + "NCCL_DEBUG=INFO srun torchrun --nnodes=2 --nproc_per_node=4 "
                             "--rdzv_endpoint=$MASTER_ADDR:29500 train.py\n")
    assert len(spec.launchers) == 1 and spec.launchers[0].srun
