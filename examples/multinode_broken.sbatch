#!/bin/bash
#SBATCH --job-name=llama-ft
#SBATCH --nodes=2
#SBATCH --gres=gpu:4

export WORLD_SIZE=4
export RANK=0

# Runs on the first node only, with a hard-coded node count.
torchrun --nnodes=1 --nproc_per_node=8 --node_rank=0 train.py
