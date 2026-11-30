#!/bin/bash
# Launch of a G1 microwave-kimbap training yaml on the hrs partition, from the login node:
#   examples/realRobots/G1_microwave_kimbap/train_files/submit_g1_kimbap_hrs_1gpu.sh <yaml> [train_starvla.py args...]
# The DGX nodes mount /hrds only (no /users, no /home), so code, environment, data and weights live under HRDS:
#   $HRDS/starVLA_car   copy of this repository (synced from the checkout this script is in, on every submit)
#   $HRDS/envs/starVLA  conda environment (conda create --prefix ... --clone starVLA, + nvidia-cuda-nvcc)
#   $HRDS/data          g1-microwave-kimbap-* training copies and the export their videos link to
#   $HRDS/models/nvidia/Cosmos3-Edge   <- playground/Pretrained_models/nvidia
#   $HRDS/checkpoints   run directories
# GPUS=<n> (default 1) B300s of 275 GB, 32 cores and 150 GB of host memory each (CPUS / MEM override those).
# Global batch = per_device_batch_size of the yaml x GPUS; override it after the yaml, e.g.
#   ... <yaml> --datasets.vla_data.per_device_batch_size 64
# wandb: export WANDB_API_KEY before submitting (the nodes have no ~/.netrc); without it the run logs offline.
set -e
YAML=${1:?usage: $0 <yaml> [args...]}; shift
HRDS=${HRDS:-/hrds/scratch/$USER}
SRC=$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)
YAML=$(realpath --relative-to="$SRC" "$YAML")
rsync -a --delete --exclude='.git' --exclude='__pycache__' --exclude='*.log' --exclude='slurm-*.out' \
  --exclude='playground' "$SRC/" "$HRDS/starVLA_car/"
mkdir -p "$HRDS/starVLA_car/playground/Pretrained_models" "$HRDS/checkpoints" "$HRDS/logs" "$HRDS/home"
ln -sfn "$HRDS/models/nvidia" "$HRDS/starVLA_car/playground/Pretrained_models/nvidia"
[ -n "$WANDB_API_KEY" ] || export WANDB_MODE=${WANDB_MODE:-offline}
cd "$HRDS/starVLA_car"
# HOME: the nodes have no /home/<user>; caches (HF, torch, wandb, matplotlib) go under HRDS
# CUDA_HOME: deepspeed asks nvcc for its version on import and the nodes have none: pip install nvidia-cuda-nvcc==13.0.*
GPUS=${GPUS:-1}
sbatch --gres=gpu:"$GPUS" --cpus-per-task="${CPUS:-$((32 * GPUS))}" --mem="${MEM:-$((150 * GPUS))G}" \
  --job-name="${JOB_NAME:-$(basename "$YAML" .yaml | sed 's/^starvla_cosmos3edge_policy_//')}" \
  --output="$HRDS/logs/slurm-%x-%j.out" \
  --export=ALL,HOME="$HRDS/home",CUDA_HOME="$HRDS/envs/starVLA/lib/python3.10/site-packages/nvidia/cu13",HF_HOME="$HRDS/home/.cache/huggingface",PYTHON_BIN="$HRDS/envs/starVLA/bin",DATA_ROOT="$HRDS/data",RUN_ROOT="$HRDS/checkpoints" \
  examples/realRobots/G1_microwave_kimbap/train_files/submit_g1_kimbap_slurm.sh "$YAML" "$@"
