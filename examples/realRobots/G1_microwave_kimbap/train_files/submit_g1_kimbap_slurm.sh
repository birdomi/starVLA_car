#!/bin/bash
#SBATCH --job-name=g1_kimbap
#SBATCH --partition=hrs
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --output=slurm-%x-%j.out
# Slurm launch of a G1 microwave-kimbap training yaml (the hrs partition: DGX nodes, 8 x B300 with 275 GB each).
# Submit from the repository root, which must be on a file system the compute nodes mount (/hrds, not /users):
#   sbatch --export=ALL,PYTHON_BIN=<env>/bin,DATA_ROOT=<dir with the datasets>,RUN_ROOT=<dir for checkpoints> \
#       examples/realRobots/G1_microwave_kimbap/train_files/submit_g1_kimbap_slurm.sh <yaml> [train_starvla.py args...]
# DATA_ROOT / RUN_ROOT replace the yaml's data_root_dir / run_root_dir (paths of the workstation the yamls were written
# on). ZeRO-0 as run_g1_kimbap.sh; the NCCL P2P switch of that box is not needed here.
YAML=${1:?usage: sbatch $0 <yaml> [args...]}; shift
: "${PYTHON_BIN:?set PYTHON_BIN to the bin/ directory of the training environment}"
: "${DATA_ROOT:?set DATA_ROOT}" "${RUN_ROOT:?set RUN_ROOT}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
NPROC=$(echo "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}" | tr ',' '\n' | grep -c .)
mkdir -p "$RUN_ROOT"
env PYTHONPATH=$PWD ACCELERATE_DEEPSPEED_ZERO_STAGE=0 OMP_NUM_THREADS=1 STARVLA_MAIN_TORCH_THREADS=8 \
  "$PYTHON_BIN/torchrun" --nproc_per_node="$NPROC" --master_port="${MASTER_PORT:-29761}" \
  starVLA/training/train_starvla.py --config_yaml "$YAML" --run_root_dir "$RUN_ROOT" \
  --datasets.vla_data.data_root_dir "$DATA_ROOT" --datasets.val_data.data_root_dir "$DATA_ROOT" "$@"
