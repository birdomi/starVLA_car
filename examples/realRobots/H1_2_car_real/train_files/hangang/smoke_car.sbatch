#!/bin/bash
# Smoke test of several car yamls in ONE 1-node job (HANGANG: one small test job before the real ones): each yaml runs
# STEPS training steps in turn (no checkpoint, run_id smoke_<yaml stem>, run dirs removed afterwards), then a summary.
# Also builds the dataset caches (meta/stats_gr00t.<mode>.json, steps_data_index.pkl) of a new dataset on its first use.
#   [STEPS=20] [EXTRA="--key value ..."] sbatch --nodes=1 examples/realRobots/H1_2_car_real/train_files/hangang/smoke_car.sbatch <yaml> [<yaml> ...]
# EXTRA: overrides appended to every run (e.g. a stand-in --trainer.pretrained_checkpoint before the real one exists).
#SBATCH -J smoke_car
#SBATCH -p natStr
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH -t 1:30:00
#SBATCH --comment="field=robotics;appl=deepspeed"
#SBATCH -o /scratch/t509a04/workspace/logs/%x_%j.out

set -o pipefail
STEPS=${STEPS:-20}
REPO=/scratch/t509a04/workspace/starVLA_car

module load miniconda3 cuda/12.8 aws-ofi-nccl/1.20.0 libfabric/2.3.1
source activate /home01/t509a04/envs/starVLA
unset NCCL_NET   # one node: no CXI, NVLink only (see train_car.sbatch)
export NCCL_NET_PLUGIN=none NCCL_IB_DISABLE=1
export HF_HUB_OFFLINE=1 RAYON_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated"
export OMP_NUM_THREADS=1 STARVLA_MAIN_TORCH_THREADS=8 PYTHONPATH=${REPO}
export MASTER_ADDR=$(hostname) MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000)) STEPS EXTRA=${EXTRA:-}
cd ${REPO}
export YAMLS="$*"

srun --kill-on-bad-exit=1 --cpus-per-task=288 bash -c '
ulimit -u $(ulimit -Hu) 2>/dev/null || true
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader -l 20 > /scratch/t509a04/workspace/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_gpu.csv &
for Y in ${YAMLS}; do
  R=smoke_$(basename ${Y} .yaml)
  echo "===== [$(date +%T)] ${Y}"
  accelerate launch --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml --num_machines 1 --num_processes 4 \
    --main_process_ip ${MASTER_ADDR} --main_process_port ${MASTER_PORT} starVLA/training/train_starvla.py \
    --config_yaml ${Y} --trainer.max_train_steps ${STEPS} --trainer.save_interval 100000 --trainer.logging_frequency 10 \
    --run_id ${R} ${EXTRA} > /scratch/t509a04/workspace/logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_${R}.log 2>&1
  rc=$?   # before $(date) below, which would reset $?
  echo "===== [$(date +%T)] ${Y}: exit ${rc}"
  rm -rf -- "playground/Checkpoints/${R:?}"
done
'
echo "[$(date +%T)] done"
