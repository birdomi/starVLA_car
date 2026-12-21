#!/bin/bash
# HumanoidDojo Main training (starVLA/training/train_starvla.py) on KISTI Hangang (GH200, 4 GPUs per node).
# Submit from the repo root (/scratch/x3935a04/starVLA_dojo):
#   main run (2 nodes, 24 h):
#     (sbatch) examples/simBenchmarks/HumanoidDojo/train_files/hangang/train_dojo.sbatch <yaml> [--key value ...]
#   first time: data preparation + a 20-step smoke test (as many nodes as the main run, to test NCCL across them):
#     (sbatch) -t 01:00:00 --export=ALL,PREP=1,SMOKE=1 \
#       examples/simBenchmarks/HumanoidDojo/train_files/hangang/train_dojo.sbatch <yaml>
# PREP=1: download the dataset's 50 Hz Main episodes (HumanoidLab/HumanoidDojo at the v1.0 revision, 4240 files,
# 8.4 GB) to /appsdata/x3935a04/datasets/humanoiddojo unless there, then write the train / val copies
# (prepare_humanoiddojo.py) and the quality weights (quality_weights.py). Compute nodes reach the internet; the site
# guide prefers dm01-04 for large downloads, which agents may not use.
# SMOKE=1: 20 steps into <run_id>_smoke, nothing saved. With trainer.is_resume (the Hangang yaml) a second submission
# of the main run continues from its newest checkpoint (weights; the optimizer restarts). Hangang policy forbids jobs
# that resubmit themselves.
#SBATCH -J dojo_train
#SBATCH -p natStr
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=288
#SBATCH --exclusive
#SBATCH -t 24:00:00
#SBATCH --comment="field=robotics;appl=pytorch"
#SBATCH --exclude=node1602,node1573,node1613,node1970,node1666
#SBATCH -o /scratch/x3935a04/logs/%x_%j.out

set -eo pipefail
YAML=${1:?usage: sbatch train_dojo.sbatch <yaml> [--key value ...]}
shift
export EXTRA="$*"
REPO=/scratch/x3935a04/starVLA_dojo
DS=/appsdata/x3935a04/datasets
export PY=/appsdata/x3935a04/envs/starVLA/bin/python
module load cuda/12.8 aws-ofi-nccl/1.20.0 libfabric/2.3.1
cd ${REPO}
echo "[$(date)] job ${SLURM_JOB_ID}: ${SLURM_NNODES} node(s) $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ') yaml=${YAML} PREP=${PREP:-0} SMOKE=${SMOKE:-0} extra=${EXTRA}"

# slow-node check: some nodes read /appsdata at a few MB/s and never reach the first step
if ! timeout 15 dd if=/appsdata/x3935a04/models/Cosmos3-Edge/model.safetensors.index.json of=/dev/null status=none \
   || ! timeout 30 dd if=$(ls /appsdata/x3935a04/models/Cosmos3-Edge/transformer/*.safetensors 2>/dev/null | head -1) \
        of=/dev/null bs=16M count=32 status=none; then
  echo "SLOW_NODE $(hostname): /appsdata read test failed, abort"; exit 3
fi

# ~/.local holds a huggingface_hub 2.8 / hf_xet of another architecture that shadows the env's packages: leave it out
export PYTHONNOUSERSITE=1
export HF_HOME=/appsdata/x3935a04/hf TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "${PREP:-0}" = 1 ]; then
  if [ ! -f ${DS}/humanoiddojo/DOWNLOAD_DONE ]; then
    HF_HUB_DISABLE_XET=1 ${PY} - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("HumanoidLab/HumanoidDojo", repo_type="dataset", revision="40ac5eceae431d9e6c55fd044b380a146c682b39",
                  allow_patterns=["Humanoid-Main /*/*/50hz/*", "Humanoid-Main /*/*/50hz/**"],
                  local_dir="/appsdata/x3935a04/datasets/humanoiddojo", max_workers=16)
EOF
    n=$(ls -d "${DS}/humanoiddojo/Humanoid-Main "/*/*/50hz | wc -l)
    [ "$n" = 40 ] || { echo "download incomplete: $n of 40 task folders"; exit 4; }
    touch ${DS}/humanoiddojo/DOWNLOAD_DONE
  fi
  ln -sfn "Humanoid-Main " "${DS}/humanoiddojo/Humanoid-Main%20"   # prepare_humanoiddojo.py reads the tool's encoded name
  [ -d ${DS}/humanoiddojo-main-50hz ] || ${PY} examples/simBenchmarks/HumanoidDojo/prepare_humanoiddojo.py \
    --src ${DS}/humanoiddojo --dst ${DS}/humanoiddojo-main-50hz
  ${PY} examples/simBenchmarks/HumanoidDojo/quality_weights.py --data ${DS}/humanoiddojo-main-50hz \
    --out ${DS}/humanoiddojo-main-50hz/quality_weights.json
  echo "[$(date)] data ready"
fi

export HF_HUB_OFFLINE=1 WANDB_MODE=offline OMP_NUM_THREADS=4 PYTHONPATH=${REPO}
if [ "${SMOKE:-0}" = 1 ]; then
  RUN_ID=$(${PY} -c "from omegaconf import OmegaConf as O; import sys; print(O.load(sys.argv[1]).run_id)" ${YAML})_smoke
  EXTRA="--run_id ${RUN_ID} --trainer.max_train_steps 20 --trainer.save_interval 100000 --trainer.eval_interval 100000 \
--trainer.logging_frequency 1 --trainer.is_resume false ${EXTRA}"
fi
if [ "${SLURM_NNODES}" -gt 1 ]; then
  # as the 8-node mem_pretrain job: the aws-ofi-nccl module's Libfabric (cxi) plugin across nodes
  export NCCL_NET="AWS Libfabric" FI_PROVIDER=cxi NCCL_IB_DISABLE=1 NCCL_PROTO=^LL128
else
  # one node: the module's NCCL_NET=AWS Libfabric fails ("Failed to initialize any NET plugin", job 1461154); no plugin
  unset NCCL_NET
  export NCCL_NET_PLUGIN=none
fi
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
export YAML
# one torchrun per node with all 288 cores (srun binds a task to one core unless told otherwise)
srun --kill-on-bad-exit=1 --cpus-per-task=288 bash -c '
export TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}_${SLURM_NODEID}
${PY} -m torch.distributed.run --nnodes ${SLURM_NNODES} --nproc_per_node 4 --node_rank ${SLURM_NODEID} \
  --master_addr ${MASTER_ADDR} --master_port ${MASTER_PORT} \
  starVLA/training/train_starvla.py --config_yaml ${YAML} ${EXTRA}
'
echo "[$(date)] exit $?"
