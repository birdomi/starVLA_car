#!/bin/bash
# Evaluation of car4task-100ep models (eval_val_car_v3.py protocol: every episode walked from frame 0, one query per
# STRIDE frames, paired seeds, memory carried for streamed-memory models) on car4task_eval_episodes.json
# (make_car4task_eval_lists.py): car-1015-v3-ep/val (the official val episodes of the 4 tasks) and car-1015-v3-ep/train
# (100 held-out episodes, 25 per task, unseen by car4task). Every model reads the sets with its own training data config
# (--val_robot train: frame t, or t-90 .. t for a HAMLET run). Each spec runs as PARTS parts (spread over the 4 GPUs),
# all specs at once, then merged into <OUT>/<name>/result.json.
#   [STRIDE=30] [PARTS=4] [LISTS=<json>] [OUT=<dir>] sbatch eval_val_car4task.sbatch <name>=<ckpt>[=reset] [...]
#SBATCH -J eval_car4task
#SBATCH -p natStr
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH -t 3:00:00
#SBATCH --comment="field=robotics;appl=deepspeed"
#SBATCH -o /scratch/t509a04/workspace/logs/%x_%j.out
export REPO=/scratch/t509a04/workspace/starVLA_car
export OUT=${OUT:-${REPO}/playground/eval_results/car4task_eval} STRIDE=${STRIDE:-30} PARTS=${PARTS:-4}
export LISTS=${LISTS:-${REPO}/examples/realRobots/H1_2_car_real/car4task_eval_episodes.json}
export VALSETS=${VALSETS:-car-1015-v3-ep/val,car-1015-v3-ep/train}
export SPECS="$*" EXTRA_ARGS="${EXTRA_ARGS:-}"   # EXTRA_ARGS: more eval_val_car_v3.py flags for every spec, e.g. --swap_lr
module load miniconda3 cuda/12.8
source activate /home01/t509a04/envs/starVLA
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RANK=0
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated"
export PYTHONPATH=${REPO}
cd ${REPO}
echo "[$(date)] stride ${STRIDE}, ${PARTS} parts, ${VALSETS} from ${LISTS} -> ${OUT}"
srun --cpus-per-task=288 bash -c '
ulimit -u $(ulimit -Hu) 2>/dev/null || true
E=examples/realRobots/H1_2_car_real/eval_val_car_v3.py
pids=(); g=0
for spec in ${SPECS}; do
  IFS="=" read -r name ckpt reset <<< "${spec}"
  flag=""; [ "${reset}" = reset ] && flag="--memory_reset"
  mkdir -p ${OUT}/${name}
  for i in $(seq 0 $((PARTS - 1))); do
    CUDA_VISIBLE_DEVICES=$((g % 4)) TRITON_CACHE_DIR=/tmp/triton_${SLURM_JOB_ID}_${g} python ${E} --ckpt ${ckpt} --out ${OUT}/${name} \
      --stride ${STRIDE} --part ${i}/${PARTS} --lists ${LISTS} --val ${VALSETS} --val_robot train ${flag} ${EXTRA_ARGS} > ${OUT}/${name}/part${i}.log 2>&1 &
    pids+=($!); g=$((g + 1))
  done
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
echo "[$(date)] parts done (fail=${fail})"
for spec in ${SPECS}; do
  IFS="=" read -r name ckpt reset <<< "${spec}"
  echo "===== ${name}"
  python ${E} --ckpt ${ckpt} --out ${OUT}/${name} --merge_parts ${PARTS} 2>&1 | grep -E "ALL|rollout|car-|memory_reset" || echo "merge failed: see ${OUT}/${name}/part*.log"
done
exit ${fail}
'
rc=$?
echo "[$(date)] done (exit ${rc})"
exit ${rc}
