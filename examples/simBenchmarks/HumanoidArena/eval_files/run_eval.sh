#!/bin/bash
# Closed-loop evaluation of one policy on a HumanoidArena task (Isaac Sim 5, SONIC backend) with the benchmark's own
# batch evaluator (eval_vla_suite_parallel.py) and its protocol: seeds and repeats from the test config (base_test:
# 3 seeds x 20 repeats = 60 episodes), one persistent simulator per seed, MAX_STEPS as the task's official script.
# The policy is an HTTP server started by the evaluator, one per worker: SERVER_SCRIPT under SERVER_PYTHON, called as
#   <script> --policy-path MODEL_PATH --device cuda:N --host H --port P     (POST /reset, POST /infer)
# Defaults serve a starVLA checkpoint through serve_starvla_http.py; for a released LeRobot checkpoint set
#   SERVER_PYTHON=/home/user/miniconda3/envs/lerobot/bin/python SERVER_SCRIPT=$HA/lerobot/scripts/serve_lerobot_vla_http.py
# Usage: MODEL_PATH=<checkpoint> TAG=<name> [GPU=3] [SERVER_GPUS=$GPU] [WORKERS=3] [TEST_CONFIG=...] [MAX_STEPS=1800]
#        [CORES=40-63] run_eval.sh
# Physics and SONIC stay on the CPU (GPU physics breaks these tasks). GPU renders every simulator; the policy servers
# run on SERVER_GPUS (comma-separated), WORKERS of them per GPU, each with its own simulator.
set -uo pipefail
HA=${HA:-/mnt/DATA2/yyg/HumanoidArena}
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../../../.." && pwd)
MODEL_PATH=${MODEL_PATH:?checkpoint}; TAG=${TAG:?results tag}
GPU=${GPU:-3}; SERVER_GPUS=${SERVER_GPUS:-$GPU}; WORKERS=${WORKERS:-3}; CORES=${CORES:-40-63}
TEST_CONFIG=${TEST_CONFIG:-tasks/common_test_config/base_test/open_door_sonic_test.yaml}
MAX_STEPS=${MAX_STEPS:-1800}
SERVER_PYTHON=${SERVER_PYTHON:-/home/user/miniconda3/envs/starVLA/bin/python}
SERVER_SCRIPT=${SERVER_SCRIPT:-$HERE/serve_starvla_http.py}
RESULTS_DIR=${RESULTS_DIR:-/mnt/DATA3/yyg/humanoidarena_eval/${TAG}}
SONIC=$HA/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release
source /home/user/miniconda3/etc/profile.d/conda.sh; conda activate unitree_sim_env
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 HA_RENDER_GPU=$GPU LEROBOT_VLA_RECORD_OUTPUTS=1
export PYTHONPATH=$HA/isaaclab_twist2_g1:$REPO
export ROBOT_USD_OVERRIDE=$HA/isaaclab_twist2_g1/assets/robots/g1-29dof_wholebody_dex3/g1_29dof_with_dex3_rev_1_0_m2.usd
export HA_PORT_LOCK=${HA_PORT_LOCK:-/tmp/humanoidarena_vla_server_port_selection.$(id -un).lock}
export SONIC_VLA_USE_HEADING_ALIGN=${SONIC_VLA_USE_HEADING_ALIGN:-1} SONIC_OUTPUT_DELAY_STEPS=${SONIC_OUTPUT_DELAY_STEPS:-0} ENABLE_DEPTH=0
cd $HA/isaaclab_twist2_g1/script/eval_scripts/sonic
read -r TASK SEEDS REPEATS < <(python - "$HA/isaaclab_twist2_g1/$TEST_CONFIG" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1])); d = cfg.get("test_defaults", {})
print(cfg["task_name"], ",".join(str(s) for s in d.get("seeds", [0, 1, 2])), d.get("repeats_per_seed", 20))
PY
)
SEEDS=${SEEDS_OVERRIDE:-$SEEDS}; REPEATS=${REPEATS_PER_SEED:-$REPEATS}
echo "[run_eval] $(date '+%F %T') task=$TASK seeds=$SEEDS repeats=$REPEATS max_steps=$MAX_STEPS render_gpu=$GPU server_gpus=$SERVER_GPUS x $WORKERS model=$MODEL_PATH -> $RESULTS_DIR"
taskset -c "$CORES" python eval_vla_suite_parallel.py \
  --task "$TASK" --env_config_yaml "$HA/isaaclab_twist2_g1/$TEST_CONFIG" --model-path "$MODEL_PATH" \
  $(for s in ${SEEDS//,/ }; do echo --seed $s; done) --repeats_per_seed "$REPEATS" --persistent_sim ${PERSISTENT_SIM:-1} \
  --max_steps "$MAX_STEPS" --video_fps 30 --post_termination_record_steps 10 --step_log_every_n 100 \
  --robot_type unitree_g1_refpose_v3_1 --sonic_encoder_path $SONIC/model_encoder.onnx --sonic_decoder_path $SONIC/model_decoder.onnx \
  --sonic_vla_root_rot6d_layout row --sonic_vla_root_max_delta_deg 26.0 \
  --results_dir "$RESULTS_DIR" --headless --isaac_device cpu --num_workers "$WORKERS" \
  --server_python "$SERVER_PYTHON" --server_script "$SERVER_SCRIPT" --server_gpu_ids "$SERVER_GPUS" \
  --server_port_base ${PORT_BASE:-18500} --server_ready_timeout 600 --lerobot_server_timeout 360
echo "[run_eval] exit=$? $(date '+%F %T')"
