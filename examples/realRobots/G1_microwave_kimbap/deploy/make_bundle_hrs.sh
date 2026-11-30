#!/bin/bash
# (the hrs cluster version of make_bundle.sh) Assemble a self-contained deploy bundle for a G1 microwave Cosmos3EdgePolicy / QwenGR00T checkpoint:
#   model/        run-dir layout for PolicyServerWrapper / baseframework.from_pretrained: config.yaml (= the run's
#                 config.full.yaml, base model path rewritten to base/<name>), dataset_statistics.json (TRAIN
#                 normalization), checkpoints/steps_<STEP>_pytorch_model.pt
#   base/<name>/  the base model folder the checkpoint leaves out (Cosmos3-Edge: text_tokenizer, vae, transformer;
#                 QwenGR00T: the Qwen3.5 folder)
#   starVLA_src/  the starVLA + deployment packages and examples/realRobots/G1_microwave_kimbap as in this working tree
#   stats/        modality.json, stats_gr00t.abs.json, tasks.json (the instructions of the training split)
#   sample/       a LeRobot val split cut down to SAMPLE_EPISODES (meta + parquet + the 3 model cameras' mp4), the
#                 --dataset of deploy/predict_recording.py
#   README.md, MANIFEST.txt
# Usage: [SAMPLE_EPISODES=1,2] make_bundle.sh <run_dir> <step> <out_dir>
# Run from the login node; the paths inside the bundle are relative to the bundle root (cd there before serving).
set -eo pipefail
RUN=${1:?run dir}; STEP=${2:?step}; OUT=${3:?out dir}
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
PY=${PY:-/hrds/scratch/$USER/envs/starVLA/bin/python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
CK=${RUN}/checkpoints/steps_${STEP}_pytorch_model.pt
[ -f "${CK}" ] || { echo "missing ${CK}"; exit 1; }
[ -e "${OUT}" ] && { echo "${OUT} exists; remove it first"; exit 1; }
cd "${REPO}"
read -r BASE_KEY BASE DATA_ROOT DATA_MIX < <(${PY} - "${RUN}/config.full.yaml" <<'EOF'
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
fw = cfg.framework
key, base = ("world_model.base_wm", fw.world_model.base_wm) if "world_model" in fw else ("qwenvl.base_vlm", fw.qwenvl.base_vlm)
print(key, base, cfg.datasets.vla_data.data_root_dir, cfg.datasets.vla_data.data_mix)
EOF
)
# the run's training dataset (the first of its mixture) and its val split
read -r DSET < <(PYTHONPATH=${REPO} ${PY} -c "
from starVLA.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES
print(DATASET_NAMED_MIXTURES['${DATA_MIX}'][0][0])" 2>/dev/null | tail -1)
TRAIN=${DATA_ROOT}/${DSET}; VAL=${TRAIN%/train}/val
echo "[$(date +%T)] ${CK} -> ${OUT}  (base ${BASE}, data ${TRAIN})"

mkdir -p "${OUT}"/{model/checkpoints,base,stats,starVLA_src,sample}
${PY} - "${RUN}/config.full.yaml" "${OUT}/model/config.yaml" "${BASE_KEY}" "base/$(basename ${BASE})" <<'EOF'
import sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(sys.argv[1])
OmegaConf.update(cfg, "framework." + sys.argv[3], sys.argv[4])
OmegaConf.save(cfg, sys.argv[2])
EOF
cp "${RUN}/dataset_statistics.json" "${OUT}/model/"
cp "${CK}" "${OUT}/model/checkpoints/"
cp -rL "${BASE}" "${OUT}/base/$(basename ${BASE})"
cp "${TRAIN}/meta/modality.json" "${TRAIN}/meta/stats_gr00t.abs.json" "${OUT}/stats/"
${PY} -c "
import json; json.dump([json.loads(l)['task'] for l in open('${TRAIN}/meta/tasks.jsonl')], open('${OUT}/stats/tasks.json', 'w'), indent=1, ensure_ascii=False)"

tar --exclude=__pycache__ -cf - starVLA deployment requirements.txt pyproject.toml \
    examples/realRobots/G1_microwave_kimbap \
  | tar -xf - -C "${OUT}/starVLA_src"

# sample: the val split's meta and SAMPLE_EPISODES at their own paths (predict_recording.py --dataset sample)
${PY} - "${VAL}" "${OUT}/sample" "${SAMPLE_EPISODES:-1,2}" <<'EOF'
import json, shutil, sys
from pathlib import Path
val, out, want = Path(sys.argv[1]), Path(sys.argv[2]), [int(e) for e in sys.argv[3].split(",")]
info = json.loads((val / "meta/info.json").read_text())
(out / "meta").mkdir(parents=True)
for name in ("info.json", "modality.json", "tasks.jsonl"):
    shutil.copy(val / "meta" / name, out / "meta" / name)
episodes = [json.loads(l) for l in (val / "meta/episodes.jsonl").read_text().splitlines()]
with open(out / "meta/episodes.jsonl", "w") as f:
    for e in episodes:
        if e["episode_index"] in want:
            f.write(json.dumps(e) + "\n")
            print(f"sample episode {e['episode_index']}: {e['length']} frames, {e['tasks'][0]}")
for e in want:
    chunk = e // info["chunks_size"]
    rel = Path(info["data_path"].format(episode_chunk=chunk, episode_index=e))
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(val / rel, out / rel)
    for cam in ("head_left", "wrist_left", "wrist_right"):
        rel = Path(info["video_path"].format(episode_chunk=chunk, video_key=f"observation.images.{cam}", episode_index=e))
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile((val / rel).resolve(), out / rel)
EOF

cp "$(dirname "$0")/README.md" "${OUT}/README.deploy.md"
${PY} - "${OUT}" "${STEP}" "${RUN}" <<'EOF'
import sys
from pathlib import Path
from omegaconf import OmegaConf
out, step, run = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = OmegaConf.load(out / "model/config.yaml")
fw, vd, tr = cfg.framework, cfg.datasets.vla_data, cfg.trainer
am = fw.action_model
heads = dict(am.get("action_heads", {}) or {})
wm = fw.get("world_model", None)
ck = f"model/checkpoints/steps_{step}_pytorch_model.pt"
base = fw.world_model.base_wm if wm is not None else fw.qwenvl.base_vlm
lines = [
    f"# G1 microwave: {fw.name}, step {step}", "",
    f"- run `{Path(run).name}`, step {step} of {tr.max_train_steps}, data mix `{vd.data_mix}`",
    f"- action chunk {am.action_horizon} x {am.action_dim} at 50 Hz (t+1 .. t+{am.action_horizon}); heads "
    + (", ".join(f"{k} {v}" for k, v in heads.items()) or "one"),
    "  - joint 49 = body_q 29 (Unitree hardware order) + hand commands 6 + 6 + pan/tilt 2 + heading-relative root rot6d 6",
    "  - sonic 78 = SONIC motion token 64 + hand commands 6 + 6 + pan/tilt 2. Checkpoints from before the 2026-11-20 resume"
    " learned the raw operator pan/tilt command (tilt down to about -1.19 rad, past the head's reach), later ones the command"
    " clipped to the measured range: clip the SONIC pan/tilt output to pan -0.604 .. 0.752, tilt -0.775 .. 0.187 rad",
    "- state 43 = body_q 29 + left hand 6 + right hand 6 + pan/tilt 2, measured at t",
    "- cameras, in this order: head_left (= front_view, left image of the head stereo pair, 376 x 672), wrist_left"
    " (= left_wrist_view, 480 x 640), wrist_right (= right_wrist_view, 480 x 640), RGB uint8 at their native size"
    + (f"; {wm.past_frames} past frames every {round(wm.fps / wm.video_fps)} ticks + the current one" if wm is not None else ""),
    "", "## Run", "",
    "From the bundle root, in the starVLA environment (GPU):", "", "```bash",
    "export PYTHONPATH=$PWD/starVLA_src",
    "D=starVLA_src/examples/realRobots/G1_microwave_kimbap/deploy",
    "# one prediction from a recorded val frame (both heads) -> /tmp/pred.npz",
    f"python $D/predict_recording.py --checkpoint {ck} --dataset sample --episode 1 --tick 1000 --output /tmp/pred.npz",
    "# policy server for the robot (websocket, port 10093)",
    f"python starVLA_src/deployment/model_server/server_policy.py --ckpt_path {ck} --port 10093",
    "```", "",
    f"`model/config.yaml` points `{('world_model.base_wm' if wm is not None else 'qwenvl.base_vlm')}` at `{base}`: run from the bundle root"
    " (or set an absolute path there). SONIC bridge, MuJoCo and robot I/O: README.deploy.md (`--action-head joint|sonic`).", "",
]
(out / "README.md").write_text("\n".join(lines))
EOF
{
  echo "built $(date '+%F %T %Z') from ${REPO} @ $(git rev-parse HEAD) (+ uncommitted: $(git status --short starVLA deployment examples/realRobots/G1_microwave_kimbap | awk '{print $2}' | tr '\n' ' '))"
  echo "run ${RUN}  step ${STEP}"
  (cd "${OUT}" && sha256sum model/checkpoints/*.pt model/config.yaml model/dataset_statistics.json)
} > "${OUT}/MANIFEST.txt"
du -sh "${OUT}"
echo "[$(date +%T)] done"
