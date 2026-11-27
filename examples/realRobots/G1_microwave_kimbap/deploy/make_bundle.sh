#!/bin/bash
# Assemble a self-contained deploy bundle for a G1 microwave-kimbap Cosmos3EdgePolicy checkpoint:
#   model/        run-dir layout for baseframework.from_pretrained: config.yaml, dataset_statistics.json (TRAIN
#                 normalization), checkpoints/steps_<STEP>_pytorch_model.pt; config.full.yaml for reference
#   base_model/   the Cosmos3-Edge folder of framework.world_model.base_wm (frozen text tower, VAE, tokenizer)
#   starVLA_src/  the repo's starVLA + deployment packages and this example (data registry, deploy/), as in this tree
#   sonic/        SONIC_MODELS' model_decoder.onnx, model_encoder.onnx, observation_config.yaml (if SONIC_MODELS is set)
#   stats/        modality.json, tasks.json (the run's instructions), pose_only.json (if the data has one)
#   sample/val/   SAMPLE_EPISODES of the run's val split, the 3 model cameras only, for verify_bundle.py
#   train_samples/ the run's validation image + metrics at this step (samples/step_<STEP>.*), if it wrote them
#   environment/  pip freeze and versions of the python that built the bundle (the training env)
#   serve_policy.sh / verify_bundle.py / README.md (from this folder; README filled per model) / MANIFEST.txt
# Usage: [SONIC_MODELS=<dir>] [SAMPLE_EPISODES=2,6] [TITLE="..."] [PY=python] make_bundle.sh <run_dir> <step> <out_dir>
set -eo pipefail
RUN=${1:?run dir}; STEP=${2:?step}; OUT=${3:?out dir}
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
EXAMPLE=examples/realRobots/G1_microwave_kimbap
PY=${PY:-python}
CK=${RUN}/checkpoints/steps_${STEP}_pytorch_model.pt
[ -f "${CK}" ] || { echo "missing ${CK}"; exit 1; }
[ -e "${OUT}" ] && { echo "${OUT} exists; remove it first"; exit 1; }
cd "${REPO}"
read -r BASE VAL < <(PYTHONPATH=${REPO} ${PY} - "${RUN}/config.yaml" <<'EOF' 2>/dev/null | tail -1
import sys
from pathlib import Path
from omegaconf import OmegaConf
from starVLA.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES
cfg = OmegaConf.load(sys.argv[1])
(name, _, _), = DATASET_NAMED_MIXTURES[str(cfg.datasets.val_data.data_mix)]
print(Path(str(cfg.framework.world_model.base_wm)).absolute(), Path(str(cfg.datasets.val_data.data_root_dir)) / name)
EOF
) || true
[ -d "${BASE}" ] && [ -d "${VAL}" ] || { echo "base weights '${BASE}' or val split '${VAL}' not found"; exit 1; }
echo "[$(date +%T)] ${CK} -> ${OUT}"

mkdir -p "${OUT}"/{model/checkpoints,base_model,starVLA_src,stats,sample/val,environment}
cp "${RUN}/config.yaml" "${RUN}/config.full.yaml" "${RUN}/dataset_statistics.json" "${OUT}/model/"
cp "${CK}" "${OUT}/model/checkpoints/"
cp -rL "${BASE}" "${OUT}/base_model/$(basename "${BASE}")"
if [ -n "${SONIC_MODELS}" ]; then
  mkdir -p "${OUT}/sonic"
  cp "${SONIC_MODELS}"/{model_decoder.onnx,model_encoder.onnx,observation_config.yaml} "${OUT}/sonic/"
fi
STEP7=$(printf "%07d" "${STEP}")
if [ -f "${RUN}/samples/step_${STEP7}.json" ]; then
  mkdir -p "${OUT}/train_samples"
  cp "${RUN}/samples/step_${STEP7}".{json,png} "${OUT}/train_samples/"
fi

# source as trained (this working tree), without caches and logs
tar --exclude=__pycache__ --exclude='*.log' -cf - starVLA deployment requirements.txt pyproject.toml "${EXAMPLE}" \
  | tar -xf - -C "${OUT}/starVLA_src"
cp "${HERE}/verify_bundle.py" "${HERE}/serve_policy.sh" "${OUT}/"
chmod +x "${OUT}/serve_policy.sh"

# sample/val: the chosen val episodes in the training layout (parquet, the 3 model cameras' mp4, meta); stats/
${PY} - "${VAL}" "${OUT}" "${SAMPLE_EPISODES:-}" <<'EOF'
import json, shutil, sys
from pathlib import Path
val, out, want = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sample, meta = out / "sample/val", val / "meta"
episodes = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
if want:
    picked = [int(e) for e in want.split(",")]
else:  # the first val episode of each task
    picked = sorted({e["task_index"]: e["episode_index"] for e in reversed(episodes)}.values())
info = json.loads((meta / "info.json").read_text())
modality = json.loads((meta / "modality.json").read_text())
cameras = ("front_view", "left_wrist_view", "right_wrist_view")
for episode in picked:
    chunk = f"chunk-{episode // info.get('chunks_size', 1000):03d}"
    name = f"episode_{episode:06d}"
    (sample / "data" / chunk).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(val / "data" / chunk / f"{name}.parquet", sample / "data" / chunk / f"{name}.parquet")
    for camera in cameras:
        folder = Path("videos") / chunk / modality["video"][camera]["original_key"]
        (sample / folder).mkdir(parents=True, exist_ok=True)
        shutil.copyfile((val / folder / f"{name}.mp4").resolve(), sample / folder / f"{name}.mp4")
    print("sample episode", episode, next(e for e in episodes if e["episode_index"] == episode)["tasks"][0])
(sample / "meta").mkdir()
for name in ("info.json", "modality.json", "tasks.jsonl"):
    shutil.copyfile(meta / name, sample / "meta" / name)
(sample / "meta/episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes if e["episode_index"] in picked))
shutil.copyfile(meta / "modality.json", out / "stats/modality.json")
if (meta / "pose_only.json").exists():
    rows = json.loads((meta / "pose_only.json").read_text())
    json.dump({str(e): rows[str(e)] for e in picked}, open(out / "stats/pose_only.json", "w"), indent=1)
tasks = [json.loads(line)["task"] for line in (meta / "tasks.jsonl").read_text().splitlines()]
json.dump(tasks, open(out / "stats/tasks.json", "w"), indent=1, ensure_ascii=False)
EOF

${PY} -m pip freeze > "${OUT}/environment/pip_freeze.txt" 2>/dev/null
{
  ${PY} -c "import sys, torch, diffusers, transformers; print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.version.cuda); print('diffusers', diffusers.__version__); print('transformers', transformers.__version__)"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sort | uniq -c
} > "${OUT}/environment/versions.txt"

# README: the template with this model's description block and the run's validation at this step
${PY} - "${RUN}/config.yaml" "${OUT}" "${HERE}/BUNDLE_README.md" "${STEP}" "${TITLE:-}" <<'EOF'
import json, sys
from pathlib import Path
from omegaconf import OmegaConf
cfg, out, template, step, title = OmegaConf.load(sys.argv[1]), Path(sys.argv[2]), open(sys.argv[3]).read(), sys.argv[4], sys.argv[5]
fw, tr, vd = cfg.framework, cfg.trainer, cfg.datasets.vla_data
wm, am = fw.world_model, fw.action_model
heads = dict(am.get("action_heads", None) or {})
groups = list(am.get("action_group_dims", None) or [])
if heads:
    layout = ("one action token per tick; one MLP encoder and one MLP decoder per head ("
              + ", ".join(f"{name} {width}-D" for name, width in heads.items())
              + "); a training sample uses one head, picked at random; each head is sampled on its own at inference")
elif groups:
    layout = f"{len(groups)} action tokens per tick (groups of {', '.join(str(g) for g in groups)} values) through the released projection rows"
else:
    layout = "one action token per tick through the released projection rows"
towers = [name for name, on in (("generation tower", wm.get("train_gen_tower", True)), ("text tower", wm.get("train_und_tower", False))) if on]
lines = [
    f"- **Framework:** `{fw.name}` on {Path(str(wm.base_wm)).name}: actions and {'future video' if wm.get('predict_future_video', False) else 'no video'} "
    f"are denoised together inside the backbone, {am.num_inference_timesteps} steps at inference. "
    f"History: {wm.get('past_frames', 0)} past frames per camera; future clip: {wm.get('future_frames', 0)} frames (training target only).",
    f"- **Actions:** {am.action_horizon} ticks x {am.action_dim} values; {layout}.",
    f"- **Data:** `{vd.data_mix}`; {tr.max_train_steps} steps planned at batch {int(vd.per_device_batch_size)} per GPU, lr {tr.learning_rate.base}; "
    f"this bundle: step {step}.",
    f"- **Starting point:** {tr.get('pretrained_checkpoint', None) or 'the released base weights (no earlier run)'}; trained: {', '.join(towers)} + action / state layers; the VAE is frozen.",
]
sample = out / "train_samples" / f"step_{int(step):07d}.json"
if sample.exists():
    m = json.load(open(sample))["metrics"]
    lines += ["", f"The run's validation at step {step} ({len(json.load(open(sample))['lang'])} fixed val samples, one sampled chunk each):", "",
              "| metric | value |", "|---|---|",
              f"| future-frame PSNR, generated | {m['video_psnr']:.2f} dB |",
              f"| future-frame PSNR, observation held still | {m['video_psnr_copy']:.2f} dB |",
              f"| future-frame PSNR, VAE reconstruction (ceiling) | {m['video_psnr_vae']:.2f} dB |"]
    lines += [f"| action RMSE, {'whole chunk' if key == 'action_rmse' else key[len('action_rmse_'):] + ' head'} (normalised units) | {value:.3f} |"
              for key, value in m.items() if key.startswith("action_rmse")]
text = template.replace("@TITLE@", title or f"{fw.name}, step {step}").replace("@MODEL_BLOCK@", "\n".join(lines))
open(out / "README.md", "w").write(text)
EOF
{
  echo "built $(date '+%F %T') from ${REPO} @ $(git rev-parse HEAD) (+ uncommitted: $(git status --short starVLA deployment ${EXAMPLE} | awk '{print $2}' | tr '\n' ' '))"
  echo "run ${RUN}  step ${STEP}"
  (cd "${OUT}" && sha256sum model/checkpoints/*.pt model/config.yaml model/dataset_statistics.json $(ls sonic/* 2>/dev/null))
} > "${OUT}/MANIFEST.txt"
du -sh "${OUT}"
echo "[$(date +%T)] done"
