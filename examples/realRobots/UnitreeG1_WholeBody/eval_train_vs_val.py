"""Compare a Cosmos3EdgePolicy checkpoint on training and on validation examples: the same sampling as the trainer's
evaluation hook (evaluate_future_video), N random examples of each split, the SMPL-X joint errors of the chunks.

    python eval_train_vs_val.py <run dir> <step> <out dir> --model <smplx dir> [--num 32]

Writes <out dir>/step_<step>_{train,val}.npz (predicted / recorded / state / lang), _{train,val}.png (the first 4
examples: recorded over generated frames) and prints / saves the summary (<out dir>/step_<step>_train_vs_val.json).
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.extend(p for p in os.environ.get("SMPLX_PYLIB", "").split(":") if p)  # after site-packages: it holds an older numpy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("step", type=int); ap.add_argument("out"); ap.add_argument("--model", required=True)
    ap.add_argument("--num", type=int, default=32); ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--splits", default="val,train")
    ap.add_argument("--inference-steps", type=int, nargs="*", default=[0],
                    help="denoising steps to compare (0 = the checkpoint's); files get the suffix _n<steps>")
    args = ap.parse_args()
    from omegaconf import OmegaConf
    from PIL import Image

    from starVLA.dataloader.lerobot_datasets import get_vla_dataset
    from starVLA.model.framework.base_framework import build_framework
    from viz_action_chunk import bodies

    full = f"{args.run}/config.full.yaml"  # config.yaml of a resumed run only holds what the command line set
    cfg = OmegaConf.load(full if os.path.exists(full) else f"{args.run}/config.yaml")
    cfg.trainer.pretrained_checkpoint = None
    train = get_vla_dataset(data_cfg=cfg.datasets.vla_data)
    splits = {}
    for name, mix in (("val", cfg.datasets.val_data.data_mix), ("train", cfg.datasets.vla_data.data_mix)):
        data_cfg = copy.deepcopy(cfg.datasets.val_data)  # the evaluation's view of an example (frames, no augmentation)
        data_cfg.data_mix = mix
        data = get_vla_dataset(data_cfg=data_cfg)
        for dataset in data.datasets:
            dataset.set_transforms_metadata(train.merged_metadata[dataset.tag])
        if name not in args.splits.split(","):
            continue
        picks = np.random.default_rng(1).choice(len(data), size=args.num, replace=False)
        splits[name] = [data[int(i)] for i in picks]
        print(name, len(data), "steps;", args.num, "examples loaded", flush=True)

    model = build_framework(cfg=cfg)
    state = torch.load(f"{args.run}/checkpoints/steps_{args.step}_pytorch_model.pt", map_location="cpu")
    model.load_state_dict(state, strict=True)
    del state
    model = model.to("cuda").eval()
    os.makedirs(args.out, exist_ok=True)
    summary = {}
    for name, examples, steps in [(n, e, k) for k in args.inference_steps for n, e in splits.items()]:
        if steps:
            model.num_inference_timesteps = steps
        name = f"{name}_n{steps}" if steps else name
        predicted, recorded, psnr, copy_psnr = [], [], [], []
        for i in range(0, len(examples), args.batch):
            result = model.evaluate_future_video(examples[i:i + args.batch], seed=i)
            predicted.append(result["actions"]["predicted"]); recorded.append(result["actions"]["recorded"])
            psnr.append(result["metrics"]["video_psnr"]); copy_psnr.append(result["metrics"]["video_psnr_copy"])
            if i == 0:
                Image.fromarray(result["grid"]).save(f"{args.out}/step_{args.step:07d}_{name}.png")
        predicted, recorded = np.concatenate(predicted), np.concatenate(recorded)
        states = np.stack([np.asarray(e["state"], dtype=np.float32).reshape(-1) for e in examples])
        np.savez(f"{args.out}/step_{args.step:07d}_{name}.npz", predicted=predicted, recorded=recorded, state=states,
                 lang=np.array([str(e["lang"]) for e in examples]))
        body, hand, hold, first = [], [], [], []
        for b in range(len(examples)):
            _, j_pre, _ = bodies(predicted[b], args.model)
            _, j_rec, _ = bodies(recorded[b], args.model)
            _, j_state, _ = bodies(states[b].reshape(1, -1), args.model)
            error = np.linalg.norm(j_pre - j_rec, axis=-1) * 100
            body.append(error[:, :22].mean()); hand.append(error[:, 25:55].mean()); first.append(error[0, :22].mean())
            hold.append((np.linalg.norm(j_state - j_rec, axis=-1) * 100)[:, :22].mean())
        summary[name] = {
            "examples": len(examples),
            "action_rmse": float(np.sqrt(np.mean((predicted - recorded) ** 2))),
            "action_rmse_hold": float(np.sqrt(np.mean((states[:, None] - recorded) ** 2))),
            "body_cm": float(np.mean(body)), "body_cm_median": float(np.median(body)),
            "body_cm_hold": float(np.mean(hold)), "body_cm_first_frame": float(np.mean(first)),
            "hand_cm": float(np.mean(hand)), "better_than_hold": int(np.sum(np.array(body) < np.array(hold))),
            "video_psnr": float(np.mean(psnr)), "video_psnr_copy": float(np.mean(copy_psnr)),
            "body_cm_each": [round(float(x), 2) for x in body], "hold_cm_each": [round(float(x), 2) for x in hold],
        }
        print(name, json.dumps(summary[name]), flush=True)
    tag = "_steps" + "-".join(map(str, args.inference_steps)) if any(args.inference_steps) else ""
    with open(f"{args.out}/step_{args.step:07d}_train_vs_val{tag}.json", "w") as f:
        json.dump(summary, f, indent=1)
    print("done")


if __name__ == "__main__":
    main()
