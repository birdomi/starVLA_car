"""One figure per evaluation example of a Cosmos3EdgePolicy run: what the model was given and what it produced.

    row 1  input: the instruction, the 5 head-camera frames (t-0.8 s .. t) and the SMPL-X state at t
    row 2  recorded future frames (t+0.2 .. t+0.8 s)     row 3  the generated ones
    row 4  recorded SMPL-X action chunk at 5 of its 50 frames     row 5  the predicted one

Reads <samples>/step_<step>_actions.npz (predicted / recorded / state / lang), <samples>/step_<step>.png (the
generated frames) and the same validation examples the trainer's hook picks (the head-camera frames).

    OMP_NUM_THREADS=1 python viz_eval_io.py <config yaml> <samples dir> <step> <out prefix> --model <smplx dir>
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.extend(p for p in os.environ.get("SMPLX_PYLIB", "").split(":") if p)  # after site-packages: it holds an older numpy
from viz_action_chunk import PREDICTED, RECORDED, bodies  # noqa: E402

FONT = "/hrds/scratch/ygyu/fonts/dl/NotoSansKR.ttf"
STATE = [0.62, 0.62, 0.62]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("samples"); ap.add_argument("step", type=int); ap.add_argument("out")
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from omegaconf import OmegaConf
    from PIL import Image

    if os.path.exists(FONT):
        font_manager.fontManager.addfont(FONT)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    cfg = OmegaConf.load(args.config)
    world = cfg.framework.world_model
    height, width = [int(x) for x in world.image_size]
    num_future, num_past = int(world.future_frames), int(world.past_frames)
    stem = f"{args.samples}/step_{args.step:07d}"
    data = np.load(f"{stem}_actions.npz")
    predicted, recorded, state = data["predicted"], data["recorded"], data["state"]
    B, T, _ = predicted.shape

    # the trainer's examples (Cosmos3EdgePolicy._load_eval_examples): the same picks of the validation mixture
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset

    val = get_vla_dataset(data_cfg=cfg.datasets.val_data)
    picks = np.random.default_rng(0).choice(len(val), size=B, replace=False)
    examples = [val[int(i)] for i in picks]
    grid = np.asarray(Image.open(f"{stem}.png").convert("RGB"))  # half size: per example [obs | futures] recorded, generated
    th, tw = grid.shape[0] // (2 * B), grid.shape[1] // (1 + num_future)
    eye = np.array([np.cos(np.radians(10)) * np.cos(np.radians(35)), np.cos(np.radians(10)) * np.sin(np.radians(35)),
                    np.sin(np.radians(10))])
    times = np.linspace(0, T - 1, 5).astype(int)

    def body(ax, vertices, faces, rgb, centre, title):
        tri = vertices[faces]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        colour = (0.35 + 0.65 * np.abs(n @ eye))[:, None] * np.array(rgb)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=colour, edgecolors="none"))
        for setl, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
            setl(centre[k] - 0.9, centre[k] + 0.9)
        ax.set_box_aspect((1, 1, 1), zoom=1.9); ax.view_init(10, 35); ax.set_axis_off()
        ax.set_title(title, fontsize=10)

    def frame(ax, image, title):
        ax.imshow(image); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=10)

    for b, example in enumerate(examples):
        if str(example["lang"]) != str(data["lang"][b]):
            raise ValueError(f"example {b}: the validation pick is not the saved one ({example['lang']!r})")
        offsets = [int(o) for o in example["frame_offsets"]]
        images = [np.asarray(img.convert("RGB").resize((width, height))) for img in example["image"]]
        given = [(o, img) for o, img in zip(offsets, images) if o <= 0][-(num_past + 1):]
        v_state, _, faces = bodies(state[b].reshape(1, -1), args.model)
        v_rec, j_rec, _ = bodies(recorded[b], args.model)
        v_pre, j_pre, _ = bodies(predicted[b], args.model)
        floor = min(v_state[..., 2].min(), v_rec[..., 2].min())
        for v in (v_state, v_rec, v_pre):
            v[..., 2] -= floor
        centre = np.array([*v_state[0][:, :2].mean(0), 0.9])
        err = np.linalg.norm(j_pre - j_rec, axis=-1)[:, :22].mean(1) * 100

        fig = plt.figure(figsize=(18, 17.5), dpi=70)
        gs = fig.add_gridspec(5, 6, height_ratios=[1, 1, 1, 1.5, 1.5], hspace=0.28, wspace=0.04,
                              left=0.07, right=0.995, top=0.93, bottom=0.01)
        fig.suptitle(f"{args.step}걸음 평가 · 예시 {b + 1}/{B}\n입력 지시문: \"{example['lang']}\"", fontsize=15)
        for i, (o, img) in enumerate(given):
            when = "지금 (t)" if o == 0 else f"{-o / 30:.1f}초 전"
            frame(fig.add_subplot(gs[0, i]), img, f"입력 카메라 · {when}")
        body(fig.add_subplot(gs[0, 5], projection="3d"), v_state[0], faces, STATE, centre, "입력 자세 (지금의 SMPL-X)")
        row = 2 * b * th
        for i in range(num_future):
            when = f"{(i + 1) * 6 / 30:.1f}초 뒤"
            cell = slice((1 + i) * tw, (2 + i) * tw)
            frame(fig.add_subplot(gs[1, 1 + i]), grid[row: row + th, cell], f"정답 영상 · {when}")
            frame(fig.add_subplot(gs[2, 1 + i]), grid[row + th: row + 2 * th, cell], f"예측 영상 · {when}")
        for i, t in enumerate(times):
            when = f"{(t + 1) / 30:.2f}초 뒤"
            body(fig.add_subplot(gs[3, 1 + i], projection="3d"), v_rec[t], faces, RECORDED, centre, f"정답 행동 · {when}")
            body(fig.add_subplot(gs[4, 1 + i], projection="3d"), v_pre[t], faces, PREDICTED, centre,
                 f"예측 행동 · {when} (관절 {err[t]:.0f} cm 차이)")
        for r, text in enumerate(("입력", "출력 1\n미래 영상\n(정답)", "출력 1\n미래 영상\n(모델 예측)",
                                  "출력 2\nSMPL-X 행동\n50프레임 중 5개\n(정답)", "출력 2\nSMPL-X 행동\n(모델 예측)")):
            box = gs[r, 0].get_position(fig)
            fig.text(0.008, (box.y0 + box.y1) / 2, text, fontsize=13, va="center", weight="bold",
                     color="black" if r in (0, 1, 3) else "tab:blue")
        fig.savefig(f"{args.out}_example{b}.png")
        plt.close(fig)
        print(f"example {b}: body joints {err.mean():.1f} cm | {example['lang'][:70]}")
    print("done", args.out)


if __name__ == "__main__":
    main()
