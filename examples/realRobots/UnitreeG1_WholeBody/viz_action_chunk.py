"""Draw the SMPL-X action chunks a Cosmos3EdgePolicy evaluation saved (samples/step_<step>_actions.npz: `predicted`
and `recorded` [B, horizon, 178] in the observed frame's heading frame, `lang`) as bodies: recorded | predicted |
both, one video per example and one sheet of all examples at 5 times of the chunk.

    OMP_NUM_THREADS=1 python viz_action_chunk.py <step_*_actions.npz> <out prefix> --model <smplx model dir>

Prints the mean distance between the predicted and the recorded joints (22 body joints / 30 hand joints, cm).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "omega_home"))
from omega_to_smplx import forward  # noqa: E402
from prepare_mncai_smplx import SMPLX_PARTS  # noqa: E402

FPS = 30
RECORDED, PREDICTED = [0.80, 0.72, 0.62], [0.45, 0.62, 0.85]
_DRAW = None


def _draw(args):
    return _DRAW(*args)


def bodies(chunk, model_dir):
    """[T, 178] (or the scaled 150-D of SMPLXScale) -> (vertices [T, V, 3], joints [T, J, 3], faces), z up."""
    if chunk.shape[-1] != sum(n for key, n in SMPLX_PARTS if key != "betas"):
        import importlib.util  # by path: other benchmarks have a data_config module too

        spec = importlib.util.spec_from_file_location(
            "smplx30_data_config", os.path.join(HERE, "train_files", "data_registry", "data_config.py"))
        module = sys.modules.get(spec.name) or importlib.util.module_from_spec(spec)
        if spec.name not in sys.modules:
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        chunk = module.smplx_unscale(chunk)
    params, i = {"betas": np.zeros(10, np.float32)}, 0
    for key, n in SMPLX_PARTS:
        if key != "betas":
            params[key] = chunk[:, i:i + n].astype(np.float32)
            i += n
    return forward(params, model_dir, canonical=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz"); ap.add_argument("out"); ap.add_argument("--model", required=True)
    ap.add_argument("--step", type=int, default=2); ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    import multiprocessing as mp

    import av
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    data = np.load(args.npz, allow_pickle=False)
    predicted, recorded = data["predicted"].astype(np.float32), data["recorded"].astype(np.float32)
    langs = [str(x) for x in data["lang"]] if "lang" in data else [""] * len(predicted)
    B, T, _ = predicted.shape
    meshes = []
    for b in range(B):
        v_rec, j_rec, faces = bodies(recorded[b], args.model)
        v_pre, j_pre, _ = bodies(predicted[b], args.model)
        floor = min(v_rec[..., 2].min(), v_pre[..., 2].min())
        v_rec[..., 2] -= floor; v_pre[..., 2] -= floor
        err = np.linalg.norm(j_pre - j_rec, axis=-1) * 100  # [T, J] cm
        meshes.append((v_rec, v_pre, err))
        print(f"example {b}: body joints {err[:, :22].mean():.1f} cm (last frame {err[-1, :22].mean():.1f}), "
              f"hand joints {err[:, 25:55].mean():.1f} cm, pelvis path {np.linalg.norm(j_pre[-1, 0] - j_rec[-1, 0]) * 100:.1f} cm"
              f" off at the end | {langs[b][:70]}")
    eye = np.array([np.cos(np.radians(10)) * np.cos(np.radians(35)), np.cos(np.radians(10)) * np.sin(np.radians(35)),
                    np.sin(np.radians(10))])

    def shade(tri, rgb):
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        return (0.35 + 0.65 * np.abs(n @ eye))[:, None] * np.array(rgb)

    def panel(ax, parts, centre, title):
        ax.clear()
        for vertices, rgb, alpha in parts:
            tri = vertices[faces]
            ax.add_collection3d(Poly3DCollection(tri, facecolors=shade(tri, rgb), edgecolors="none", alpha=alpha))
        for setl, k in ((ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)):
            setl(centre[k] - 0.9, centre[k] + 0.9)
        ax.set_box_aspect((1, 1, 1), zoom=1.75); ax.view_init(10, 35); ax.set_axis_off()
        if title:
            ax.set_title(title, fontsize=11)

    fig = plt.figure(figsize=(13, 5.6), dpi=80)
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.88, wspace=0.0)
    axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]

    def draw(b, t):
        v_rec, v_pre, err = meshes[b]
        centre = np.array([*v_rec[t][:, :2].mean(0), 0.9])
        panel(axes[0], [(v_rec[t], RECORDED, 1.0)], centre, "recorded")
        panel(axes[1], [(v_pre[t], PREDICTED, 1.0)], centre, "predicted")
        panel(axes[2], [(v_rec[t], RECORDED, 0.45), (v_pre[t], PREDICTED, 0.45)], centre,
              f"both: body joints {err[t, :22].mean():.1f} cm apart")
        fig.suptitle(f"{langs[b][:90]}\nframe t+{t + 1} of {T}  ({(t + 1) / FPS:.2f} s after the observation)", fontsize=11)
        fig.canvas.draw()
        return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

    global _DRAW
    _DRAW = draw  # forked workers inherit it
    times = sorted(set(list(range(0, T, args.step)) + [T - 1]))
    jobs = [(b, t) for b in range(B) for t in times]
    with mp.get_context("fork").Pool(args.workers) as pool:
        images = dict(zip(jobs, pool.map(_draw, jobs, chunksize=2)))
    picks = [times[i] for i in np.linspace(0, len(times) - 1, 5).astype(int)]
    for b in range(B):
        container = av.open(f"{args.out}_example{b}.mp4", "w")
        stream = container.add_stream("libx264", rate=max(1, FPS // args.step // 2))  # half speed
        h, w = images[(b, times[0])].shape[:2]
        stream.width, stream.height, stream.pix_fmt = w // 2 * 2, h // 2 * 2, "yuv420p"
        for _ in range(3):  # the chunk is 1.67 s: played three times
            for t in times:
                frame = av.VideoFrame.from_ndarray(images[(b, t)][: stream.height, : stream.width], format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
    # the sheet: one row per example, the "both" panel at 5 times
    w3 = images[jobs[0]].shape[1] // 3
    rows = [np.concatenate([images[(b, t)][:, 2 * w3: 3 * w3] for t in picks], axis=1) for b in range(B)]
    plt.imsave(f"{args.out}_sheet.png", np.concatenate(rows, axis=0))
    print("done", args.out, "frames of the sheet: t+" + ", t+".join(str(t + 1) for t in picks))


if __name__ == "__main__":
    main()
