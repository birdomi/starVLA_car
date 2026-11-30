# When does which part of each hand touch? Share of each hand region's vertices in contact, per frame, per method.
# Usage: contact_timeline.py <fit.npz> <out.png> <title> <label=contact.npz> ...
import sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body_model
fit_path, out, title = sys.argv[1:4]; methods = [a.split("=", 1) for a in sys.argv[4:]]
fit = np.load(fit_path, allow_pickle=True); V = np.load(fit_path.replace(".npz", ".vertices.npy")).astype(np.float32); J = fit["joints"]
_, _, ids, JOINT_NAMES = body_model.load(fit_path)
FINGERS = ("thumb", "index", "middle", "ring", "pinky"); REGIONS = (*FINGERS, "palm")

def regions(side, f=0):
    """region index of each of the 778 hand vertices: nearest finger (from its knuckle outwards) within 1.3 cm, else palm"""
    verts = V[f][ids[side + "_hand"]]; best = np.full(778, np.inf); label = np.full(778, 5)
    for k, finger in enumerate(FINGERS):
        names = [f"{side}_{finger}{i}" for i in ((2, 3) if finger == "thumb" else (1, 2, 3))] + [f"{side}_{finger}"]
        pts = J[f][[JOINT_NAMES.index(n) for n in names]]
        for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            t = np.clip(((verts - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1); d = np.linalg.norm(verts - (a + t[:, None] * (b - a)), axis=1)
            ok = (d < 0.013) & (d < best) & ((t > 0.15) if i == 0 else np.ones(778, bool))
            best[ok] = d[ok]; label[ok] = k
    return label

label = {side: regions(side) for side in ("left", "right")}
ramp = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
INK, MUTED = "#1a1a19", "#6b6b68"
fig, axes = plt.subplots(len(methods), 2, figsize=(11, 1.9 * len(methods) + 0.9), squeeze=False, facecolor="#fcfcfb", sharex=True, gridspec_kw=dict(hspace=0.35))
for r, (name, path) in enumerate(methods):
    data = np.load(path); frames = data["frames"]
    contact = data["prob"] > float(data["threshold"]) if "prob" in data.files else data["dist"] < 0.01
    for c, side in enumerate(("left", "right")):
        share = np.stack([contact[:, c][:, label[side] == k].mean(1) for k in range(6)]) * 100  # [6, T]
        ax = axes[r, c]; ax.set_facecolor("#fcfcfb")
        im = ax.imshow(share, aspect="auto", cmap=ramp, vmin=0, vmax=100, extent=(frames[0] / 30, (frames[-1] + 1) / 30, 6, 0), interpolation="nearest")
        for y in range(1, 6): ax.axhline(y, color="#fcfcfb", lw=2)
        ax.set_yticks(np.arange(6) + 0.5, REGIONS, color=INK, fontsize=9); ax.tick_params(length=0, colors=MUTED, labelsize=9)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(f"{name} - {side} hand", loc="left", fontsize=10, color=INK)
        if r == len(methods) - 1: ax.set_xlabel("time in the episode (s)", color=MUTED, fontsize=9)
cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02); cbar.set_label("share of the region's vertices in contact (%)", color=MUTED, fontsize=9)
cbar.outline.set_visible(False); cbar.ax.tick_params(length=0, colors=MUTED, labelsize=8)
fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
fig.savefig(out, dpi=130, bbox_inches="tight", facecolor="#fcfcfb"); print("wrote", out, {s: np.bincount(label[s], minlength=6).tolist() for s in label})
