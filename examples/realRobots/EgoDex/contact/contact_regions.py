"""The 12 contact values per frame: for each hand, the mean contact probability over six regions (thumb, index,
middle, ring, pinky, palm). A finger's value is averaged over its last segment (the fingertip, all around): that
is where the predicted contact sits, and averaging the whole finger dilutes it (holding: index 0.60 -> 0.83, after
release 0.16 -> 0.24 on add_remove_lid/0). The palm's value is averaged over its inner side. The whole-region mean is
kept for comparison. Averaging the palm side of the whole finger instead was tried and is worse: it leaves the
fingertips out.

    python contact_regions.py <episode.hdf5> <fit.npz> <contact_haco.npz> <out.npz> <curves.png> <frames.png> [--smooth 5] [--frames 0,30,47,93]

<out.npz>: values [T, 12] (left thumb .. palm, right thumb .. palm), values_whole, region_of_vertex [2, 778],
counted [2, 778] (the vertices that are averaged). <curves.png>: the regions on the hand and both versions of the values over the episode.
<frames.png>: the video frame next to the two palms, every region filled by its value.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body_model

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
REGIONS = (*FINGERS, "palm")
SIDES = ("left", "right")


def regions(verts, joints, names, side):
    """(region index [778], fingertip [778] bool) of the hand vertices: the nearest finger (from its knuckle
    outwards) within 1.3 cm, else palm; fingertip = nearest to the finger's last segment"""
    best, label, tip = np.full(778, np.inf), np.full(778, 5), np.zeros(778, bool)
    for k, finger in enumerate(FINGERS):
        chain = [f"{side}_{finger}{i}" for i in ((2, 3) if finger == "thumb" else (1, 2, 3))] + [f"{side}_{finger}"]
        pts = joints[[names.index(n) for n in chain]]
        for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            t = np.clip(((verts - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            d = np.linalg.norm(verts - (a + t[:, None] * (b - a)), axis=1)
            ok = (d < 0.013) & (d < best) & ((t > 0.15) if i == 0 else np.ones(778, bool))
            best[ok], label[ok], tip[ok] = d[ok], k, i == len(pts) - 2
    return label, tip


def palm_frame(joints, names, side):
    """(wrist, unit vector along the middle finger, unit vector out of the palm)"""
    j = lambda n: joints[names.index(f"{side}_{n}")]
    up = j("middle1") - j("wrist")
    up /= np.linalg.norm(up)
    normal = np.cross(j("index1") - j("wrist"), j("pinky1") - j("wrist")) * (1 if side == "right" else -1)
    normal -= up * (normal @ up)
    return j("wrist"), up, normal / np.linalg.norm(normal)


def palm_side(kind, faces, ids, names):
    """[2, 778] bool: vertices whose surface faces the space in front of the palm (where a held object is), found on
    the flat rest-pose hand: the vertex normal points towards a point 5 cm in front of the palm centre."""
    import smplx, torch
    model = smplx.create(body_model.MODELS, model_type=kind, gender="neutral", use_pca=False, flat_hand_mean=True, num_betas=10, ext="npz")
    out = model()
    verts, joints = out.vertices[0].detach().numpy().astype(np.float64), out.joints[0].detach().numpy().astype(np.float64)
    normals = np.zeros_like(verts)
    face_normal = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normal)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    result = []
    for side in SIDES:
        _, _, out_of_palm = palm_frame(joints, names, side)
        knuckles = np.mean([joints[names.index(f"{side}_{f}1")] for f in ("index", "middle", "ring", "pinky")] + [joints[names.index(f"{side}_wrist")]], axis=0)
        focus = knuckles + 0.05 * out_of_palm
        vid = ids[side + "_hand"]
        towards = focus - verts[vid]
        towards /= np.linalg.norm(towards, axis=1, keepdims=True)
        result.append((normals[vid] * towards).sum(1) > 0.25)
    return np.stack(result)


def region_values(prob, labels, counted=None, smooth=1):
    """prob [T, 2, 778] -> [T, 12]; `counted` [2, 778] restricts the average; optional moving average over frames"""
    counted = np.ones((2, 778), bool) if counted is None else counted
    values = np.stack([np.nan_to_num(prob[:, s])[:, (labels[s] == k) & counted[s]].mean(1) for s in range(2) for k in range(6)], axis=1)
    if smooth > 1:
        padded = np.pad(values, ((smooth // 2, smooth // 2), (0, 0)), mode="edge")
        values = np.stack([np.convolve(padded[:, j], np.ones(smooth) / smooth, mode="valid") for j in range(values.shape[1])], axis=1)
    return values


if __name__ == "__main__":
    import cv2, h5py
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args = sys.argv[1:]
    smooth, picked = 5, None
    if "--smooth" in args:
        i = args.index("--smooth"); smooth = int(args[i + 1]); del args[i:i + 2]
    if "--frames" in args:
        i = args.index("--frames"); picked = [int(f) for f in args[i + 1].split(",")]; del args[i:i + 2]
    episode, fit_path, contact_path, out_npz, curves_png, frames_png = args[:6]
    kind, faces, ids, names = body_model.load(fit_path)
    fit = np.load(fit_path, allow_pickle=True)
    V = np.load(fit_path.replace(".npz", ".vertices.npy")).astype(np.float32)
    J = fit["joints"]
    contact = np.load(contact_path)
    frames, prob = [int(f) for f in contact["frames"]], contact["prob"]
    f0 = frames[0]
    assigned = [regions(V[f0][ids[side + "_hand"]], J[f0], names, side) for side in SIDES]
    labels, tips = [a[0] for a in assigned], np.stack([a[1] for a in assigned])
    counted = np.where(np.stack(labels) == 5, palm_side(kind, faces, ids, names), tips)  # fingertips, inner palm
    whole, values = region_values(prob, labels, smooth=smooth), region_values(prob, labels, counted, smooth)
    np.savez(out_npz, frames=np.array(frames), values=values, values_whole=whole, columns=np.array([f"{s}_{r}" for s in SIDES for r in REGIONS]),
             region_of_vertex=np.stack(labels), counted=counted, smooth=smooth)
    for s, side in enumerate(SIDES):
        print(f"{side}: vertices per region {dict(zip(REGIONS, np.bincount(labels[s], minlength=6).tolist()))}, averaged "
              f"{dict(zip(REGIONS, [int(((labels[s] == k) & counted[s]).sum()) for k in range(6)]))}")
    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    print("whole region: min", whole.min(0), "\n              max", whole.max(0))
    print("fingertips:   min", values.min(0), "\n              max", values.max(0))

    COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # fixed order: thumb .. palm
    RAMP = ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # sequential, light -> dark
    INK, MUTED, SURFACE, UNUSED = "#1a1a19", "#6b6b68", "#fcfcfb", (222, 221, 216)
    to_bgr = lambda c: tuple(int(c[i:i + 2], 16) for i in (5, 3, 1))
    hand_tri = {}
    for side in SIDES:
        lut = np.full(V.shape[1], -1); lut[ids[side + "_hand"]] = np.arange(778)
        hand_tri[side] = lut[faces][(lut[faces] >= 0).all(1)]

    def draw_hand(f, s, vertex_bgr, back=False, size=(300, 450), scale=2100.0):
        """one hand of frame f seen from its palm side (or its back), filled with the given vertex colours [778, 3]"""
        side = SIDES[s]; verts = V[f][ids[side + "_hand"]]; tri = hand_tri[side]
        wrist, up, normal = palm_frame(J[f], names, side)
        direction = -normal if back else normal
        right = np.cross(up, direction); p = verts - wrist
        px = np.stack((size[0] / 2 + p @ right * scale, size[1] - 25 - p @ up * scale), 1)
        fn = np.cross(verts[tri[:, 1]] - verts[tri[:, 0]], verts[tri[:, 2]] - verts[tri[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-9
        shade = 0.62 + 0.38 * np.abs(fn @ direction)
        img = np.full((size[1], size[0], 3), 252, np.uint8)
        for t in np.argsort((p @ direction)[tri].mean(1)):
            cv2.fillConvexPoly(img, np.round(px[tri[t]]).astype(np.int32), tuple(float(c) for c in vertex_bgr[tri[t]].mean(0) * shade[t]), lineType=cv2.LINE_AA)
        return img, px

    def region_colours(s):  # counted vertices in their region's colour, the rest light grey
        c = np.tile(np.array(UNUSED, float), (778, 1))
        for k in range(6):
            c[(labels[s] == k) & counted[s]] = to_bgr(COLOURS[k])
        return c

    # ---- picture 1: the regions, and the values over the episode (whole region vs palm side)
    fig = plt.figure(figsize=(14.5, 5.2), facecolor=SURFACE)
    grid = fig.add_gridspec(2, 3, width_ratios=(1.05, 1, 1), hspace=0.36, wspace=0.16)
    ax = fig.add_subplot(grid[:, 0])
    ax.imshow(cv2.cvtColor(np.concatenate([draw_hand(f0, 1, region_colours(1), back)[0] for back in (False, True)], 1), cv2.COLOR_BGR2RGB)); ax.axis("off")
    ax.set_title("vertices that are averaged (right hand: palm side, back)\nfingertips and inner palm; grey = not counted", loc="left", fontsize=10, color=INK)
    for k, region in enumerate(REGIONS):
        ax.plot([], [], "s", color=COLOURS[k], ms=9, label=f"{region} ({int(((labels[1] == k) & counted[1]).sum())} of {int((labels[1] == k).sum())})")
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK, bbox_to_anchor=(0.5, 0.02), columnspacing=1.0, handletextpad=0.3)
    time = np.array(frames) / 30.0
    for s, side in enumerate(SIDES):
        for c, (title, data) in enumerate((("whole finger / whole palm", whole), ("fingertip / inner palm", values))):
            ax = fig.add_subplot(grid[s, c + 1]); ax.set_facecolor(SURFACE)
            for k in range(6):
                ax.plot(time, data[:, s * 6 + k], color=COLOURS[k], lw=2)
            ax.set_ylim(-0.03, 1.03); ax.set_xlim(time[0], time[-1]); ax.grid(axis="y", color="#e6e5e0", lw=0.8)
            for spine in ("top", "right", "left"): ax.spines[spine].set_visible(False)
            ax.spines["bottom"].set_color("#c9c8c2"); ax.tick_params(length=0, colors=MUTED, labelsize=8.5)
            if c: ax.set_yticklabels([])
            ax.set_title(f"{side} hand, {title}", loc="left", fontsize=10, color=INK)
            if s == 1: ax.set_xlabel("time in the episode (s)", color=MUTED, fontsize=9)
    fig.suptitle("Region value = mean contact probability of the region's vertices", x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(curves_png, dpi=130, bbox_inches="tight", facecolor=SURFACE)

    # ---- picture 2: frames, every region filled by its value
    ramp = np.array([to_bgr(c) for c in RAMP], float)
    shade_of = lambda v: np.array([np.interp(np.clip(v, 0, 1) * 5, np.arange(6), ramp[:, i]) for i in range(3)])
    with h5py.File(episode) as h:
        cams, K = h["transforms/camera"][:], h["camera/intrinsic"][:]
    cap = cv2.VideoCapture(episode.replace(".hdf5", ".mp4")); rows = []
    for f in (picked or [frames[0], frames[len(frames) // 3], frames[len(frames) // 2], frames[-1]]):
        n = frames.index(f)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, frame = cap.read(); assert ok
        both = np.concatenate([V[f][ids[side + "_hand"]] for side in SIDES])
        pc = (np.linalg.inv(cams[f]) @ np.c_[both, np.ones(len(both))].T).T[:, :3]; uv = (K @ pc.T).T; uv = uv[:, :2] / uv[:, 2:3]
        c = uv.mean(0); half = max(np.ptp(uv[:, 0]), np.ptp(uv[:, 1]) * 16 / 9, 500) * 0.65
        x0, y0 = int(np.clip(c[0] - half, 0, 1920 - 2 * half)), int(np.clip(c[1] - half * 9 / 16, 0, 1080 - 2 * half * 9 / 16))
        view = cv2.resize(frame[y0:int(y0 + 2 * half * 9 / 16), x0:int(x0 + 2 * half)], (800, 450))
        cv2.rectangle(view, (0, 0), (800, 32), (30, 30, 30), -1)
        cv2.putText(view, f"frame {f} ({f / 30:.2f} s)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panels = [view]
        for s, side in enumerate(SIDES):
            colour = np.tile(np.array(UNUSED, float), (778, 1))
            for k in range(6):
                colour[(labels[s] == k) & counted[s]] = shade_of(values[n, s * 6 + k])
            img, px = draw_hand(f, s, colour)
            cv2.putText(img, f"{side} palm", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
            for k, region in enumerate(REGIONS):  # the value, written at the region's counted vertices
                at = px[(labels[s] == k) & counted[s]].mean(0) if k == 5 else px[(labels[s] == k) & counted[s]][np.argmin(px[(labels[s] == k) & counted[s]][:, 1])] - [0, 12 + 17 * (k % 2)]
                text = f"{values[n, s * 6 + k]:.2f}"
                (w, h_), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                org = (int(np.clip(at[0] - w / 2, 2, img.shape[1] - w - 2)), int(np.clip(at[1], 40, img.shape[0] - 4)))
                cv2.rectangle(img, (org[0] - 2, org[1] - h_ - 3), (org[0] + w + 2, org[1] + 3), (252, 252, 252), -1)
                cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
            panels.append(img)
        rows.append(np.concatenate(panels, 1))
    picture = np.concatenate(rows, 0)
    bar = np.full((46, picture.shape[1], 3), 252, np.uint8)  # colour scale
    for x in range(300):
        cv2.line(bar, (840 + x, 12), (840 + x, 30), tuple(float(v) for v in shade_of(x / 299)), 1)
    for v in (0, 0.5, 1):
        cv2.putText(bar, f"{v:g}", (840 + int(v * 299) - 6, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    cv2.putText(bar, "each region is filled by its value (fingertips, inner palm); grey = not counted", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(frames_png, np.concatenate((bar, picture), 0))
    print("wrote", out_npz, curves_png, frames_png)
