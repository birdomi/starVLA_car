# Contact pictures for EgoDex frames: per frame one row per method -- the camera image with the contact vertices of
# the fitted hands, and each hand drawn from its palm side and its back side with the contact area in red.
# Usage: show_contact.py <episode.hdf5> <fit.npz> <out.png> <label=contact.npz> ... [--objects objects.npz]
import sys, numpy as np, h5py, cv2
args = sys.argv[1:]; objects = None
if "--objects" in args: i = args.index("--objects"); objects = np.load(args[i + 1]); del args[i:i + 2]
ep, fit_path, out = args[:3]; methods = [a.split("=", 1) for a in args[3:]]
fit = np.load(fit_path, allow_pickle=True); V = np.load(fit_path.replace(".npz", ".vertices.npy")).astype(np.float32); J = fit["joints"]
ids = np.load("/mnt/DATA3/yyg/body_models/smplx/MANO_SMPLX_vertex_ids.npz")
faces = np.load("/mnt/DATA3/yyg/body_models/smplx/SMPLX_NEUTRAL.npz")["f"].astype(np.int64)
hand_faces = {}
for side in ("left", "right"):  # the hand's triangles, in the 778-vertex hand numbering
    lut = np.full(V.shape[1], -1); lut[ids[side + "_hand"]] = np.arange(778)
    hand_faces[side] = lut[faces][(lut[faces] >= 0).all(1)]
JOINT = {"left": dict(wrist=20, index=25, middle=28, pinky=31), "right": dict(wrist=21, index=40, middle=43, pinky=46)}
with h5py.File(ep) as h:
    cams = h["transforms/camera"][:]; K = h["camera/intrinsic"][:]
GREY, PALE, RED = np.array([205, 205, 205.0]), np.array([150, 215, 245.0]), np.array([40, 40, 225.0])

def scores(name, data, n):
    """per hand: (score 0..1 [778], contact mask [778])"""
    if "prob" in data.files:
        p = data["prob"][n]; return p, p > float(data["threshold"])
    d = data["dist"][n]; return np.clip(1 - d / 0.04, 0, 1), d < 0.01

def colours(score, contact):
    c = GREY + (PALE - GREY) * np.nan_to_num(score)[:, None]; c[contact] = RED; return c

def render_hand(verts, tri, colour, origin, up, normal, size=(230, 300)):
    """orthographic view from the side `normal` points to; painter's algorithm"""
    right = np.cross(up, normal); p = verts - origin
    xy = np.stack((p @ right, p @ up), 1); depth = p @ normal
    img = np.full((size[1], size[0], 3), 255, np.uint8); scale = size[1] / 0.26
    px = np.stack((size[0] / 2 + xy[:, 0] * scale, size[1] - 25 - xy[:, 1] * scale), 1)
    fn = np.cross(verts[tri[:, 1]] - verts[tri[:, 0]], verts[tri[:, 2]] - verts[tri[:, 0]]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-9
    shade = 0.55 + 0.45 * np.abs(fn @ normal)
    for t in np.argsort(depth[tri].mean(1)):
        cv2.fillConvexPoly(img, np.round(px[tri[t]]).astype(np.int32), (colour[tri[t]].mean(0) * shade[t]).tolist(), lineType=cv2.LINE_AA)
    return img

loaded = [(name, np.load(path)) for name, path in methods]
frames = [int(f) for f in loaded[0][1]["frames"]]
cap = cv2.VideoCapture(ep.replace(".hdf5", ".mp4")); rows = []
for n, f in enumerate(frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, frame = cap.read(); assert ok
    cam_inv = np.linalg.inv(cams[f])
    def project(points):
        pc = (cam_inv @ np.c_[points, np.ones(len(points))].T).T[:, :3]; uv = (K @ pc.T).T
        return uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
    hand_uv = {side: project(V[f][ids[side + "_hand"]]) for side in ("left", "right")}
    both = np.concatenate(list(hand_uv.values())); c = both.mean(0); half = max(np.ptp(both[:, 0]), np.ptp(both[:, 1]) * 16 / 9, 500) * 0.65
    x0, y0 = int(np.clip(c[0] - half, 0, 1920 - 2 * half)), int(np.clip(c[1] - half * 9 / 16, 0, 1080 - 2 * half * 9 / 16))
    x1, y1 = int(x0 + 2 * half), int(y0 + 2 * half * 9 / 16)
    for name, data in loaded:
        m = list(data["frames"]).index(f); score, contact = scores(name, data, m)
        img = frame.copy()
        if objects is not None and "dist" in data.files and f"masks_{f}" in objects.files:
            masks = np.unpackbits(objects[f"masks_{f}"])[: np.prod(objects[f"shape_{f}"])].reshape(objects[f"shape_{f}"]).astype(np.uint8)
            for k, mask in enumerate(masks):
                cv2.drawContours(img, cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 255, 0), 3)
        for s, side in enumerate(("left", "right")):
            for (u, v), hit in zip(hand_uv[side], contact[s]):
                if hit: cv2.circle(img, (int(u), int(v)), 5, (0, 0, 255), -1)
        view = cv2.resize(img[y0:y1, x0:x1], (640, 360))
        cv2.putText(view, f"frame {f}  {name}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 4); cv2.putText(view, f"frame {f}  {name}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)
        view = cv2.copyMakeBorder(view, 0, 0, 0, 0, cv2.BORDER_CONSTANT)
        panels = [np.concatenate((view, np.full((300 - 360, 640, 3), 255, np.uint8)), 0) if False else view]
        hands = []
        for s, side in enumerate(("left", "right")):
            j = JOINT[side]; w = J[f][j["wrist"]]; up = J[f][j["middle"]] - w; up /= np.linalg.norm(up)
            normal = np.cross(J[f][j["index"]] - w, J[f][j["pinky"]] - w) * (1 if side == "right" else -1)
            normal -= up * (normal @ up); normal /= np.linalg.norm(normal)  # out of the palm
            col = colours(score[s], contact[s]); verts = V[f][ids[side + "_hand"]]
            for label, direction in (("palm", normal), ("back", -normal)):
                r = render_hand(verts, hand_faces[side], col, w, up, direction)
                cv2.putText(r, f"{side} {label}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
                cv2.putText(r, f"{int(contact[s].sum())} of 778", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1)
                hands.append(r)
        hands = np.concatenate(hands, 1); hands = cv2.copyMakeBorder(hands, 30, 30, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        rows.append(np.concatenate((view, hands), 1))
if out.endswith(".mp4"):  # one video frame per episode frame: its rows stacked
    per = len(loaded); size = (rows[0].shape[1], rows[0].shape[0] * per)
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), float(sys.modules["__main__"].__dict__.get("FPS", 10)), size)
    for i in range(0, len(rows), per): writer.write(np.concatenate(rows[i:i + per], 0))
    writer.release(); print("wrote", out, size, len(rows) // per, "frames")
else:
    cv2.imwrite(out, np.concatenate(rows, 0)); print("wrote", out, np.concatenate(rows, 0).shape)
