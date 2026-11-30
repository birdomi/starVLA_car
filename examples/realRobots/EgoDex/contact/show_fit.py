# Picture of an EgoDex SMPL-X fit: the fitted body projected into the headset camera (over the video frame) and seen
# from the front and the side, with the EgoDex joints. Usage: show_fit.py <episode.hdf5> <fit.npz> <out.png> [frames]
import sys, numpy as np, h5py, cv2
ep, fit_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
fit = np.load(fit_path, allow_pickle=True); V = np.load(fit_path.replace(".npz", ".vertices.npy")).astype(np.float32)
with h5py.File(ep) as h:
    P = {k: h["transforms"][k][:] for k in h["transforms"]}; K = h["camera/intrinsic"][:]
T = len(V); frames = [int(f) for f in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0, T // 2, T - 1]
ego_names = [k for k in P if k != "camera"]
cap = cv2.VideoCapture(ep.replace(".hdf5", ".mp4"))
def project(points, cam):  # world -> pixels; EgoDex camera: x right, y down, z forward
    pc = (np.linalg.inv(cam) @ np.c_[points, np.ones(len(points))].T).T[:, :3]
    uv = (K @ pc.T).T; return uv[:, :2] / uv[:, 2:3], pc[:, 2]
rows = []
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, img = cap.read(); assert ok
    cam = P["camera"][f]
    uv, z = project(V[f][::3], cam)
    for (u, v), d in zip(uv, z):
        if d > 0.05 and 0 <= u < img.shape[1] and 0 <= v < img.shape[0]: cv2.circle(img, (int(u), int(v)), 2, (0, 140, 255), -1)
    uv, z = project(np.stack([P[k][f][:3, 3] for k in ego_names]), cam)
    for (u, v), d in zip(uv, z):
        if d > 0.05 and 0 <= u < img.shape[1] and 0 <= v < img.shape[0]: cv2.circle(img, (int(u), int(v)), 6, (0, 255, 0), 2)
    cv2.putText(img, f"frame {f}: SMPL-X vertices (orange), EgoDex joints (green)", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    img = cv2.resize(img, (960, 540))
    # front (looking at the person) and side views, 540 px tall, 2.0 m of height
    yaw = float(fit["root_orient"][f][1]); c, s = np.cos(-yaw), np.sin(-yaw); R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    centre = fit["trans"][f] * [1, 0, 1]
    body = (V[f] - centre) @ R.T; ego = (np.stack([P[k][f][:3, 3] for k in ego_names]) - centre) @ R.T
    views = []
    for axis, label in ((0, "front"), (2, "side")):
        view = np.full((540, 360, 3), 255, np.uint8); scale = 540 / 2.0
        def pix(p): return (int(180 + p[axis] * scale * (-1 if axis == 0 else 1)), int(530 - p[1] * scale))
        for p in body[::4]: cv2.circle(view, pix(p), 1, (0, 140, 255), -1)
        for p in ego: cv2.circle(view, pix(p), 3, (0, 160, 0), -1)
        cv2.line(view, (0, 530), (360, 530), (160, 160, 160), 1); cv2.putText(view, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        views.append(view)
    rows.append(np.concatenate([img, *views], axis=1))
cv2.imwrite(out, np.concatenate(rows, axis=0)); print("wrote", out)
