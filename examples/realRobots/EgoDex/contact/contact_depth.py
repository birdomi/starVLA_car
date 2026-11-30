# Method 2 (visible surface): object mask + monocular depth, scaled with the fitted body mesh, back-projected to 3D;
# contact = distance from every hand vertex to the nearest object point.
# Usage: contact_depth.py <episode.hdf5> <fit.npz> <objects.npz> <depth.npz> <out.npz>
import sys, numpy as np, h5py, cv2
from scipy.spatial import cKDTree
ep, fit_path, obj_path, depth_path, out = sys.argv[1:6]
V = np.load(fit_path.replace(".npz", ".vertices.npy")).astype(np.float32)
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body_model
_, faces, ids, _ = body_model.load(fit_path)
objects, depth = np.load(obj_path), np.load(depth_path)
with h5py.File(ep) as h:
    cams = h["transforms/camera"][:]; K = h["camera/intrinsic"][:]
frames = [int(f) for f in depth["frames"]]; names = list(objects["names"])
H, W = 1080, 1920
dist = np.full((len(frames), 2, 778), np.nan, np.float32); info = {}
for n, f in enumerate(frames):
    Vc = (np.linalg.inv(cams[f]) @ np.c_[V[f], np.ones(len(V[f]))].T).T[:, :3]
    uv = (K @ Vc.T).T; uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
    # body depth image: triangles in front of the camera, far ones first
    tri = faces[(Vc[faces][:, :, 2] > 0.05).all(1)]
    tri = tri[np.argsort(-Vc[tri][:, :, 2].mean(1))]
    zbuf = np.zeros((H, W), np.float32)
    for t in tri:
        p = uv[t]
        if p[:, 0].max() < 0 or p[:, 1].max() < 0 or p[:, 0].min() >= W or p[:, 1].min() >= H: continue
        cv2.fillConvexPoly(zbuf, np.round(p).astype(np.int32), float(Vc[t, 2].mean()))
    body = zbuf > 0
    zm, valid = depth[f"depth_{f}"], depth[f"valid_{f}"]
    inner = cv2.erode(body.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & valid & np.isfinite(zm)
    x, y = zm[inner].astype(np.float64), zbuf[inner].astype(np.float64)
    keep = np.ones(len(x), bool)
    for _ in range(5):  # z_mesh = a * z_moge + b on the body pixels, outliers dropped
        a, b = np.polyfit(x[keep], y[keep], 1); r = np.abs(a * x + b - y); keep = r < max(2.5 * np.median(r[keep]), 0.005)
    info[f"align_{f}"] = np.array([a, b, np.median(r[keep]), keep.mean(), len(x)])
    masks = np.unpackbits(objects[f"masks_{f}"])[: np.prod(objects[f"shape_{f}"])].reshape(objects[f"shape_{f}"]).astype(bool)
    near_body = cv2.dilate(body.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    obj = (masks.any(0) if len(masks) else np.zeros((H, W), bool)) & ~near_body & valid & np.isfinite(zm)
    vs, us = np.nonzero(obj)
    z = a * zm[vs, us] + b
    points = np.stack(((us - K[0, 2]) / K[0, 0] * z, (vs - K[1, 2]) / K[1, 1] * z, z), 1)
    info[f"object_points_{f}"] = points[:: max(1, len(points) // 20000)].astype(np.float32)
    print(f"frame {f}: depth fit z = {a:.3f} z_moge + {b:.3f}, residual {np.median(r[keep]) * 100:.1f} cm on {keep.mean() * 100:.0f}% of {len(x)} body pixels; "
          f"objects {[names[c] for c in objects[f'cls_{f}']]}, {len(points)} object pixels", flush=True)
    if len(points) < 50: continue
    tree = cKDTree(points)
    for s, side in enumerate(("left", "right")):
        dist[n, s] = tree.query(Vc[ids[side + "_hand"]])[0]
        print(f"   {side}: nearest {dist[n, s].min() * 100:.1f} cm, vertices within 1 cm {(dist[n, s] < 0.01).sum()}, within 2 cm {(dist[n, s] < 0.02).sum()}")
np.savez_compressed(out, frames=np.array(frames), dist=dist, **info); print("wrote", out)
