"""The fitted SMPL-X body and the hand contact in one picture, per frame of an EgoDex episode:

  left, top      the original camera image
  left, bottom   the same image with the fitted hands drawn over the real ones (contact area in red)
  next           each hand from its palm side and its back side (left hand above, right hand below)
  middle         the whole body seen from the front-right (the legs are the fixed standing pose)
  right          close on the hands, from the front and above; cyan dots are the object's visible surface
                 (with --objects-3d)

    python show_body_contact.py <episode.hdf5> <fit.npz> <contact.npz> <out.png | out.mp4> [--objects-3d contact_depth.npz]

<contact.npz> is the output of contact_haco.py (prob) or contact_depth.py (dist); a .png stacks its frames, a .mp4
plays them.
"""

import sys

import cv2
import h5py
import numpy as np

args = sys.argv[1:]
objects_3d = None
if "--objects-3d" in args:
    i = args.index("--objects-3d")
    objects_3d = np.load(args[i + 1])
    del args[i : i + 2]
episode, fit_path, contact_path, out = args[:4]

import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import body_model

KIND, faces, ids, NAMES = body_model.load(fit_path)
fit = np.load(fit_path, allow_pickle=True)
V = np.load(fit_path.replace(".npz", ".vertices.npy")).astype(np.float32)
J = fit["joints"]
contact_data = np.load(contact_path)
frames = [int(f) for f in contact_data["frames"]]
with h5py.File(episode) as h:
    cams = h["transforms/camera"][:]
    K = h["camera/intrinsic"][:]

SKIN, PALE, RED, CYAN = np.array([196, 203, 214.0]), np.array([150, 215, 245.0]), np.array([40, 40, 225.0]), (220, 190, 0)
SIDES = ("left", "right")
LABEL = {"smplh": "SMPL-H", "smplx": "SMPL-X"}[KIND]
JOINT = {side: {part: NAMES.index(f"{side}_{part}" + ("" if part == "wrist" else "1")) for part in ("wrist", "index", "middle", "pinky")} for side in SIDES}
hand_faces = {}
for side in SIDES:  # the hand's triangles, in the 778-vertex hand numbering
    lut = np.full(V.shape[1], -1)
    lut[ids[side + "_hand"]] = np.arange(778)
    hand_faces[side] = lut[faces][(lut[faces] >= 0).all(1)]


def hand_values(n):
    """(score 0..1, contact mask) [2, 778] of contact frame n"""
    if "prob" in contact_data.files:
        p = contact_data["prob"][n]
        return np.nan_to_num(p), np.nan_to_num(p) > float(contact_data["threshold"])
    d = contact_data["dist"][n]
    return np.nan_to_num(np.clip(1 - d / 0.04, 0, 1)), np.nan_to_num(d, nan=1.0) < 0.01


def vertex_colours(score, contact):
    """BGR per body vertex: skin, the hands shaded by their score, contact vertices red"""
    colour = np.tile(SKIN, (V.shape[1], 1))
    for s, side in enumerate(SIDES):
        c = SKIN + (PALE - SKIN) * score[s][:, None]
        c[contact[s]] = RED
        colour[ids[side + "_hand"]] = c
    return colour


def draw_mesh(img, px, depth, tri, colour, normal_towards_viewer, points=None):
    """Painter's algorithm: triangles (and optional points [(px, depth)]) from far to near. `depth` grows towards
    the viewer; `normal_towards_viewer` [F] is the cosine between each face normal and the view direction."""
    front = normal_towards_viewer > 0
    tri, shade = tri[front], 0.45 + 0.55 * normal_towards_viewer[front]
    face_depth = depth[tri].mean(1)
    order = np.argsort(face_depth)
    polygons = np.round(px[tri]).astype(np.int32)
    face_colour = colour[tri].mean(1) * shade[:, None]
    point_order = np.argsort(points[1]) if points is not None else []
    k = 0
    for t in order:
        while k < len(point_order) and points[1][point_order[k]] < face_depth[t]:
            cv2.circle(img, tuple(int(v) for v in points[0][point_order[k]]), 2, CYAN, -1)
            k += 1
        cv2.fillConvexPoly(img, polygons[t], face_colour[t].tolist(), lineType=cv2.LINE_AA)
    for j in point_order[k:]:
        cv2.circle(img, tuple(int(v) for v in points[0][j]), 2, CYAN, -1)


def face_normals(verts, tri):
    n = np.cross(verts[tri[:, 1]] - verts[tri[:, 0]], verts[tri[:, 2]] - verts[tri[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


def third_person(verts, colour, view, centre, pixels_per_metre, size, tri, object_points=None):
    """orthographic picture from the direction `view` (pointing from the scene to the viewer)"""
    x = np.cross([0, 1.0, 0], view)
    x /= np.linalg.norm(x)
    y = np.cross(view, x)
    project = lambda p: np.stack((size[0] / 2 + (p - centre) @ x * pixels_per_metre, size[1] / 2 - (p - centre) @ y * pixels_per_metre), 1)
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    points = (project(object_points), object_points @ view) if object_points is not None and len(object_points) else None
    draw_mesh(img, project(verts), verts @ view, tri, colour, face_normals(verts, tri) @ view, points)
    return img


def hand_view(verts, tri, colour, origin, up, normal, size=(160, 360)):
    right = np.cross(up, normal)
    p = verts - origin
    scale = 1050.0  # pixels per metre
    px = np.stack((size[0] / 2 + p @ right * scale, size[1] - 55 - p @ up * scale), 1)
    img = np.full((size[1], size[0], 3), 255, np.uint8)
    draw_mesh(img, px, p @ normal, tri, colour, np.abs(face_normals(verts, tri) @ normal))
    return img


def label(img, text, at=(8, 22), scale=0.55, colour=(30, 30, 30), band=False):
    if band:  # over a photo: white text on a dark strip
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv2.rectangle(img, (0, 0), (img.shape[1], at[1] + 10), (30, 30, 30), -1)
        colour = (255, 255, 255)
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def picture(n, f, frame):
    score, contact = hand_values(n)
    colour = vertex_colours(score, contact)
    verts = V[f]
    cam_inv = np.linalg.inv(cams[f])

    # --- camera image with the fitted hands over the real ones
    pc = (cam_inv @ np.c_[verts, np.ones(len(verts))].T).T[:, :3]
    uv = (K @ pc.T).T
    uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
    overlay = frame.copy()
    for side in SIDES:
        vid = ids[side + "_hand"]
        if pc[vid, 2].min() < 0.05:
            continue
        tri = vid[hand_faces[side]]
        normal = face_normals(pc, tri)
        towards = -(normal * (pc[tri].mean(1) / np.linalg.norm(pc[tri].mean(1), axis=1, keepdims=True))).sum(1)
        draw_mesh(overlay, uv, -pc[:, 2], tri, colour, towards)
    blended = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    both = np.concatenate([uv[ids[s + "_hand"]] for s in SIDES])
    c = both.mean(0)
    half = max(np.ptp(both[:, 0]), np.ptp(both[:, 1]) * 16 / 9, 500) * 0.65
    x0, y0 = int(np.clip(c[0] - half, 0, 1920 - 2 * half)), int(np.clip(c[1] - half * 9 / 16, 0, 1080 - 2 * half * 9 / 16))
    crop = lambda image: cv2.resize(image[y0 : int(y0 + 2 * half * 9 / 16), x0 : int(x0 + 2 * half)], (640, 360))
    original_view, camera_view = crop(frame), crop(blended)
    label(original_view, f"frame {f} ({f / 30:.2f} s): original video", band=True)
    label(camera_view, f"frame {f} ({f / 30:.2f} s): fitted {LABEL} hands over the video, contact in red", band=True)

    # --- each hand from its palm side and its back side
    hands = []
    for s, side in enumerate(SIDES):
        j = JOINT[side]
        wrist = J[f][j["wrist"]]
        up = J[f][j["middle"]] - wrist
        up /= np.linalg.norm(up)
        normal = np.cross(J[f][j["index"]] - wrist, J[f][j["pinky"]] - wrist) * (1 if side == "right" else -1)
        normal -= up * (normal @ up)
        normal /= np.linalg.norm(normal)  # out of the palm
        hv = verts[ids[side + "_hand"]]
        for name, direction in (("palm", normal), ("back", -normal)):
            view = hand_view(hv, hand_faces[side], colour[ids[side + "_hand"]], wrist, up, direction)
            label(view, f"{side} {name}")
            if name == "palm":
                label(view, f"{int(contact[s].sum())} of 778 in contact", at=(8, 42), scale=0.42, colour=(90, 90, 90))
            hands.append(view)
    left_column = np.concatenate((original_view, camera_view), 0)  # 640 x 720: the video, and the hands over it
    hand_grid = np.concatenate((np.concatenate(hands[:2], 1), np.concatenate(hands[2:], 1)), 0)  # 320 x 720

    # --- the body from the front-right, whole and close on the hands
    yaw = float(fit["root_orient"][f][1])
    forward, left = np.array([np.sin(yaw), 0, np.cos(yaw)]), np.array([np.cos(yaw), 0, -np.sin(yaw)])
    azimuth, elevation = np.radians(40), np.radians(18)
    view = np.cos(elevation) * (np.cos(azimuth) * forward - np.sin(azimuth) * left) + np.sin(elevation) * np.array([0, 1.0, 0])
    low, high = verts[:, 1].min(), verts[:, 1].max()
    centre = np.array([fit["trans"][f][0], (low + high) / 2, fit["trans"][f][2]]) + 0.12 * forward
    body = third_person(verts, colour, view, centre, 700 / (high - low + 0.05), (380, 720), faces)
    label(body, f"{LABEL} body (legs fixed standing)")

    # close on the hands: from the front and above, so that both hands and the space between them show
    azimuth, elevation = np.radians(12), np.radians(48)
    view = np.cos(elevation) * (np.cos(azimuth) * forward - np.sin(azimuth) * left) + np.sin(elevation) * np.array([0, 1.0, 0])
    wrists = (J[f][JOINT["left"]["wrist"]] + J[f][JOINT["right"]["wrist"]]) / 2 + 0.06 * forward
    near = np.linalg.norm(verts - wrists, axis=1) < 0.6
    tri = faces[near[faces].all(1)]
    points = None
    if objects_3d is not None and f"object_points_{f}" in objects_3d.files:
        p = objects_3d[f"object_points_{f}"].astype(np.float64)  # camera frame -> world
        points = (cams[f] @ np.c_[p, np.ones(len(p))].T).T[:, :3]
        points = points[np.linalg.norm(points - wrists, axis=1) < 0.4][::3]
    close = third_person(verts, colour, view, wrists, 720 / 0.5, (540, 720), tri, points)
    label(close, "hands from the front, above" + (" + visible object surface (cyan)" if points is not None else ""))
    return np.concatenate((left_column, hand_grid, body, close), 1)  # 1880 x 720


cap = cv2.VideoCapture(episode.replace(".hdf5", ".mp4"))
pictures = []
for n, f in enumerate(frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, frame = cap.read()
    assert ok, f"frame {f}"
    pictures.append(picture(n, f, frame))
if out.endswith(".mp4"):
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (pictures[0].shape[1], pictures[0].shape[0]))
    for p in pictures:
        writer.write(p)
    writer.release()
else:
    cv2.imwrite(out, np.concatenate(pictures, 0))
print("wrote", out, len(pictures), "frames")
