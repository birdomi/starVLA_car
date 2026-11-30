"""Which vertices of the SMPL-H mesh are the MANO hand vertices (SMPL-H's hands are the MANO hands; no index file is
published for it as there is for SMPL-X).

The hand region of SMPL-H has MANO's triangles, so the map is found from the mesh connectivity: a rough geometric
alignment of the templates proposes triangles that correspond, and from one of them the correspondence is carried
from triangle to triangle across shared edges. A proposal is accepted when the walk covers all 778 vertices one to
one and every MANO triangle lands on an SMPL-H triangle.

    python mano_vertex_ids.py <MANO folder with MANO_LEFT.pkl / MANO_RIGHT.pkl> <SMPLH_NEUTRAL.npz> <out.npz>
"""
import os, pickle, sys
from collections import defaultdict, deque

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "stubs"))  # chumpy stand-in
mano_dir, smplh_path, out = sys.argv[1:4]
body = np.load(smplh_path)
template, weights, body_faces = body["v_template"], body["weights"], body["f"].astype(int)
body_joints = body["J_regressor"] @ template
body_edges = defaultdict(list)  # directed edge -> the vertex that completes its triangle
for a, b, c in body_faces:
    for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
        body_edges[(u, v)].append(w)
body_face_set = {tuple(sorted(f)) for f in body_faces}


def rough_match(hand, hand_wrist, wrist, fingers):
    """MANO vertex -> SMPL-H vertex by geometry alone (wrong for part of the vertices)"""
    candidates = np.flatnonzero(weights[:, [wrist, *fingers]].sum(1) > 0.2)
    target = template[candidates]
    moved = hand - hand_wrist + body_joints[wrist]
    for _ in range(30):
        nearest = target[cKDTree(target).query(moved)[1]]
        a, b = moved - moved.mean(0), nearest - nearest.mean(0)
        u, s, vt = np.linalg.svd(a.T @ b)
        d = np.sign(np.linalg.det(vt.T @ u.T))
        moved = (s * [1, 1, d]).sum() / (a ** 2).sum() * a @ (vt.T @ np.diag([1, 1, d]) @ u.T).T + nearest.mean(0)
    rows, cols = linear_sum_assignment(np.linalg.norm(moved[:, None] - target[None], axis=-1))
    return candidates[cols]


def walk(hand_faces, seed, mapped_seed):
    """carry the correspondence of one triangle across shared edges; None if it runs into a contradiction"""
    edges = defaultdict(list)
    for a, b, c in hand_faces:
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            edges[(u, v)].append(w)
    mapping = dict(zip(hand_faces[seed], mapped_seed))
    queue = deque((u, v) for u, v in zip(hand_faces[seed], np.roll(hand_faces[seed], -1)))
    seen = set()
    while queue:
        u, v = queue.popleft()
        for a, b in ((u, v), (v, u)):  # the triangle on each side of the edge
            if (a, b) in seen:
                continue
            seen.add((a, b))
            if not edges[(a, b)]:
                continue  # the wrist opening
            w, images = edges[(a, b)][0], body_edges[(mapping[a], mapping[b])]
            if len(images) != 1 or mapping.get(w, images[0]) != images[0]:
                return None
            mapping[w] = images[0]
            queue.extend(((b, w), (w, a)))
    return mapping


result = {}
for side, wrist, fingers in (("left", 20, range(22, 37)), ("right", 21, range(37, 52))):
    with open(f"{mano_dir}/MANO_{side.upper()}.pkl", "rb") as f:
        mano = pickle.load(f, encoding="latin1")
    hand, hand_faces = np.asarray(mano["v_template"], dtype=np.float64), np.asarray(mano["f"]).astype(int)
    rough = rough_match(hand, (np.asarray(mano["J_regressor"].todense()) @ hand)[0], wrist, fingers)
    found = None
    for seed in range(len(hand_faces)):
        if tuple(sorted(rough[hand_faces[seed]])) not in body_face_set:
            continue
        mapping = walk(hand_faces, seed, rough[hand_faces[seed]])
        if mapping and len(mapping) == 778 and len(set(mapping.values())) == 778:
            ids = np.array([mapping[i] for i in range(778)])
            if all(tuple(sorted(t)) in body_face_set for t in ids[hand_faces]):
                found = ids
                break
    if found is None:
        raise SystemExit(f"{side}: no consistent map found")
    result[side + "_hand"] = found
    print(f"{side}: 778 vertices one to one, all {len(hand_faces)} MANO triangles are SMPL-H triangles "
          f"(seed triangle {seed}; the geometric guess agreed on {(rough == found).mean() * 100:.0f}% of the vertices)")
np.savez(out, **result)
print("wrote", out)
