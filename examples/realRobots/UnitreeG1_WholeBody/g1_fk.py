"""G1 (29 dof + Dex3 hands) forward kinematics with MuJoCo: joint angles -> body poses in the pelvis frame.

Runs in an env with mujoco (sonic_sim). Input npz: q (T, 43) joint angles named by `names` (LeRobot state order).
Output npz: body names, pos (T, B, 3) and rot (T, B, 3, 3) with the pelvis fixed at the origin, identity rotation
(x forward, y left, z up), plus every mesh geom (body index, local pose, vertices, faces) for drawing the robot.

  python g1_fk.py <in.npz> <out.npz> [--xml g1_29dof_with_hand.xml] [--grid 0.01]
"""
import argparse

import mujoco
import numpy as np


def decimate(v, f, grid):
    """Vertex clustering: merge vertices on a grid (m), drop collapsed / duplicate faces. Keeps the surface closed."""
    key = np.floor(v / grid).astype(np.int64)
    _, cell, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    nv = np.zeros((len(cell), 3)); np.add.at(nv, inv, v); nv /= np.bincount(inv)[:, None]
    f = inv[f]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    _, keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return nv.astype(np.float32), f[np.sort(keep)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--xml", default="/hrds/scratch/ygyu/sonic/g1/g1_29dof_with_hand.xml")
    ap.add_argument("--grid", type=float, default=0.01, help="vertex clustering grid (m) for the drawing meshes")
    args = ap.parse_args()
    src = np.load(args.src)
    q, names = src["q"], [str(n) for n in src["names"]]
    m = mujoco.MjModel.from_xml_path(args.xml); d = mujoco.MjData(m)
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
    bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, m.nbody)]
    T, B = len(q), len(bodies)
    pos, rot = np.empty((T, B, 3), np.float32), np.empty((T, B, 3, 3), np.float32)
    d.qpos[:] = m.qpos0; d.qpos[:3] = 0; d.qpos[3:7] = [1, 0, 0, 0]
    for t in range(T):
        d.qpos[adr] = q[t]
        mujoco.mj_kinematics(m, d)
        pos[t], rot[t] = d.xpos[1:], d.xmat[1:].reshape(-1, 3, 3)
    geoms = []
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.geom_group[g] not in (0, 1, 2):
            continue
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]: m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        f = m.mesh_face[m.mesh_faceadr[k]: m.mesh_faceadr[k] + m.mesh_facenum[k]]
        v, f = decimate(v, f, args.grid)
        quat = m.geom_quat[g]; R = np.empty(9); mujoco.mju_quat2Mat(R, quat)
        geoms.append((m.geom_bodyid[g] - 1, m.geom_pos[g].copy(), R.reshape(3, 3), v.copy(), f.copy()))
    # visual and collision copies of the same mesh: keep one per (body, mesh)
    seen, keep = set(), []
    for gb in geoms:
        key = (gb[0], len(gb[3]))
        if key not in seen:
            seen.add(key); keep.append(gb)
    np.savez(args.dst, bodies=np.array(bodies), pos=pos, rot=rot,
             geom_body=np.array([g[0] for g in keep]), geom_pos=np.stack([g[1] for g in keep]),
             geom_rot=np.stack([g[2] for g in keep]),
             **{f"geom_v{i}": g[3] for i, g in enumerate(keep)}, **{f"geom_f{i}": g[4] for i, g in enumerate(keep)})
    print(f"{args.dst}: {T} frames, {B} bodies, {len(keep)} meshes, {sum(len(g[4]) for g in keep)} faces")


if __name__ == "__main__":
    main()
