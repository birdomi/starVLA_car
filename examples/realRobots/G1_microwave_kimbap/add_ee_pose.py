"""Append the wrist / foot end-effector poses and the torso orientation to a prepared G1 split (prepare_g1_kimbap.py
output).

For every row, from the measured body_q (ee_pose.py forward kinematics, pelvis frame):
  * ee_pose (36): per end effector (left_wrist, right_wrist, left_foot, right_foot) position (m) and rot6d
  * torso_rot6d (6): the torso_link orientation, i.e. the three waist joints (exactly recoverable:
    ee_pose.waist_from_torso), which the wrist poses leave open
appended to observation.state and registered as action groups in meta/modality.json. The data config makes every
chunk relative to its first frame (RelativeActionWindow), as root_rot6d. Videos are linked, the other meta files
copied.

usage: python add_ee_pose.py --src <data>/g1-microwave-merged-dual-head-pose-handcmd \
           --dst <data>/g1-microwave-merged-dual-head-pose-handcmd-ee
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .ee_pose import EE_DIM, ee_poses, matrix_to_rot6d, torso_rotation
else:
    from ee_pose import EE_DIM, ee_poses, matrix_to_rot6d, torso_rotation


def ee_columns(body_q):
    """[T, 29] -> [T, 42]: ee_pose 36 + torso_rot6d 6."""
    ee = [np.concatenate([p, matrix_to_rot6d(r)], axis=1) for p, r in ee_poses(body_q).values()]
    return np.concatenate([*ee, matrix_to_rot6d(torso_rotation(body_q))], axis=1).astype(np.float32)


def convert(src, dst, body_q):
    table = pq.read_table(src)
    column = table.schema.get_field_index("observation.state")
    field = table.schema.field(column)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    stacked = np.concatenate((state, ee_columns(state[:, body_q[0]:body_q[1]])), axis=1)
    if pa.types.is_fixed_size_list(field.type):
        values = pa.FixedSizeListArray.from_arrays(pa.array(stacked.ravel()), stacked.shape[1])
    else:
        values = pa.array(stacked.tolist(), type=field.type)
    table = table.set_column(column, field.with_type(values.type), values)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst)
    return table.num_rows


def add_split(src: Path, dst: Path) -> None:
    info = json.loads((src / "meta/info.json").read_text())
    fields = json.loads((src / "meta/modality.json").read_text())
    body_q = fields["action"]["body_q"]
    if body_q["original_key"] != "observation.state":
        raise ValueError("expected the joint head's body_q target in observation.state")
    (dst / "meta").mkdir(parents=True, exist_ok=True)
    for item in (src / "meta").iterdir():
        if item.name not in ("info.json", "modality.json") and not item.name.startswith("stats_gr00t") \
                and item.name != "steps_data_index.pkl":
            shutil.copy2(item, dst / "meta" / item.name)
    feature = info["features"]["observation.state"]
    start = feature["shape"][0]
    feature["shape"] = [start + EE_DIM + 6]
    if isinstance(feature.get("names"), list):
        feature["names"].extend([*(f"ee_pose_{i}" for i in range(EE_DIM)), *(f"torso_rot6d_{i}" for i in range(6))])
    fields["action"]["ee_pose"] = {"start": start, "end": start + EE_DIM, "original_key": "observation.state",
                                   "dtype": "float32"}
    fields["action"]["torso_rot6d"] = {"start": start + EE_DIM, "end": start + EE_DIM + 6,
                                       "original_key": "observation.state", "dtype": "float32"}
    (dst / "meta/info.json").write_text(json.dumps(info, indent=2))
    (dst / "meta/modality.json").write_text(json.dumps(fields, indent=2))
    videos = dst / "videos"
    if not videos.exists():
        videos.symlink_to((src / "videos").resolve())
    episodes = [json.loads(line) for line in (src / "meta/episodes.jsonl").read_text().splitlines()]
    paths = [info["data_path"].format(episode_chunk=e["episode_index"] // info["chunks_size"],
                                      episode_index=e["episode_index"]) for e in episodes]
    with ProcessPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        rows = list(pool.map(convert, [src / p for p in paths], [dst / p for p in paths],
                             [(body_q["start"], body_q["end"])] * len(paths), chunksize=8))
    print(f"{dst}: {len(paths)} episodes, {sum(rows)} rows, ee_pose = observation.state[{start}:{start + EE_DIM}], "
          f"torso_rot6d = [{start + EE_DIM}:{start + EE_DIM + 6}]")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    args = ap.parse_args()
    for split in ("train", "val"):
        add_split(args.src / split, args.dst / split)


if __name__ == "__main__":
    main()
