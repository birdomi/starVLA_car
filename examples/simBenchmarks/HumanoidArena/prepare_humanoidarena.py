"""Training copies of a HumanoidArena LeRobot v3.0 dataset (release V3.1) for the starVLA loader.

    python prepare_humanoidarena.py --src <HumanoidArena_datasets_v3_1>/HSI_open_door/sonic_refpose_v3_1 \
        --dst /mnt/DATA3/yyg/data/humanoidarena-open-door-sonic [--val-episodes 9,29,49,69,89]

Writes <dst>/train and <dst>/val: `data` and `videos` are symlinks to the source (nothing is copied or re-encoded),
`meta/episodes` lists the split's episodes only (the loader builds its steps from that table), and `meta/modality.json`
names the groups of the 64-D state and the 40-D action for the data configs in train_files/data_registry:

  state   root_rot6d 0:6 (root orientation, heading-canonical) | dof_pos 6:35 | dof_vel 35:64 (29 joints, the
          benchmark's canonical order: left / right / waist interleaved)
  action  root_xy_delta 0:2 (per step, in the reference base frame) | root_z 2:3 | root_rot6d 3:9 (row layout, in the
          episode's reference frame) | joint_pos 9:38 | hand 38:40 (0 open / 1 closed, left and right)

The action is the reference pose the whole-body controller tracks (SONIC encodes it), not the measured pose.
The release has no validation split; the val episodes are held out here. The loader's normalization statistics
are computed over the data files, i.e. over both splits.
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

STATE = {"root_rot6d": (0, 6), "dof_pos": (6, 35), "dof_vel": (35, 64)}
ACTION = {"root_xy_delta": (0, 2), "root_z": (2, 3), "root_rot6d": (3, 9), "joint_pos": (9, 38), "hand": (38, 40)}
CAMERA = "observation.images.front"


def modality() -> dict:
    group = lambda fields, column: {
        name: {"start": start, "end": end, "original_key": column, "dtype": "float32"} for name, (start, end) in fields.items()
    }
    return {
        "state": group(STATE, "observation.state"),
        "action": group(ACTION, "action"),
        "video": {"front": {"original_key": CAMERA}},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--val-episodes", default="9,29,49,69,89")
    args = parser.parse_args()

    src = args.src.resolve()
    info = json.loads((src / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["features"]["action"]["shape"] != [40] or info["features"]["observation.state"]["shape"] != [64]:
        raise ValueError(f"{src} is not a HumanoidArena V3.1 export (LeRobot v3.0, state 64, action 40)")
    tables = sorted((src / "meta/episodes").glob("*/*.parquet"))
    episodes = pd.concat([pd.read_parquet(path) for path in tables], ignore_index=True)
    episodes = episodes[[column for column in episodes.columns if not column.startswith("stats/")]]
    val = sorted(int(e) for e in args.val_episodes.split(",") if e)
    if not set(val) <= set(episodes["episode_index"]):
        raise ValueError(f"val episodes {val} are not all in the dataset ({len(episodes)} episodes)")
    for split, keep in (("train", ~episodes["episode_index"].isin(val)), ("val", episodes["episode_index"].isin(val))):
        out = args.dst / split
        (out / "meta/episodes/chunk-000").mkdir(parents=True, exist_ok=True)
        for name in ("data", "videos"):
            link = out / name
            if link.is_symlink():
                link.unlink()
            link.symlink_to(src / name)
        part = episodes[keep].reset_index(drop=True)
        part.to_parquet(out / "meta/episodes/chunk-000/file-000.parquet")
        shutil.copyfile(src / "meta/tasks.parquet", out / "meta/tasks.parquet")
        split_info = dict(info, total_episodes=len(part), total_frames=int(part["length"].sum()), splits={split: f"0:{len(part)}"})
        (out / "meta/info.json").write_text(json.dumps(split_info, indent=2))
        (out / "meta/modality.json").write_text(json.dumps(modality(), indent=2))
        print(f"{out}: {len(part)} episodes, {int(part['length'].sum())} frames")


if __name__ == "__main__":
    main()
