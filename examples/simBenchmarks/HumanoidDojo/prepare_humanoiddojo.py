"""Training copies of the HumanoidDojo Main suite (dataset v1.0, 50 Hz views; LeRobot v2.1) for the starVLA loader.

    python prepare_humanoiddojo.py --src /mnt/DATA3/yyg/humanoiddojo_data/dataset \
        --dst /mnt/DATA3/yyg/data/humanoiddojo-main-50hz [--val-episodes 24,49]

One dataset per task (40: Apartment H01-H10, Industry I01-I10, Office O01-O10, Retail R01-R10, public numbering, the
same as evaluate.py). Writes <dst>/<task>/train and <dst>/<task>/val: `data` and `videos` are symlinks to the source,
`meta/episodes.jsonl` lists the split's episodes only (the loader builds its steps from it), and `meta/modality.json`
names the groups of the 46-D state and the 78-D action for train_files/data_registry/data_config.py:

  state   left_leg 0:6 | right_leg 6:12 | waist 12:15 | left_arm 15:22 | right_arm 22:29 | left_hand 29:36 |
          right_hand 36:43 (Dex3, index-first: index 0/1, middle 0/1, thumb 0/1/2) | projected_gravity 43:46
  action  motion_token 0:64 (the GEAR-SONIC latent the controller decodes) | left_hand_joints 64:71 |
          right_hand_joints 71:78 (Dex3 targets in the controller's thumb-first order, although info.json names them
          index-first; the evaluator passes them through unchanged)

The release has no validation split; the val episodes are held out here. The loader's normalization statistics are
computed over the data files, i.e. over both splits.
"""

import argparse
import json
import shutil
from pathlib import Path

STATE = {"left_leg": (0, 6), "right_leg": (6, 12), "waist": (12, 15), "left_arm": (15, 22), "right_arm": (22, 29),
         "left_hand": (29, 36), "right_hand": (36, 43), "projected_gravity": (43, 46)}
ACTION = {"motion_token": (0, 64), "left_hand_joints": (64, 71), "right_hand_joints": (71, 78)}
CAMERA = "observation.images.ego_view"


def modality() -> dict:
    group = lambda fields, column: {
        name: {"start": start, "end": end, "original_key": column, "dtype": "float32"} for name, (start, end) in fields.items()
    }
    return {
        "state": group(STATE, "observation.state"),
        "action": group(ACTION, "action"),
        "video": {"ego_view": {"original_key": CAMERA}},
        "annotation": {"human.task_description": {"original_key": "task_index"}},
    }


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="<download>/dataset")
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--val-episodes", default="24,49")
    args = parser.parse_args()

    val = {int(e) for e in args.val_episodes.split(",") if e}
    roots = sorted((args.src.resolve() / "Humanoid-Main%20").glob("*/*/50hz"))
    if len(roots) != 40:
        raise ValueError(f"expected the 40 Main tasks under {args.src}/Humanoid-Main%20/<scene>/<task>/50hz, found {len(roots)}")
    for src in roots:
        task = src.parent.name
        info = json.loads((src / "meta/info.json").read_text())
        if (info["codebase_version"] != "v2.1" or info["fps"] != 50 or info["features"]["action"]["shape"] != [78]
                or info["features"]["observation.state"]["shape"] != [46]):
            raise ValueError(f"{src} is not a HumanoidDojo Main 50 Hz view (LeRobot v2.1, state 46, action 78)")
        episodes = read_jsonl(src / "meta/episodes.jsonl")
        stats = {row["episode_index"]: row for row in read_jsonl(src / "meta/episodes_stats.jsonl")}
        if not val <= {e["episode_index"] for e in episodes}:
            raise ValueError(f"{task}: val episodes {sorted(val)} are not all in the dataset ({len(episodes)} episodes)")
        for split, keep in (("train", lambda e: e not in val), ("val", lambda e: e in val)):
            out = args.dst / task / split
            (out / "meta").mkdir(parents=True, exist_ok=True)
            for name in ("data", "videos"):
                link = out / name
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(src / name)
            part = [e for e in episodes if keep(e["episode_index"])]
            write_jsonl(out / "meta/episodes.jsonl", part)
            write_jsonl(out / "meta/episodes_stats.jsonl", [stats[e["episode_index"]] for e in part])
            for name in ("tasks.jsonl", "stats.json"):
                shutil.copyfile(src / "meta" / name, out / "meta" / name)
            frames = sum(e["length"] for e in part)
            split_info = dict(info, total_episodes=len(part), total_frames=frames, splits={split: f"0:{len(part)}"})
            (out / "meta/info.json").write_text(json.dumps(split_info, indent=2))
            (out / "meta/modality.json").write_text(json.dumps(modality(), indent=2))
            print(f"{out}: {len(part)} episodes, {frames} frames")


if __name__ == "__main__":
    main()
