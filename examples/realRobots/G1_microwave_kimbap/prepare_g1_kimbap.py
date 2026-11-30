"""Training copy of a G1 microwave-kimbap export (LeRobot v2.0, 50 Hz) for train_files/data_registry/data_config.py.

    python examples/realRobots/G1_microwave_kimbap/prepare_g1_kimbap.py \
        --src /mnt/DATA3/yyg/data/microwave-kimbap_01a1e3db-b458-700e-ad89-596f88becdba \
        --dst /mnt/DATA3/yyg/data/g1-microwave-kimbap-ep

Per split (train, val; a split without meta/info.json is skipped):
  1. data/: the parquets with only the columns training reads (observation.state, action, indices, task). The export
     carries 224 columns (SMPL pose / joints 675 floats per frame, VR and controller bookkeeping); the loader's
     statistics pass concatenates every column of every parquet, and each sample reads its episode's parquet.
  2. videos/: a symlink to the source videos (new files of an unfinished download show up as they land).
  3. meta/: info.json (features of the kept columns + the videos), episodes / tasks / subtasks copied, and
     modality.json written here: state AND action groups both point at observation.state (the policy predicts
     measured joints, see data_config.py), sliced by the source modality.json.
Use --sonic-tokens and a separate destination for the recorded SONIC latent,
hand and pan/tilt command targets. Use --root-rotation to append the absolute
root rotation used by the joint-reference loader. Combine both flags for dual-head targets.
Use --pose-only to drop the rows outside the POSE stream mode (PLANNER, PLANNER_FROZEN: the operator re-centres
the VR rig) and the return to the operator's pose after them, and to ease the join (pose_segments.py). The kept rows
keep their source timestamp / frame_index, which is how the loader finds their video frames; meta/episodes.jsonl
carries the new lengths and meta/pose_only.json the joins. Use --hand-commands to take the left / right hand action
groups from the recorded hand commands instead of the measured hand positions.
Always: the pan/tilt reading's dropouts (single ticks of (0, 0), valid.pantilt false) are interpolated, and with
--sonic-tokens / --hand-commands the commands missing in teleop dropouts are filled (hands: the previous command,
pan/tilt: interpolated).
The source is never written to.
"""
import argparse
import json
import shutil
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

KEEP = ["observation.state", "action", "timestamp", "frame_index", "episode_index", "index", "task_index",
        "annotation.human.task_description", "next.done"]
# group -> source state key (g1 export modality.json); used for state and action alike
GROUPS = {
    "body_q": "g1.observation.robot.body_q",                         # 29 body joints, the SONIC encoder input
    "left_hand": "g1.observation.hand.left.joints.normalized",       # BrainCo Revo2, 6 DoF, 0..1
    "right_hand": "g1.observation.hand.right.joints.normalized",
    "pantilt": "g1.observation.pantilt.current_angles",              # head pan / tilt
}
SONIC_TOKENS = "g1.action.controller.token_level_action"
SONIC_REVISION = "cc80d505b7e055fd6ae26426ae8bfa0a74c26011"
SONIC_COMPAT_ID = "sonic64@lm_c55741f4"
COMMANDS = {
    "motion_token": SONIC_TOKENS,
    "left_hand": "g1.action.reference.hand.left.normalized",
    "right_hand": "g1.action.reference.hand.right.normalized",
    "pantilt": "g1.action.reference.pantilt.target_angles",
}
CAMERAS = ["front_view", "head_right", "left_wrist_view", "right_wrist_view"]
STREAM_MODE = "vr.operator.vr_modes.stream_mode_name"
PANTILT_VALID = "g1.observation.valid.pantilt"
HANDS = ("left_hand", "right_hand")


def modality(src_mod: dict, sonic_tokens: bool = False, hand_commands: bool = False) -> dict:
    # cameras as the source names them: front_view / left_wrist_view / right_wrist_view (the 11-16 kimbap export) or
    # head_left / wrist_left / wrist_right (merge_microwave_exports.py output and the later exports)
    cameras = list(src_mod.get("video", {})) or CAMERAS
    groups = {}
    for name, key in GROUPS.items():
        s = src_mod["state"][key]
        groups[name] = {"start": s["start"], "end": s["end"], "original_key": "observation.state", "dtype": "float32"}
    actions = {k: dict(v) for k, v in groups.items()}
    if hand_commands:
        # A hand that holds something stops short of its command (the right hand reads 0.5-0.8 at a command of
        # 1.0); the measured position replayed as a command would close it no further than that.
        for name in HANDS:
            actions[name] = {**src_mod["action"][COMMANDS[name]], "original_key": "action", "dtype": "float32"}
    if sonic_tokens:
        actions = {
            name: {**src_mod["action"][key], "original_key": "action", "dtype": "float32"}
            for name, key in COMMANDS.items()
        }
    return {
        "state": groups,
        "action": actions,
        "video": {c: {"original_key": f"observation.images.{c}"} for c in cameras},
        "annotation": {"human.task_description": {}},
    }


def sonic_action_table(src: Path, state_fields: dict, action_fields: dict) -> pa.Table:
    validity = "g1.action.controller.token_valid"
    revision = "meta.controller.hf.revision"
    compat_id = "meta.controller.latent_compat_id"
    verified = "meta.controller.artifact_verified"
    aux_present = {name: COMMANDS[name] + "_present" for name in ("left_hand", "right_hand", "pantilt")}
    table = pq.read_table(src, columns=[*KEEP, validity, revision, compat_id, verified, *aux_present.values()])
    if not (
        all(table[validity].to_pylist())
        and all(table[verified].to_pylist())
        and set(table[revision].to_pylist()) == {SONIC_REVISION}
        and set(table[compat_id].to_pylist()) == {SONIC_COMPAT_ID}
    ):
        raise ValueError(f"{src} has invalid tokens or another SONIC controller version")
    action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    token = action[:, action_fields["motion_token"]["start"]:action_fields["motion_token"]["end"]]
    if token.shape[1] != 64 or not np.isfinite(token).all() or not np.any(token, axis=1).all():
        raise ValueError(f"{src} must have a valid 64-D SONIC token at every tick")
    if __package__:
        from .pose_segments import fill_missing, interpolate_missing
    else:
        from pose_segments import fill_missing, interpolate_missing
    for name, key in aux_present.items():
        present = np.asarray(table[key].to_pylist(), dtype=bool)
        action_field = action_fields[name]
        columns = slice(action_field["start"], action_field["end"])
        if present.any():
            # teleop dropouts: the hands keep the previous command, the pan/tilt command is interpolated across
            fill = interpolate_missing if name == "pantilt" else fill_missing
            action[:, columns] = fill(action[:, columns], present)
        else:  # never recorded: the measured position
            state_field = state_fields[name]
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
            action[:, columns] = state[:, state_field["start"]:state_field["end"]]
    column = table.schema.get_field_index("action")
    table = table.set_column(column, table.schema.field(column), pa.array(action.tolist(), type=table.schema.field(column).type))
    return table.select(KEEP)


def replace_list_column(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    column = table.schema.get_field_index(name)
    field = table.schema.field(column)
    if pa.types.is_fixed_size_list(field.type):
        array = pa.FixedSizeListArray.from_arrays(pa.array(values.ravel(), type=field.type.value_type), values.shape[1])
    else:
        array = pa.array(values.tolist(), type=field.type)
    return table.set_column(column, field.with_type(array.type), array)


def slim(src: Path, dst: Path, sonic_modality: dict | None = None, root_quaternion: dict | None = None,
         hand_commands: dict | None = None, pose_fields: dict | None = None,
         pantilt_state: tuple | None = None) -> tuple[int, list]:
    """Write the training copy of one episode. Returns its row count and, with `pose_fields`, its joins."""
    if sonic_modality is None:
        table = pq.read_table(src, columns=KEEP)
    else:
        table = sonic_action_table(src, sonic_modality["state"], sonic_modality["action"])
    if __package__:
        from .pose_segments import blend_seams, fill_missing, interpolate_missing, pose_rows, seam_rows
    else:
        from pose_segments import blend_seams, fill_missing, interpolate_missing, pose_rows, seam_rows
    if pantilt_state is not None and PANTILT_VALID in pq.read_schema(src).names:
        # The pan/tilt reading drops to (0, 0) for single ticks (valid.pantilt false): interpolate across them. It is
        # the state and the joint head's pan/tilt target alike. Filled on the full episode, before any row is dropped.
        valid = pq.read_table(src, columns=[PANTILT_VALID])[PANTILT_VALID].to_numpy(zero_copy_only=False).astype(bool)
        if not valid.all():
            state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
            columns = slice(*pantilt_state)
            state[:, columns] = interpolate_missing(state[:, columns], valid)
            table = replace_list_column(table, "observation.state", state)
    if hand_commands:
        # The command is not recorded during teleop dropouts (~7 ticks after each switch back to POSE, and here and
        # there): keep the previous recorded one. Filled on the full episode, before any row is dropped.
        present = pq.read_table(src, columns=[group["present"] for group in hand_commands.values()])
        action = np.asarray(table["action"].to_pylist(), dtype=np.float64)
        for group in hand_commands.values():
            columns = slice(group["start"], group["end"])
            action[:, columns] = fill_missing(action[:, columns], present[group["present"]].to_numpy(zero_copy_only=False))
        table = replace_list_column(table, "action", action)
    joins = []
    if pose_fields:
        mode = pq.read_table(src, columns=[STREAM_MODE])[STREAM_MODE].to_numpy(zero_copy_only=False)
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        body_q = np.arange(*pose_fields["body_q"])
        keep = pose_rows(mode, state[:, body_q])
        source_rows = np.flatnonzero(keep)
        table = table.filter(pa.array(keep))
        state = state[keep]
        seams = seam_rows(keep)
        jumps = [float(np.abs(state[seam, body_q] - state[seam - 1, body_q]).max()) for seam in seams]
        state, counts = blend_seams(state, seams, columns=np.concatenate((body_q, np.arange(*pose_fields["pantilt"]))),
                                    quaternion=np.arange(*pose_fields["base_quat"]))
        table = replace_list_column(table, "observation.state", state)
        joins = [{"row": int(seam), "source_row": int(source_rows[seam]), "dropped": int(source_rows[seam] - source_rows[seam - 1] - 1),
                  "mode": str(mode[source_rows[seam - 1] + 1]), "jump_rad": jump, "eased_rows": int(count)}
                 for seam, jump, count in zip(seams, jumps, counts)]
    if root_quaternion is not None:
        if __package__:
            from .root_rotation import quat_to_rot6d
        else:
            from root_rotation import quat_to_rot6d

        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        rotation = quat_to_rot6d(state[:, root_quaternion["start"]:root_quaternion["end"]])
        column = table.schema.get_field_index("observation.state")
        field = table.schema.field(column)
        stacked = np.concatenate((state, rotation), axis=1)
        if pa.types.is_fixed_size_list(field.type):
            values = pa.FixedSizeListArray.from_arrays(pa.array(stacked.ravel()), stacked.shape[1])
        else:
            values = pa.array(stacked.tolist(), type=field.type)
        table = table.set_column(column, field.with_type(values.type), values)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, dst)
    return table.num_rows, joins


def prepare_split(src: Path, dst: Path, sonic_tokens: bool = False, root_rotation: bool = False,
                  pose_only: bool = False, hand_commands: bool = False) -> None:
    info = json.load(open(src / "meta" / "info.json"))
    eps = [json.loads(line) for line in open(src / "meta" / "episodes.jsonl")]
    (dst / "meta").mkdir(parents=True, exist_ok=True)

    missing = [k for k in KEEP if k not in info["features"]]
    if missing:
        raise KeyError(f"{src}: columns {missing} not in meta/info.json")
    info["features"] = {k: v for k, v in info["features"].items()
                        if k in KEEP or k.startswith("observation.images.")}
    src_fields = json.loads((src / "meta" / "modality.json").read_text())
    fields = modality(src_fields, sonic_tokens and not root_rotation, hand_commands)
    hand_fields = pose_fields = None
    if hand_commands:
        hand_fields = {name: {"present": COMMANDS[name] + "_present", **{k: fields["action"][name][k] for k in ("start", "end")}}
                       for name in HANDS}
    if pose_only:
        pose_fields = {name: (src_fields["state"][key]["start"], src_fields["state"][key]["end"])
                       for name, key in (("body_q", GROUPS["body_q"]), ("pantilt", GROUPS["pantilt"]),
                                         ("base_quat", "g1.observation.robot.base_quat"))}
    sonic_modality = modality(src_fields, sonic_tokens=True) if sonic_tokens else None
    pantilt_state = (src_fields["state"][GROUPS["pantilt"]]["start"], src_fields["state"][GROUPS["pantilt"]]["end"])
    root_quaternion = None
    if root_rotation:
        root_quaternion = src_fields["state"]["g1.observation.robot.base_quat"]
        state_feature = info["features"]["observation.state"]
        start = state_feature["shape"][0]
        state_feature["shape"] = [start + 6]
        if isinstance(state_feature.get("names"), list):
            state_feature["names"].extend(f"root_rotation_6d_{i}" for i in range(6))
        fields["action"]["root_rot6d"] = {
            "start": start, "end": start + 6, "original_key": "observation.state", "dtype": "float32",
        }
    json.dump(info, open(dst / "meta" / "info.json", "w"), indent=2)
    for name in ["episodes.jsonl", "tasks.jsonl", "subtasks.jsonl"]:
        if (src / "meta" / name).exists():
            shutil.copy2(src / "meta" / name, dst / "meta" / name)
    if sonic_tokens and root_rotation:
        fields["action"].update({
            name if name == "motion_token" else f"sonic_{name}": group
            for name, group in sonic_modality["action"].items()
        })
    (dst / "meta" / "modality.json").write_text(json.dumps(fields, indent=2))

    jobs = []
    for e in eps:
        rel = info["data_path"].format(episode_chunk=e["episode_index"] // info["chunks_size"],
                                       episode_index=e["episode_index"])
        jobs.append((e, src / rel, dst / rel))
    # processes: the per-row list conversions hold the GIL, 16 threads ran at ~1 core
    with ProcessPoolExecutor(min(32, os.cpu_count() or 1)) as pool:
        results = list(pool.map(slim, [j[1] for j in jobs], [j[2] for j in jobs], *(
            [arg] * len(jobs) for arg in (sonic_modality, root_quaternion, hand_fields, pose_fields, pantilt_state)),
            chunksize=4))
    rows = [n for n, _ in results]
    if pose_only:
        empty = [e["episode_index"] for e, n in zip(eps, rows) if n == 0]
        if empty:
            raise ValueError(f"{src}: no POSE rows in episodes {empty[:5]}")
        report = {str(e["episode_index"]): {"source_length": e["length"], "length": n, "joins": joins}
                  for e, (n, joins) in zip(eps, results)}
        (dst / "meta" / "pose_only.json").write_text(json.dumps(report))
        with open(dst / "meta" / "episodes.jsonl", "w") as f:
            for e, n in zip(eps, rows):
                f.write(json.dumps({**e, "length": n}) + "\n")
        info["total_frames"] = sum(rows)
        (dst / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    else:
        bad = [(e["episode_index"], e["length"], n) for (e, _, _), n in zip(jobs, rows) if n != e["length"]]
        if bad:
            raise ValueError(f"{src}: parquet rows != episodes.jsonl length for (episode, length, rows) {bad[:5]}")

    link = dst / "videos"
    if link.is_symlink():
        link.unlink()
    link.symlink_to((src / "videos").resolve(), target_is_directory=True)

    absent = {}
    for c in fields["video"]:
        key = f"observation.images.{c}"
        absent[c] = sum(not (src / info["video_path"].format(
            episode_chunk=e["episode_index"] // info["chunks_size"], episode_index=e["episode_index"],
            video_key=key)).exists() for e in eps)
    frames = sum(rows)
    print(f"{dst}: {len(eps)} episodes, {frames} frames ({frames / info['fps'] / 3600:.2f} h); "
          f"videos not (yet) present per camera: {absent}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", required=True, type=Path)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--sonic-tokens", action="store_true", help="use recorded SONIC tokens and auxiliary targets")
    ap.add_argument("--root-rotation", action="store_true", help="add root rotation to measured joint targets")
    ap.add_argument("--pose-only", action="store_true", help="drop the PLANNER / PLANNER_FROZEN rows and ease the joins")
    ap.add_argument("--hand-commands", action="store_true", help="hand action groups = the recorded hand commands")
    args = ap.parse_args()
    for split in args.splits:
        if not (args.src / split / "meta" / "info.json").exists():
            print(f"skip {split}: no {args.src / split / 'meta' / 'info.json'}")
            continue
        prepare_split(args.src / split, args.dst / split, args.sonic_tokens, args.root_rotation,
                      args.pose_only, args.hand_commands)


if __name__ == "__main__":
    main()
