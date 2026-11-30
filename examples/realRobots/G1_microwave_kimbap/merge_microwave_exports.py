"""Merge the G1 microwave exports (LeRobot v2.0, 50 Hz) into one deduplicated dataset for prepare_g1_kimbap.py.

    python examples/realRobots/G1_microwave_kimbap/merge_microwave_exports.py --dry-run      # report only
    python examples/realRobots/G1_microwave_kimbap/merge_microwave_exports.py \
        --dst /hrds/scratch/ygyu/data/g1-microwave-merged --fix-labels --table-side

The exports overlap: microwave-1102-1105 is mostly a subset of microwave_1014, and microwave-1106-1118 contains all of
microwave-kimbap, with the train / val membership of a copy differing between exports. This script:
  1. Deduplicates. Two episodes are the same when the body_q of their first 100 rows is identical (fingerprint).
     Of the copies, the one of the newest export (meta/info.json created_at) is kept, among the copies whose four
     videos are complete (file present, frame count = episode length): an episode whose videos are still downloading
     falls back to an older complete copy, or is left out until a rerun once the download is done.
  2. Names the cameras head_left / head_right / wrist_left / wrist_right (the 1014 / kimbap exports call them
     front_view / head_right / left_wrist_view / right_wrist_view). The videos are per-episode symlinks.
  3. Drops the UNKNOWN stream-mode rows (VR operator packets that did not arrive: every vr_modes field reads -1 for a
     few frames). The kept rows keep their frame_index / timestamp, which is how the loader finds their video frames.
  4. Splits train / val by a hash of the fingerprint (--val-frac, default 5%): stable when episodes are added, and a
     duplicate cannot end up on both sides.
  5. Optionally rewrites the instructions (the label checks are reported either way):
     --fix-labels   put <-> take swapped in the source labels. The robot turns between the table and the microwave
                    while it carries the object; the body yaw (+ head pan) between grasp and release gives the
                    direction, and the layout (table left / right of the microwave) the expected sign.
     --table-side   name the table by its side in the pick / place instructions (not in the button presses):
                    "Pick up the hamburger from the right table and put it into the microwave."
                    "Take the hamburger out of the microwave and place it on the left table."
     Layout: the table stands to the right of the microwave (seen from the robot facing the microwave) in the
     sessions up to 2026-10-29 and to the left from 2026-11-02 (--layout-switch).
meta/source_map.jsonl records, per merged episode, the source export / split / episode, the fingerprint, the dropped
rows, the yaw check and the original / final instruction. The sources are never written to.
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATA = Path("/hrds/scratch/ygyu/data")
DEFAULT_SRC = sorted(str(p) for p in DATA.glob("microwave*") if (p / "train" / "meta" / "info.json").exists())
CAMERA_NAMES = {"front_view": "head_left", "left_wrist_view": "wrist_left", "right_wrist_view": "wrist_right"}
CAMERAS = ["head_left", "head_right", "wrist_left", "wrist_right"]
MODE = "vr.operator.vr_modes.stream_mode_name"
WALL = "hub.timestamp"
STATE_SLICES = {"base_quat": (57, 61), "pantilt": (52, 54), "left_hand": (2, 8), "right_hand": (28, 34),
                "body_q": (90, 119)}  # observation.state of the g1 exports (checked against meta/modality.json)
PUT = re.compile(r"^Pick up the (.+) from the table and put it into the microwave\.$")
TAKE = re.compile(r"^Take the (.+) out of the microwave and place it on the table\.$")
TURN_MIN_DEG = 30.0  # below this the grasp -> release turn is too small to tell the direction


def put_text(obj, where="table"): return f"Pick up the {obj} from the {where} and put it into the microwave."
def take_text(obj, where="table"): return f"Take the {obj} out of the microwave and place it on the {where}."


def parse_task(task):
    if m := PUT.match(task):
        return "put", m.group(1)
    if m := TAKE.match(task):
        return "take", m.group(1)
    return None, None


def check_modality(export: Path):
    mod = json.loads((export / "train" / "meta" / "modality.json").read_text())["state"]
    for name, key in (("base_quat", "g1.observation.robot.base_quat"), ("pantilt", "g1.observation.pantilt.current_angles"),
                      ("left_hand", "g1.observation.hand.left.joints.normalized"),
                      ("right_hand", "g1.observation.hand.right.joints.normalized"),
                      ("body_q", "g1.observation.robot.body_q")):
        if (mod[key]["start"], mod[key]["end"]) != STATE_SLICES[name]:
            raise ValueError(f"{export}: {key} at {mod[key]['start']}:{mod[key]['end']}, expected {STATE_SLICES[name]}")


def episode_paths(export: Path, split: str, info: dict, ep: int):
    chunk = ep // info["chunks_size"]
    data = export / split / info["data_path"].format(episode_chunk=chunk, episode_index=ep)
    src_mod = json.loads((export / split / "meta" / "modality.json").read_text())["video"]
    videos = {}
    for src_name, v in src_mod.items():
        key = v["original_key"]
        videos[CAMERA_NAMES.get(src_name, src_name)] = export / split / info["video_path"].format(
            episode_chunk=chunk, episode_index=ep, video_key=key)
    return data, videos


def video_frames(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return -1
    try:
        with av.open(str(path)) as c:
            return c.streams.video[0].frames
    except Exception:  # still downloading: no moov atom yet
        return -1


def yaw(quat):  # w, x, y, z; + = turning left (checked on the head camera)
    w, x, y, z = quat.T
    return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def scan(job):
    export, split, info, e = job
    data, videos = episode_paths(Path(export), split, info, e["episode_index"])
    t = pq.read_table(data, columns=["observation.state", MODE, WALL])
    s = np.stack(t["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float64)
    mode = np.asarray(t[MODE].to_pylist())
    rec = dict(export=str(export), split=split, ep=e["episode_index"], task=e["tasks"][0], length=len(s),
               fp=hashlib.md5(np.round(s[:100, slice(*STATE_SLICES["body_q"])], 5).tobytes()).hexdigest(),
               wall=float(t[WALL][0].as_py()), unknown_rows=int(np.sum(mode == "UNKNOWN")))
    rec["video_ok"] = {c: video_frames(videos.get(c, Path("/nonexistent"))) == len(s) for c in CAMERAS}
    hand = np.maximum(s[:, slice(*STATE_SLICES["right_hand"])].max(1), s[:, slice(*STATE_SLICES["left_hand"])].max(1))
    closed = np.diff(np.r_[0, (hand > 0.3).astype(int), 0])
    starts, ends = np.where(closed == 1)[0], np.where(closed == -1)[0]
    if len(starts):  # the longest grasp = carrying the object
        k = np.argmax(ends - starts)
        heading = yaw(s[:, slice(*STATE_SLICES["base_quat"])]) + s[:, STATE_SLICES["pantilt"][0]]
        rec["turn_deg"] = float(np.degrees(heading[ends[k] - 1] - heading[starts[k]]))
    return rec


def label(rec, switch_ts, fix_labels, table_side):
    """(side, detected direction, final instruction)."""
    side = "right" if rec["wall"] < switch_ts else "left"
    direction, obj = parse_task(rec["task"])
    detected = None
    if direction and abs(rec.get("turn_deg", 0.0)) > TURN_MIN_DEG:
        # table on the right: table -> microwave is a left (+) turn
        left_turn = rec["turn_deg"] > 0
        detected = "put" if left_turn == (side == "right") else "take"
    task = rec["task"]
    if direction:
        final = detected if fix_labels and detected else direction
        where = f"{side} table" if table_side else "table"
        task = put_text(obj, where) if final == "put" else take_text(obj, where)
    return side, detected, task


def write_episode(job):
    rec, dst_split, new_ep, index0, task_index, info = job
    data, videos = episode_paths(Path(rec["export"]), rec["split"], info[rec["export"]], rec["ep"])
    t = pq.read_table(data)
    if rec["unknown_rows"]:
        t = t.filter(pc.not_equal(t[MODE], "UNKNOWN"))
    n = t.num_rows
    for name, values in (("episode_index", np.full(n, new_ep)), ("index", np.arange(index0, index0 + n)),
                         ("task_index", np.full(n, task_index)),
                         ("annotation.human.task_description", np.full(n, task_index))):
        t = t.set_column(t.schema.get_field_index(name), name, pa.array(values, pa.int64()))
    chunk = new_ep // 1000
    out = dst_split / f"data/chunk-{chunk:03d}/episode_{new_ep:06d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, out)
    for cam in CAMERAS:
        link = dst_split / f"videos/chunk-{chunk:03d}/observation.images.{cam}/episode_{new_ep:06d}.mp4"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(videos[cam].resolve())
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", default=DEFAULT_SRC, help="export directories (with train/ [val/])")
    ap.add_argument("--dst", type=Path, default=DATA / "g1-microwave-merged")
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--min-seconds", type=float, default=5.0,
                    help="drop shorter episodes (aborted recordings: a pick / place takes 54 s or more at the 1st "
                         "percentile, a button press 6 s or more)")
    ap.add_argument("--layout-switch", default="2026-10-31", help="UTC date: table right before, left from then on")
    ap.add_argument("--fix-labels", action="store_true", help="relabel put / take from the carrying turn")
    ap.add_argument("--table-side", action="store_true", help="'the left / right table' in pick / place instructions")
    ap.add_argument("--dry-run", action="store_true", help="scan and report, write nothing")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()
    switch_ts = datetime.datetime.fromisoformat(args.layout_switch).replace(tzinfo=datetime.timezone.utc).timestamp()

    exports = [Path(p) for p in args.src]
    info, created, jobs = {}, {}, []
    for export in exports:
        check_modality(export)
        for split in ("train", "val"):
            meta = export / split / "meta"
            if not (meta / "info.json").exists():
                continue
            info.setdefault(str(export), json.loads((meta / "info.json").read_text()))
            created[str(export)] = info[str(export)]["created_at"]
            jobs += [(str(export), split, info[str(export)], json.loads(line)) for line in open(meta / "episodes.jsonl")]
    print(f"scanning {len(jobs)} episodes of {len(exports)} exports")
    with ProcessPoolExecutor(args.workers) as pool:
        recs = list(pool.map(scan, jobs, chunksize=8))

    groups = {}
    for r in recs:
        groups.setdefault(r["fp"], []).append(r)
    kept, waiting, length_mismatch = [], [], 0
    for fp, copies in groups.items():
        copies.sort(key=lambda r: created[r["export"]], reverse=True)  # newest export first
        if len({r["length"] for r in copies}) > 1:
            length_mismatch += 1
        complete = [r for r in copies if all(r["video_ok"].values())]
        if complete:
            kept.append({**complete[0], "copies": [f"{Path(r['export']).name}/{r['split']}/{r['ep']}" for r in copies]})
        else:
            waiting.append(copies[0])
    too_short = [r for r in kept if (r["length"] - r["unknown_rows"]) / 50 < args.min_seconds]
    kept = [r for r in kept if (r["length"] - r["unknown_rows"]) / 50 >= args.min_seconds]
    for r in too_short:
        print(f"dropped (< {args.min_seconds:g} s): {Path(r['export']).name[:20]}/{r['split']}/{r['ep']} "
              f"{r['length'] / 50:.2f} s  {r['task'][:60]}")

    for r in kept:
        r["side"], r["detected"], r["final_task"] = label(r, switch_ts, args.fix_labels, args.table_side)
        r["out_split"] = "val" if int(r["fp"][:8], 16) % 10000 < args.val_frac * 10000 else "train"

    # report
    print(f"\n{len(recs)} episodes -> {len(groups)} unique; {len(kept)} with complete videos, "
          f"{len(waiting)} waiting for videos; copies with differing lengths: {length_mismatch}")
    for export in exports:
        name = str(export)
        n_src = sum(r["export"] == name for r in recs)
        n_kept = sum(r["export"] == name for r in kept)
        n_wait = sum(r["export"] == name for r in waiting)
        print(f"  {export.name:58s} {created[name][:10]}  episodes {n_src:5d}  kept from here {n_kept:5d}  "
              f"waiting {n_wait}")
    swapped = [r for r in kept if r["detected"] and r["detected"] != parse_task(r["task"])[0]]
    unclear = [r for r in kept if parse_task(r["task"])[0] and not r["detected"]]
    print(f"\nput/take label check: {len(swapped)} swapped ({'fixed' if args.fix_labels else 'NOT fixed, --fix-labels'}), "
          f"{len(unclear)} turn < {TURN_MIN_DEG:.0f} deg (kept as labeled)")
    for r in swapped[:50]:
        print(f"  {Path(r['export']).name[:20]} {r['split']} ep{r['ep']} "
              f"{datetime.datetime.fromtimestamp(r['wall'], datetime.timezone.utc):%m-%d %H:%M} turn {r['turn_deg']:+.0f}  "
              f"labeled {parse_task(r['task'])[0]} -> {r['detected']}: {r['task'][:60]}")
    print(f"UNKNOWN rows dropped: {sum(r['unknown_rows'] for r in kept)} in {sum(r['unknown_rows'] > 0 for r in kept)} episodes")
    table = {}
    for r in kept:
        table.setdefault(r["final_task"], {"train": 0, "val": 0, "hours": 0.0})
        table[r["final_task"]][r["out_split"]] += 1
        table[r["final_task"]]["hours"] += (r["length"] - r["unknown_rows"]) / 50 / 3600
    print(f"\n{'train':>6} {'val':>4} {'hours':>6}  instruction")
    for task, c in sorted(table.items()):
        print(f"{c['train']:6d} {c['val']:4d} {c['hours']:6.2f}  {task}")
    if waiting:
        print(f"\nwaiting for videos (rerun when the download is complete): {len(waiting)} episodes, e.g. "
              + ", ".join(f"{Path(r['export']).name[:20]}/{r['split']}/{r['ep']} "
                          f"{[c for c, ok in r['video_ok'].items() if not ok]}" for r in waiting[:3]))
    if args.dry_run:
        return

    # write
    if args.dst.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.dst} exists; pass --overwrite to rebuild it")
        shutil.rmtree(args.dst)
    tmp = args.dst.with_name(args.dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tasks = sorted({r["final_task"] for r in kept})
    task_index = {t: i for i, t in enumerate(tasks)}
    newest = max(created, key=created.get)
    src_modality = json.loads((Path(newest) / "train" / "meta" / "modality.json").read_text())
    src_modality["video"] = {c: {"original_key": f"observation.images.{c}"} for c in CAMERAS}
    template = json.loads((Path(newest) / "train" / "meta" / "info.json").read_text())
    for split in ("train", "val"):
        eps = sorted((r for r in kept if r["out_split"] == split), key=lambda r: r["wall"])
        if not eps:
            continue
        dst_split = tmp / split
        index0, wjobs = 0, []
        for i, r in enumerate(eps):
            wjobs.append((r, dst_split, i, index0, task_index[r["final_task"]], info))
            index0 += r["length"] - r["unknown_rows"]
        with ProcessPoolExecutor(args.workers) as pool:
            lengths = list(pool.map(write_episode, wjobs, chunksize=4))
        meta = dst_split / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        with open(meta / "episodes.jsonl", "w") as f:
            for i, (r, n) in enumerate(zip(eps, lengths)):
                f.write(json.dumps({"episode_index": i, "length": n, "task_index": task_index[r["final_task"]],
                                    "tasks": [r["final_task"]]}) + "\n")
        with open(meta / "tasks.jsonl", "w") as f, open(meta / "subtasks.jsonl", "w") as g:
            for t, i in task_index.items():
                f.write(json.dumps({"task_index": i, "task": t}) + "\n")
                g.write(json.dumps({"subtask_index": i, "subtask": t}) + "\n")
        with open(meta / "source_map.jsonl", "w") as f:
            for i, (r, n) in enumerate(zip(eps, lengths)):
                f.write(json.dumps({"episode_index": i, "length": n, "source": f"{Path(r['export']).name}/{r['split']}/{r['ep']}",
                                    "copies": r["copies"], "fingerprint": r["fp"], "wall_time": r["wall"],
                                    "unknown_rows_dropped": r["unknown_rows"], "table_side": r["side"],
                                    "turn_deg": r.get("turn_deg"), "detected_direction": r["detected"],
                                    "source_task": r["task"], "task": r["final_task"]}) + "\n")
        out_info = json.loads(json.dumps(template))
        feats = {k: v for k, v in out_info["features"].items() if not k.startswith("observation.images.")}
        video_feat = {c: template["features"].get(f"observation.images.{c}") for c in CAMERAS}
        for c, src_name in (("head_left", "front_view"), ("wrist_left", "left_wrist_view"), ("wrist_right", "right_wrist_view")):
            if video_feat[c] is None:  # template export with the old camera names
                video_feat[c] = template["features"][f"observation.images.{src_name}"]
        feats.update({f"observation.images.{c}": v for c, v in video_feat.items()})
        out_info.update(features=feats, total_episodes=len(eps), total_frames=int(sum(lengths)),
                        total_tasks=len(tasks), total_videos=len(eps) * len(CAMERAS),
                        total_chunks=(len(eps) - 1) // 1000 + 1, chunks_size=1000,
                        splits={split: f"0:{len(eps)}"},
                        created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                        merged_from={Path(e).name: created[e] for e in created})
        (meta / "info.json").write_text(json.dumps(out_info, indent=2))
        (meta / "modality.json").write_text(json.dumps(src_modality, indent=2))
        print(f"{args.dst / split}: {len(eps)} episodes, {sum(lengths)} frames ({sum(lengths) / 50 / 3600:.2f} h)")
    os.replace(tmp, args.dst)
    (args.dst / "merge_args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))


if __name__ == "__main__":
    main()
