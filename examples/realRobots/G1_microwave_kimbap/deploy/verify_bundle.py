"""Offline check of a G1 microwave-kimbap deploy bundle, no robot: query the bundled checkpoint on the bundled val
episodes (sample/val) the way the bridge does -- camera frames decoded from the mp4s, buffered by
sonic_bridge.ObservationHistory, the raw 43-D state normalised by the server wrapper -- and compare every 100-tick
chunk with the recorded one.

    python verify_bundle.py [--device cuda] [--use-bf16] [--queries 6] [--episodes 2,6]

Per query, chunk means (ticks past the episode end repeat its last row, as in training):
  joint head   body joints / pan-tilt / root rotation in deg, hand commands in their 0..1 units
  SONIC head   motion token: L2 distance per tick and the share of its 64 values on the recorded 1/16 grid step,
               hand commands (0..1), pan-tilt command in deg
  nR.<head>    RMSE of each head in normalised units: the action_rmse_<head> of the training run's validation
next to "hold": the same errors when the values of the capture row are repeated for the whole chunk. The summary also
gives the first 25 ticks (0.5 s) alone: the bridge replaces a chunk long before its end. The first query is repeated
with each head sampled alone (the bridge's mode), which must leave the other head's slice NaN.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

BUNDLE = Path(__file__).resolve().parent
SOURCE = BUNDLE / "starVLA_src"
EXAMPLE = SOURCE / "examples/realRobots/G1_microwave_kimbap"
sys.path[:0] = [str(SOURCE), str(EXAMPLE / "deploy")]


def rotation_error_deg(a, b):
    """Angle between rotations given as 6-D (first two matrix columns, row-major)."""

    def matrices(rot6d):
        columns = np.asarray(rot6d, dtype=np.float64).reshape(-1, 3, 2)
        x = columns[..., 0] / np.linalg.norm(columns[..., 0], axis=-1, keepdims=True)
        y = columns[..., 1] - (x * columns[..., 1]).sum(-1, keepdims=True) * x
        y = y / np.linalg.norm(y, axis=-1, keepdims=True)
        return np.stack((x, y, np.cross(x, y)), axis=-1)

    trace = np.einsum("nij,nij->n", matrices(a), matrices(b))
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def chunk_errors(predicted, recorded, slices, normalise, heads):
    """{name: chunk-mean error} of one [T, D] chunk; D is ordered as the policy's action keys. ``normalise`` maps raw
    chunks to the training units and ``heads`` is {name: (start, end)} for the per-head RMSE in them."""
    difference = normalise(predicted) - normalise(recorded)
    part = lambda array, name: array[:, slices[name][0]:slices[name][1]]
    mae = lambda name: float(np.abs(part(predicted, name) - part(recorded, name)).mean())
    hands = lambda prefix: (mae(f"{prefix}left_hand") + mae(f"{prefix}right_hand")) / 2.0
    token, target = part(predicted, "motion_token"), part(recorded, "motion_token")
    return {
        "body_deg": float(np.degrees(mae("body_q"))),
        "hand": hands(""),
        "pantilt_deg": float(np.degrees(mae("pantilt"))),
        "root_deg": float(rotation_error_deg(part(predicted, "root_rot6d"), part(recorded, "root_rot6d")).mean()),
        "token_l2": float(np.linalg.norm(token - target, axis=1).mean()),
        "token_grid": float((np.round(token * 16) == np.round(target * 16)).mean()),
        "sonic_hand": hands("sonic_"),
        "sonic_pantilt_deg": float(np.degrees(mae("sonic_pantilt"))),
        **{f"nrmse_{name}": float(np.sqrt(np.mean(difference[:, start:end] ** 2))) for name, (start, end) in heads.items()},
    }


COLUMNS = {"body_deg": "body deg", "hand": "hand", "pantilt_deg": "pantilt", "root_deg": "root deg", "token_l2": "token L2",
           "token_grid": "on grid", "sonic_hand": "s.hand", "sonic_pantilt_deg": "s.pantilt"}


def row(errors):
    return "  ".join(f"{errors[name]:9.3f}" for name in errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use-bf16", action="store_true", help="run the model in bfloat16 (as server_policy.py --use_bf16)")
    parser.add_argument("--queries", type=int, default=6, help="evenly spaced capture rows per episode")
    parser.add_argument("--episodes", default="", help="comma-separated episode indices (default: all of sample/val)")
    parser.add_argument("--checkpoint", type=Path, default=None, help="default: the bundle's model/checkpoints/*.pt")
    args = parser.parse_args()

    import pyarrow.parquet as pq
    import torch
    import yaml

    from deployment.model_server.policy_wrapper import PolicyServerWrapper
    from examples.realRobots.G1_microwave_kimbap.root_rotation import heading_relative_rot6d
    from predict_recording import read_recording

    dataset = BUNDLE / "sample/val"
    checkpoint = args.checkpoint or sorted((BUNDLE / "model/checkpoints").glob("*.pt"))[-1]
    modality = json.loads((dataset / "meta/modality.json").read_text())["action"]
    listed = [json.loads(line)["episode_index"] for line in (dataset / "meta/episodes.jsonl").read_text().splitlines()]
    episodes = [int(e) for e in args.episodes.split(",")] if args.episodes else listed

    policy = PolicyServerWrapper(
        str(checkpoint), device=args.device, use_bf16=args.use_bf16,
        config_overrides=[f"framework.world_model.base_wm={BUNDLE / 'base_model/Cosmos3-Edge'}"],
    )
    horizon = policy.metadata["action_chunk_size"]
    keys = [key.split(".", 1)[1] for key in policy.metadata["action_keys"]]
    widths = [6 if key == "root_rot6d" else modality[key]["end"] - modality[key]["start"] for key in keys]
    bounds = np.concatenate(([0], np.cumsum(widths)))
    slices = {key: (int(bounds[i]), int(bounds[i + 1])) for i, key in enumerate(keys)}
    config = yaml.safe_load((checkpoint.parents[1] / "config.yaml").read_text())
    heads = dict(config["framework"]["action_model"].get("action_heads") or {})  # {name: width}, in output order
    head_bounds = np.concatenate(([0], np.cumsum(list(heads.values())))).astype(int)
    head_slices = {name: (int(head_bounds[i]), int(head_bounds[i + 1])) for i, name in enumerate(heads)}
    normalise = policy.get_norm_processor().apply_actions
    errors_of = lambda chunk, recorded: chunk_errors(chunk, recorded, slices, normalise, head_slices)
    header = "  ".join(f"{name:>9s}" for name in (*COLUMNS.values(), *(f"nR.{name}"[:9] for name in heads)))
    early = 25  # ticks: 0.5 s
    print(f"checkpoint {checkpoint.name}  device {args.device}{' bf16' if args.use_bf16 else ''}  chunk {horizon} x {bounds[-1]}  heads {heads or None}")

    def recorded_chunk(table, capture_row):
        """Rows capture_row .. capture_row + horizon of the policy's action groups: (targets [T, D], hold [T, D])."""
        rows = np.minimum(np.arange(capture_row, capture_row + horizon + 1), table.num_rows - 1)
        columns = {name: np.asarray(table[name].take(rows).to_pylist(), dtype=np.float32) for name in ("observation.state", "action")}
        targets, hold = [], []
        for key in keys:
            window = columns[modality[key]["original_key"]][:, modality[key]["start"]:modality[key]["end"]]
            if key == "root_rot6d":  # relative to the heading of the capture row, as RelativeRootActionWindow
                targets.append(heading_relative_rot6d(window))
                hold.append(np.repeat(heading_relative_rot6d(window[[0, 0]]), horizon, axis=0))
            else:
                targets.append(window[1:])
                hold.append(np.repeat(window[:1], horizon, axis=0))
        return np.concatenate(targets, axis=1), np.concatenate(hold, axis=1)

    def predict(example, **kwargs):
        torch.manual_seed(0)
        start = time.perf_counter()
        actions = policy.predict_action([dict(example)], **kwargs)["actions"][0]
        return actions, time.perf_counter() - start

    latency, single = [], False
    totals = {"model": [], "hold": [], f"model, first {early} ticks": [], f"hold, first {early} ticks": []}
    for episode in episodes:
        table = pq.read_table(dataset / f"data/chunk-{episode // 1000:03d}/episode_{episode:06d}.parquet")
        capture_rows = np.linspace(0, table.num_rows - 1 - horizon, args.queries).round().astype(int)
        print(f"\nepisode {episode}: {table.num_rows} rows\n{'row':>6s}  {'':5s}  {header}  {'sec':>6s}")
        for capture_row in capture_rows:
            example = read_recording(checkpoint, dataset, episode, int(capture_row))
            recorded, hold = recorded_chunk(table, int(capture_row))
            actions, seconds = predict(example)
            if actions.shape != recorded.shape or not np.isfinite(actions).all():
                raise RuntimeError(f"episode {episode} row {capture_row}: served chunk {actions.shape} is not a finite {recorded.shape}")
            errors, hold_errors = errors_of(actions, recorded), errors_of(hold, recorded)
            totals["model"].append(errors), totals["hold"].append(hold_errors), latency.append(seconds)
            totals[f"model, first {early} ticks"].append(errors_of(actions[:early], recorded[:early]))
            totals[f"hold, first {early} ticks"].append(errors_of(hold[:early], recorded[:early]))
            print(f"{capture_row:6d}  model  {row(errors)}  {seconds:6.2f}\n{'':6s}  hold   {row(hold_errors)}")
            if heads and not single:  # once: each head on its own, as the bridge asks for it
                single = True
                start = 0
                for head, width in heads.items():
                    alone, seconds = predict(example, action_head=head)
                    own, other = alone[:, start:start + width], np.delete(alone, np.s_[start:start + width], axis=1)
                    if not np.isfinite(own).all() or not np.isnan(other).all():
                        raise RuntimeError(f"action_head={head!r}: expected its own slice finite and the rest NaN")
                    print(f"{'':6s}  {head} head alone: columns {start}:{start + width} finite, the rest NaN  {seconds:6.2f} s")
                    start += width
    count = len(totals["model"])
    print(f"\nmean over {count} queries\n{'':24s}{header}")
    for label, rows in totals.items():
        print(f"{label:24s}{row({name: float(np.mean([r[name] for r in rows])) for name in rows[0]})}")
    later = latency[1:] or latency
    print(f"predict latency ({args.device}, both heads in one call): mean {np.mean(later):.2f} s, max {np.max(later):.2f} s "
          f"(a {horizon}-tick chunk lasts {horizon / 50:.1f} s; the bridge replans every 10 ticks = 0.2 s by default)")


if __name__ == "__main__":
    main()
