"""G1 microwave-kimbap preparation: rows outside the POSE stream mode, the joins they leave, hand commands."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

from examples.realRobots.G1_microwave_kimbap import prepare_g1_kimbap as prepare
from examples.realRobots.G1_microwave_kimbap.pose_segments import (blend_seams, fill_missing, interpolate_missing, pose_rows,
                                                               seam_rows)
from examples.realRobots.G1_microwave_kimbap.root_rotation import quat_to_rot6d

FPS = 50


def detour_episode(rows=400, start=100, end=160, back=20, shift=0.1):
    """Joints on a slow ramp; over [start, end) the planner takes joint 0 away by 0.6 rad, and over the `back` rows
    after it the robot returns to the ramp, `shift` rad off."""
    body_q = np.tile(np.linspace(0.0, 0.4, rows)[:, None], (1, 29))
    mode = np.array(["POSE"] * rows, dtype=object)
    mode[start:end] = "PLANNER"
    body_q[start:end, 0] += np.linspace(0.0, 0.6, end - start)
    body_q[end : end + back, 0] += np.linspace(0.6, shift, back)
    body_q[end + back :, 0] += shift
    return mode, body_q


class PoseRowsTest(unittest.TestCase):
    def test_detour_and_return_are_dropped(self):
        mode, body_q = detour_episode()
        keep = pose_rows(mode, body_q)
        self.assertTrue(keep[:100].all())
        self.assertFalse(keep[100:160].any())
        first_kept = 160 + int(np.flatnonzero(keep[160:])[0])
        self.assertGreaterEqual(first_kept, 160 + 19)  # the return (20 rows) goes with the detour
        self.assertLessEqual(first_kept, 160 + 25)
        self.assertTrue(keep[first_kept:].all())
        self.assertEqual(seam_rows(keep).tolist(), [100])
        kept = body_q[keep]
        # the join: the 0.1 rad shift + the ramp over the dropped rows, not the 0.6 rad of the planner pose
        self.assertLess(np.abs(kept[100] - kept[99]).max(), 0.1 + 0.4 * 85 / 399 + 1e-6)

    def test_frozen_segment_drops_nothing_more(self):
        mode, body_q = detour_episode()
        body_q = np.tile(np.linspace(0.0, 0.4, 400)[:, None], (1, 29))  # no detour in the joints
        body_q[100:160] = body_q[99]
        mode[100:160] = "PLANNER_FROZEN"
        body_q[160:] = body_q[99] + (body_q[160:] - body_q[160]) + 0.001
        keep = pose_rows(mode, body_q)
        self.assertEqual(int((~keep).sum()), 60)

    def test_run_at_an_end_is_dropped_alone(self):
        mode, body_q = detour_episode(start=0, end=30)
        keep = pose_rows(mode, body_q)
        self.assertEqual(np.flatnonzero(~keep).tolist(), list(range(30)))
        self.assertEqual(len(seam_rows(keep)), 0)
        mode, body_q = detour_episode(start=380, end=400, back=0)
        keep = pose_rows(mode, body_q)
        self.assertEqual(np.flatnonzero(~keep).tolist(), list(range(380, 400)))
        self.assertEqual(len(seam_rows(keep)), 0)

    def test_window_stops_at_the_next_detour(self):
        mode, body_q = detour_episode()
        mode[170:180] = "PLANNER_FROZEN"  # 10 rows after the first detour ends
        keep = pose_rows(mode, body_q)
        self.assertFalse(keep[100:160].any())
        self.assertFalse(keep[170:180].any())
        self.assertTrue(keep[169])  # the row closest to the pose before the detour, among the 10 POSE rows


class BlendSeamsTest(unittest.TestCase):
    def setUp(self):
        mode, body_q = detour_episode()
        keep = pose_rows(mode, body_q)
        yaw = np.where(np.arange(400) < 160, 0.1, 0.18)  # the heading jumps 4.6 degrees over the detour
        quat = Rotation.from_euler("zy", np.stack([yaw, np.full(400, 0.05)], axis=1)).as_quat()[:, [3, 0, 1, 2]]
        quat[200:] *= -1.0  # a recorded sign flip stays a sign flip
        self.recorded = np.concatenate([body_q, quat], axis=1)[keep]
        self.seams = seam_rows(keep)
        self.state, self.counts = blend_seams(self.recorded, self.seams, columns=np.arange(29), quaternion=np.arange(29, 33))

    def test_joints_have_no_step(self):
        seam, count = int(self.seams[0]), self.counts[0]
        natural = np.abs(np.diff(self.recorded[:90, :29], axis=0)).max()
        self.assertGreater(np.abs(self.recorded[seam, :29] - self.recorded[seam - 1, :29]).max(), 0.05)
        steps = np.abs(np.diff(self.state[:, :29], axis=0)).max(axis=1)
        self.assertLess(steps.max(), natural + 1.0 / FPS + 1e-9)  # the fade adds at most max_speed
        np.testing.assert_array_equal(self.state[:seam], self.recorded[:seam])
        np.testing.assert_array_equal(self.state[seam + count :], self.recorded[seam + count :])
        self.assertGreaterEqual(count, int(1.5 * 0.1 * FPS))

    def test_root_rotation_has_no_step(self):
        seam, count = int(self.seams[0]), self.counts[0]
        rotation = Rotation.from_quat(self.state[:, [30, 31, 32, 29]])
        step = (rotation[1:] * rotation[:-1].inv()).magnitude()
        self.assertGreater(np.degrees(0.08), 4.0)
        self.assertLess(np.degrees(step.max()), 4.6 * 1.5 / count + 0.1)
        np.testing.assert_allclose(np.linalg.norm(self.state[:, 29:33], axis=1), 1.0, atol=1e-9)
        self.assertGreater((self.state[seam : seam + count, 29:33] * self.recorded[seam : seam + count, 29:33]).sum(axis=1).min(), 0.0)
        np.testing.assert_array_equal(self.state[seam + count :, 29:33], self.recorded[seam + count :, 29:33])

    def test_short_tail(self):
        state, counts = blend_seams(self.recorded[: int(self.seams[0]) + 2], self.seams, columns=np.arange(29))
        self.assertEqual(counts, [2])
        self.assertEqual(len(state), int(self.seams[0]) + 2)


class FillMissingTest(unittest.TestCase):
    def test_previous_recorded_value(self):
        values = np.arange(10, dtype=np.float64)[:, None] * np.ones((1, 3))
        present = np.array([0, 1, 1, 0, 0, 1, 1, 0, 0, 0], dtype=bool)
        filled = fill_missing(values, present)
        self.assertEqual(filled[:, 0].tolist(), [1, 1, 2, 2, 2, 5, 6, 6, 6, 6])
        self.assertEqual(values[0, 0], 0.0)  # the input is left alone
        np.testing.assert_array_equal(fill_missing(values, np.zeros(10, dtype=bool)), values)
        np.testing.assert_array_equal(fill_missing(values, np.ones(10, dtype=bool)), values)


class InterpolateMissingTest(unittest.TestCase):
    def test_linear_between_valid_rows(self):
        values = np.array([[1.0, -1.0], [2.0, -2.0], [0.0, 0.0], [0.0, 0.0], [5.0, -5.0], [0.0, 0.0]])
        present = np.array([1, 1, 0, 0, 1, 0], dtype=bool)
        filled = interpolate_missing(values, present)
        np.testing.assert_allclose(filled[:, 0], [1, 2, 3, 4, 5, 5])
        np.testing.assert_allclose(filled[:, 1], [-1, -2, -3, -4, -5, -5])
        self.assertEqual(values[2, 0], 0.0)  # the input is left alone
        np.testing.assert_array_equal(interpolate_missing(values, np.zeros(6, dtype=bool)), values)


def write_export(root: Path, episodes=2, rows=400):
    """A tiny export with the columns and meta files prepare_g1_kimbap.py reads."""
    state_fields = {"g1.observation.hand.left.joints.normalized": (2, 8), "g1.observation.hand.right.joints.normalized": (28, 34),
                    "g1.observation.pantilt.current_angles": (52, 54), "g1.observation.robot.base_quat": (57, 61),
                    "g1.observation.robot.body_q": (90, 119)}
    action_fields = {"g1.action.controller.token_level_action": (29, 93), "g1.action.reference.hand.left.normalized": (101, 107),
                     "g1.action.reference.hand.right.normalized": (125, 131), "g1.action.reference.pantilt.target_angles": (143, 145)}
    split = root / "train"
    (split / "meta").mkdir(parents=True)
    (split / "videos").mkdir()
    features = {name: {"dtype": "float32", "shape": [1]} for name in prepare.KEEP}
    features["observation.state"] = {"dtype": "float32", "shape": [181]}
    info = {"fps": FPS, "chunks_size": 1000, "total_frames": episodes * rows, "features": features,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"}
    (split / "meta" / "info.json").write_text(json.dumps(info))
    (split / "meta" / "modality.json").write_text(json.dumps({
        "state": {key: {"start": a, "end": b} for key, (a, b) in state_fields.items()},
        "action": {key: {"start": a, "end": b} for key, (a, b) in action_fields.items()}}))
    (split / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "put it in"}) + "\n")
    with open(split / "meta" / "episodes.jsonl", "w") as f:
        for episode in range(episodes):
            f.write(json.dumps({"episode_index": episode, "length": rows, "task_index": 0, "tasks": ["put it in"]}) + "\n")
    rng = np.random.default_rng(0)
    for episode in range(episodes):
        mode, body_q = detour_episode(rows)
        state = rng.uniform(0.0, 1.0, (rows, 181))
        state[:, 90:119] = body_q
        state[:, 52:54] = 0.2
        yaw = np.where(np.arange(rows) < 160, 0.1, 0.18)
        state[:, 57:61] = Rotation.from_euler("z", yaw).as_quat()[:, [3, 0, 1, 2]]
        action = rng.uniform(0.0, 1.0, (rows, 154))
        action[:, 125:131] = np.where(np.arange(rows)[:, None] < 250, 0.0, 1.0)  # the right hand closes at row 250
        present = np.ones(rows, dtype=bool)
        present[[40, *range(245, 252)]] = False
        action[~present, 101:107] = 0.0
        action[~present, 125:131] = 0.0  # a missing command is recorded as zeros
        table = pa.table({
            "observation.state": pa.array(state.tolist(), type=pa.list_(pa.float64())),
            "action": pa.array(action.tolist(), type=pa.list_(pa.float64())),
            "timestamp": np.arange(rows) / FPS, "frame_index": np.arange(rows), "episode_index": np.full(rows, episode),
            "index": np.arange(rows) + episode * rows, "task_index": np.zeros(rows, dtype=np.int64),
            "annotation.human.task_description": np.zeros(rows, dtype=np.int64), "next.done": np.arange(rows) == rows - 1,
            prepare.STREAM_MODE: pa.array(mode.tolist()),
            "g1.action.reference.hand.left.normalized_present": present, "g1.action.reference.hand.right.normalized_present": present,
        })
        path = split / "data" / "chunk-000" / f"episode_{episode:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)
    return split


class PrepareSplitTest(unittest.TestCase):
    def test_pose_only_hand_commands_root_rotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = write_export(Path(tmp) / "src")
            dst = Path(tmp) / "dst" / "train"
            prepare.prepare_split(src, dst, root_rotation=True, pose_only=True, hand_commands=True)

            source = pq.read_table(src / "data/chunk-000/episode_000000.parquet").to_pandas()
            table = pq.read_table(dst / "data/chunk-000/episode_000000.parquet").to_pandas()
            self.assertEqual(list(table.columns), prepare.KEEP)
            episodes = [json.loads(line) for line in (dst / "meta/episodes.jsonl").read_text().splitlines()]
            self.assertEqual([e["length"] for e in episodes], [len(table)] * 2)
            self.assertEqual(json.loads((dst / "meta/info.json").read_text())["total_frames"], 2 * len(table))
            self.assertLess(len(table), 400 - 60)

            # the kept rows are the source rows: their timestamps still address the source video
            frames = table["frame_index"].to_numpy()
            self.assertFalse(np.isin(frames, np.arange(100, 160)).any())
            np.testing.assert_array_equal(table["timestamp"].to_numpy(), frames / FPS)
            self.assertTrue(bool(table["next.done"].iloc[-1]))

            report = json.loads((dst / "meta/pose_only.json").read_text())["0"]
            self.assertEqual((report["source_length"], report["length"]), (400, len(table)))
            (join,) = report["joins"]
            self.assertEqual((join["row"], join["mode"]), (100, "PLANNER"))
            self.assertEqual(join["source_row"], int(frames[100]))
            self.assertEqual(join["dropped"], int(frames[100]) - 100)

            state = np.stack(table["observation.state"].to_numpy())
            self.assertEqual(state.shape[1], 187)
            self.assertLess(np.abs(np.diff(state[:, 90:119], axis=0)).max(), 0.4 / 399 + 1.0 / FPS + 1e-6)
            np.testing.assert_allclose(state[:, 181:], quat_to_rot6d(state[:, 57:61]), atol=1e-6)  # of the eased root
            heading = np.arctan2(state[:, 183], state[:, 181])
            self.assertLess(np.abs(np.diff(heading)).max(), 0.08 * 0.6)
            recorded = np.stack(source["observation.state"].to_numpy())[frames]
            np.testing.assert_allclose(state[:, 28:34], recorded[:, 28:34], atol=1e-6)  # measured hands stay as recorded

            # hand action groups: the recorded commands, a missing one replaced by the next recorded one
            fields = json.loads((dst / "meta/modality.json").read_text())
            self.assertEqual(fields["action"]["right_hand"], {"start": 125, "end": 131, "original_key": "action", "dtype": "float32"})
            self.assertEqual(fields["action"]["left_hand"]["original_key"], "action")
            self.assertEqual(fields["action"]["body_q"]["original_key"], "observation.state")
            self.assertEqual(fields["state"]["right_hand"], {"start": 28, "end": 34, "original_key": "observation.state", "dtype": "float32"})
            self.assertEqual(fields["action"]["root_rot6d"]["start"], 181)
            command = np.stack(table["action"].to_numpy())[:, 125]
            source_command = np.stack(source["action"].to_numpy())[:, 125]
            self.assertEqual(source_command[244:253].tolist(), [0.0] * 8 + [1.0])  # 245 .. 251 are not recorded
            # the previous recorded command (open) until the first recorded close at 252
            self.assertEqual(command[np.isin(frames, np.arange(244, 253))].tolist(), [0.0] * 8 + [1.0])
            left = np.stack(table["action"].to_numpy())[:, 101:107]
            np.testing.assert_allclose(left[frames == 40], np.stack(source["action"].to_numpy())[39:40, 101:107])

    def test_plain_copy_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = write_export(Path(tmp) / "src", episodes=1)
            dst = Path(tmp) / "dst" / "train"
            prepare.prepare_split(src, dst)
            source = pq.read_table(src / "data/chunk-000/episode_000000.parquet", columns=prepare.KEEP)
            self.assertTrue(pq.read_table(dst / "data/chunk-000/episode_000000.parquet").equals(source))
            fields = json.loads((dst / "meta/modality.json").read_text())
            self.assertEqual(fields["action"]["right_hand"]["original_key"], "observation.state")
            self.assertFalse((dst / "meta/pose_only.json").exists())
            self.assertEqual(json.loads((dst / "meta/episodes.jsonl").read_text().splitlines()[0])["length"], 400)


if __name__ == "__main__":
    unittest.main()
