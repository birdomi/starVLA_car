"""Stream a served microwave policy to SONIC and the robot's auxiliary drivers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
import logging
from pathlib import Path
import time

import numpy as np
import zmq

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from sonic_bridge import CONTROL_HZ, ObservationHistory, check_recorded_sonic_artifacts, request_reference, sonic_stop_message


def run_loop(client, robot_io, publish, instruction, past_frames, replan_ticks, image_size=(256, 256), stop_after=None, native_tokens=False, dual_head=False, use_root_rotation=False, action_head=None):
    """Drive the I/O loop while a single worker waits for Cosmos inference."""
    history = ObservationHistory(past_frames=past_frames, max_camera_lag=2, image_size=image_size)
    start = time.monotonic()
    last_tick = -1
    last_request = -replan_ticks
    pending = None
    reference = None
    # A fixed upright reference. SONIC aligns its initial yaw to the robot heading.
    root_reference = np.array([1, 0, 0, 0], dtype=np.float32)
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        while True:
            next_tick = start + (last_tick + 1) / CONTROL_HZ
            time.sleep(max(0.0, next_tick - time.monotonic()))
            tick = max(int((time.monotonic() - start) * CONTROL_HZ), last_tick + 1)
            if stop_after is not None and tick >= stop_after:
                return
            last_tick = tick
            observation = robot_io.read()
            capture_quat = observation.get("base_quat")
            history.push(tick, **{key: value for key, value in observation.items() if key != "base_quat"})
            if pending is not None and pending.done():
                candidate = pending.result()
                pending = None
                if tick <= candidate.frame_index[-1]:
                    if not native_tokens:
                        publish(candidate.pose_message(first_tick=tick))
                    reference = candidate
                else:
                    logging.warning("Discarded expired Cosmos chunk ending at tick %d", candidate.frame_index[-1])
            if reference is not None and tick > reference.frame_index[-1] and native_tokens:
                raise RuntimeError("SONIC token chunk expired before a new chunk was ready")
            if reference is not None and reference.frame_index[0] <= tick <= reference.frame_index[-1]:
                if native_tokens:
                    publish(reference.pose_message(tick))
                robot_io.write_auxiliary(*reference.auxiliary_at(tick))
            if pending is None and tick - last_request >= replan_ticks:
                try:
                    example = history.example(instruction)
                except LookupError:
                    continue
                if use_root_rotation:
                    if capture_quat is None:
                        raise ValueError("joint+root policies require base_quat (wxyz) from the capture")
                    root_reference = np.asarray(capture_quat, dtype=np.float32).copy()
                pending = executor.submit(
                    request_reference, client, example, tick, root_reference, native_tokens, dual_head, action_head,
                )
                last_request = tick
    finally:
        if native_tokens and reference is not None:
            publish(sonic_stop_message())
        client.close()
        executor.shutdown(cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=10093)
    parser.add_argument("--sonic-bind", default="tcp://127.0.0.1:5556")
    parser.add_argument("--robot-io", required=True, help="module:factory for camera, state, Revo2 and pan/tilt I/O")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--action-head", choices=("joint", "sonic"), default="joint", help="active output of a dual-head policy")
    parser.add_argument("--sonic-models", type=Path, help="recorded SONIC decoder and observation config for token mode")
    parser.add_argument("--past-frames", type=int, choices=(0, 4), default=4)
    parser.add_argument("--replan-ticks", type=int, default=10)
    args = parser.parse_args()
    if args.replan_ticks <= 0:
        parser.error("--replan-ticks must be positive")

    module, separator, factory = args.robot_io.partition(":")
    if not separator or not module or not factory:
        parser.error("--robot-io must be module:factory")
    logging.basicConfig(level=logging.INFO)
    startup = getattr(import_module(module), factory)
    with startup() as robot_io, zmq.Context() as context, context.socket(zmq.PUB) as publisher:
        publisher.setsockopt(zmq.LINGER, 200)
        publisher.bind(args.sonic_bind)
        client = WebsocketClientPolicy(host=args.policy_host, port=args.policy_port)
        metadata = client.get_server_metadata()
        mix = metadata.get("training_data_mix") or ""
        dual_head = mix.startswith(("g1_kimbap_dual_head", "g1_microwave_dual_head"))
        native_tokens = mix.startswith("g1_kimbap_sonic_tokens") or (dual_head and args.action_head == "sonic")
        try:
            if not (dual_head or native_tokens or mix.startswith("g1_kimbap_3cam_joint")) or (
                ("past12x4" in mix) != bool(args.past_frames)
            ):
                raise ValueError(f"server data mix {mix!r} does not match the requested microwave camera history")
            if native_tokens:
                if args.sonic_models is None:
                    parser.error("SONIC token mode requires --sonic-models")
                check_recorded_sonic_artifacts(args.sonic_models)
            run_loop(
                client, robot_io, publisher.send, args.instruction, args.past_frames, args.replan_ticks,
                image_size=metadata["training_obs_image_size"], native_tokens=native_tokens, dual_head=dual_head,
                use_root_rotation="root6d" in mix and not native_tokens,
                # a server with separate heads samples the active one alone (half the batch)
                action_head=args.action_head if metadata.get("action_heads") else None,
            )
        finally:
            client.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
