# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os

import av
import cv2
import numpy as np

import torch  # noqa: F401 # isort: skip
import torchvision  # noqa: F401 # isort: skip

# Import decord with graceful fallback
try:
    import decord  # noqa: F401

    DECORD_AVAILABLE = True
except ImportError:
    DECORD_AVAILABLE = False

try:
    import torchcodec

    TORCHCODEC_AVAILABLE = True
except (ImportError, RuntimeError):
    TORCHCODEC_AVAILABLE = False


# Per-process LRU cache of CUDA decoders. NVDEC session setup costs ~1s, so
# reuse decoders across samples (dataset video files are few and large).
# Requires DataLoader workers with a "spawn" multiprocessing context: CUDA
# cannot be (re)initialized in a forked worker.
_CUDA_DECODER_CACHE: "dict[str, object]" = {}
# STARVLA_CUDA_DECODER_CACHE raises it when the decoders are cheap and the files many (car-turn-signal:
# 351 files, ~20 MiB per 720p decoder, ~6 MiB per 480p one; a miss costs ~70 ms CPU to build a decoder).
_CUDA_DECODER_CACHE_CAP = int(os.environ.get("STARVLA_CUDA_DECODER_CACHE", "4"))

# Per-process cache of decord readers + their frame-timestamp tables.
# Keyed by path; kwargs are effectively constant per run.
_DECORD_READER_CACHE = {}
_DECORD_READER_CACHE_CAP = 8


def _get_decord_reader(video_path: str, **video_backend_kwargs):
    entry = _DECORD_READER_CACHE.get(video_path)
    if entry is None:
        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        frame_ts = vr.get_frame_timestamp(range(len(vr)))
        if len(_DECORD_READER_CACHE) >= _DECORD_READER_CACHE_CAP:
            _DECORD_READER_CACHE.pop(next(iter(_DECORD_READER_CACHE)))
        _DECORD_READER_CACHE[video_path] = entry = (vr, frame_ts)
    return entry


def _get_cuda_decoder(video_path: str):
    import os

    if not TORCHCODEC_AVAILABLE:
        raise ImportError("torchcodec is not available.")
    decoder = _CUDA_DECODER_CACHE.get(video_path)
    if decoder is None:
        device = f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}"
        decoder = torchcodec.decoders.VideoDecoder(video_path, device=device)
        if len(_CUDA_DECODER_CACHE) >= _CUDA_DECODER_CACHE_CAP:
            _CUDA_DECODER_CACHE.pop(next(iter(_CUDA_DECODER_CACHE)))
        _CUDA_DECODER_CACHE[video_path] = decoder
    return decoder


def get_frames_by_indices(
    video_path: str,
    indices: list[int] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    if video_backend == "decord":
        if not DECORD_AVAILABLE:
            raise ImportError("decord is not available.")
        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        frames = vr.get_batch(indices)
        return frames.asnumpy()
    elif video_backend == "torchcodec":
        if not TORCHCODEC_AVAILABLE:
            raise ImportError("torchcodec is not available.")
        decoder = torchcodec.decoders.VideoDecoder(
            video_path, device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0
        )
        return decoder.get_frames_at(indices=indices).data.numpy()
    elif video_backend == "opencv":
        frames = []
        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Unable to read frame at index {idx}")
            frames.append(frame)
        cap.release()
        frames = np.array(frames)
        return frames
    elif video_backend == "pyav":
        # Use PyAV directly without torchvision wrapper
        container = None
        try:
            container = av.open(video_path)
            stream = container.streams.video[0]
            time_base = float(stream.time_base)
            fps = float(stream.average_rate) if stream.average_rate else float(stream.guessed_rate)
            
            loaded_frames = []
            
            for target_idx in indices:
                # Convert frame index to timestamp, then to pts
                target_ts = target_idx / fps
                target_pts = int(target_ts / time_base)
                
                # Seek to the target position
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)
                
                closest_frame = None
                closest_idx_diff = float('inf')
                
                for frame in container.decode(video=0):
                    current_ts = float(frame.pts * time_base)
                    current_idx = int(round(current_ts * fps))
                    current_diff = abs(current_idx - target_idx)
                    
                    if current_diff < closest_idx_diff:
                        closest_idx_diff = current_diff
                        closest_frame = frame
                    
                    # If we've passed the target and diff is increasing, stop
                    if current_idx > target_idx and current_diff > closest_idx_diff:
                        break
                    
                    # Stop if we're significantly past the target
                    if current_idx > target_idx + 5:
                        break
                
                if closest_frame is not None:
                    frame_data = closest_frame.to_ndarray(format="rgb24")
                    loaded_frames.append(frame_data)
                else:
                    raise ValueError(f"Unable to find frame at index {target_idx}")
            
            frames = np.array(loaded_frames)
            return frames
            
        finally:
            if container is not None:
                container.close()
    else:
        raise NotImplementedError


def _close_tv_reader(reader) -> None:
    if reader is None:
        return
    if hasattr(reader, "_c"):
        reader._c = None
    if getattr(reader, "container", None) is not None:
        reader.container.close()
        reader.container = None


def _tv_next(reader):
    try:
        return next(reader)
    except StopIteration:
        return None


def _torchvision_av_frames(video_path: str, timestamps, max_forward_s: float = 0.1) -> np.ndarray:
    """The frame closest to every timestamp, with torchvision's pyav VideoReader (video_backend torchvision_av).

    A seek on a reader that has already decoded can land on the NEXT keyframe or yield nothing (PyAV / FFmpeg mp4,
    seen after reading the frame at t = 0: frames [0, 15, 45, 75] came back as frame 0 + the frames of the next
    keyframe in a 3-keyframe episode, and as 1 frame for a 1-keyframe episode; the old loop returned that silently).
    Here a frame more than half a frame period from its timestamp is read again on a fresh reader, exactly as a
    one-timestamp call reads it, and a timestamp with no frame raises (LeRobotMixtureDataset then draws another sample)
    instead of returning fewer frames. The distinct timestamps are read once, in increasing order, each by a seek
    (cheap: ~0.03 s for a 720p frame, while every frame the reader yields costs an RGB conversion, so reading forward
    only pays for the next few frames, max_forward_s). One-timestamp calls read the same frame as before.
    """
    torchvision.set_video_backend("pyav")
    want = [float(t) for t in np.asarray(timestamps, dtype=np.float64).reshape(-1)]
    reader = torchvision.io.VideoReader(video_path, "video")
    try:
        fps = (reader.get_metadata().get("video", {}).get("fps") or [0.0])[0] or 0.0
        tol = 0.5 / fps if fps > 0 else 1.0 / 60.0
        found = {}
        last = None    # the frame read after the previous timestamp's closest one (the reader's position)
        used = False   # this reader has decoded (a later seek on it may misbehave)
        at_first = False  # the previous frame was the file's first one: a seek after it is the known failure case
        for ts in sorted(set(want)):
            for attempt in range(2):
                if attempt == 0 and last is not None and last["pts"] - tol <= ts <= last["pts"] + max_forward_s:
                    best, best_d = last, abs(last["pts"] - ts)  # continue forward, no seek
                else:
                    if attempt == 0 and at_first:  # skip the doomed seek (it decodes up to the next keyframe)
                        _close_tv_reader(reader)
                        reader = torchvision.io.VideoReader(video_path, "video")
                        used = False
                    reader.seek(ts, keyframes_only=True)
                    best, best_d = None, float("inf")
                last = None
                while True:
                    frame = _tv_next(reader)
                    if frame is None:
                        break
                    d = abs(frame["pts"] - ts)
                    if d < best_d:
                        best, best_d = frame, d
                    else:
                        last = frame
                        break
                if best is not None and (best_d <= tol or not used):
                    break
                if attempt == 0:  # redo it on a fresh reader
                    _close_tv_reader(reader)
                    reader = torchvision.io.VideoReader(video_path, "video")
                    used, last = False, None
            if best is None:
                raise ValueError(f"no frame at {ts:.4f} s in {video_path}")
            used, at_first = True, best["pts"] <= tol
            data = best["data"]
            found[ts] = data.cpu().numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
    finally:
        _close_tv_reader(reader)
    return np.stack([found[t] for t in want]).transpose(0, 2, 3, 1)


def get_frames_by_timestamps(
    video_path: str,
    timestamps: list[float] | np.ndarray,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
) -> np.ndarray:
    """Get frames from a video at specified timestamps.
    Args:
        video_path (str): Path to the video file.
        timestamps (list[int] | np.ndarray): Timestamps to retrieve frames for, in seconds.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
    Returns:
        np.ndarray: Frames at the specified timestamps.
    """
    if video_backend == "decord":
        # For some GPUs, AV format data cannot be read
        if not DECORD_AVAILABLE:
            raise ImportError("decord is not available.")
        # LeRobot v3 packs many episodes per mp4, so workers reopen the same
        # few large files constantly; cache readers (like the CUDA path) to
        # avoid re-parsing the container index on every sample.
        vr, frame_ts = _get_decord_reader(video_path, **video_backend_kwargs)
        # Map each requested timestamp to the closest frame index
        # Only take the first element of the frame_ts array which corresponds to start_seconds
        indices = np.abs(frame_ts[:, :1] - timestamps).argmin(axis=0)
        frames = vr.get_batch(indices)
        return frames.asnumpy()
    elif video_backend == "torchcodec":
        if not TORCHCODEC_AVAILABLE:
            raise ImportError("torchcodec is not available.")
        decoder = torchcodec.decoders.VideoDecoder(
            video_path, device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0
        )
        return decoder.get_frames_played_at(seconds=timestamps).data.numpy()
    elif video_backend == "torchcodec_cuda":
        decoder = _get_cuda_decoder(video_path)
        frames = decoder.get_frames_played_at(seconds=list(timestamps)).data  # NCHW on GPU
        return frames.permute(0, 2, 3, 1).cpu().numpy()
    elif video_backend == "opencv":
        # Open the video file
        cap = cv2.VideoCapture(video_path, **video_backend_kwargs)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")
        # Retrieve the total number of frames
        num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # Calculate timestamps for each frame
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_ts = np.arange(num_frames) / fps
        frame_ts = frame_ts[:, np.newaxis]  # Reshape to (num_frames, 1) for broadcasting
        # Map each requested timestamp to the closest frame index
        indices = np.abs(frame_ts - timestamps).argmin(axis=0)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                raise ValueError(f"Unable to read frame at index {idx}")
            frames.append(frame)
        cap.release()
        frames = np.array(frames)
        return frames
    elif video_backend == "pyav":
        # Use PyAV directly without torchvision wrapper
        container = None
        try:
            container = av.open(video_path)
            stream = container.streams.video[0]
            
            # Get video properties
            time_base = float(stream.time_base)
            fps = float(stream.average_rate) if stream.average_rate else float(stream.guessed_rate)
            duration = float(stream.duration * time_base) if stream.duration else None
            
            loaded_frames = []
            
            for target_ts in timestamps:
                # Convert timestamp to pts (presentation timestamp)
                target_pts = int(target_ts / time_base)
                
                # Seek to the target timestamp (seek to keyframe before target)
                container.seek(target_pts, stream=stream, backward=True, any_frame=False)
                
                closest_frame = None
                closest_ts_diff = float('inf')
                
                for frame in container.decode(video=0):
                    current_ts = float(frame.pts * time_base)
                    current_diff = abs(current_ts - target_ts)
                    
                    if current_diff < closest_ts_diff:
                        # Release the previous frame
                        if closest_frame is not None:
                            del closest_frame
                        closest_ts_diff = current_diff
                        closest_frame = frame
                    
                    # If we've passed the target and diff is increasing, stop
                    if current_ts > target_ts and current_diff > closest_ts_diff:
                        break
                    
                    # Also stop if we're significantly past the target (optimization)
                    if current_ts > target_ts + 1.0:
                        break
                
                if closest_frame is not None:
                    frame_data = closest_frame.to_ndarray(format="rgb24")
                    loaded_frames.append(frame_data)
                    del closest_frame
                else:
                    raise ValueError(f"Unable to find frame at timestamp {target_ts}")
            
            frames = np.array(loaded_frames)
            return frames
            
        finally:
            if container is not None:
                container.close()
                container = None
    
    elif video_backend == "torchvision_av":
        return _torchvision_av_frames(video_path, timestamps)
    elif video_backend == "torchvision_av_legacy":  # the old loop (silently drops / misreads after a seek to t = 0)
        torchvision.set_video_backend("pyav")
        loaded_frames = []
        loaded_ts = []

        reader = None
        try:
            reader = torchvision.io.VideoReader(video_path, "video")

            for target_ts in timestamps:
                # Reset reader state
                reader.seek(target_ts, keyframes_only=True)
                
                closest_frame = None
                closest_ts_diff = float('inf')
                
                for frame in reader:
                    current_ts = frame["pts"]
                    current_diff = abs(current_ts - target_ts)
                    
                    if closest_frame is None:
                        closest_frame = frame
                    
                    if current_diff < closest_ts_diff:
                        # Release the previous frame
                        if closest_frame is not None:
                            del closest_frame
                        closest_ts_diff = current_diff
                        closest_frame = frame
                    else:
                        # The time difference starts to increase, stop searching
                        break
                
                if closest_frame is not None:
                    frame_data = closest_frame["data"]
                    if isinstance(frame_data, torch.Tensor):
                        frame_data = frame_data.cpu().numpy()
                    loaded_frames.append(frame_data)
                    loaded_ts.append(closest_frame["pts"])
                    
                    # Immediately release frame reference
                    del closest_frame
                    
        finally:
            # Thoroughly clean resources
            if reader is not None:
                if hasattr(reader, '_c'):
                    reader._c = None
                if hasattr(reader, 'container'):
                    reader.container.close()
                    reader.container = None
        
        frames = np.array(loaded_frames)
        return frames.transpose(0, 2, 3, 1)
    else:
        raise NotImplementedError


def get_all_frames(
    video_path: str,
    video_backend: str = "decord",
    video_backend_kwargs: dict = {},
    resize_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Get all frames from a video.
    Args:
        video_path (str): Path to the video file.
        video_backend (str, optional): Video backend to use. Defaults to "decord".
        video_backend_kwargs (dict, optional): Keyword arguments for the video backend.
        resize_size (tuple[int, int], optional): Resize size for the frames. Defaults to None.
    """
    if video_backend == "decord":
        if not DECORD_AVAILABLE:
            raise ImportError("decord is not available.")
        vr = decord.VideoReader(video_path, **video_backend_kwargs)
        frames = vr.get_batch(range(len(vr))).asnumpy()
    elif video_backend == "torchcodec":
        if not TORCHCODEC_AVAILABLE:
            raise ImportError("torchcodec is not available.")
        decoder = torchcodec.decoders.VideoDecoder(
            video_path, device="cpu", dimension_order="NHWC", num_ffmpeg_threads=0
        )
        frames = decoder.get_frames_at(indices=range(len(decoder)))
        return frames.data.numpy(), frames.pts_seconds.numpy()
    elif video_backend == "pyav":
        container = av.open(video_path)
        frames = []
        for frame in container.decode(video=0):
            frame = frame.to_ndarray(format="rgb24")
            frames.append(frame)
        frames = np.array(frames)
    elif video_backend == "torchvision_av":
        # set backend and reader
        torchvision.set_video_backend("pyav")
        reader = torchvision.io.VideoReader(video_path, "video")
        frames = []
        for frame in reader:
            frames.append(frame["data"].numpy())
        frames = np.array(frames)
        frames = frames.transpose(0, 2, 3, 1)
    else:
        raise NotImplementedError(f"Video backend {video_backend} not implemented")
    # resize frames if specified
    if resize_size is not None:
        frames = [cv2.resize(frame, resize_size) for frame in frames]
        frames = np.array(frames)
    return frames