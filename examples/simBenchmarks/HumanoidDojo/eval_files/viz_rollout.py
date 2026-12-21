"""A HumanoidDojo evaluate.py episode as an H.264 video: left the policy's head camera (the Isaac frame of every
policy call, held for the 10 steps until the next one), right the robot from a third-person MuJoCo view (the saved
50 Hz physics states replayed in the saved scene, the camera following the pelvis from behind its heading, 35 degrees
to the side, from above; walls and ceiling hidden), with the task, the instruction, the time and the outcome (status and phase score) on top; also a
VP9 .webm copy for VS Code.

    MUJOCO_GL=egl /mnt/DATA2/yyg/HumanoidDojo-Benchmark/envs/eval-sim/bin/python viz_rollout.py <run dir> <out.mp4> [stride]

<run dir> is runs/evaluation/runs/<time>-<task>-random (it holds simulation/). [stride] renders every stride-th 50 Hz
state (default 1; 2 = a 25 fps video, half the rendering time), still in real time.
"""
import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, HEAD = 640, 480, 74
DOJO = Path("/mnt/DATA2/yyg/HumanoidDojo-Benchmark")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def main(run, out, stride=1):
    run, out, stride = Path(run), Path(out), int(stride)
    sim = run / "simulation"
    states = dict(np.load(sim / "trajectory/states.npz"))  # NpzFile would decompress the array on every access
    model = mujoco.MjModel.from_binary_path(str(sim / "trajectory/scene.mjb"))
    data = mujoco.MjData(model)
    spec = int(states["state_spec"])
    times = states["timestamps"]
    stance = json.loads((sim / "trajectory/recording.json").read_text())["includes_stance_seconds"]
    result = json.loads((run / "result.json").read_text())
    task = result["public_task"]
    tasks = json.loads((DOJO / "benchmark/public/tasks.json").read_text())["tasks"]
    instruction = next(t["runtime_prompt"] for t in tasks if t["task_id"] == task)
    score = (result.get("stage_score") or {}).get("official_score")
    frames = sorted((sim / "observations").glob("*.png"))
    calls = len(frames)
    first_policy = len(times) - 10 * calls  # 50 Hz samples before the first policy call (the stance)
    # cutaway: hide the walls (thin slabs, half height > 1.2 m) and the ceiling (centre above 2.3 m), which would
    # stand between the camera and the robot
    mujoco.mj_forward(model, data)
    for g in range(model.ngeom):
        size = np.sort(model.geom_size[g])
        z = data.geom_xpos[g][2]
        if (size[0] < 0.1 and size[1] > 1.2 and z > 0.3) or z > 2.3:  # not the floor
            model.geom_rgba[g, 3] = 0.0
    renderer = mujoco.Renderer(model, H, W)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 1
    opt.sitegroup[:] = 0
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "g1_pelvis")  # the robot's floating base
    if pelvis < 0:
        raise ValueError("no g1_pelvis body in the saved scene")
    title, small = ImageFont.truetype(BOLD, 20), ImageFont.truetype(FONT, 15)
    status = result.get("status", "?") + (f" (score {score:.0f})" if score is not None else "")
    with tempfile.TemporaryDirectory() as tmp:
        for n, i in enumerate(range(max(first_policy, 0), len(times), stride)):
            mujoco.mj_setState(model, data, states["states"][i], spec)
            mujoco.mj_forward(model, data)
            heading = data.xmat[pelvis].reshape(3, 3)[:, 0]
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [*data.xpos[pelvis][:2], 0.8]
            cam.distance, cam.elevation = 3.2, -35
            cam.azimuth = np.degrees(np.arctan2(heading[1], heading[0])) + 35  # the view direction: from behind
            renderer.update_scene(data, cam, scene_option=opt)
            third = Image.fromarray(renderer.render())
            k = min((i - first_policy) // 10, calls - 1)
            ego = Image.open(frames[k]).convert("RGB").resize((W, H))
            img = Image.new("RGB", (2 * W, HEAD + H), "white")
            img.paste(ego, (0, HEAD))
            img.paste(third, (W, HEAD))
            d = ImageDraw.Draw(img)
            t = times[i] - stance
            d.text((10, 6), f"{task}   t = {t:5.1f} s   outcome: {status}", fill="black", font=title)
            d.text((10, 34), "\n".join(textwrap.wrap(instruction, 150)[:2]), fill="black", font=small)
            d.text((10, HEAD + 6), "head camera (policy input, every 10 steps)", fill="white", font=small)
            d.text((W + 10, HEAD + 6), "third-person (MuJoCo replay)", fill="white", font=small)
            img.save(f"{tmp}/{n:05d}.png")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(50 / stride), "-i", f"{tmp}/%05d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
                        "-movflags", "+faststart", str(out)], check=True)
    # a VP9 copy next to it: VS Code's video preview does not play H.264
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(out), "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "36",
                    "-row-mt", "1", "-deadline", "good", "-cpu-used", "4", str(out.with_suffix(".webm"))], check=True)
    print(out, f"{len(times) - max(first_policy, 0)} frames, {calls} policy calls, {status}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
