# Monocular depth (MoGe) for frames of an EgoDex episode. Output depth is up to an unknown scale; the hand mesh fixes
# it later. Usage: depth_moge.py <episode.hdf5> <out.npz> <frames>
import sys, numpy as np, cv2, torch
from moge.model.v1 import MoGeModel
ep, out = sys.argv[1], sys.argv[2]; frames = [int(f) for f in sys.argv[3].split(",")]
model = MoGeModel.from_pretrained("Ruicheng/moge-vitl").cuda().eval()
cap = cv2.VideoCapture(ep.replace(".hdf5", ".mp4")); res = {}
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, bgr = cap.read(); assert ok
    img = torch.tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) / 255.0, dtype=torch.float32).permute(2, 0, 1).cuda()
    with torch.no_grad():
        o = model.infer(img)
    res[f"depth_{f}"] = o["depth"].cpu().numpy().astype(np.float32); res[f"valid_{f}"] = o["mask"].cpu().numpy()
    res[f"K_{f}"] = o["intrinsics"].cpu().numpy()
    d = res[f"depth_{f}"]; print(f"frame {f}: depth {np.nanmin(d[res[f'valid_{f}']]):.3f}..{np.nanmax(d[res[f'valid_{f}']]):.3f}, focal (normalised) {res[f'K_{f}'][0, 0]:.3f}", flush=True)
np.savez_compressed(out, frames=np.array(frames), **res); print("wrote", out)
