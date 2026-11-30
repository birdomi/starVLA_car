# Method 1: HACO (image -> per-vertex contact on the MANO hand) on frames of an EgoDex episode. The hand boxes come
# from the fitted SMPL-H / SMPL-X hands projected into the camera. Run from the HACO_RELEASE folder.
# Usage: contact_haco.py <episode.hdf5> <fit.npz> <out.npz> <frames: a,b,c | step:N>
import sys, numpy as np, h5py, cv2, torch
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [".", HERE, os.path.join(HERE, "stubs")]
from lib.core.config import cfg, update_config
update_config(backbone_type="hamer", exp_dir="experiments_egodex")
from lib.models.model import HACO
from lib.utils.preprocessing import augmentation_contact
from lib.utils.contact_utils import get_contact_thres
from torchvision.transforms import Normalize

ep, fit_path, out = sys.argv[1:4]
V = np.load(fit_path.replace(".npz", ".vertices.npy")).astype(np.float32)
with h5py.File(ep) as h:
    cams = h["transforms/camera"][:]; K = h["camera/intrinsic"][:]
T = len(V)
frames = list(range(0, T, int(sys.argv[4][5:]))) if sys.argv[4].startswith("step:") else [int(f) for f in sys.argv[4].split(",")]
import body_model
ids = body_model.load(fit_path)[2]
device = "cuda"
model = HACO().to(device).eval()
model.load_state_dict(torch.load("release_checkpoint/haco_neurips_hamer_checkpoint.ckpt", map_location=device)["state_dict"])
normalize = Normalize(mean=cfg.MODEL.img_mean, std=cfg.MODEL.img_std)
cap = cv2.VideoCapture(ep.replace(".hdf5", ".mp4"))
prob = np.full((len(frames), 2, 778), np.nan, np.float32); boxes = np.zeros((len(frames), 2, 4), np.float32); crops = []
for n, f in enumerate(frames):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, bgr = cap.read(); assert ok
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    for s, side in enumerate(("left", "right")):
        pc = (np.linalg.inv(cams[f]) @ np.c_[V[f][ids[side + "_hand"]], np.ones(778)].T).T[:, :3]
        uv = (K @ pc.T).T; uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = uv.min(0); x1, y1 = uv.max(0)
        if pc[:, 2].min() < 0.05 or x1 < 0 or y1 < 0 or x0 >= rgb.shape[1] or y0 >= rgb.shape[0]:
            continue  # hand outside the image
        w, h_ = x1 - x0, y1 - y0; r = cfg.DATASET.ho_big_bbox_expand_ratio  # the demo's box: the hand box, twice as wide and high
        box = [(x0 + x1) / 2 - r * w / 2, (y0 + y1) / 2 - r * h_ / 2, r * w, r * h_]; boxes[n, s] = box
        crop = augmentation_contact(rgb.copy(), box, "test", enforce_flip=(side == "left"))[0]  # left hands are mirrored
        x = normalize(torch.from_numpy(crop.transpose(2, 0, 1) / 255.0)).float()[None].to(device)
        with torch.no_grad():
            prob[n, s] = model({"input": {"image": x}}, mode="test")["contact_out"].sigmoid()[0].cpu().numpy()
        crops.append(crop.astype(np.uint8))
    print(f"frame {f}: contact vertices left {(prob[n, 0] > 0.52).sum()} right {(prob[n, 1] > 0.52).sum()}", flush=True)
np.savez(out, frames=np.array(frames), prob=prob, boxes=boxes, threshold=get_contact_thres("hamer"), crops=np.stack(crops[:8]))
print("wrote", out)
