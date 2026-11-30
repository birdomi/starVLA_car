# Object masks for frames of an EgoDex episode: open-vocabulary detection with the episode's own object names
# (hdf5 attribute llm_objects), each box refined by SAM 2. Usage: segment_objects.py <episode.hdf5> <out.npz> <frames> [extra names]
import sys, numpy as np, h5py, cv2
from ultralytics import YOLOE, SAM
ep, out = sys.argv[1], sys.argv[2]; frames = [int(f) for f in sys.argv[3].split(",")]
with h5py.File(ep) as h:
    names = [n.decode() if isinstance(n, bytes) else str(n) for n in h.attrs.get("llm_objects", [])]
names += sys.argv[4].split(",") if len(sys.argv) > 4 else []
print("objects:", names)
detector = YOLOE("yoloe-11l-seg.pt"); detector.set_classes(names, detector.get_text_pe(names))
sam = SAM("sam2.1_l.pt")
cap = cv2.VideoCapture(ep.replace(".hdf5", ".mp4")); result = {}
for f in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, bgr = cap.read(); assert ok
    det = detector.predict(bgr, conf=0.05, verbose=False)[0]
    boxes, cls, conf = det.boxes.xyxy.cpu().numpy(), det.boxes.cls.cpu().numpy().astype(int), det.boxes.conf.cpu().numpy()
    masks = np.zeros((0, *bgr.shape[:2]), bool)
    if len(boxes):
        masks = sam(bgr, bboxes=boxes.tolist(), verbose=False)[0].masks.data.cpu().numpy().astype(bool)
    for b, c, p, m in zip(boxes, cls, conf, masks): print(f"frame {f}: {names[c]} conf {p:.2f} box {b.round().tolist()} mask {int(m.sum())} px")
    result[f"masks_{f}"] = np.packbits(masks, axis=None); result[f"shape_{f}"] = np.array(masks.shape); result[f"cls_{f}"] = cls; result[f"conf_{f}"] = conf; result[f"boxes_{f}"] = boxes
np.savez_compressed(out, names=np.array(names), frames=np.array(frames), **result); print("wrote", out)
