"""Camera views -> one canvas, frames -> one clip. numpy / PIL only: dataloader workers import this too."""
import math
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image

LAYOUTS = ("horizontal", "grid", "top_wide")
FITS = ("stretch", "crop")


@dataclass(frozen=True)
class CanvasLayout:
    """Where each camera view goes in the canvas, and how a view is fitted to its tile.

    layout:
      "horizontal": the views side by side, each [view_height, view_width]
      "grid":       row-major in a near-square grid of [view_height, view_width] tiles (unused cells black)
      "top_wide":   the first view across the top, [top_height, canvas_width]; the other views side by side
                    below it, sharing the remaining [canvas_height - top_height, canvas_width]
    fit:
      "stretch":    resize the whole view to the tile (bilinear), whatever its aspect ratio
      "crop":       centre-crop the view to the tile's aspect ratio, then resize (bicubic): no distortion
    """

    layout: str = "horizontal"
    view_height: int = 256
    view_width: int = 256
    canvas_height: int = 0
    canvas_width: int = 0
    top_height: int = 0
    fit: str = "stretch"

    def __post_init__(self):
        if self.layout not in LAYOUTS:
            raise ValueError(f"view layout must be one of {LAYOUTS}, got {self.layout!r}")
        if self.fit not in FITS:
            raise ValueError(f"view fit must be one of {FITS}, got {self.fit!r}")
        if self.layout == "top_wide" and not 0 < self.top_height < self.canvas_height:
            raise ValueError(
                f"top_wide needs canvas_size [H, W] and 0 < top_height < H, got canvas "
                f"{self.canvas_height} x {self.canvas_width}, top_height {self.top_height}"
            )

    @classmethod
    def from_config(cls, cfg, layout_key: str = "layout", fit_key: str = "fit") -> "CanvasLayout":
        """From a dict-like config: <layout_key>, image_size [H, W], canvas_size [H, W], top_height, <fit_key>."""
        image_size = list(cfg.get("image_size", None) or [256, 256])
        canvas = list(cfg.get("canvas_size", None) or [0, 0])
        return cls(
            layout=str(cfg.get(layout_key, "horizontal")), view_height=int(image_size[0]), view_width=int(image_size[1]),
            canvas_height=int(canvas[0]), canvas_width=int(canvas[1]), top_height=int(cfg.get("top_height", 0) or 0),
            fit=str(cfg.get(fit_key, "stretch")),
        )

    def boxes(self, num_views: int) -> List[Tuple[int, int, int, int]]:
        """(top, left, height, width) of every view's tile."""
        h, w = self.view_height, self.view_width
        if self.layout == "top_wide":
            if num_views < 2 or self.canvas_width % (num_views - 1):
                raise ValueError(
                    f"top_wide: {num_views} views do not tile a canvas {self.canvas_width} wide "
                    "(one on top, the others side by side below)"
                )
            below_h, below_w = self.canvas_height - self.top_height, self.canvas_width // (num_views - 1)
            return [(0, 0, self.top_height, self.canvas_width)] + [
                (self.top_height, i * below_w, below_h, below_w) for i in range(num_views - 1)
            ]
        if self.layout == "horizontal" or num_views == 1:
            return [(0, i * w, h, w) for i in range(num_views)]
        cols = math.ceil(math.sqrt(num_views))
        return [((i // cols) * h, (i % cols) * w, h, w) for i in range(num_views)]

    def size(self, num_views: int) -> Tuple[int, int]:
        """(H, W) of the canvas of ``num_views`` views."""
        if self.layout == "top_wide":
            return self.canvas_height, self.canvas_width
        if self.layout == "horizontal" or num_views == 1:
            return self.view_height, self.view_width * num_views
        cols = math.ceil(math.sqrt(num_views))
        return self.view_height * math.ceil(num_views / cols), self.view_width * cols


def _tile(view, height: int, width: int, fit: str) -> np.ndarray:
    if isinstance(view, np.ndarray) and view.dtype == np.uint8 and view.shape == (height, width, 3):
        return view
    if not isinstance(view, Image.Image):
        view = Image.fromarray(np.asarray(view).astype(np.uint8))
    if view.mode != "RGB":
        view = view.convert("RGB")
    if view.size != (width, height):
        if fit == "crop":
            src_w, src_h = view.size
            keep_w, keep_h = min(src_w, src_h * width / height), min(src_h, src_w * height / width)
            left, top = (src_w - keep_w) / 2, (src_h - keep_h) / 2
            view = view.resize((width, height), Image.BICUBIC, box=(left, top, left + keep_w, top + keep_h))
        else:
            view = view.resize((width, height), Image.BILINEAR)
    return np.asarray(view)


def compose_canvas(views, layout: CanvasLayout) -> np.ndarray:
    """Fit each camera view (PIL image / uint8 array) to its tile and tile them into one uint8 canvas [H, W, 3]."""
    if not isinstance(views, (list, tuple)):
        views = [views]
    boxes = layout.boxes(len(views))
    if layout.layout == "horizontal" or (layout.layout == "grid" and len(views) == 1):
        return np.concatenate([_tile(view, h, w, layout.fit) for view, (_, _, h, w) in zip(views, boxes)], axis=1)
    canvas = np.zeros((*layout.size(len(views)), 3), dtype=np.uint8)
    for view, (top, left, h, w) in zip(views, boxes):
        canvas[top : top + h, left : left + w] = _tile(view, h, w, layout.fit)
    return canvas


def split_canvas(canvas: np.ndarray, num_views: int, layout: CanvasLayout) -> List[np.ndarray]:
    """The inverse of compose_canvas: the ``num_views`` tiles of a canvas [H, W, 3]."""
    return [canvas[top : top + h, left : left + w] for top, left, h, w in layout.boxes(num_views)]


def compose_clip(images: Sequence, offsets: Sequence[int], layout: CanvasLayout) -> Tuple[np.ndarray, List[int], int]:
    """The images of one example (camera-major, ``offsets[i]`` = time offset of ``images[i]``) ->
    (clip [T, H, W, 3] uint8 with one canvas per offset, oldest first; its T offsets; the number of views)."""
    offsets = [int(offset) for offset in offsets]
    if len(offsets) != len(images):
        raise ValueError(f"{len(images)} images but {len(offsets)} frame offsets")
    steps = sorted(set(offsets))
    frames = [[image for image, offset in zip(images, offsets) if offset == step] for step in steps]
    if len({len(views) for views in frames}) != 1:
        raise ValueError(f"frame offsets {offsets} do not hold the same number of views at every offset")
    clip = np.stack([compose_canvas(views, layout) for views in frames])
    return clip, steps, len(frames[0])
