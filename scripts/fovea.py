"""Fixed "fovea" window of the front (head) camera: a fourth policy image (team 07, experiment E).

The window is a square region of the 640x480 front image around the place where the task's
graspable objects lie, enlarged to SIZE x SIZE. The cameras are unchanged: the fovea is computed
from the front image the policy already receives. The SAME function is used by the dataset export
(training images) and by the evaluator (policy input), so both see identical pixels for a given
front frame.

Windows file (JSON): {"size": 480, "image": [640, 480],
                      "windows": {"T1": [cx, cy, side], ..., "all": [cx, cy, side]}}
with the window centre (pixels, x to the right, y down) and its side length in the front image.
A task without its own entry uses "all". The file travels with the model: the training script
copies it into every checkpoint's pretrained_model folder (fovea_windows.json), and the
evaluator switches the fovea input on when it finds the file there.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

KEY = "fovea"                     # dataset / observation key: observation.images.fovea
FILE = "fovea_windows.json"       # name of the windows file inside a pretrained_model folder
SIZE = 480                        # side of the stored / fed fovea image (pixels)


def load(path):
    """Read a windows file (a path to the JSON, or a folder that holds FILE). Returns the dict."""
    path = Path(path)
    if path.is_dir():
        path = path / FILE
    cfg = json.loads(path.read_text())
    assert cfg.get("size", SIZE) == SIZE, f"{path}: size {cfg.get('size')} != {SIZE}"
    assert all(len(w) == 3 for w in cfg["windows"].values()), f"{path}: every window is [cx, cy, side]"
    return cfg


def window_for(cfg, task):
    """[cx, cy, side] of `task` ("T1".."T10"), or the common window "all"."""
    w = cfg["windows"]
    if task in w:
        return w[task]
    if "all" in w:
        return w["all"]
    raise KeyError(f"no fovea window for {task} and no common window 'all'")


def box(window, width=640, height=480):
    """(x0, y0, x1, y1) of the window, shifted to lie inside the image (side clipped to the image)."""
    cx, cy, side = window
    side = int(min(round(side), width, height))
    x0 = int(round(cx - side / 2))
    y0 = int(round(cy - side / 2))
    x0 = min(max(x0, 0), width - side)
    y0 = min(max(y0, 0), height - side)
    return x0, y0, x0 + side, y0 + side


def fovea_image(front, window):
    """front: (H, W, 3) uint8 head-camera image -> (SIZE, SIZE, 3) uint8 fovea image (bicubic)."""
    front = np.asarray(front)
    assert front.ndim == 3 and front.shape[2] == 3 and front.dtype == np.uint8, (front.shape, front.dtype)
    x0, y0, x1, y1 = box(window, front.shape[1], front.shape[0])
    crop = np.ascontiguousarray(front[y0:y1, x0:x1])
    return np.asarray(Image.fromarray(crop).resize((SIZE, SIZE), Image.BICUBIC))
