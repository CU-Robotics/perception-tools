"""Backgrounds in raw RGB with a typical brightness of 1"""

from pathlib import Path

import cv2
import numpy as np

from synthetic.camera import picture_to_raw
from synthetic.common import Background
from utilities.paths import project_path

PANORAMAS = {".hdr", ".exr"}
PICTURES = {".png", ".jpg", ".jpeg", ".bmp"}


def list_backgrounds(config: Background) -> list[Path]:
    files = []
    for path in map(project_path, config.paths):
        found = [path] if path.is_file() else sorted(path.rglob("*"))
        found = [p for p in found if p.suffix.lower() in PANORAMAS | PICTURES]
        if not found:
            raise ValueError(f"no background images in {path}")
        files += found
    return files


def clutter(rng, height=1024) -> np.ndarray:
    """random boxes, stripes and lamps as a panorama. Only a stand-in for real pictures"""
    w, h = 2 * height, height
    v = np.linspace(0, 1, h)[:, None, None]
    top, bottom = rng.uniform(0.2, 2, 3), rng.uniform(0.3, 1.2, 3)
    image = np.broadcast_to(np.where(v < 0.5, top.mean(), bottom.mean()), (h, w, 3))
    image = image.astype("f4").copy()

    for _ in range(rng.integers(60, 400)):
        size = (rng.lognormal(3.3, 0.9, 2)).astype(int) + 2
        x, y = rng.integers(0, w), int(np.clip(rng.normal(0.5, 0.12), 0, 1) * h)
        color = rng.lognormal(-0.9, 0.9) * rng.uniform(0.6, 1.4, 3)
        if rng.random() < 0.06:
            color = rng.uniform(10, 80) * rng.uniform(0.7, 1, 3)  # lamp
            size = size // 4 + 1
        angle = float(rng.choice([0, 0, rng.uniform(-90, 90)]))
        box = cv2.boxPoints(((float(x), float(y)), tuple(map(float, size)), angle))
        cv2.fillPoly(image, [box.astype(int)], tuple(map(float, color)))

    grain = cv2.resize(rng.normal(1, 0.15, (h // 4, w // 4, 3)).astype("f4"), (w, h))
    return image * np.clip(grain, 0.3, 2)


def normalize(image: np.ndarray) -> np.ndarray:
    return image / max(float(np.median(image.mean(-1))), 0.01)


def load_background(files: list[Path], rng) -> tuple[np.ndarray, bool, str]:
    """image, whether it is a panorama, and its name"""
    if not files:
        return normalize(clutter(rng)), True, "clutter"
    path = files[rng.integers(len(files))]
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"cannot read {path}")
    if image.ndim == 2:
        image = np.repeat(image[..., None], 3, axis=-1)
    if path.suffix.lower() in PANORAMAS:
        raw = np.clip(image[..., 2::-1].astype("f4"), 0, 1e4)
        return normalize(raw), True, str(path)
    if image.dtype == np.uint16:
        image = (image >> 8).astype("u1")
    return normalize(picture_to_raw(image[..., :3])), False, str(path)


def draw_panorama(image, rays_world: np.ndarray, turn: float) -> np.ndarray:
    """rays: (h, w, 3) in a frame with Z up"""
    h, w = image.shape[:2]
    x, y, z = np.moveaxis(rays_world, -1, 0)
    u = ((np.arctan2(x, y) / (2 * np.pi) + turn) % 1) * w - 0.5
    v = np.arctan2(np.hypot(x, y), z) / np.pi * h - 0.5
    return cv2.remap(
        image, u.astype("f4"), v.astype("f4"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )


def draw_picture(image, size: tuple[int, int], rng, flip: bool) -> np.ndarray:
    """random crop that fills the frame"""
    w, h = size
    ih, iw = image.shape[:2]
    k = max(w / iw, h / ih) * rng.uniform(1, 1.3)
    cw, ch = w / k, h / k
    x0, y0 = rng.uniform(0, iw - cw), rng.uniform(0, ih - ch)
    M = np.array([[1 / k, 0, x0 + 0.5 / k - 0.5], [0, 1 / k, y0 + 0.5 / k - 0.5]])
    out = cv2.warpAffine(
        image, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
    )
    return out[:, ::-1].copy() if flip else out
