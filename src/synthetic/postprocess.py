"""Turn plate tiles into labeled camera images.

Output under the run directory:
    images/CAMERA/FRAME.png     labels/CAMERA/FRAME.txt     YOLO boxes around whole plates
    dataset.yaml train.txt val.txt                          frames of a stereo pair stay together
    crops/ICON/*.png                                        plate boxes for the icon classifier
    annotations.jsonl                                       poses, corners and everything random
    preview.jpg                                             first frames with labels drawn in
"""

import json
import os
from multiprocessing import Pool

import cv2
import mrcal
import numpy as np
from tqdm import tqdm

from synthetic import camera
from synthetic.background import draw_panorama, draw_picture, list_backgrounds, load_background
from synthetic.bake_poses import (
    MIN_VISIBLE,
    MM,
    R_LEVEL_CAMERA_WORLD,
    clip_box,
    extrinsics_matrix,
    load_models,
    plate_box,
    transform,
)
from synthetic.common import Manifest, get_config
from synthetic.plate import geometry

# class order of the detector in hive
CLASSES = ["Blank Plate", "Blue Plate", "Red Plate"]
CLASS_ID = {None: 0, "blue": 1, "red": 2}
KEY_TINT = (1.1, 1.0, 0.85)
PREVIEW_FRAMES = 12
SUBPIXELS = 4  # per axis


def warp_tile(tile, view, model, shift_m=None):
    """resample a tile into the camera image, averaging over each pixel's area.

    shift_m: how far the plate moves during the exposure, in camera coordinates.
    Returns the patch and the integer position of its first pixel, or None if out of view."""
    R, f = np.array(view["R_tile_cam"]), view["focal_px"]
    w, h = view["width_px"], view["height_px"]
    center = np.array([(w - 1) / 2, (h - 1) / 2])  # integer pixel centers

    t = np.array(view["T_cam_obj"])[:3, 3]
    blur = np.zeros(2)
    if shift_m is not None:
        ends = np.stack([t - shift_m / 2, t + shift_m / 2]) @ R.T
        blur = np.diff(ends[:, :2] / ends[:, 2:], axis=0)[0] * f

    # patch that covers the outline of the tile
    s = np.linspace(-1, 1, 9)
    edge = np.concatenate([[(a, b), (b, a)] for a in s for b in (-1, 1)])
    edge = edge * (center + np.abs(blur) / 2) / f
    rays = np.column_stack([edge, np.ones(len(edge))]) @ R
    q = mrcal.project(rays, *model.intrinsics())
    if not np.isfinite(q).all():
        return None
    size = np.array(model.imagersize())
    lo = np.clip(np.floor(q.min(0)) - 1, 0, size).astype(int)
    hi = np.clip(np.ceil(q.max(0)) + 2, 0, size).astype(int)
    if (hi - lo < 1).any():
        return None

    # where each pixel looks, one extra all around; sub-pixels are interpolated between them
    x, y = np.meshgrid(np.arange(lo[0] - 1, hi[0] + 1), np.arange(lo[1] - 1, hi[1] + 1))
    rays = mrcal.unproject(np.stack([x, y], -1).astype(float), *model.intrinsics()) @ R.T
    look = (rays[..., :2] / rays[..., 2:] * f + center).astype("f4")

    sub = (np.arange(SUBPIXELS) + 0.5) / SUBPIXELS - 0.5
    pw, ph = hi - lo
    gx, gy = np.meshgrid(
        (np.arange(pw)[:, None] + sub + 1).ravel(), (np.arange(ph)[:, None] + sub + 1).ravel()
    )
    look = cv2.remap(look, gx.astype("f4"), gy.astype("f4"), cv2.INTER_LINEAR)

    steps = int(np.clip(np.ceil(np.linalg.norm(blur) / 2), 1, 48))
    patch = 0
    for k in range(steps):
        at = look - (blur * ((k + 0.5) / steps - 0.5)).astype("f4")
        # tiles are premultiplied by alpha, so black outside is right
        patch = patch + cv2.remap(tile, at, None, cv2.INTER_LINEAR, borderValue=0)
    patch = cv2.resize(patch / steps, (int(pw), int(ph)), interpolation=cv2.INTER_AREA)
    return patch, lo


def colorize(patch, plate, frame):
    """combine the three kinds of light into raw RGB, see render_plates.py"""
    led = np.array(camera.HUE.get(plate["team"], (0, 0, 0))) * frame["led_gain"]
    room = np.ones(3) * frame["ambient"]
    key = np.array(KEY_TINT) * frame["ambient"]
    return patch[..., :3] @ np.stack([led, room, key]).astype("f4")


class Worker:
    def __init__(self, config: Manifest):
        self.config = config
        self.models = load_models(config)
        self.run = config.run_path()
        self.backgrounds = list_backgrounds(config.background)
        self.rays = {}
        for name, model in self.models.items():
            w, h = model.imagersize()
            # splined models are slow to unproject and a backdrop does not need every pixel
            q = np.stack(np.meshgrid(np.arange(0, w + 8, 8), np.arange(0, h + 8, 8)), -1)
            rays = mrcal.unproject(q.astype(float), *model.intrinsics()).astype("f4")
            x, y = np.meshgrid(np.arange(w, dtype="f4") / 8, np.arange(h, dtype="f4") / 8)
            rays = cv2.remap(rays, x, y, cv2.INTER_LINEAR)
            R_cam_ref = extrinsics_matrix(model)[:3, :3]
            # good enough for a backdrop: the reference camera is taken as level
            self.rays[name] = (rays @ R_cam_ref @ R_LEVEL_CAMERA_WORLD).astype("f4")

    def frame(self, frame) -> list[dict]:
        rng = np.random.default_rng(frame["seed"])
        backdrop, panorama, source = load_background(self.backgrounds, rng)
        turn, look = rng.random(), rng.integers(2**31)

        records = []
        for name, model in self.models.items():
            if panorama:
                image = draw_panorama(backdrop, self.rays[name], turn)
            else:
                view_rng = np.random.default_rng(look)  # same crop for every camera
                flip = bool(view_rng.integers(2))
                image = draw_picture(backdrop, model.imagersize(), view_rng, flip)
            image = image * frame["ambient"]
            records.append(self.camera_image(frame, name, model, image, source, rng))
        return records

    def camera_image(self, frame, name, model, image, source, rng) -> dict:
        stem = f"{frame['frame']:06d}"
        s = self.config.sensor

        # far to near
        order = sorted(
            range(len(frame["plates"])), key=lambda k: -frame["plates"][k]["T_ref_obj"][2][3]
        )
        plates = []
        for k in order:
            plate = frame["plates"][k]
            view = plate["cameras"].get(name)
            if view is None:
                continue
            tile = np.load(self.run / "tiles" / f"{stem}_{k}_{name}.npy").astype("f4")
            R_cam_ref = extrinsics_matrix(model)[:3, :3]
            shift = R_cam_ref @ plate["velocity_ref_mps"] * frame["exposure_ms"] / 1000
            warped = warp_tile(tile, view, model, shift)
            if warped is not None:
                patch, (x, y) = warped
                h, w = patch.shape[:2]
                region = image[y : y + h, x : x + w]
                region *= 1 - np.clip(patch[..., 3:], 0, 1)
                region += colorize(patch, plate, frame)

            T_cam_obj = np.array(view["T_cam_obj"])
            box, visible = clip_box(plate_box(T_cam_obj, model), model)
            corners = mrcal.project(
                transform(T_cam_obj, geometry.border_corners() * MM), *model.intrinsics()
            )
            plates.append(
                dict(
                    icon=plate["icon"] if plate["team"] else None,
                    team=plate["team"],
                    labeled=bool(visible >= MIN_VISIBLE),
                    visible=float(visible),
                    box_px=box.tolist(),
                    border_corners_px=corners.tolist(),
                    distance_m=float(np.linalg.norm(T_cam_obj[:3, 3])),
                    T_cam_obj=view["T_cam_obj"],
                )
            )

        image = camera.lens(image, frame["focus_sigma_px"], frame["bloom"])
        image = camera.expose(
            image, frame["exposure_ev"], s.read_noise, s.full_well_e, s.bayer, rng
        )

        path = self.run / "images" / name / f"{stem}.png"
        cv2.imwrite(str(path), image)
        self.write_labels(name, stem, model, plates)
        self.write_crops(name, stem, image, plates)

        keys = "exposure_ev ambient led_gain exposure_ms focus_sigma_px bloom".split()
        return dict(
            image=str(path.relative_to(self.run)),
            frame=frame["frame"],
            camera=name,
            background=source,
            **{k: frame[k] for k in keys},
            plates=plates,
        )

    def write_labels(self, name, stem, model, plates):
        w, h = model.imagersize()
        lines = []
        for p in plates:
            if p["labeled"]:
                x0, y0, x1, y1 = p["box_px"]
                # yolo measures from the image's edge, half a pixel before the first center
                box = (x0 + x1 + 1) / 2 / w, (y0 + y1 + 1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h
                lines.append(f"{CLASS_ID[p['team']]} " + " ".join(f"{v:.6f}" for v in box))
        (self.run / "labels" / name / f"{stem}.txt").write_text("\n".join(lines))

    def write_crops(self, name, stem, image, plates):
        for k, p in enumerate(plates):
            if p["icon"] is None or p["visible"] < 0.99:
                continue
            x0, y0, x1, y1 = np.round(np.array(p["box_px"]) + 0.5).astype(int)
            crop = image[max(y0, 0) : y1, max(x0, 0) : x1]
            if min(crop.shape[:2]) >= 4:
                folder = self.run / "crops" / p["icon"]
                cv2.imwrite(str(folder / f"{stem}_{name}_{k}.png"), crop)


def draw_labels(image, plates):
    for p in plates:
        x0, y0, x1, y1 = np.round(p["box_px"]).astype(int).tolist()
        cv2.rectangle(image, (x0, y0), (x1, y1), (0, 255, 0) if p["labeled"] else (0, 160, 255), 1)
        for x, y in p["border_corners_px"]:
            at = (round(x * 16), round(y * 16))
            cv2.circle(image, at, 2 * 16, (255, 255, 255), 1, cv2.LINE_AA, shift=4)
        text = f"{p['icon'] or 'off'} {p['distance_m']:.1f}m"
        cv2.putText(image, text, (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return image


def write_preview(config, records):
    """each frame next to an enlarged view of its nearest plate"""
    rows = []
    for r in records[:PREVIEW_FRAMES]:
        image = cv2.imread(str(config.run_file(r["image"])))
        frame = cv2.resize(draw_labels(image.copy(), r["plates"]), None, fx=0.4, fy=0.4)
        side = frame.shape[0]
        close = np.zeros((side, side, 3), "u1")
        if r["plates"]:
            box = np.array(min(r["plates"], key=lambda p: p["distance_m"])["box_px"])
            half = int((box[2:] - box[:2]).max() * 0.7) + 4
            x, y = ((box[:2] + box[2:]) / 2).astype(int)
            padded = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
            close = padded[y : y + 2 * half, x : x + 2 * half]
            close = cv2.resize(close, (side, side), interpolation=cv2.INTER_NEAREST)
        rows.append(np.hstack([frame, close]))
    if len(rows) % 2:
        rows.append(np.zeros_like(rows[0]))
    sheet = [np.hstack(rows[i : i + 2]) for i in range(0, len(rows), 2)]
    cv2.imwrite(str(config.run_file("preview.jpg")), np.vstack(sheet))


_worker = None


def _start(config):
    global _worker
    cv2.setNumThreads(1)
    _worker = Worker(config)


def _run(frame):
    return _worker.frame(frame)


def main():
    config = get_config()
    run = config.run_path()
    frames = json.loads(config.run_file("bakery.json").read_bytes())["frames"]
    list_backgrounds(config.background)  # complain early

    icons = {p["icon"] for f in frames for p in f["plates"]}
    folders = [run / kind / name for kind in ("images", "labels") for name in config.cameras.root]
    for folder in folders + [run / "crops" / icon for icon in icons]:
        folder.mkdir(parents=True, exist_ok=True)
    # leftovers of an earlier, larger run would mix with this one
    for kind in ("images", "labels", "crops"):
        for old in (run / kind).glob("*/*"):
            old.unlink()

    with Pool(min(os.cpu_count(), 8), _start, (config,)) as pool:
        done = pool.imap(_run, frames)
        records = [r for rs in tqdm(done, total=len(frames), unit="frames") for r in rs]

    with config.run_file("annotations.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    order = np.random.default_rng(config.seed).permutation(len(frames))
    val = set(order[: round(len(frames) * config.val_fraction)].tolist())
    for split, wanted in (("train", False), ("val", True)):
        images = [f"./{r['image']}\n" for r in records if (r["frame"] in val) == wanted]
        config.run_file(f"{split}.txt").write_text("".join(images))
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    config.run_file("dataset.yaml").write_text(f"train: train.txt\nval: val.txt\nnames:\n{names}\n")

    write_preview(config, records)
    labeled = sum(p["labeled"] for r in records for p in r["plates"])
    print(f"wrote {len(records)} images with {labeled} labeled plates to {run}")


if __name__ == "__main__":
    main()
