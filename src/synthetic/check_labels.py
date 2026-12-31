"""Measure how far rendered LEDs are from where the labels say they are.

$ python3 -m synthetic.check_labels --config CONFIG

Uses the tiles of a finished run and the same lens warp as the dataset, without blur, noise or
clipping. Only LEDs that are at least MIN_PITCH_PX apart can be told from their neighbours.
"""

import json

import mrcal
import numpy as np

from synthetic.bake_poses import MM, load_models, transform
from synthetic.common import get_config
from synthetic.plate import geometry
from synthetic.postprocess import warp_tile

MIN_PITCH_PX = 4


def led_offsets(patch, origin, q, pitch):
    """measured minus labeled position of each LED: brightness centroid around the label"""
    r = pitch * 0.45
    offsets = []
    for x, y in q - origin:
        x0, x1 = int(np.floor(x - r)), int(np.ceil(x + r)) + 1
        y0, y1 = int(np.floor(y - r)), int(np.ceil(y + r)) + 1
        if x0 < 0 or y0 < 0 or x1 > patch.shape[1] or y1 > patch.shape[0]:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1) - x, np.arange(y0, y1) - y)
        window = patch[y0:y1, x0:x1]
        weight = np.clip(window - 0.25 * window.max(), 0, None) * (np.hypot(gx, gy) <= r)
        offsets.append([(weight * gx).sum(), (weight * gy).sum()] / weight.sum())
    return np.array(offsets)


def main():
    config = get_config()
    models = load_models(config)
    frames = json.loads(config.run_file("bakery.json").read_bytes())["frames"]
    found = {name: [] for name in models}

    for frame in frames:
        for k, plate in enumerate(frame["plates"]):
            if plate["team"] is None:
                continue
            leds = np.array(geometry.icon_leds(plate["icon"]) + geometry.border_leds())
            leds = np.column_stack([leds, np.zeros(len(leds))]) * MM
            for name, view in plate["cameras"].items():
                model = models[name]
                q = mrcal.project(transform(np.array(view["T_cam_obj"]), leds), *model.intrinsics())
                gaps = np.linalg.norm(q[:, None] - q[None], axis=-1)
                pitch = np.min(gaps + 1e9 * np.eye(len(q)))
                if pitch < MIN_PITCH_PX:
                    continue
                tile = np.load(
                    config.run_file(f"tiles/{frame['frame']:06d}_{k}_{name}.npy")
                ).astype("f4")
                warped = warp_tile(tile, view, model)
                if warped is None:
                    continue
                offsets = led_offsets(warped[0][..., 0], warped[1], q, pitch)
                if len(offsets):
                    found[name].append(np.median(offsets, axis=0))

    for name, offsets in found.items():
        if not offsets:
            print(f"{name}: no plate close enough to measure")
            continue
        offsets = np.array(offsets)
        mean, worst = offsets.mean(0), np.linalg.norm(offsets, axis=1).max()
        print(
            f"{name}: {len(offsets)} plates, mean offset ({mean[0]:+.3f}, {mean[1]:+.3f}) px, "
            f"worst plate {worst:.3f} px"
        )


if __name__ == "__main__":
    main()
