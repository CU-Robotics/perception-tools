import json
import unittest
from pathlib import Path

import mrcal
import numpy as np
from pydantic import ValidationError

from synthetic import camera
from synthetic.bake_poses import bake, clip_box, load_models, tile_camera
from synthetic.common import Manifest
from synthetic.plate import geometry
from synthetic.postprocess import warp_tile
from utilities.paths import project_path

CONFIGS = sorted(project_path(Path("configs/synthetic")).glob("*.json"))


def manifest(name="default", **changes):
    path = project_path(Path(f"configs/synthetic/{name}.json"))
    return Manifest.model_validate(json.loads(path.read_bytes()) | changes)


def blob(w, h, x, y, sigma):
    gx, gy = np.meshgrid(np.arange(w) - x, np.arange(h) - y)
    return np.exp(-(gx**2 + gy**2) / (2 * sigma**2)).astype("f4")


def centroid(image):
    gx, gy = np.meshgrid(np.arange(image.shape[1]), np.arange(image.shape[0]))
    return np.array([(image * gx).sum(), (image * gy).sum()]) / image.sum()


class Synthetic(unittest.TestCase):
    def test_example_configs_and_icons_load(self):
        self.assertTrue(CONFIGS)
        for path in CONFIGS:
            manifest(path.stem)
        for path in geometry.ICON_DIR.glob("*.txt"):
            geometry.load_icon(path.stem)

    def test_bad_config_is_rejected(self):
        with self.assertRaises(ValidationError):
            manifest(poses={"type": "random", "frames": 1, "icons": ["nope"]})
        with self.assertRaises(ValidationError):
            manifest(sensor={"exposure_ev": [2, 1]})
        with self.assertRaises(ValidationError):
            manifest(typo=1)

    def test_bake_is_repeatable_and_plates_are_in_view(self):
        config = manifest()
        first, second = json.dumps(bake(config)), json.dumps(bake(config))
        self.assertEqual(first, second)
        frames = json.loads(first)["frames"]
        self.assertEqual(len(frames), 12)
        for plate in (p for f in frames for p in f["plates"]):
            self.assertIn("left", plate["cameras"])
            distance = np.linalg.norm(np.array(plate["cameras"]["left"]["T_cam_obj"])[:3, 3])
            self.assertTrue(1 <= distance <= 7)

    def test_warp_keeps_integer_pixel_centers(self):
        """what sits on the tile's optical axis must land where mrcal projects it"""
        model = next(iter(load_models(manifest()).values()))
        T = np.eye(4)
        T[:3, :3] = np.diag([1, -1, -1])
        for t in ([0, 0, 1.5], [0.4, -0.2, 1.5], [-0.5, 0.3, 2]):
            T[:3, 3] = t
            view = dict(T_cam_obj=T.tolist(), **tile_camera(T, model, 3))
            w, h = view["width_px"], view["height_px"]
            tile = np.dstack([blob(w, h, (w - 1) / 2, (h - 1) / 2, 6)] * 4)
            patch, origin = warp_tile(tile, view, model)
            found = centroid(patch[..., 0]) + origin
            expected = mrcal.project(np.array(t, float), *model.intrinsics())
            np.testing.assert_allclose(found, expected, atol=0.02)

    def test_camera_does_not_shift_the_image(self):
        spot = blob(200, 160, 90.3, 70.6, 4)[..., None] * np.ones(3, "f4") * 20
        for bayer in (False, True):
            image = camera.lens(spot, 0.8, 0)
            rng = np.random.default_rng(0)
            out = camera.expose(image, 0, 0, 1e9, bayer, rng)
            linear = camera.srgb_decode(out / 255).mean(-1)
            np.testing.assert_allclose(centroid(linear), (90.3, 70.6), atol=0.05)

    def test_clip_box(self):
        model = next(iter(load_models(manifest()).values()))
        w, _ = model.imagersize()
        box, visible = clip_box(np.array([w - 10.5, 10, w + 9.5, 20]), model)
        self.assertAlmostEqual(visible, 0.5)
        self.assertEqual(box[2], w - 0.5)


if __name__ == "__main__":
    unittest.main()
