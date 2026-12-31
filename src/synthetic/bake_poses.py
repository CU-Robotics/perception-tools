"""Decide everything random about a dataset and write it to bakery.json.

Each plate gets its own small render per camera: a pinhole "tile" aimed at the plate, sharp enough
for that camera at that spot. Rendering the whole field of view instead would spend nearly all
pixels on nothing and still leave distant plates too coarse.
"""

import json

import mrcal
import numpy as np
from scipy.spatial.transform import Rotation

from synthetic.common import InlinePoses, Manifest, RandomPoses, get_config
from synthetic.plate import geometry
from utilities.paths import project_path

MM = 1e-3
MAX_FACING_DEG = 80
MIN_VISIBLE = 0.5  # share of the plate's box inside the image
TILE_MARGIN = 1.05

# front-facing rotation for plate
R_FRONT = np.diag([1, -1, -1])

# level camera: world X right, Y forward, Z up
R_LEVEL_CAMERA_WORLD = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])


def make_T(R, t=(0, 0, 0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def transform(T, points) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def extrinsics_matrix(model: mrcal.cameramodel) -> np.ndarray:
    Rt = model.Rt_cam_ref()
    return make_T(Rt[:3], Rt[3])


def load_models(config: Manifest) -> dict[str, mrcal.cameramodel]:
    return {
        name: mrcal.cameramodel(str(project_path(path)))
        for name, path in config.cameras.root.items()
    }


def plate_box(T_cam_obj, model) -> np.ndarray | None:
    """(x0, y0, x1, y1) around the whole plate in pixels, not clipped to the image"""
    points = transform(T_cam_obj, geometry.frame_outline() * MM)
    if (points[:, 2] <= 0.05).any():
        return None
    q = mrcal.project(points, *model.intrinsics())
    if not np.isfinite(q).all():
        return None
    return np.concatenate([q.min(0), q.max(0)])


def clip_box(box, model) -> tuple[np.ndarray, float]:
    """box clipped to the image, and the share of it that remains"""
    w, h = model.imagersize()
    clipped = np.clip(box, -0.5, [w - 0.5, h - 0.5] * 2)
    area = lambda b: max(b[2] - b[0], 0) * max(b[3] - b[1], 0)
    return clipped, area(clipped) / area(box)


class StretchMap:
    """how much longer a small circle gets in one direction than in the other"""

    STEP = 16

    def __init__(self, model):
        w, h = model.imagersize()
        q = np.stack(np.meshgrid(np.arange(0, w, self.STEP), np.arange(0, h, self.STEP)), -1)
        z = mrcal.unproject(q.astype(float), *model.intrinsics(), normalize=True)
        x = np.cross([0, 1, 0], z)
        x /= np.linalg.norm(x, axis=-1, keepdims=True)
        y = np.cross(z, x)
        eps = 1e-3
        center, dx, dy = (
            mrcal.project(v, *model.intrinsics()) for v in (z, z + eps * x, z + eps * y)
        )
        J = np.nan_to_num(np.stack([dx - center, dy - center], -1) / eps)
        s = np.linalg.svd(J, compute_uv=False)
        self.map = s[..., 0] / np.maximum(s[..., 1], 1e-6)

    def worst(self, box) -> float:
        """over the part of the box inside the image, which must not be empty"""
        h, w = self.map.shape
        x0, y0 = np.clip(np.floor(box[:2] / self.STEP), 0, (w - 1, h - 1)).astype(int)
        x1, y1 = np.clip(np.ceil(box[2:] / self.STEP), 0, (w - 1, h - 1)).astype(int)
        return self.map[y0 : y1 + 1, x0 : x1 + 1].max()


def facing_deg(T_cam_obj) -> float:
    t = T_cam_obj[:3, 3]
    return np.degrees(np.arccos(-T_cam_obj[:3, 2] @ t / np.linalg.norm(t)))


def tile_camera(T_cam_obj, model, supersample) -> dict:
    """pinhole camera at the real camera's position that looks straight at the plate"""
    z = T_cam_obj[:3, 3] / np.linalg.norm(T_cam_obj[:3, 3])
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    R_cam_tile = np.stack([x, np.cross(z, x), z], axis=-1)

    # pixels per radian of the real camera at this spot
    eps = 1e-3
    rays = z + eps * np.stack([0 * z, R_cam_tile[:, 0], R_cam_tile[:, 1]])
    q = mrcal.project(rays, *model.intrinsics())
    focal = supersample * np.linalg.norm(q[1:] - q[0], axis=-1).max() / eps

    points = transform(T_cam_obj, geometry.hull_points() * MM) @ R_cam_tile
    if (points[:, 2] <= 0.05).any():
        raise ValueError("plate is too close to the camera")
    half = np.abs(points[:, :2] / points[:, 2:]).max(0) * focal * TILE_MARGIN
    width, height = (2 * np.ceil(half) + 4).astype(int)

    return dict(
        R_tile_cam=R_cam_tile.T.tolist(),
        focal_px=float(focal),
        width_px=int(width),
        height_px=int(height),
    )


def level_plate(t_world, yaw_deg, wobble) -> np.ndarray:
    """R_world_obj of a plate leaning back on a level robot; yaw 0 faces the camera"""
    lean = np.radians(geometry.LEAN_DEG)
    up = np.array([0, 0, 1])
    heading = -t_world * (1, 1, 0)
    heading /= np.linalg.norm(heading)
    heading = Rotation.from_euler("z", yaw_deg, degrees=True).apply(heading)
    R = np.stack(
        [
            np.cross(up, heading),
            np.cos(lean) * up - np.sin(lean) * heading,
            np.cos(lean) * heading + np.sin(lean) * up,
        ],
        axis=-1,
    )
    return Rotation.from_rotvec(wobble, degrees=True).as_matrix() @ R


def sample_light(rng) -> dict:
    """room light around one plate, see render_plates.py"""
    return dict(
        ceiling=float(rng.uniform(0.3, 1.5)),
        walls=float(rng.uniform(0.4, 1.6)),
        key_azimuth_deg=float(rng.uniform(-80, 80)),
        key_elevation_deg=float(rng.uniform(5, 70)),
        key_level=float(rng.uniform(0, 1.5) * (rng.random() < 0.6)),
    )


def inline_frames(poses: InlinePoses, rng):
    T_ref_world = make_T(R_LEVEL_CAMERA_WORLD)
    for pose in poses.items:
        e = pose.rotation
        R_delta = Rotation.from_euler(
            "YXZ", [e.yaw_deg, e.pitch_deg, e.roll_deg], degrees=True
        ).as_matrix()
        plate = dict(
            icon=pose.icon,
            team=pose.team,
            T_ref_obj=make_T(R_FRONT @ R_delta, pose.translation_m),
        )
        yield T_ref_world, [plate]


def random_frames(poses: RandomPoses, models, rng):
    model = next(iter(models.values()))
    T_first_ref = extrinsics_matrix(model)
    size = np.array(model.imagersize())
    stretch = {name: StretchMap(m) for name, m in models.items()}

    for _ in range(poses.frames):
        R_camera = Rotation.from_euler(
            "xz",
            [rng.uniform(*poses.camera_pitch_deg), rng.uniform(*poses.camera_roll_deg)],
            degrees=True,
        ).as_matrix()
        T_first_world = make_T(R_camera @ R_LEVEL_CAMERA_WORLD)
        T_ref_world = np.linalg.inv(T_first_ref) @ T_first_world

        plates, taken = [], []
        lo, hi = poses.plates_per_frame
        wanted = rng.integers(lo, hi + 1)
        for _ in range(200 * wanted):
            if len(plates) == wanted:
                break
            q = rng.uniform(-0.5, size - 0.5)
            ray = mrcal.unproject(q, *model.intrinsics(), normalize=True)
            if not np.isfinite(ray).all():
                continue
            t_world = T_first_world[:3, :3].T @ ray * rng.uniform(*poses.distance_m)
            R = level_plate(
                t_world,
                rng.uniform(*poses.yaw_deg),
                rng.normal(0, 1, 3) * poses.plate_wobble_deg,
            )
            T_ref_obj = T_ref_world @ make_T(R, t_world)

            # must be whole in the first camera and clear of the other plates in all of them
            boxes = {}
            for name, m in models.items():
                T_cam_obj = extrinsics_matrix(m) @ T_ref_obj
                if facing_deg(T_cam_obj) <= MAX_FACING_DEG:
                    boxes[name] = plate_box(T_cam_obj, m)
            first = boxes.get(next(iter(models)))
            if first is None or clip_box(first, model)[1] < 1:
                continue
            if any(
                box is not None
                and clip_box(box, models[n])[1] > 0
                and stretch[n].worst(box) > poses.max_lens_stretch
                for n, box in boxes.items()
            ):
                continue
            if any(
                b[n] is not None
                and a is not None
                and (a[:2] < b[n][2:] + 10).all()
                and (b[n][:2] < a[2:] + 10).all()
                for b in taken
                for n, a in boxes.items()
                if n in b
            ):
                continue

            taken.append(boxes)
            lit = rng.random() >= poses.unlit_fraction
            plates.append(
                dict(
                    icon=str(rng.choice(poses.icons)),
                    team=str(rng.choice(["red", "blue"])) if lit else None,
                    T_ref_obj=T_ref_obj,
                )
            )
        yield T_ref_world, plates


def bake(config: Manifest) -> dict:
    models = load_models(config)
    rng = np.random.default_rng(config.seed)
    s = config.sensor

    if isinstance(config.poses, InlinePoses):
        source = inline_frames(config.poses, rng)
    else:
        source = random_frames(config.poses, models, rng)

    frames = []
    for i, (T_ref_world, plates) in enumerate(source):
        for plate in plates:
            T_ref_obj = plate["T_ref_obj"]
            direction = rng.normal(size=3) * (1, 0.2, 1)  # mostly along the floor
            velocity = rng.uniform(*s.speed_mps) * direction / np.linalg.norm(direction)
            plate["velocity_ref_mps"] = (T_ref_world[:3, :3] @ velocity[[0, 2, 1]]).tolist()
            plate["light"] = sample_light(rng)
            plate["R_world_obj"] = (T_ref_world[:3, :3].T @ T_ref_obj[:3, :3]).tolist()
            plate["cameras"] = {}

            for name, model in models.items():
                T_cam_obj = extrinsics_matrix(model) @ T_ref_obj
                box = plate_box(T_cam_obj, model)
                if box is None or facing_deg(T_cam_obj) > MAX_FACING_DEG:
                    continue
                if clip_box(box, model)[1] <= 0:
                    continue
                plate["cameras"][name] = dict(
                    T_cam_obj=T_cam_obj.tolist(),
                    **tile_camera(T_cam_obj, model, config.render.supersample),
                )
            plate["T_ref_obj"] = T_ref_obj.tolist()

        frames.append(
            dict(
                frame=i,
                seed=int(rng.integers(2**31)),
                exposure_ev=float(rng.uniform(*s.exposure_ev)),
                ambient=float(rng.uniform(*s.ambient)),
                led_gain=float(rng.uniform(*s.led_gain)),
                exposure_ms=float(rng.uniform(*s.exposure_ms)),
                focus_sigma_px=float(rng.uniform(*s.focus_sigma_px)),
                bloom=float(rng.uniform(*s.bloom)),
                plates=plates,
            )
        )

    return dict(render=config.render.model_dump(), frames=frames)


def main():
    config = get_config()
    config.ensure_run_exists()
    bakery = bake(config)
    config.run_file("bakery.json").write_text(json.dumps(bakery))
    plates = sum(len(f["plates"]) for f in bakery["frames"])
    print(f"baked {len(bakery['frames'])} frames, {plates} plates")


if __name__ == "__main__":
    main()
