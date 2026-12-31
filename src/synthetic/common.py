import argparse
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, RootModel

from synthetic.plate.geometry import load_icon
from utilities.paths import SCRATCH_DIR, project_path

"""
Conventions:
* pixel coordinates follow mrcal: integer coordinates are pixel centers, so an image spans
  -0.5 to width-0.5. The only exception are YOLO labels, which are normalized to image edges.
* scene brightness: 1 is the arena floor under normal light. LEDs have a fixed brightness.
* poses are T_to_from, in meters. The object frame is described in plate/geometry.py.
"""


def _ordered(v: tuple[float, float]) -> tuple[float, float]:
    assert v[0] <= v[1], "range must be [low, high]"
    return v


# sampled uniformly; use the same value twice to pin it
Range = Annotated[tuple[float, float], AfterValidator(_ordered)]
Team = Literal["red", "blue"]


def _known_icon(name: str) -> str:
    load_icon(name)
    return name


Icon = Annotated[str, AfterValidator(_known_icon)]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Cameras(RootModel[dict[str, Path]]):
    pass


class RenderConfig(Config):
    supersample: int = Field(3, ge=1, le=8)  # tile pixels per camera pixel, per axis
    samples: int = Field(16, ge=1)  # per tile pixel; LED brightness is then good to about 1%
    device: Literal["CPU", "CUDA", "OPTIX"] = "CPU"


class EulerRotation(Config):
    type: Literal["euler"]
    yaw_deg: float
    pitch_deg: float
    roll_deg: float


class InlinePose(Config):
    """pose in the calibration reference frame; no rotation is an upright plate facing the camera"""

    translation_m: tuple[float, float, float]
    rotation: EulerRotation
    icon: Icon = "3"
    team: Team | None = "red"  # null: LEDs off


class InlinePoses(Config):
    """one plate per frame, given explicitly"""

    type: Literal["inline"]
    items: list[InlinePose] = Field(min_length=1)


class RandomPoses(Config):
    """plates on level robots, spread evenly over the first camera's image"""

    type: Literal["random"]
    frames: int = Field(gt=0)
    plates_per_frame: tuple[int, int] = (1, 2)
    icons: list[Icon] = Field(min_length=1)
    unlit_fraction: float = Field(0.05, ge=0, le=1)
    distance_m: Range = (1.0, 7.0)
    yaw_deg: Range = (-70, 70)
    camera_pitch_deg: Range = (-15, 15)
    camera_roll_deg: Range = (-3, 3)
    plate_wobble_deg: float = Field(2.0, ge=0)  # sigma about each axis
    # Keep plates away from where the lens model stretches shapes more than this. Splined models are
    # erratic where the calibration had no data, usually along the edges of the image.
    max_lens_stretch: float = Field(1.4, gt=1)


class Background(Config):
    """pictures are drawn at random; without any, clutter is generated

    .hdr/.exr files are treated as 360 degree panoramas, everything else as camera pictures.
    Never use pictures that contain armor plates: they would not be labeled."""

    paths: list[Path] = []  # files or directories


class Sensor(Config):
    """exposure 0 matches our camera settings in the legacy plate photos"""

    exposure_ev: Range = (-1, 2)
    ambient: Range = (0.3, 1.5)  # room light
    led_gain: Range = (0.6, 1.6)  # LED centers are overexposed in all footage, so not known well
    exposure_ms: Range = (0.5, 5)
    speed_mps: Range = (0, 3)  # with exposure_ms, sets the motion blur
    focus_sigma_px: Range = (0.4, 1.2)
    bloom: Range = (0.3, 1)
    read_noise: float = Field(0.0012, ge=0)  # share of full scale
    full_well_e: float = Field(10000, gt=0)
    bayer: bool = True


class Manifest(Config):
    name: str
    seed: int = 0
    cameras: Cameras
    render: RenderConfig = RenderConfig()
    poses: InlinePoses | RandomPoses = Field(discriminator="type")
    background: Background = Background()
    sensor: Sensor = Sensor()
    val_fraction: float = Field(0.1, ge=0, le=1)

    def run_path(self) -> Path:
        return project_path(SCRATCH_DIR / "synthetic" / self.name)

    def ensure_run_exists(self):
        self.run_path().mkdir(parents=True, exist_ok=True)

    def run_file(self, path: str | Path) -> Path:
        return self.run_path() / path


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    assert args.config.is_file(), "config file must exist"
    return Manifest.model_validate(json.loads(args.config.read_bytes()))
