"""Render the plate tiles listed in bakery.json. Runs inside blender.

Everything in the scene is grey, so one render can carry three kinds of light in its three
channels: R is light from the LEDs, G from the room, B from a key light. Colors, exposure and the
balance between them are applied later and need no new render. Alpha is the plate's coverage.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# blender imports
import bpy  # type: ignore
import numpy as np
from mathutils import Matrix  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synthetic.plate.model import Plate, Room

"""
opencv/mrcal (right-handed system):
    X right
    Y down
    Z forward
blender (right-handed system):
    X right
    Y up
    Z backward
"""
CV_TO_BLENDER = Matrix.Diagonal((1, -1, -1, 1))


def make_camera():
    scene = bpy.context.scene
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    camera.data.clip_start = 0.01
    camera.data.sensor_fit = "HORIZONTAL"
    scene.collection.objects.link(camera)
    scene.camera = camera
    return camera


def configure(render):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = render["samples"]
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False  # would mix the three kinds of light
    scene.cycles.max_bounces = 4
    scene.cycles.transparent_max_bounces = 16
    scene.render.film_transparent = True
    scene.render.use_persistent_data = True
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "16"

    if render["device"] != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = render["device"]
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == render["device"]
        assert any(d.use for d in prefs.devices), f"no {render['device']} device"
        scene.cycles.device = "GPU"


def render_tile(camera, plate, view, path):
    scene = bpy.context.scene
    scene.render.resolution_x = view["width_px"]
    scene.render.resolution_y = view["height_px"]

    # f_mm / w_mm = f_px / w_px. Blender's optical axis is the middle of the image, which is
    # (width - 1) / 2 when integer coordinates are pixel centers.
    camera.data.lens = view["focal_px"] * camera.data.sensor_width / view["width_px"]

    T_tile_cam = Matrix(view["R_tile_cam"]).to_4x4()
    T_tile_obj = T_tile_cam @ Matrix(view["T_cam_obj"])
    camera.matrix_world = plate.frame.matrix_world @ T_tile_obj.inverted() @ CV_TO_BLENDER

    # python in blender has no EXR reader, hence the detour over a file
    exr = path.with_suffix(f".{os.getpid()}.exr")
    scene.render.filepath = str(exr)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(exr))
    w, h = image.size
    assert (w, h) == (view["width_px"], view["height_px"])
    pixels = np.empty(w * h * 4, "f4")
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    exr.unlink()
    np.save(path, pixels.reshape(h, w, 4)[::-1].astype("f2"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--shard", default="0/1", help="K/N: every Nth plate, from the Kth")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])

    bakery = json.loads((args.run / "bakery.json").read_bytes())
    tiles = args.run / "tiles"
    tiles.mkdir(exist_ok=True)

    jobs = [
        (plate["icon"], plate["team"] or "", frame["frame"], k, plate)
        for frame in bakery["frames"]
        for k, plate in enumerate(frame["plates"])
    ]
    # neighbours share an icon, which saves swapping glow textures
    jobs.sort(key=lambda job: job[:4])
    shard, shards = map(int, args.shard.split("/"))
    jobs = jobs[shard::shards]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    configure(bakery["render"])
    plate = Plate()
    room = Room()
    camera = make_camera()

    start = time.time()
    for n, (icon, team, frame, k, job) in enumerate(jobs):
        plate.show(icon, team or None)
        plate.frame.matrix_world = Matrix(job["R_world_obj"]).to_4x4()
        room.set(**job["light"], facing=plate.frame.matrix_world.to_3x3().col[2])
        for name, view in job["cameras"].items():
            render_tile(camera, plate, view, tiles / f"{frame:06d}_{k}_{name}.npy")
        if n % 50 == 49:
            rate = (n + 1) / (time.time() - start)
            print(f"shard {args.shard}: {n + 1}/{len(jobs)} plates, {rate:.1f}/s", flush=True)


if __name__ == "__main__":
    main()
