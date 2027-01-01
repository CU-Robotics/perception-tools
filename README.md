# perception-tools
Camera calibration and perception tools for CU Robotics' hive repository. Most tools must be run in one of two docker services:
* `calibration-tools`: calibration only, and much smaller
* `synth`: everything in `calibration-tools`, plus Blender and notebooks for synthetic data
```
$ docker compose up -d --build calibration-tools
$ docker compose --profile synth up -d --build synth
```
Each command builds only what its service needs. Add more of the compose YAMLs with `-f`, after `-f compose.yaml`:
* `compose.x11.yaml`: Let `calibration-tools` use X11 displays (for `imshow` and other GUIs). Open a PR if you use wayland.
* `compose.nvidia.yaml`: Give `synth` an NVIDIA GPU for hardware acceleration. NVIDIA Container Toolkit required.

## multi-camera calibration 
The collection process for calibration images is documented in hive under the `calibrate` Cargo feature. Inputs and outputs live under `.scratch/calibration/`:
* `targets/`: YAML files that describe your calibration targets
* `batches/`: image batches, copied from a robot by `scripts/pull_batch <robot-hostname>`
* `models/<batch>/`: the resulting camera models, copied to a robot by `scripts/push_models <robot-hostname>`

Run both scripts on your own machine, not in the container.
```
$ python3 -m calibration_tools.calibrate -h

usage: calibrate [-h] -t TARGET [-b BATCH] -f FOCAL_ESTIMATE [-l LENSMODEL] [-d]

process hive calibration batch

options:
  -h, --help            show this help message and exit
  -t, --target TARGET   name of the target's YAML file under
                        .scratch/calibration/targets
  -b, --batch BATCH     name of the batch under .scratch/calibration/batches (default:
                        the latest)
  -f, --focal-estimate FOCAL_ESTIMATE
                        focal length estimate
  -l, --lensmodel LENSMODEL
                        full name of an mrcal lens model (default: LENSMODEL_OPENCV8)
  -d, --debug           enable debug features
```
`TARGET` must name a YAML under `targets/` that completely specifies the geometry of your calibration target. Generally we should opt to use `strong_checkerboard`s. `FOCAL_ESTIMATE` specifies a preliminary estimate for the focal length in pixels and is required by the optimizer. You should use an existing calibration to seed this value.

`LENSMODEL` is the lens model to fit. For the splined model that hive's Basler calibrations use, pass `-l LENSMODEL_SPLINED_STEREOGRAPHIC_order=3_Nx=30_Ny=18_fov_x_deg=120`. Splined models need images that cover the whole view, including the edges.

All mrcal command-line tools are available within the container, including uncertainty and cross-validation utilities.

## synthetic dataset creation
Generates labeled images of the LED dot matrix armor plates, as seen by a calibrated camera rig. Blender renders each plate, mrcal applies the real lens model, and a sensor model adds motion blur, bloom, exposure, noise and demosaicing. Runs in the `synth` service.
```
$ ./scripts/synthesize_dataset [--config CONFIG] [--stage all|bake|render|postprocess] [--jobs N]
```
Examples are in `configs/synthetic/`: `default.json` (12 random frames for a quick look), `fixed_poses.json` (chosen poses) and `train.json` (2000 random frames). All options are documented in `src/synthetic/common.py`. To match your robot, copy its models to `assets/models/` and list them under `cameras`; several cameras give synchronized views of the same scene.

The result goes to `.scratch/synthetic/<name>/`; start with `preview.jpg`.
* `dataset.yaml`, `images/`, `labels/`: YOLO dataset with hive's classes (blank, blue, red). Boxes cover the whole plate without its brackets.
* `crops/<icon>/`: the same boxes cut out, for the icon classifier.
* `annotations.jsonl`: per image, each plate's `T_cam_obj` (meters), distance, icon, box, and the corners of the LED border as PnP keypoints (top left, top right, bottom right, bottom left; `border_corners()` in `src/synthetic/plate/geometry.py` has their 3D positions).

Pixel coordinates follow mrcal: **integer coordinates are pixel centers**. Only the YOLO files are relative to the image's edges, as that format requires.

Exposure, light levels, blur, noise and backgrounds are applied after rendering. To change how they look for existing poses, edit `sensor` or `background`; exposure and light levels are drawn while baking, so run `--stage bake` and then `--stage postprocess`. Changing anything about poses, cameras or `render` needs all stages.

**Speed:** set `"render": {"device": "OPTIX"}` to render on an NVIDIA GPU (needs `compose.nvidia.yaml`) and pass `--jobs 1`. On a laptop with an MX570 this took 17 s instead of 101 s for 60 stereo frames; postprocessing takes another 20 to 30 s.

**Image edges:** splined lens models are erratic where the calibration images had no checkerboard. Random plates avoid those areas (`max_lens_stretch`), so a calibration that covers the whole image also gives a dataset that does.

**Backgrounds:** set `background.paths` to pictures from your cameras without armor plates in them, or to `.hdr`/`.exr` panoramas. Without any, random shapes are drawn, which is fine for testing but not for training.

**Icons:** `src/synthetic/plate/icons/*.txt`, one character per LED. 1, 3, 4 and 7 were read from DJI's footage. `2_guess` and `5_guess` are placeholders. To add one, write the text file or start from a picture:
```
$ python3 -m synthetic.plate.make_icon picture.png NAME
```

**What is and is not known:** plate dimensions come from the manufacturer's drawing, and the LED layout and glow were fitted to DJI's footage. LED centers are overexposed in that footage, so their true brightness is an estimate (`sensor.led_gain` varies it). The unlit plate is a guess. Color and exposure were fitted to photos of the legacy plates.

**Checks:**
```
$ python3 -m unittest discover tests
$ python3 -m synthetic.check_labels --config CONFIG   # after a run: rendered LEDs vs. labels
```
