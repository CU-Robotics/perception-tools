import argparse

import cv2
import mrcal
import numpy as np

from calibration_tools import mrcal_helpers
from calibration_tools.batch import Batch, add_batch_arguments, load_batch
from calibration_tools.detection import Detection
from utilities.cv import gallery
from utilities.paths import MODELS_DIR, project_path


DEFAULT_LENSMODEL = "LENSMODEL_OPENCV8"


def lensmodel(name: str) -> str:
    try:
        has_core = mrcal.lensmodel_metadata_and_config(name)["has_core"]
    except Exception:
        has_core = False

    # the solve is seeded with a focal length and image center
    if not has_core:
        raise argparse.ArgumentTypeError(f"unsupported mrcal lens model: {name}")
    return name


def show_detections(batch: Batch):
    def debug_image(det: Detection) -> np.ndarray:
        debug = batch.detector.draw_detection(det.image, det.observation)
        return cv2.resize(debug, None, fx=0.5, fy=0.5)

    for camera_name, camera_detections in batch.detections.items():
        gallery(camera_name, camera_detections, debug_image)


def main():
    parser = argparse.ArgumentParser(
        prog="calibrate",
        description="process hive calibration batch",
    )
    add_batch_arguments(parser)
    parser.add_argument(
        "-f",
        "--focal-estimate",
        required=True,
        type=float,
        help="focal length estimate",
    )
    parser.add_argument(
        "-l",
        "--lensmodel",
        default=DEFAULT_LENSMODEL,
        type=lensmodel,
        help="full name of an mrcal lens model (default: %(default)s)",
    )
    parser.add_argument(
        "-d",
        "--debug",
        action="store_true",
        help="enable debug features",
    )
    args = parser.parse_args()

    batch = load_batch(args)

    if args.debug:
        show_detections(batch)

    print(f"lens model: {args.lensmodel}")

    # calibrate
    (
        camera_names,
        used_frame_ids,
        observations,
        indices_frame_camera,
        imagersizes,
        imagepaths,
    ) = mrcal_helpers.assemble_mrcal_observations(batch.detections)

    opt_inputs, stats = mrcal_helpers.solve(
        camera_names,
        used_frame_ids,
        observations,
        indices_frame_camera,
        imagersizes,
        imagepaths,
        args.focal_estimate,
        batch.detector.board,
        args.lensmodel,
    )

    report = mrcal_helpers.make_report(opt_inputs, stats)
    print(report)

    models = mrcal_helpers.make_models(opt_inputs, stats)
    note = mrcal_helpers.make_note(report)

    output_dir = project_path(MODELS_DIR) / batch.name
    output_dir.mkdir(parents=True, exist_ok=True)

    for camera_name, model in zip(camera_names, models):
        output_path = output_dir / f"{camera_name}.cameramodel"
        model.write(str(output_path), note=note)
        print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
