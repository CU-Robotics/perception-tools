"""Setup shared by every command that works on a calibration batch."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import TypeAdapter

from calibration_tools.detection import (
    BoardDetector,
    DatasetDetections,
    DetectorConfig,
    make_detector,
    process_dataset_detections,
)
from utilities.paths import BATCHES_DIR, TARGETS_DIR, project_path


@dataclass
class Batch:
    name: str
    detector: BoardDetector
    detections: DatasetDetections


def add_batch_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "-t",
        "--target",
        required=True,
        help=f"name of the target's YAML file under {TARGETS_DIR}",
    )
    parser.add_argument(
        "-b",
        "--batch",
        help=f"name of the batch under {BATCHES_DIR} (default: the latest)",
    )


def find_batch(name: str | None) -> Path:
    root = project_path(BATCHES_DIR)

    if name is not None:
        path = root / name
        if not path.is_dir():
            raise SystemExit(f"batch not found: {path}")
        return path

    batches = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    if not batches:
        raise SystemExit(f"no calibration batches in {root}, see scripts/pull_batch")
    return max(batches, key=lambda path: path.stat().st_mtime)


def load_batch(args: argparse.Namespace) -> Batch:
    """detect the target in every image of the batch, or load the cached detections"""
    target = project_path(TARGETS_DIR) / args.target
    if not target.is_file():
        raise SystemExit(f"calibration target not found: {target}")

    config = TypeAdapter(DetectorConfig).validate_python(
        yaml.safe_load(target.read_text())
    )
    detector = make_detector(config)
    path = find_batch(args.batch)

    return Batch(
        name=path.name,
        detector=detector,
        detections=process_dataset_detections(config, detector, path),
    )
