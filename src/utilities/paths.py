from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRATCH_DIR = Path(".scratch")

# calibration inputs and outputs, also used by scripts/pull_batch and scripts/push_models
CALIBRATION_DIR = SCRATCH_DIR / "calibration"
TARGETS_DIR = CALIBRATION_DIR / "targets"
BATCHES_DIR = CALIBRATION_DIR / "batches"
MODELS_DIR = CALIBRATION_DIR / "models"


def project_path(path: str | Path) -> Path:
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path
