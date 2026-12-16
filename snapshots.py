import json
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import joblib


PROJECT_ROOT = Path(__file__).resolve().parent
SNAPSHOTS_DIR = PROJECT_ROOT / "snapshots"


def validate_snapshot_name(name):
    """Validate a user-defined snapshot name."""

    if not isinstance(name, str):
        raise TypeError("Snapshot name must be a string.")

    name = name.strip()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError(
            "Snapshot name must contain 1-64 characters: "
            "letters, numbers, underscores, or hyphens."
        )

    return name


def save_snapshot(
    name,
    pipeline,
    threshold,
    metadata=None,
    snapshots_dir=SNAPSHOTS_DIR
):
    """
    Save a complete model snapshot.

    The snapshot includes:
    - Complete fitted pipeline
    - Trained classifier
    - Fitted preprocessing component
    - Selected decision threshold
    - Metadata
    """

    name = validate_snapshot_name(name)

    if not 0 <= float(threshold) <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    if not hasattr(pipeline, "named_steps"):
        raise TypeError("The provided model must be a fitted sklearn Pipeline.")

    if "classifier" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a 'classifier' step.")

    if "preprocessing" not in pipeline.named_steps:
        raise ValueError("Pipeline must contain a 'preprocessing' step.")

    snapshots_dir = Path(snapshots_dir)
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    snapshot_path = snapshots_dir / name

    if snapshot_path.exists():
        raise FileExistsError(
            f"Snapshot '{name}' already exists. "
            "Choose another name instead of overwriting it."
        )

    snapshot_metadata = {
        "snapshot_name": name,
        "created_at": datetime.now().astimezone().isoformat(),
        "selected_threshold": float(threshold),
        "model_type": type(
            pipeline.named_steps["classifier"]
        ).__name__,
        "pipeline_steps": list(pipeline.named_steps.keys()),
        "preprocessing_included": True,
        "files": [
            "pipeline.joblib",
            "model.joblib",
            "preprocessor.joblib",
            "metadata.json"
        ]
    }

    if metadata:
        snapshot_metadata["details"] = metadata

    temp_path = Path(
        tempfile.mkdtemp(
            prefix=f".{name}_",
            dir=snapshots_dir
        )
    )

    try:
        # Save the complete pipeline.
        joblib.dump(
            pipeline,
            temp_path / "pipeline.joblib"
        )

        # Save individual components for inspection and reuse.
        joblib.dump(
            pipeline.named_steps["classifier"],
            temp_path / "model.joblib"
        )

        joblib.dump(
            pipeline.named_steps["preprocessing"],
            temp_path / "preprocessor.joblib"
        )

        # Save metadata in JSON format.
        with open(
            temp_path / "metadata.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                snapshot_metadata,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        # Rename the completed temporary folder.
        # This prevents partially written snapshots.
        temp_path.rename(snapshot_path)

    except Exception:
        shutil.rmtree(temp_path, ignore_errors=True)
        raise

    return snapshot_path


def load_snapshot(
    name,
    snapshots_dir=SNAPSHOTS_DIR
):
    """Load a saved snapshot and its metadata."""

    name = validate_snapshot_name(name)

    snapshot_path = Path(snapshots_dir) / name

    if not snapshot_path.is_dir():
        raise FileNotFoundError(
            f"Snapshot '{name}' was not found."
        )

    required_files = [
        "pipeline.joblib",
        "model.joblib",
        "preprocessor.joblib",
        "metadata.json"
    ]

    for filename in required_files:
        if not (snapshot_path / filename).is_file():
            raise FileNotFoundError(
                f"Snapshot '{name}' is incomplete. "
                f"Missing file: {filename}"
            )

    with open(
        snapshot_path / "metadata.json",
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    pipeline = joblib.load(
        snapshot_path / "pipeline.joblib"
    )

    model = joblib.load(
        snapshot_path / "model.joblib"
    )

    preprocessor = joblib.load(
        snapshot_path / "preprocessor.joblib"
    )

    threshold = float(metadata["selected_threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError(
            f"Snapshot '{name}' contains an invalid threshold."
        )

    return {
        "name": name,
        "pipeline": pipeline,
        "model": model,
        "preprocessor": preprocessor,
        "threshold": threshold,
        "metadata": metadata
    }


def list_snapshots(
    snapshots_dir=SNAPSHOTS_DIR
):
    """Return information about all valid saved snapshots."""

    snapshots_dir = Path(snapshots_dir)

    if not snapshots_dir.exists():
        return []

    snapshots = []

    for snapshot_path in sorted(snapshots_dir.iterdir()):
        if not snapshot_path.is_dir():
            continue

        metadata_path = snapshot_path / "metadata.json"

        if not metadata_path.is_file():
            continue

        try:
            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as file:
                metadata = json.load(file)

            snapshots.append({
                "name": metadata.get(
                    "snapshot_name",
                    snapshot_path.name
                ),
                "created_at": metadata.get("created_at"),
                "model_type": metadata.get("model_type"),
                "threshold": metadata.get("selected_threshold"),
                "path": str(snapshot_path)
            })

        except (json.JSONDecodeError, OSError):
            continue

    return snapshots
