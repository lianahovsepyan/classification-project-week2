
from pathlib import Path
from datetime import datetime
import json
import zipfile

ROOT = Path(__file__).resolve().parent

ARTIFACTS = ROOT / "artifacts"
RESULTS = ROOT / "results"
SNAPSHOTS = ROOT / "snapshots"

OUTPUT_FILE = ARTIFACTS / "evidence_bundle.zip"


def collect_evidence():
    """Collect important project evaluation evidence."""

    files = []

    # Batch inference results.
    files.append(
        RESULTS / "batch_predictions.csv"
    )

    # Prediction disagreement analysis.
    files.append(
        ARTIFACTS / "prediction_disagreements.csv"
    )

    # Robustness evaluation.
    files.append(
        ARTIFACTS / "robustness_report.csv"
    )

    # Calibration evaluation.
    files.extend([
        ARTIFACTS / "calibration_bins.csv",
        ARTIFACTS / "calibration_summary.csv",
    ])

    # Structured reports.
    files.extend([
        ARTIFACTS / "structured_report" / "evaluation_report.json",
        ARTIFACTS / "structured_report" / "evaluation_report.md",
    ])
    # Week 3 evaluation artifacts.
    week3_dir = ARTIFACTS / "week3_evaluation"

    if week3_dir.exists():
        files.extend(
            file for file in week3_dir.rglob("*")
            if file.is_file()
            and file.suffix.lower() in {
                ".csv", ".json", ".md"
            }
        )

    # Snapshot metadata.
    if SNAPSHOTS.exists():
        for snapshot_dir in SNAPSHOTS.iterdir():
            if snapshot_dir.is_dir():
                metadata_file = snapshot_dir / "metadata.json"

                if metadata_file.exists():
                    files.append(metadata_file)

    # Main run history.
    files.append(
        RESULTS / "run_history.csv"
    )

    # Run history and model comparison results.
    if RESULTS.exists():
        for run_dir in RESULTS.glob("run_*"):
            if run_dir.is_dir():
                files.extend(
                    file for file in run_dir.rglob("*")
                    if file.is_file()
                    and file.suffix.lower() in {
                        ".csv", ".json", ".md"
                    }
                )



    # Keep only existing files and remove duplicates.
    existing_files = list(dict.fromkeys(
        file for file in files if file.is_file()
    ))

    return existing_files


def create_evidence_bundle():
    """Create a ZIP archive containing project evidence."""

    ARTIFACTS.mkdir(
        parents=True,
        exist_ok=True
    )

    evidence_files = collect_evidence()

    if not evidence_files:
        raise FileNotFoundError(
            "No evidence files were found."
        )

    manifest = {
        "project": "Classification Project",
        "generated_at": datetime.now().isoformat(),
        "total_files": len(evidence_files),
        "included_files": [
            str(file.relative_to(ROOT))
            for file in evidence_files
        ],
    }

    with zipfile.ZipFile(
        OUTPUT_FILE,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for file in evidence_files:
            archive.write(
                file,
                arcname=file.relative_to(ROOT)
            )

        archive.writestr(
            "manifest.json",
            json.dumps(
                manifest,
                indent=4,
                ensure_ascii=False
            )
        )

    print("\nEvidence Bundle Created Successfully")
    print("=" * 50)
    print(f"Included files: {len(evidence_files)}")
    print(f"Output: {OUTPUT_FILE}")

    for file in evidence_files:
        print(f"- {file.relative_to(ROOT)}")

    return OUTPUT_FILE


if __name__ == "__main__":
    create_evidence_bundle()
