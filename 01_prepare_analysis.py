"""Prepare clinical metadata, session quality, and analysis cohorts."""

from pathlib import Path
import argparse

from _pipeline import run_step


def main():
    parser = argparse.ArgumentParser(
        description="Run Steps 01–03 for all three sessions"
    )
    parser.add_argument("--master", required=True, type=Path)
    parser.add_argument("--evokeds", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    metadata = out / "metadata.csv"
    qc = out / "session_qc.csv"
    run_step(
        "01_prepare_clinical_data.py", ["--master", args.master, "--output", metadata]
    )
    run_step(
        "02_check_session_quality.py",
        ["--metadata", metadata, "--evokeds", args.evokeds, "--output", qc],
    )
    for carrier in ("bbn", "3kHz", "8kHz"):
        run_step(
            "03_prepare_cohorts.py",
            [
                "--carrier",
                carrier,
                "--metadata",
                metadata,
                "--qc",
                qc,
                "--output",
                out / f"cohorts_{carrier}",
            ],
        )


if __name__ == "__main__":
    main()
