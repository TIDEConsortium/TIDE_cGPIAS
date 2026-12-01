"""Run sensor waveform extraction, permutation inference, and results."""

from pathlib import Path
import argparse

from _pipeline import run_step


def main():
    parser = argparse.ArgumentParser(
        description="Run Steps 04–06 for full and matched cohorts"
    )
    parser.add_argument(
        "--prepared",
        required=True,
        type=Path,
        help="Output directory from 01_prepare_analysis.py",
    )
    parser.add_argument("--evokeds", required=True, type=Path)
    parser.add_argument("--fsl-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    for path in (
        args.prepared / "cohorts_bbn/full_fold_assignments.csv",
        args.prepared / "cohorts_bbn/matched_fold_assignments.csv",
        args.prepared / "metadata_excluded_subjects.csv",
    ):
        if not path.is_file():
            parser.error(f"Study input file does not exist: {path}")
    if not (args.fsl_root / "bin/randomise").is_file():
        parser.error("--fsl-root must contain bin/randomise.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    qc = args.prepared / "session_qc.csv"
    for carrier in ("bbn", "3kHz", "8kHz"):
        clinical = args.prepared / f"cohorts_{carrier}"
        waveforms = out / f"waveforms_{carrier}.npz"
        step04 = [
            "--carrier",
            carrier,
            "--clinical",
            clinical / "full_clinical.csv",
            "--qc",
            qc,
            "--evokeds",
            args.evokeds,
            "--output",
            waveforms,
        ]
        if carrier == "bbn":
            step04.extend(
                [
                    "--reference-exclusions",
                    args.prepared / "metadata_excluded_subjects.csv",
                ]
            )
        run_step("04_extract_sensor_waveforms.py", step04)
        for cohort in ("full", "matched"):
            run_step(
                "05_run_sensor_cluster_permutations.py",
                (
                    ["--peak-windows", out / "bbn_full_peak_windows.csv"]
                    if carrier == "bbn" and cohort == "full"
                    else []
                )
                + [
                    "--carrier",
                    carrier,
                    "--cohort",
                    cohort,
                    "--clinical",
                    clinical / f"{cohort}_clinical.csv",
                    "--waveforms",
                    waveforms,
                    "--qc",
                    qc,
                    "--output",
                    out / f"{carrier}_{cohort}_cluster",
                    "--fsl-root",
                    args.fsl_root,
                    "--execute",
                ],
            )
    run_step(
        "06_calculate_sensor_results.py",
        [
            "--prepared",
            args.prepared,
            "--waveforms",
            out / "waveforms_bbn.npz",
            "--full-cluster",
            out / "bbn_full_cluster",
            "--matched-cluster",
            out / "bbn_matched_cluster",
            "--output",
            out / "bbn_sensor_results",
        ],
    )


if __name__ == "__main__":
    main()
