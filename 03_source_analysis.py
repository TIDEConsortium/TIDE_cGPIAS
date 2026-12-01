"""Run BBN covariance estimation, source reconstruction, and inference."""

from pathlib import Path
import argparse
import os

from _pipeline import run_step


def main():
    parser = argparse.ArgumentParser(
        description="Run Steps 07–11 for BBN full-cohort source analysis"
    )
    parser.add_argument(
        "--prepared",
        required=True,
        type=Path,
        help="Output directory from 01_prepare_analysis.py",
    )
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--evokeds", required=True, type=Path)
    parser.add_argument("--forward", required=True, type=Path)
    parser.add_argument("--anatomy", required=True, type=Path)
    parser.add_argument(
        "--sensor",
        required=True,
        type=Path,
        help="Output directory from 02_sensor_analysis.py",
    )
    parser.add_argument("--fsl-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not (args.fsl_root / "bin/randomise").is_file():
        parser.error("--fsl-root must contain bin/randomise.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    clinical = args.prepared / "cohorts_bbn/full_clinical.csv"
    covariance = out / "covariances"
    source = out / "source"
    glm = out / "source_Group_GLM_preparation"
    os.environ["GPIAS_SOURCE_INPUT_ROOT"] = str(out)
    os.environ["GPIAS_SOURCE_OUTPUT_ROOT"] = str(out / "source_FL")
    os.environ["GPIAS_SOURCE_GEOMETRY_REFERENCE_ROOT"] = str(args.anatomy.resolve())
    os.environ["GPIAS_BBN_FULL_CLINICAL"] = str(clinical.resolve())
    os.environ["GPIAS_BBN_FSL_BANK"] = str(
        (args.sensor / "bbn_full_cluster/permutation_bank.npz").resolve()
    )
    os.environ["GPIAS_FSL_ROOT"] = str(args.fsl_root.resolve())
    run_step(
        "07_source_noise_covariance.py",
        ["--clinical", clinical, "--data-root", args.data_root, "--output", covariance],
    )
    run_step(
        "08_reconstruct_source_signals.py",
        [
            "--clinical",
            clinical,
            "--evokeds",
            args.evokeds,
            "--covariances",
            covariance,
            "--forward",
            args.forward,
            "--output",
            source,
        ],
    )
    run_step(
        "09_calculate_source_inhibition.py",
        [
            "--clinical",
            clinical,
            "--source",
            source,
            "--anatomy",
            args.anatomy,
            "--output",
            glm,
        ],
    )
    run_step("10_run_bbn_source_permutations.py", [])
    run_step("11_calculate_source_results.py", [])


if __name__ == "__main__":
    main()
