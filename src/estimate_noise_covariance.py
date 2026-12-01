"""Estimate each participant's PO BBN baseline covariance for source inversion."""

from pathlib import Path
import argparse
import os
import tempfile

os.environ.setdefault(
    "NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "tide_share_numba")
)

import mne
import pandas as pd

SITE_FOLDERS = {
    "UIUC": "4_Illinois",
    "TCD": "2_dublin",
    "BCG": "3_ghent",
    "UZH": "7_zuerich",
    "UKT": "6_tuebingen",
    "UR": "5_regensburg",
}
EPOCH_FILE = "epochs-gpias-interp-avgref.fif"
EVOKED_FILE = "evoked-gpias-interp-avgref.fif"


def prepare_reference(evoked):
    evoked = evoked.copy()
    evoked.set_montage(
        mne.channels.make_standard_montage("easycap-M1"),
        match_case=False,
        on_missing="ignore",
        verbose=False,
    )
    if not any(
        projector["desc"] == "Average EEG reference"
        for projector in evoked.info["projs"]
    ):
        evoked.set_eeg_reference("average", projection=True, verbose=False)
    evoked.apply_proj(verbose=False)
    return evoked


def covariance(epoch_path, info):
    epochs = mne.read_epochs(epoch_path, preload=True, verbose=False)["PO_bbn"]
    epochs.set_montage(
        mne.channels.make_standard_montage("easycap-M1"),
        match_case=False,
        on_missing="ignore",
        verbose=False,
    )
    if not any(
        projector["desc"] == "Average EEG reference"
        for projector in epochs.info["projs"]
    ):
        epochs.set_eeg_reference("average", projection=True, verbose=False)
    epochs.apply_proj(verbose=False)
    assert len(epochs) >= 20
    estimate = mne.compute_covariance(
        epochs, tmax=0.0, method="shrunk", rank=None, verbose=False
    )
    return mne.cov.regularize(estimate, info, eeg=0.1, verbose=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root containing Evokeds/ and each site's epochs folder",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohort = (
        pd.read_csv(args.clinical).sort_values("participant_id").reset_index(drop=True)
    )
    assert cohort.participant_id.is_unique and len(cohort) > 0
    assert set(cohort.site_abbr) == set(SITE_FOLDERS)
    args.output.mkdir(parents=True, exist_ok=False)
    prepared_po = []
    for participant_id in cohort.participant_id:
        path = args.data_root / "Evokeds" / str(participant_id) / EVOKED_FILE
        evokeds = mne.read_evokeds(path, verbose="ERROR")
        po = next(evoked for evoked in evokeds if evoked.comment == "PO_bbn")
        prepared_po.append(prepare_reference(po))
    common_info = mne.grand_average(
        prepared_po, interpolate_bads=False, drop_bads=False
    ).info
    for row in cohort.itertuples():
        epoch_path = (
            args.data_root
            / SITE_FOLDERS[row.site_abbr]
            / "interpolated_epochs_avgref"
            / str(row.participant_id)
            / EPOCH_FILE
        )
        estimate = covariance(epoch_path, common_info)
        mne.write_cov(
            args.output / f"{row.participant_id}-cov.fif",
            estimate,
            overwrite=False,
            verbose=False,
        )
    print(f"Saved {len(cohort)} individual PO BBN covariances to {args.output}")


if __name__ == "__main__":
    main()
