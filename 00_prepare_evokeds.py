"""Prepare EEG epochs and condition averages for the six TIDE study sites."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

_CACHE = Path(tempfile.gettempdir()) / "gpias_preparation"
os.environ.setdefault("NUMBA_CACHE_DIR", str(_CACHE / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE / "matplotlib"))
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import mne
import numpy as np

TARGET_CHANNELS = [
    "AF3", "AF4", "AF7", "AF8", "AFz", "C1", "C2", "C3",
    "C4", "C5", "C6", "CP1", "CP2", "CP3", "CP4", "CP5",
    "CP6", "CPz", "Cz", "F1", "F2", "F3", "F4", "F5",
    "F6", "F7", "F8", "FC1", "FC2", "FC3", "FC4", "FC5",
    "FC6", "FCz", "FT10", "FT7", "FT8", "FT9", "Fp1", "Fp2",
    "Fz", "O1", "O2", "Oz", "P1", "P2", "P3", "P4",
    "P5", "P6", "P7", "P8", "PO3", "PO4", "PO7", "PO8",
    "POz", "Pz", "T7", "T8", "TP10", "TP7", "TP8", "TP9",
]
KEEP_CONDITIONS = [
    "PO_bbn",
    "GP_bbn",
    "GO_bbn",
    "G_bbn",
    "PO_3kHz",
    "GP_3kHz",
    "GO_3kHz",
    "G_3kHz",
    "PO_8kHz",
    "GP_8kHz",
    "GO_8kHz",
    "G_8kHz",
    "PO70_pre",
    "PO75_pre",
    "PO80_pre",
    "PO85_pre",
    "PO90_pre",
    "PO70_post",
    "PO75_post",
    "PO80_post",
    "PO85_post",
    "PO90_post",
]
REQUIRED_CONDITIONS = [
    f"{kind}_{carrier}" for carrier in ("bbn", "3kHz", "8kHz") for kind in ("PO", "GP")
]
SITE_FOLDERS = [
    "2_dublin",
    "3_ghent",
    "4_Illinois",
    "5_regensburg",
    "6_tuebingen",
    "7_zuerich",
]


def check_separate(input_path, output_path):
    """Keep generated outputs outside the input directory."""
    source, destination = (input_path.resolve(), output_path.resolve())
    if source == destination or destination.is_relative_to(source):
        raise ValueError("Choose an output outside the input directory.")


def new_output(path, overwrite=False):
    if path.exists() and (not overwrite):
        raise FileExistsError(f"Output already exists: {path}; choose a new output.")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def discover(root, filename):
    """Find participant files under a site's epoch directory."""
    result = {}
    for path in sorted(root.glob(f"*/{filename}")):
        subject = path.parent.name
        if subject in result:
            raise ValueError(f"Multiple matching inputs for subject {subject}.")
        result[subject] = path
    if not result:
        raise FileNotFoundError(f"No {filename} files found under {root}.")
    return result


def eeg_names(epochs):
    return [
        epochs.ch_names[i]
        for i in mne.pick_types(epochs.info, eeg=True, meg=False, exclude=[])
    ]


def require_finite(epochs):
    if not np.isfinite(epochs.get_data(copy=False)).all():
        raise ValueError("Non-finite data; output was not saved.")


def target_only(epochs):
    if not set(TARGET_CHANNELS).issubset(eeg_names(epochs)):
        raise ValueError("The complete 64-channel EEG target layout is required.")
    epochs.pick(TARGET_CHANNELS, exclude=[])
    epochs.reorder_channels(TARGET_CHANNELS)
    return epochs


def interpolate_missing(
    epochs, existing_bads="already-repaired", montage_name="easycap-M1"
):
    """Prepare EEG channels on the target montage."""
    if existing_bads not in ("already-repaired", "preserve"):
        raise ValueError("Unknown existing-bads policy.")
    epochs = epochs.copy().load_data()
    epochs.pick("eeg", exclude=[])
    original_bads = list(epochs.info["bads"])
    before_names = list(epochs.ch_names)
    before_data = epochs.get_data(copy=True)
    before_events = epochs.events.copy()
    before_event_id = epochs.event_id.copy()
    before_selection = epochs.selection.copy()
    before_drop_log = epochs.drop_log
    before_baseline = epochs.baseline
    old_average_reference = any(
        (p["desc"] == "Average EEG reference" for p in epochs.info["projs"])
    )
    if old_average_reference:
        epochs.set_eeg_reference(ref_channels=[], projection=False, verbose="ERROR")
    missing = [ch for ch in TARGET_CHANNELS if ch not in before_names]
    donors = [ch for ch in before_names if ch not in original_bads]
    if missing:
        if len(donors) < 4:
            raise ValueError(
                "Fewer than four unflagged EEG donors; inspect the montage."
            )
        montage = mne.channels.make_standard_montage(montage_name)
        epochs.set_montage(montage, match_case=True, on_missing="raise")
        positions = [
            epochs.info["chs"][epochs.ch_names.index(c)]["loc"][:3] for c in donors
        ]
        if not np.isfinite(positions).all():
            raise ValueError("An interpolation donor has invalid coordinates.")
        info = mne.create_info(missing, epochs.info["sfreq"], ch_types="eeg")
        zeros = np.zeros((len(epochs), len(missing), len(epochs.times)))
        added = mne.EpochsArray(
            zeros,
            info,
            events=epochs.events.copy(),
            event_id=epochs.event_id.copy(),
            tmin=epochs.tmin,
            baseline=None,
            on_missing="ignore",
            verbose="ERROR",
        )
        added.set_montage(montage, on_missing="raise")
        epochs.add_channels([added], force_update_info=True)
        epochs.set_montage(montage, on_missing="raise")
        epochs.info["bads"] = original_bads + missing
        epochs.interpolate_bads(
            reset_bads=False,
            method={"eeg": "spline"},
            exclude=original_bads,
            verbose="ERROR",
        )
    np.testing.assert_array_equal(epochs.get_data(picks=before_names), before_data)
    np.testing.assert_array_equal(epochs.events, before_events)
    np.testing.assert_array_equal(epochs.selection, before_selection)
    assert epochs.event_id == before_event_id and epochs.drop_log == before_drop_log
    assert epochs.baseline == before_baseline
    epochs.info["bads"] = original_bads if existing_bads == "preserve" else []
    target_only(epochs)
    require_finite(epochs)
    record = {
        "previously_present_signals_unchanged": True,
        "original_bad_flags": original_bads,
        "existing_bads_policy": existing_bads,
        "previous_bad_channels_used_as_donors": False,
        "newly_interpolated_channels": missing,
        "donor_channels": donors if missing else [],
        "remaining_bad_flags": list(epochs.info["bads"]),
        "montage": montage_name if missing else "existing input geometry",
        "old_average_reference_projector_removed_without_changing_samples": old_average_reference,
    }
    return (epochs, record)


def process_subject(path, output, existing_bads):
    """Prepare one participant's epochs and evoked responses."""
    epochs = mne.read_epochs(path, preload=True, verbose="ERROR")
    original_channels = eeg_names(epochs)
    prepared, channels = interpolate_missing(epochs, existing_bads=existing_bads)
    if prepared.info["bads"]:
        raise ValueError("Unresolved bad flags remain before average referencing.")
    prepared.set_eeg_reference("average", projection=False, verbose="ERROR")
    require_finite(prepared)
    channel_mean = float(np.max(np.abs(prepared.get_data(copy=False).mean(axis=1))))
    if channel_mean > 1e-12:
        raise ValueError("The final channel mean is not zero after re-referencing.")
    counts = {
        condition: int((prepared.events[:, 2] == code).sum())
        for condition, code in prepared.event_id.items()
    }
    absent = [
        condition for condition in REQUIRED_CONDITIONS if counts.get(condition, 0) == 0
    ]
    if absent:
        raise ValueError(f"Missing or empty required conditions: {absent}")
    evokeds = []
    for condition in KEEP_CONDITIONS:
        if counts.get(condition, 0) == 0:
            continue
        evoked = prepared[condition].average()
        evoked.comment = condition
        if not np.isfinite(evoked.data).all():
            raise ValueError(f"Non-finite condition average: {condition}")
        evokeds.append(evoked)
    subject = path.parent.name
    epoch_path = new_output(
        output
        / "interpolated_epochs_avgref"
        / subject
        / "epochs-gpias-interp-avgref.fif"
    )
    evoked_path = new_output(
        output / "evokeds" / subject / "evoked-gpias-interp-avgref.fif"
    )
    prepared.save(epoch_path, fmt="double", overwrite=False, verbose="ERROR")
    mne.write_evokeds(evoked_path, evokeds, overwrite=False, verbose="ERROR")
    return {
        "original_eeg_channels": original_channels,
        "original_bad_flags": channels["original_bad_flags"],
        "interpolated_channels": channels["newly_interpolated_channels"],
        "donor_channels": channels["donor_channels"],
        "n_epochs": len(prepared),
        "baseline": prepared.baseline,
        "saved_conditions": {ev.comment: int(ev.nave) for ev in evokeds},
        "absent_optional_conditions": [
            c for c in KEEP_CONDITIONS if counts.get(c, 0) == 0
        ],
    }


def collect_evokeds(output, sites):
    """Copy prepared responses into the combined Evokeds directory."""
    available = {}
    for site in sites:
        for path in sorted(
            (output / site / "evokeds").glob("*/evoked-gpias-interp-avgref.fif")
        ):
            subject = path.parent.name
            if subject in available:
                raise ValueError(f"Subject occurs in more than one site: {subject}")
            available[subject] = path
    if not available:
        raise ValueError("No prepared evoked files found.")
    for subject, source in available.items():
        destination = new_output(output / "Evokeds" / subject / source.name)
        shutil.copy2(source, destination)
        if (
            hashlib.sha256(source.read_bytes()).digest()
            != hashlib.sha256(destination.read_bytes()).digest()
        ):
            raise RuntimeError("An evoked copy failed its checksum comparison.")
    return {"copied_subject_count": len(available)}


def prepare_dataset(
    data_root,
    output,
    sites=None,
    existing_bads="already-repaired",
    collect=True,
):
    """Prepare the selected sites and return a processing summary."""
    data_root, output = Path(data_root), Path(output)
    sites = list(SITE_FOLDERS if sites is None else sites)
    if (
        not sites
        or len(sites) != len(set(sites))
        or any(s not in SITE_FOLDERS for s in sites)
    ):
        raise ValueError("Choose unique site names from SITE_FOLDERS.")
    if existing_bads not in ("already-repaired", "preserve"):
        raise ValueError("Unknown existing-bads policy.")
    check_separate(data_root, output)
    inputs = {}
    for site in sites:
        incoming = data_root / site / "Epochs"
        inputs[site] = discover(incoming, "epochs-gpias.fif")
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "mne_version": mne.__version__,
        "sites": sites,
        "existing_bads": existing_bads,
        "subjects": {},
        "failed_subject_count": 0,
    }
    for site, subjects in inputs.items():
        summary["subjects"][site] = {}
        for subject, path in subjects.items():
            try:
                record = process_subject(path, output / site, existing_bads)
                summary["subjects"][site][subject] = {"status": "ok", **record}
                print(f"{site}/{subject}: ok", flush=True)
            except Exception as exc:
                summary["subjects"][site][subject] = {
                    "status": "failed",
                    "error": str(exc),
                }
                summary["failed_subject_count"] += 1
                print(f"{site}/{subject}: FAILED: {exc}", flush=True)
    if summary["failed_subject_count"]:
        raise RuntimeError(
            f"{summary['failed_subject_count']} subjects failed. See the reported errors."
        )
    if collect:
        summary["collection"] = collect_evokeds(output, sites)
    return summary


def main():
    """Parse preparation paths and site selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="A new directory outside the data root",
    )
    parser.add_argument("--skip-collection", action="store_true")
    parser.add_argument(
        "--sites", nargs="+", choices=SITE_FOLDERS, default=SITE_FOLDERS
    )
    parser.add_argument(
        "--existing-bads",
        choices=("already-repaired", "preserve"),
        default="already-repaired",
    )
    args = parser.parse_args()
    prepare_dataset(
        args.data_root,
        args.output,
        sites=args.sites,
        existing_bads=args.existing_bads,
        collect=not args.skip_collection,
    )


if __name__ == "__main__":
    main()
