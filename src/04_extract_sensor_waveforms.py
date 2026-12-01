"""Extract PO and GP waveforms after excluding the outer EEG electrodes."""

from pathlib import Path
import argparse
import os
import tempfile

os.environ.setdefault(
    "NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "tide_share_numba")
)

import mne
import numpy as np
import pandas as pd

from analysis_core import a20_extract

OUTER_ELECTRODES = {
    "Fp1",
    "Fp2",
    "AF7",
    "AF8",
    "F7",
    "F8",
    "FT7",
    "FT8",
    "FT9",
    "FT10",
    "T7",
    "T8",
    "TP7",
    "TP8",
    "TP9",
    "TP10",
    "P7",
    "P8",
    "PO7",
    "PO8",
    "O1",
    "O2",
    "Oz",
}


def retained_electrodes(evoked):
    eeg = [
        evoked.ch_names[index]
        for index in mne.pick_types(evoked.info, eeg=True, exclude=[])
    ]
    assert OUTER_ELECTRODES.issubset(set(eeg))
    return [name for name in eeg if name not in OUTER_ELECTRODES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--carrier", choices=("bbn", "3kHz", "8kHz"), default="bbn")
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--qc", type=Path, required=True)
    parser.add_argument("--evokeds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference-exclusions",
        type=Path,
        help="Clinical preparation exclusion CSV for the BBN reference population",
    )
    args = parser.parse_args()
    cohort = pd.read_csv(args.clinical)
    assert cohort.participant_id.is_unique and not cohort.empty
    qc = pd.read_csv(args.qc)
    passed = qc.loc[qc[f"pass_{args.carrier}"], "participant_id"]
    assert passed.is_unique and set(cohort.participant_id).issubset(set(passed))
    analysis_ids = cohort.participant_id.astype(int).to_list()
    reference_ids = []
    if args.reference_exclusions is not None:
        if args.carrier != "bbn":
            parser.error("--reference-exclusions applies only to BBN")
        reference_ids = (
            pd.read_csv(args.reference_exclusions).participant_id.astype(int).to_list()
        )
        if len(set(reference_ids)) != len(reference_ids) or set(reference_ids) & set(
            analysis_ids
        ):
            raise ValueError(
                "Peak-reference exclusions must be unique and separate from the analysis cohort."
            )
    if args.carrier == "bbn" and args.reference_exclusions is None:
        parser.error("BBN requires the internally generated clinical exclusion CSV")
    ids = analysis_ids + reference_ids
    po, gp, times, electrodes = [], [], None, None
    for participant_id in ids:
        path = args.evokeds / str(participant_id) / "evoked-gpias-interp-avgref.fif"
        events = {ev.comment: ev for ev in mne.read_evokeds(path, verbose="ERROR")}
        pair = [events[name] for name in (f"PO_{args.carrier}", f"GP_{args.carrier}")]
        if times is None:
            times = pair[0].times.copy()
            electrodes = retained_electrodes(pair[0])
            assert electrodes and len(electrodes) == len(set(electrodes))
            adjacency, adjacency_names = mne.channels.find_ch_adjacency(
                pair[0].copy().pick(electrodes).info, "eeg"
            )
            assert adjacency_names == electrodes
        for ev in pair:
            np.testing.assert_allclose(ev.times, times)
            assert retained_electrodes(ev) == electrodes
        po.append(pair[0].get_data(picks=electrodes) * 1e6)
        gp.append(pair[1].get_data(picks=electrodes) * 1e6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    waveforms = dict(
        ids=np.asarray(ids),
        names=np.asarray(electrodes),
        times=times,
        PO_uV=np.asarray(po),
        GP_uV=np.asarray(gp),
    )
    if args.carrier == "bbn":
        reference_rows = np.arange(len(ids))
        *_, windows = a20_extract(waveforms, reference_rows, reference_rows)
        pd.DataFrame(windows).to_csv(
            args.output.with_name("bbn_full_peak_windows.csv"), index=False
        )
    np.savez_compressed(
        args.output,
        analysis_ids=np.asarray(analysis_ids, dtype=int),
        peak_reference_ids=np.asarray(reference_ids, dtype=int),
        ids=np.asarray(ids),
        names=np.asarray(electrodes),
        times=times,
        adjacency=adjacency.toarray().astype(bool),
        PO_uV=np.asarray(po),
        GP_uV=np.asarray(gp),
    )
    print(
        f"Saved {len(ids)} waveforms for {len(cohort)} analysis participants to {args.output}"
    )


if __name__ == "__main__":
    main()
