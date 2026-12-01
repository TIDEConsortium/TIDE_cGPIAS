"""Check PO N100 signal quality separately for BBN, 3 kHz, and 8 kHz."""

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

CARRIERS = ("bbn", "3kHz", "8kHz")


def gfp_snr(evoked):
    eeg = mne.pick_types(evoked.info, eeg=True, exclude="bads")
    if len(eeg) == 0:
        eeg = np.arange(len(evoked.ch_names))
    gfp = np.sqrt(np.mean(evoked.data[eeg] ** 2, axis=0))
    baseline = (evoked.times >= -0.200) & (evoked.times < 0)
    n100 = (evoked.times >= 0.060) & (evoked.times <= 0.140)
    if not baseline.any() or not n100.any():
        return 0.0
    noise = gfp[baseline].std()
    return float(gfp[n100].mean() / noise) if noise > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--evokeds", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = pd.read_csv(args.metadata).set_index("participant_id")
    records = []
    for path in sorted(args.evokeds.glob("*/evoked-gpias-interp-avgref.fif")):
        participant_id = int(path.parent.name)
        if participant_id not in metadata.index:
            continue
        row = metadata.loc[participant_id]
        if row.Group not in ("T", "C") or row.Gender not in (1, 2) or pd.isna(row.site):
            continue
        events = {ev.comment: ev for ev in mne.read_evokeds(path, verbose="ERROR")}
        record = {
            "participant_id": participant_id,
            "site": row.site,
            "Group": row.Group,
        }
        for carrier in CARRIERS:
            evoked = events.get(f"PO_{carrier}")
            snr = gfp_snr(evoked) if evoked is not None else float("nan")
            record[f"gfp_snr_n100_{carrier}"] = snr
            record[f"pass_{carrier}"] = bool(np.isfinite(snr) and snr >= 2.0)
        records.append(record)
    result = pd.DataFrame.from_records(records).sort_values("participant_id")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    for carrier in CARRIERS:
        print(
            f"{carrier}: {int(result[f'pass_{carrier}'].sum())} passed from {len(result)} eligible evoked files"
        )


if __name__ == "__main__":
    main()
