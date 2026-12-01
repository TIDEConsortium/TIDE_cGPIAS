"""Reconstruct individual dSPM waves and shared PO-window source amplitudes."""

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

from estimate_noise_covariance import prepare_reference


def source_waveforms(evoked_path, covariance_path, forward, common_info):
    evokeds = {
        ev.comment: ev
        for ev in mne.read_evokeds(evoked_path, verbose="ERROR")
        if ev.comment in {"PO_bbn", "GP_bbn"}
    }
    assert set(evokeds) == {"PO_bbn", "GP_bbn"}
    covariance = mne.read_cov(covariance_path, verbose=False)
    inverse = mne.minimum_norm.make_inverse_operator(
        common_info, forward, covariance, loose=0.2, depth=0.8, verbose=False
    )
    waves = {}
    for event, label in (("PO_bbn", "PO"), ("GP_bbn", "GP")):
        source = mne.minimum_norm.apply_inverse(
            prepare_reference(evokeds[event]),
            inverse,
            lambda2=1 / 9,
            method="dSPM",
            pick_ori="normal",
            verbose=False,
        )
        source.crop(tmin=0.035, tmax=0.165)
        waves[label] = source.data.astype(np.float32)
    return source.times, waves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clinical", type=Path, required=True)
    parser.add_argument("--evokeds", type=Path, required=True)
    parser.add_argument("--covariances", type=Path, required=True)
    parser.add_argument(
        "--forward",
        type=Path,
        required=True,
        help="Saved fsaverage EEG64 forward solution",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohort = (
        pd.read_csv(args.clinical).sort_values("participant_id").reset_index(drop=True)
    )
    assert cohort.participant_id.is_unique and len(cohort) > 0
    args.output.mkdir(parents=True, exist_ok=False)
    wave_dir = args.output / "source_waveforms"
    wave_dir.mkdir()
    forward = mne.read_forward_solution(args.forward, verbose=False)
    prepared_po = []
    for participant_id in cohort.participant_id:
        path = args.evokeds / str(participant_id) / "evoked-gpias-interp-avgref.fif"
        evokeds = mne.read_evokeds(path, verbose="ERROR")
        po = next(evoked for evoked in evokeds if evoked.comment == "PO_bbn")
        prepared_po.append(prepare_reference(po))
    common_info = mne.grand_average(
        prepared_po, interpolate_bads=False, drop_bads=False
    ).info
    times = None
    for row in cohort.itertuples():
        evoked_path = (
            args.evokeds / str(row.participant_id) / "evoked-gpias-interp-avgref.fif"
        )
        covariance_path = args.covariances / f"{row.participant_id}-cov.fif"
        subject_times, waves = source_waveforms(
            evoked_path, covariance_path, forward, common_info
        )
        if times is None:
            times = subject_times
        np.testing.assert_allclose(subject_times, times)
        np.savez_compressed(
            wave_dir / f"{row.participant_id}.npz",
            times=times,
            PO=waves["PO"],
            GP=waves["GP"],
        )
    first = np.load(wave_dir / f"{cohort.participant_id.iloc[0]}.npz")
    vertices = first["PO"].shape[0]
    assert vertices == sum(len(space["vertno"]) for space in forward["src"])
    stack_path = args.output / "po_stack.npy"
    stack = np.lib.format.open_memmap(
        stack_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(cohort), vertices, len(times)),
    )
    for index, participant_id in enumerate(cohort.participant_id):
        with np.load(wave_dir / f"{participant_id}.npz") as archive:
            stack[index] = archive["PO"]
    stack.flush()
    pooled_po = stack.mean(axis=0)
    del stack
    stack_path.unlink()
    search = np.flatnonzero((times >= 0.060) & (times <= 0.140))
    centers = search[np.argmax(np.abs(pooled_po[:, search]), axis=1)]
    peaks = times[centers]
    starts = np.searchsorted(times, peaks - 0.020, side="left")
    stops = np.searchsorted(times, peaks + 0.020, side="right")
    po = np.empty((len(cohort), vertices), dtype=np.float32)
    gp = np.empty_like(po)
    for index, participant_id in enumerate(cohort.participant_id):
        with np.load(wave_dir / f"{participant_id}.npz") as archive:
            for label, output in (("PO", po), ("GP", gp)):
                values = archive[label]
                for vertex in range(vertices):
                    output[index, vertex] = np.abs(
                        values[vertex, starts[vertex] : stops[vertex]]
                    ).mean()
    np.save(args.output / "bbn_PO_vertex.npy", po)
    np.save(args.output / "bbn_GP_vertex.npy", gp)
    np.save(args.output / "bbn_peak_t_vertex.npy", peaks)
    np.save(args.output / "participant_ids.npy", cohort.participant_id.to_numpy(int))
    print(
        f"Saved source amplitudes for {len(cohort)} participants and {vertices} vertices"
    )


if __name__ == "__main__":
    main()
