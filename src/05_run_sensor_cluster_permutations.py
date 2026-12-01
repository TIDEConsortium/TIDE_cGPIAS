"""Run conventional OLS Freedman-Lane sensor cluster permutations."""

from pathlib import Path
import os, sys, argparse, json, hashlib, subprocess

sys.dont_write_bytecode = True
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.linalg import qr, solve_triangular
from scipy.stats import t as student_t
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from analysis_core import a20_extract, group_iqr_mask

SEEDS = {
    ("bbn", "full"): 2026101512,
    ("bbn", "matched"): 1241776336,
    ("3kHz", "full"): 2026102031,
    ("8kHz", "full"): 2026102081,
    ("3kHz", "matched"): 2026111203,
    ("8kHz", "matched"): 2026111208,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--carrier", choices=["bbn", "3kHz", "8kHz"], required=True)
    parser.add_argument("--cohort", choices=["full", "matched"], required=True)
    parser.add_argument(
        "--qc", required=True, type=Path, help="Step 02 session quality CSV"
    )
    parser.add_argument(
        "--clinical", required=True, type=Path, help="Step 03 cohort CSV"
    )
    parser.add_argument(
        "--waveforms", required=True, type=Path, help="Step 04 waveforms NPZ"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--fsl-root", type=Path, help="FSL installation containing bin/randomise"
    )
    parser.add_argument(
        "--peak-windows", type=Path, help="Original BBN full-cohort peak-window CSV"
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.execute and args.fsl_root is None:
        parser.error("--fsl-root is required with --execute")
    if args.carrier == "bbn" and args.cohort == "full" and args.peak_windows is None:
        parser.error("--peak-windows is required for the BBN full cohort")
    if args.peak_windows is not None and (
        args.carrier != "bbn" or args.cohort != "full"
    ):
        parser.error("--peak-windows applies only to the BBN full cohort")
    data, windows = prepare_data(args)
    files = {
        "clinical": args.clinical,
        "quality_control": args.qc,
        "waveforms": args.waveforms,
    }
    run_conventional(data, args, windows, files)


def narrowband_clusters(field, cutoffs, adjacency):
    active = np.flatnonzero(field < -cutoffs)
    found = []
    if len(active):
        _, labels = connected_components(
            csr_matrix(adjacency[np.ix_(active, active)]), directed=False
        )
        for label in np.unique(labels):
            indices = active[labels == label]
            if len(indices) >= 2:
                found.append((indices, float(-field[indices].sum())))
    return sorted(found, key=lambda item: item[1], reverse=True)


def narrowband_fit(data):
    y = data["IR"]
    mask = data["mask"]
    x = data["X"]
    group = data["group"]
    names = data["names"]
    reduced = x[:, :-1]
    models = []
    rows = []
    for electrode, name in enumerate(names):
        indices = np.flatnonzero(mask[:, electrode])
        xx = x[indices]
        yy = y[indices, electrode]
        q, r = qr(xx, mode="economic")
        inverse = solve_triangular(r, q.T)
        beta = np.einsum("in,n->i", inverse, yy)
        residual = yy - np.einsum("ni,i->n", xx, beta)
        df = len(indices) - x.shape[1]
        rmse = float(np.sqrt(np.dot(residual, residual) / df))
        se = float(np.linalg.norm(inverse[-1]) * rmse)
        q0, r0 = qr(reduced[indices], mode="economic")
        assert np.linalg.matrix_rank(r0) == reduced.shape[1]
        fitted = np.einsum("ni,i->n", q0, np.einsum("ni,n->i", q0, yy))
        models.append(
            dict(
                ii=indices,
                q=q,
                r=r,
                inv=inverse,
                x=xx,
                mu=fitted,
                eps=yy - fitted,
                df=df,
            )
        )
        rows.append(
            dict(
                electrode=str(name),
                N=len(indices),
                Tinnitus_N=int(group[indices].sum()),
                Control_N=int((group[indices] == 0).sum()),
                Group_beta_pp=float(beta[-1]),
                OLS_SE_pp=se,
                OLS_t=float(beta[-1] / se),
                adjusted_d=float(beta[-1] / rmse),
                residual_RMSE=rmse,
                residual_df=df,
                negative_forming_cutoff=float(-student_t.ppf(0.95, df)),
            )
        )
    return models, pd.DataFrame(rows)


def prepare_data(args):
    clinical = pd.read_csv(args.clinical)
    if args.cohort == "full" and args.carrier != "bbn":
        clinical = clinical.sort_values("participant_id").reset_index(drop=True)
    assert clinical.participant_id.is_unique and len(clinical) > 0
    if args.cohort == "matched":
        assert (
            len(clinical) % 2 == 0 and int(clinical.Group.sum()) == len(clinical) // 2
        )
        assert "pair_id" in clinical and clinical.pair_id.value_counts().eq(2).all()
    with np.load(args.waveforms, allow_pickle=False) as archive:
        waveforms = {name: archive[name] for name in archive.files}
    assert set(clinical.participant_id).issubset(set(waveforms["ids"]))
    if args.cohort == "full":
        assert set(waveforms["analysis_ids"]) == set(clinical.participant_id)
        assert set(waveforms["ids"]) == set(clinical.participant_id) | set(
            waveforms["peak_reference_ids"]
        )
    assert len(waveforms["names"]) == waveforms["adjacency"].shape[0]
    lookup = {int(pid): index for index, pid in enumerate(waveforms["ids"])}
    rows = np.array([lookup[int(pid)] for pid in clinical.participant_id])
    fixed_windows = (
        pd.read_csv(args.peak_windows).to_dict("records")
        if args.peak_windows is not None
        else None
    )
    signed, po, gp, ir, valid, windows = a20_extract(
        waveforms, rows, np.arange(len(rows)), fixed_windows=fixed_windows
    )
    group = clinical.Group.to_numpy(int)
    mask = group_iqr_mask(ir, valid, group, np.arange(len(clinical)))
    sites = sorted(clinical.site.unique())
    x = np.column_stack(
        [
            np.ones(len(clinical)),
            clinical.Gender.eq(2),
            clinical.Age,
            clinical.PTA_AVE,
            *[clinical.site.eq(site) for site in sites[1:]],
            group,
        ]
    )
    assert np.linalg.matrix_rank(x) == x.shape[1]
    data = dict(
        ids=clinical.participant_id.to_numpy(int),
        names=waveforms["names"],
        IR=ir,
        PO=po,
        GP=gp,
        PO_eligible=valid,
        mask=mask,
        group=group,
        site=clinical.site.to_numpy(dtype=str),
        X=x,
        Z=x[:, :-1],
        adjacency=waveforms["adjacency"],
    )
    n = len(data["ids"])
    assert data["IR"].shape == data["mask"].shape == (n, len(data["names"]))
    assert data["X"].shape[0] == n and data["adjacency"].shape == (
        len(data["names"]),
        len(data["names"]),
    )
    assert np.array_equal(data["X"][:, -1], data["group"])
    assert np.array_equal(data["adjacency"], data["adjacency"].T)
    assert np.isfinite(data["IR"]).all()
    qc = pd.read_csv(args.qc).set_index("participant_id")
    included = qc.loc[data["ids"].astype(int)]
    assert included[f"pass_{args.carrier}"].all()
    np.testing.assert_array_equal(included.Group.map({"C": 0, "T": 1}), data["group"])
    np.testing.assert_array_equal(included.site, data["site"])
    return data, windows


def write_vest(path, array, contrast=False):
    with path.open("w") as stream:
        stream.write(f"/NumWaves\t{array.shape[1]}\n")
        stream.write(
            f"/NumContrasts\t{array.shape[0]}\n"
            if contrast
            else f"/NumPoints\t{array.shape[0]}\n"
        )
        stream.write("\n/Matrix\n")
        np.savetxt(stream, array, fmt="%.17g")


def run_conventional(data, args, windows, files):
    n = len(data["ids"])
    electrodes = len(data["names"])
    assert data["IR"].shape == data["mask"].shape == (n, electrodes)
    assert data["X"].shape[0] == n and data["adjacency"].shape == (
        electrodes,
        electrodes,
    )
    assert np.array_equal(data["adjacency"], data["adjacency"].T)
    assert np.linalg.matrix_rank(data["X"]) == data["X"].shape[1]
    models, table = narrowband_fit(data)
    cutoffs = -table.negative_forming_cutoff.to_numpy()
    observed = narrowband_clusters(table.OLS_t.to_numpy(), cutoffs, data["adjacency"])
    seed = SEEDS[(args.carrier, args.cohort)]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    table.to_csv(out / "electrode_results.csv", index=False)
    pd.DataFrame(windows).to_csv(out / "amplitude_windows.csv", index=False)
    np.savez_compressed(
        out / "features_design_masks.npz",
        **data,
        Group=data["group"],
        PO_valid=data["PO_eligible"],
        train=np.arange(n),
        test=np.array([], dtype=int),
    )
    configuration = dict(
        carrier=args.carrier,
        cohort=args.cohort,
        cohort_N=n,
        tinnitus_N=int(data["group"].sum()),
        control_N=int((data["group"] == 0).sum()),
        method="FSL randomise setup_masks Freedman-Lane",
        permutations=5000,
        seed=seed,
        model="Group + Gender + Site + linear Age + linear PTA4",
        donor_mapping="Synchronized participant rows unrestricted across sites",
        eligibility="PO >0.1 uV and separate-group lower 3xIQR",
        search_electrodes=electrodes,
        direction="Tinnitus lower than control",
        forming_threshold="Negative one-sided p < 0.05",
        minimum_cluster_extent=2,
        cluster_mass="sum(-t)",
        executed=args.execute,
        input_SHA256={
            label: hashlib.sha256(path.read_bytes()).hexdigest()
            for label, path in files.items()
        },
    )
    if not args.execute:
        (out / "configuration.json").write_text(json.dumps(configuration, indent=2))
        print(f"{args.carrier} {args.cohort}: {len(observed)} observed clusters")
        for indices, mass in observed:
            print(", ".join(data["names"][indices]), f"mass {mass:.9f}")
        return
    fsl = args.fsl_root.resolve()
    binary = fsl / "bin/randomise"
    assert binary.is_file(), binary
    configuration["FSL_randomise_SHA256"] = hashlib.sha256(
        binary.read_bytes()
    ).hexdigest()
    inputs = out / "inputs"
    maps = out / "maps"
    inputs.mkdir()
    maps.mkdir()
    nib.save(
        nib.Nifti1Image(data["IR"].T[:, None, None, :].astype("float64"), np.eye(4)),
        str(inputs / "IR.nii.gz"),
    )
    nib.save(
        nib.Nifti1Image((~data["mask"]).T[:, None, None, :].astype("uint8"), np.eye(4)),
        str(inputs / "exclusion_masks.nii.gz"),
    )
    nib.save(
        nib.Nifti1Image(np.ones((electrodes, 1, 1), dtype="uint8"), np.eye(4)),
        str(inputs / "search_mask.nii.gz"),
    )
    expanded_design = np.column_stack([data["X"], np.eye(n)])
    write_vest(inputs / "design.mat", expanded_design)
    contrast = np.zeros((1, expanded_design.shape[1]))
    contrast[0, data["X"].shape[1] - 1] = 1
    write_vest(inputs / "design.con", contrast, True)
    command = [
        str(binary),
        "-i",
        str(inputs / "IR.nii.gz"),
        "-o",
        str(maps / "run"),
        "-d",
        str(inputs / "design.mat"),
        "-t",
        str(inputs / "design.con"),
        "--vxl=-" + str(data["X"].shape[1] + 1),
        "--vxf=" + str(inputs / "exclusion_masks.nii.gz"),
        "-m",
        str(inputs / "search_mask.nii.gz"),
        "-n",
        "5001",
        "-x",
        "--permout",
        "-P",
        "--seed=" + str(seed),
        "-U",
        "1",
        "--norcmask",
    ]
    configuration["command"] = command
    (out / "configuration.json").write_text(json.dumps(configuration, indent=2))
    environment = os.environ.copy()
    environment["FSLDIR"] = str(fsl)
    environment["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    environment["PATH"] = str(fsl / "bin") + os.pathsep + environment.get("PATH", "")
    with (out / "randomise.log").open("w") as log:
        subprocess.run(
            command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    mapfiles = sorted(maps.glob("run_vox_perm*_tstat1.nii.gz"))
    assert len(mapfiles) == 5001, len(mapfiles)
    fields = np.stack(
        [np.asarray(nib.load(str(path)).dataobj).reshape(-1) for path in mapfiles]
    )
    assert fields.shape == (5001, electrodes)
    np.testing.assert_allclose(fields[0], table.OLS_t.to_numpy(), atol=5e-4, rtol=5e-4)
    permutations = np.loadtxt(maps / "run_perm_tstat1.txt").astype(int)
    if permutations.min() == 1:
        permutations -= 1
    assert permutations.shape == (5001, n)
    np.testing.assert_array_equal(permutations[0], np.arange(n))
    np.testing.assert_array_equal(
        np.sort(permutations, axis=1), np.tile(np.arange(n), (5001, 1))
    )
    maxima = np.array(
        [
            max(
                (
                    mass
                    for _, mass in narrowband_clusters(
                        field, cutoffs, data["adjacency"]
                    )
                ),
                default=0.0,
            )
            for field in fields[1:]
        ]
    )
    np.savez_compressed(
        out / "permutation_bank.npz",
        t=fields.astype("float32"),
        maximum_cluster_mass=maxima,
        permutations=permutations,
    )
    pd.DataFrame(
        dict(permutation=np.arange(1, 5001), maximum_cluster_mass=maxima)
    ).to_csv(out / "null_maximum_cluster_masses.csv", index=False)
    columns = [
        "carrier",
        "cohort",
        "cluster",
        "electrodes",
        "extent",
        "mass",
        "corrected_p",
        "exceedances",
        "permutations",
        "seed",
    ]
    result = pd.DataFrame(
        [
            dict(
                carrier=args.carrier,
                cohort=args.cohort,
                cluster=number,
                electrodes=", ".join(data["names"][indices]),
                extent=len(indices),
                mass=mass,
                corrected_p=(1 + int((maxima >= mass).sum())) / 5001,
                exceedances=int((maxima >= mass).sum()),
                permutations=5000,
                seed=seed,
            )
            for number, (indices, mass) in enumerate(observed, 1)
        ],
        columns=columns,
    )
    result.to_csv(out / "corrected_cluster_results.csv", index=False)
    print(
        result.to_string(index=False)
        if len(result)
        else f"{args.carrier} {args.cohort}: no observed cluster"
    )


if __name__ == "__main__":
    main()
