"""Calculate BBN source inhibition, eligibility, and observed group models."""

from pathlib import Path
import argparse
import json
import os
import shutil
import sys

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.sparse import load_npz

SITE_ABBR = {
    "dublin": "TCD",
    "ghent": "BCG",
    "illinois": "UIUC",
    "regensburg": "UR",
    "tuebingen": "UKT",
    "zuerich": "UZH",
}
SITE_ORDER = ["UIUC", "TCD", "BCG", "UZH", "UKT", "UR"]
CASE = "shared_PO__mean_abs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clinical", required=True, type=Path, help="Step 03 BBN full cohort CSV"
    )
    parser.add_argument(
        "--source", required=True, type=Path, help="Step 08 source amplitude output"
    )
    parser.add_argument(
        "--anatomy",
        required=True,
        type=Path,
        help="fsaverage ico5 adjacency, coordinates, and annotations",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    clinical = (
        pd.read_csv(args.clinical).sort_values("participant_id").reset_index(drop=True)
    )
    assert clinical.participant_id.is_unique
    group = clinical.Group.map({0: "C", 1: "T", "C": "C", "T": "T"})
    assert group.notna().all()
    assert set(clinical.site) == set(SITE_ABBR)
    display = clinical.site.map(SITE_ABBR)
    if "site_abbr" in clinical:
        np.testing.assert_array_equal(clinical.site_abbr, display)
    ids = np.load(args.source / "participant_ids.npy")
    np.testing.assert_array_equal(ids, clinical.participant_id.to_numpy(int))
    data = pd.DataFrame(
        dict(
            Subject_id=ids,
            site=clinical.site,
            site_abbr=display,
            Group=group,
            Age=clinical.Age,
            Gender=clinical.Gender,
            PTA_AVE=clinical.PTA_AVE,
        )
    )
    assert data[["Age", "Gender", "PTA_AVE"]].notna().all().all()

    po = np.load(args.source / "bbn_PO_vertex.npy", mmap_mode="r")
    gp = np.load(args.source / "bbn_GP_vertex.npy", mmap_mode="r")
    peaks = np.load(args.source / "bbn_peak_t_vertex.npy", mmap_mode="r")
    assert po.shape == gp.shape == (len(data), len(peaks))
    assert np.isfinite(po).all() and np.isfinite(gp).all()
    assert (po >= 0).all() and (gp >= 0).all()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "inputs"
    results = out / "results" / CASE
    anatomy = inputs / "anatomy"
    results.mkdir(parents=True)
    anatomy.mkdir(parents=True)
    data.to_csv(inputs / "clinical_cohort.csv", index=False)
    pd.DataFrame(
        dict(vertex_idx=np.arange(len(peaks)), PO_peak_ms=np.asarray(peaks) * 1000)
    ).to_csv(inputs / "peak_latencies.csv", index=False)

    for name in (
        "adjacency.npz",
        "vertex_coordinates.npz",
        "lh.aparc.annot",
        "rh.aparc.annot",
    ):
        shutil.copy2(args.anatomy / name, anatomy / name)
    adjacency = load_npz(anatomy / "adjacency.npz").tocsr()
    assert adjacency.shape == (len(peaks), len(peaks))
    assert (adjacency - adjacency.T).nnz == 0
    with np.load(anatomy / "vertex_coordinates.npz") as archive:
        hemi = archive["hemi"]
        surface = archive["surface_vertex"]
    assert len(hemi) == len(surface) == len(peaks)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        raw = 1 - gp / po
    raw[(po <= 1e-12) | ~np.isfinite(raw)] = np.nan
    filtered = raw.copy()
    is_t = data.Group.eq("T").to_numpy()
    fences = []
    for label, selected in (("C", ~is_t), ("T", is_t)):
        values = filtered[selected].copy()
        q1, q3 = np.nanpercentile(values, [25, 75], axis=0)
        low = q1 - 3 * (q3 - q1)
        high = q3 + 3 * (q3 - q1)
        values[(values < low) | (values > high)] = np.nan
        filtered[selected] = values
        fences.append(
            pd.DataFrame(
                dict(
                    vertex_idx=np.arange(len(peaks)),
                    Group=label,
                    Q1=q1,
                    Q3=q3,
                    lower=low,
                    upper=high,
                )
            )
        )
    np.save(results / "IR_unfiltered.npy", raw)
    np.save(results / "IR_filtered.npy", filtered)
    pd.concat(fences, ignore_index=True).to_csv(
        results / "group_vertex_IQR_fences.csv", index=False
    )

    sites = sorted(SITE_ABBR)
    x = np.column_stack(
        [
            np.ones(len(data)),
            data.Gender.eq(2).to_numpy(float),
            data.Age.to_numpy(float),
            data.PTA_AVE.to_numpy(float),
            *[data.site.eq(site).to_numpy(float) for site in sites[1:]],
            is_t.astype(float),
        ]
    )
    names = [
        "Intercept",
        "Gender==2",
        "Age",
        "PTA4",
        *["Site_" + SITE_ABBR[site] for site in sites[1:]],
        "Group_Tinnitus_minus_Control",
    ]
    assert np.linalg.matrix_rank(x) == x.shape[1]
    pd.DataFrame(x, columns=names).assign(Subject_id=ids).to_csv(
        inputs / "full_Group_design.csv", index=False
    )
    pd.DataFrame(x[:, :-1], columns=names[:-1]).assign(Subject_id=ids).to_csv(
        inputs / "linear_nuisance_design.csv", index=False
    )
    (inputs / "covariate_coding.json").write_text(
        json.dumps(
            dict(
                columns=names,
                site_reference=SITE_ABBR[sites[0]],
                site_abbreviations=SITE_ABBR,
                Gender_indicator_value=2,
            ),
            indent=2,
        )
    )
    composition = (
        data.groupby("site_abbr")
        .agg(
            N=("Subject_id", "size"),
            T=("Group", lambda value: int(value.eq("T").sum())),
            C=("Group", lambda value: int(value.eq("C").sum())),
        )
        .loc[SITE_ORDER]
        .reset_index()
    )
    composition.to_csv(out / "site_composition.csv", index=False)

    residuals = np.lib.format.open_memmap(
        results / "reduced_residuals.npy",
        mode="w+",
        dtype="float64",
        shape=filtered.shape,
    )
    residuals[:] = np.nan
    records = []
    for vertex in range(filtered.shape[1]):
        eligible = np.isfinite(filtered[:, vertex])
        yy = filtered[eligible, vertex].astype(float)
        xx = x[eligible]
        zz = xx[:, :-1]
        q, r = np.linalg.qr(xx, mode="reduced")
        q0, r0 = np.linalg.qr(zz, mode="reduced")
        assert np.linalg.matrix_rank(r) == len(names)
        assert np.linalg.matrix_rank(r0) == len(names) - 1
        inverse = solve_triangular(r, q.T)
        beta = np.einsum("in,n->i", inverse, yy)
        error = yy - np.einsum("ni,i->n", xx, beta)
        reduced = yy - np.einsum("ni,i->n", q0, np.einsum("ni,n->i", q0, yy))
        residuals[eligible, vertex] = reduced
        df = len(yy) - len(names)
        rmse = np.sqrt(np.dot(error, error) / df)
        se = rmse * np.linalg.norm(inverse[-1])
        leverage = np.einsum("ni,ni->n", q, q)
        hc3_terms = (inverse[-1] * error / (1 - leverage)) ** 2
        records.append(
            dict(
                vertex_idx=vertex,
                hemi="lh" if hemi[vertex] == 0 else "rh",
                surface_vertex=int(surface[vertex]),
                N=len(yy),
                df=df,
                beta_Group_pp=100 * beta[-1],
                OLS_SE_pp=100 * se,
                OLS_t=beta[-1] / se,
                adjusted_d=beta[-1] / rmse,
                maximum_leverage=float(leverage.max()),
                leverage_P95=float(np.quantile(leverage, 0.95)),
                condition_number=float(np.linalg.cond(r)),
                maximum_HC3_Group_variance_share=float(
                    hc3_terms.max() / hc3_terms.sum()
                ),
            )
        )
        if (vertex + 1) % 4096 == 0:
            print(f"Source group models: {vertex + 1}/{filtered.shape[1]}", flush=True)
    residuals.flush()
    pd.DataFrame(records).to_csv(results / "vertexwise_Group_GLM.csv", index=False)
    (out / "configuration.json").write_text(
        json.dumps(
            dict(
                case=CASE,
                participants=len(data),
                vertices=len(peaks),
                outcome="1 - GP amplitude / PO amplitude",
                source_eligibility="PO > 1e-12 and finite inhibition",
                filtering="Separate-group, vertex-wise, two-sided 3×IQR",
                model="Group + Gender + Site + linear Age + linear PTA4",
                site_abbreviations=SITE_ABBR,
                eligible_observations=int(np.isfinite(filtered).sum()),
            ),
            indent=2,
        )
    )
    print(f"Saved source inhibition and group models to {out}")


if __name__ == "__main__":
    main()
