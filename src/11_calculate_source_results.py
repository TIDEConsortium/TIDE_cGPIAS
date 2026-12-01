"""Calculate source effect intervals and anatomical summaries."""

from pathlib import Path
import os, sys, json

sys.dont_write_bytecode = True
P = Path(os.environ["GPIAS_SOURCE_OUTPUT_ROOT"])
for k in ["NUMBA_CACHE_DIR", "MPLCONFIGDIR", "XDG_CACHE_HOME"]:
    os.environ[k] = str(P / "runtime_cache" / k.lower())
for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
import numpy as np, pandas as pd, mne, nibabel as nib
from scipy.sparse import load_npz, coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t
from mne.stats.cluster_level import _find_clusters
import statsmodels.api as sm


def main():
    if (P / "results/vertexwise_results.csv").exists() or (
        P / "statistical_maps"
    ).exists():
        raise FileExistsError("Source summary outputs already exist.")
    r = json.loads((P / "INFERENCE_COMPLETE.json").read_text())
    assert r["random_draws"] == 5000 and r["blocks"] == 1
    cfg = json.loads((P / "configuration.json").read_text())
    assert "linear Age" in cfg["full_model"] and "linear PTA4" in cfg["full_model"]
    assert "None:" in cfg["blocks"] and not "bs(" in cfg["full_model"]
    for name in [
        "fsaverage-ico-5-src.fif",
        "lh.inflated",
        "rh.inflated",
        "lh.curv",
        "rh.curv",
        "lh.pial",
        "rh.pial",
    ]:
        assert (P / "inputs/anatomy" / name).is_file(), name
    data = pd.read_csv(P / "inputs/clinical_cohort.csv")
    design = pd.read_csv(P / "inputs/full_Group_design.csv")
    np.testing.assert_array_equal(design.Subject_id, data.Subject_id)
    x = design.drop(columns="Subject_id").to_numpy(float)
    assert (
        x.shape == (len(data), 10)
        and np.linalg.matrix_rank(x) == x.shape[1]
        and np.linalg.matrix_rank(x[:, :-1]) == x.shape[1] - 1
    )
    orders = np.load(P / "participant_donor_mappings.npy")
    native = np.load(P / "FSL_model_row_permutations.npy")
    np.testing.assert_array_equal(np.argsort(orders, axis=1), native)
    assert orders.shape == (len(native), len(data)) and len(
        {row.tobytes() for row in orders}
    ) == len(native)
    np.testing.assert_array_equal(
        np.sort(orders, axis=1), np.tile(np.arange(len(data)), (len(native), 1))
    )
    assert np.any(data.site.to_numpy()[orders[1:]] != data.site.to_numpy()[None, :])
    df = pd.read_csv(P / "results/vertexwise_FL_TFCE.csv")
    H = np.load(P / "results/maximum_TFCE.npy")
    M = np.load(P / "results/maximum_t.npy")
    assert (
        H.shape == M.shape == (5001,) and np.isfinite(H).all() and np.isfinite(M).all()
    )
    p_tfce = (
        1 + np.sum(H[1:, None] >= df.negative_TFCE.to_numpy()[None, :], axis=0)
    ) / 5001
    p_mt = (
        1
        + np.sum(
            M[1:, None] >= np.maximum(df.negative_Group_t.to_numpy(), 0.0)[None, :],
            axis=0,
        )
    ) / 5001
    np.testing.assert_allclose(p_tfce, df.p_TFCE_FWER, atol=1e-15, rtol=1e-15)
    np.testing.assert_allclose(p_mt, df.p_maximum_t_FWER, atol=1e-15, rtol=1e-15)
    field = np.load(
        P / "results/negative_Group_t_all_configurations.npy", mmap_mode="r"
    )
    assert field.shape == (len(orders), len(df))
    np.testing.assert_allclose(
        np.maximum(field.max(axis=1), 0.0), M, atol=5e-7, rtol=1e-7
    )
    src = mne.read_source_spaces(
        P / "inputs/anatomy/fsaverage-ico-5-src.fif", verbose=False
    )
    adj = load_npz(P / "inputs/anatomy/adjacency.npz").tocsr()
    rebuilt = mne.spatial_src_adjacency(src, verbose=False).tocsr()
    assert (adj != rebuilt).nnz == 0 and (adj - adj.T).nnz == 0
    coordinates = dict(np.load(P / "inputs/anatomy/vertex_coordinates.npz"))
    h = coordinates["hemi"]
    surface = coordinates["surface_vertex"]
    parcel = np.empty(len(df), object)
    for i, side in enumerate(["lh", "rh"]):
        ii = np.flatnonzero(h == i)
        np.testing.assert_array_equal(surface[ii], src[i]["vertno"])
        labels, _, names = nib.freesurfer.io.read_annot(
            str(P / f"inputs/anatomy/{side}.aparc.annot")
        )
        for v in ii:
            parcel[v] = (
                names[labels[surface[v]]].decode()
                if labels[surface[v]] >= 0
                else "unknown"
            )
    assert (
        adj[h == 0][:, h == 1].nnz == 0
        and connected_components(adj, directed=False, return_labels=False) == 2
    )
    for b in [0, 1, 100, 1000, 2500, 4999, 5000]:
        _, scores = _find_clusters(
            field[b].astype(float),
            threshold=dict(start=0, step=0.2),
            tail=1,
            adjacency=coo_matrix(adj),
        )
        error = abs(float(np.max(scores)) - H[b])
        assert error < 1e-9, (b, error)
    y = np.load(P / "inputs/IR_filtered.npy", mmap_mode="r")
    for v in [0, 17979, 17094, 2107, 9826, 6949, len(df) - 1]:
        keep = np.isfinite(y[:, v])
        ref = sm.OLS(y[keep, v].astype(float), x[keep]).fit()
        np.testing.assert_allclose(
            [ref.params[-1] * 100, ref.bse[-1] * 100, ref.tvalues[-1]],
            df.loc[v, ["beta_Group_pp", "OLS_SE_pp", "OLS_t"]].to_numpy(float),
            atol=1e-9,
            rtol=1e-9,
        )
    df["DK_region"] = parcel
    df["OLS_CI95_lower_pp"] = df.beta_Group_pp - t.ppf(0.975, df["df"]) * df.OLS_SE_pp
    df["OLS_CI95_upper_pp"] = df.beta_Group_pp + t.ppf(0.975, df["df"]) * df.OLS_SE_pp
    df["CI_scope"] = "Ordinary pointwise OLS 95% interval"
    df.to_csv(P / "results/vertexwise_results.csv", index=False)
    maps = P / "statistical_maps"
    maps.mkdir()
    for name, array in dict(
        Group_beta_pp=df.beta_Group_pp,
        Group_OLS_t=df.OLS_t,
        TFCE_score=df.negative_TFCE,
        TFCE_FWER_p=p_tfce,
        maximum_t_FWER_p=p_mt,
        TFCE_significant=p_tfce < 0.05,
        maximum_t_significant=p_mt < 0.05,
        significant_both=(p_tfce < 0.05) & (p_mt < 0.05),
    ).items():
        array = np.asarray(array)
        np.save(maps / (name + ".npy"), array)
        stc = mne.SourceEstimate(
            array.astype(float)[:, None],
            vertices=[s["vertno"] for s in src],
            tmin=0,
            tstep=1,
            subject="fsaverage",
        )
        stc.save(maps / name, ftype="stc", overwrite=False, verbose=False)
    regions = []
    for hemi in ["lh", "rh"]:
        subset = df.loc[df.hemi == hemi]
        for name in sorted(subset.DK_region.unique()):
            a = subset.loc[subset.DK_region == name]
            n = len(a)
            tf = a.p_TFCE_FWER < 0.05
            mt = a.p_maximum_t_FWER < 0.05
            regions.append(
                dict(
                    hemisphere=hemi,
                    DK_region=name,
                    tested_vertices=n,
                    TFCE_significant=int(tf.sum()),
                    TFCE_percent_tested=100 * tf.mean(),
                    maximum_t_significant=int(mt.sum()),
                    maximum_t_percent_tested=100 * mt.mean(),
                    both=int((tf & mt).sum()),
                    both_percent_tested=100 * (tf & mt).mean(),
                    TFCE_only=int((tf & ~mt).sum()),
                    maximum_t_only=int((mt & ~tf).sum()),
                    minimum_TFCE_p=float(a.p_TFCE_FWER.min()),
                    minimum_maximum_t_p=float(a.p_maximum_t_FWER.min()),
                )
            )
    region = pd.DataFrame(regions)
    region.to_csv(P / "results/DK_region_counts.csv", index=False)
    assert (
        int(region.tested_vertices.sum()) == len(df)
        and int(region.TFCE_significant.sum()) == r["significant_vertices"]
    )
    hemis = []
    for hemi in ["lh", "rh"]:
        a = df.loc[df.hemi == hemi]
        tf = a.p_TFCE_FWER < 0.05
        mt = a.p_maximum_t_FWER < 0.05
        hemis.append(
            dict(
                hemisphere=hemi,
                tested_vertices=len(a),
                TFCE=int(tf.sum()),
                maximum_t=int(mt.sum()),
                both=int((tf & mt).sum()),
                TFCE_only=int((tf & ~mt).sum()),
                maximum_t_only=int((mt & ~tf).sum()),
            )
        )
    pd.DataFrame(hemis).to_csv(P / "results/hemisphere_counts.csv", index=False)
    component_tables = []
    method_summaries = []
    for method, pcol, score in [
        ("TFCE", "p_TFCE_FWER", df.negative_TFCE.to_numpy()),
        ("maximum_t", "p_maximum_t_FWER", df.negative_Group_t.to_numpy()),
    ]:
        active = np.flatnonzero(df[pcol].to_numpy() < 0.05)
        comps = []
        if len(active):
            _, labs = connected_components(adj[active][:, active], directed=False)
            sets = [active[labs == k] for k in np.unique(labs)]
            sets.sort(key=lambda ix: (float(df[pcol].iloc[ix].min()), -len(ix)))
            for k, ii in enumerate(sets, 1):
                a = df.iloc[ii]
                counts = (
                    a.groupby(["DK_region", "hemi"]).size().sort_values(ascending=False)
                )
                peak = int(ii[score[ii].argmax()])
                comps.append(
                    dict(
                        method=method,
                        component=k,
                        vertices=len(ii),
                        hemisphere=";".join(sorted(a.hemi.unique())),
                        minimum_corrected_vertex_p=float(a[pcol].min()),
                        peak_vertex_idx=peak,
                        peak_region=str(parcel[peak]),
                        peak_Group_t=float(df.OLS_t.iloc[peak]),
                        mean_Group_beta_pp=float(a.beta_Group_pp.mean()),
                        median_adjusted_d=float(a.adjusted_d.median()),
                        parcels="; ".join(
                            f"{reg}-{hh} ({n})" for (reg, hh), n in counts.items()
                        ),
                    )
                )
        cols = [
            "method",
            "component",
            "vertices",
            "hemisphere",
            "minimum_corrected_vertex_p",
            "peak_vertex_idx",
            "peak_region",
            "peak_Group_t",
            "mean_Group_beta_pp",
            "median_adjusted_d",
            "parcels",
        ]
        c = pd.DataFrame(comps, columns=cols)
        c.to_csv(P / f"results/{method}_connected_components.csv", index=False)
        component_tables.append(c)
        peak = int(np.argmax(score))
        selected = df.iloc[active]
        method_summaries.append(
            dict(
                method="FL + " + method,
                N=len(data),
                random_permutations=r["random_draws"],
                minimum_corrected_p=float(df[pcol].min()),
                significant_vertices=len(active),
                LH=int((selected.hemi == "lh").sum()),
                RH=int((selected.hemi == "rh").sum()),
                connected_components=len(c),
                peak_vertex_idx=peak,
                peak_hemisphere=str(df.hemi.iloc[peak]),
                peak_DK_region=str(parcel[peak]),
                peak_Group_t=float(df.OLS_t.iloc[peak]),
                peak_Group_beta_pp=float(df.beta_Group_pp.iloc[peak]),
                peak_OLS_CI95_lower_pp=float(df.OLS_CI95_lower_pp.iloc[peak]),
                peak_OLS_CI95_upper_pp=float(df.OLS_CI95_upper_pp.iloc[peak]),
                mean_selected_beta_pp=(
                    float(selected.beta_Group_pp.mean()) if len(active) else None
                ),
                median_selected_d=(
                    float(selected.adjusted_d.median()) if len(active) else None
                ),
                status="Source FSL result",
            )
        )
    pd.concat(component_tables, ignore_index=True).to_csv(
        P / "results/all_connected_components.csv", index=False
    )
    pd.DataFrame(method_summaries).to_csv(P / "results/method_summary.csv", index=False)
    region.loc[(region.TFCE_only > 0) | (region.maximum_t_only > 0)].to_csv(
        P / "results/unique_method_regions.csv", index=False
    )
    df.loc[(df.p_TFCE_FWER < 0.05) | (df.p_maximum_t_FWER < 0.05)].to_csv(
        P / "results/significant_vertices_both_methods.csv", index=False
    )
    diagnostics = dict(
        full_rank=10,
        reduced_rank=9,
        minimum_vertex_N=int(df.N.min()),
        maximum_vertex_N=int(df.N.max()),
        minimum_residual_df=int(df["df"].min()),
        maximum_leverage=float(df.maximum_leverage.max()),
        median_vertex_P95_leverage=float(df.leverage_P95.median()),
        maximum_design_condition_number=float(df.condition_number.max()),
        maximum_HC3_Group_variance_share_diagnostic=float(
            df.maximum_HC3_Group_variance_share.max()
        ),
    )
    (P / "MODEL_DIAGNOSTICS.json").write_text(json.dumps(diagnostics, indent=2))
    print(
        json.dumps(
            dict(passed=True, hemisphere_counts=hemis, method_summary=method_summaries),
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
