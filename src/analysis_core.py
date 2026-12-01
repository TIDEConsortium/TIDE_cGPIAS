"""Numerical operations for the linear-covariate OLS analysis."""

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.stats import t
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def fit(y, x):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    assert np.isfinite(y).all() and np.isfinite(x).all()
    assert len(y) > x.shape[1] and np.linalg.matrix_rank(x) == x.shape[1]
    q, r = qr(x, mode="economic")
    inverse = solve_triangular(r, q.T)
    beta = np.einsum("in,n->i", inverse, y)
    residual = y - np.einsum("ni,i->n", x, beta)
    df = len(y) - x.shape[1]
    rmse = float(np.sqrt(np.einsum("n,n->", residual, residual) / df))
    covariance = np.einsum("in,jn->ij", inverse, inverse) * rmse**2
    return dict(beta=beta, covariance=covariance, residual=residual, df=df, rmse=rmse)


def effect(model, contrast=None):
    if contrast is None:
        contrast = np.eye(len(model["beta"]))[-1]
    beta = float(np.dot(contrast, model["beta"]))
    se = float(np.sqrt(np.einsum("i,ij,j->", contrast, model["covariance"], contrast)))
    half = float(t.ppf(0.975, model["df"]) * se)
    return dict(
        Group_beta_pp=beta,
        SE_pp=se,
        CI95_lower_pp=beta - half,
        CI95_upper_pp=beta + half,
        adjusted_d=beta / model["rmse"],
        residual_RMSE=model["rmse"],
        residual_df=model["df"],
        p_negative_one_sided=float(t.cdf(beta / se, model["df"])),
        p_two_sided=float(2 * t.sf(abs(beta / se), model["df"])),
    )


def clusters(field, cutoffs, adjacency):
    active = np.flatnonzero(field < -cutoffs)
    out = []
    if len(active):
        _, labels = connected_components(
            csr_matrix(adjacency[np.ix_(active, active)]), directed=False
        )
        for label in np.unique(labels):
            indices = active[labels == label]
            if len(indices) >= 2:
                out.append((indices, float(-field[indices].sum())))
    return sorted(out, key=lambda item: (-item[1], tuple(item[0])))


def maximum_masses(fields, cutoffs, adjacency):
    return np.array(
        [
            max([mass for _, mass in clusters(row, cutoffs, adjacency)], default=0.0)
            for row in fields
        ]
    )


def electrode_fits(a):
    import pandas as pd

    train = a["train"]
    records = []
    residual = np.zeros((len(train), 41))
    for e, name in enumerate(a["names"]):
        eligible = a["mask"][train, e]
        ii = train[eligible]
        x = a["X"][ii]
        y = a["IR"][ii, e]
        model = fit(y, x)
        record = effect(model)
        records.append(
            dict(
                electrode=str(name),
                N=len(ii),
                OLS_t=record["Group_beta_pp"] / record["SE_pp"],
                cutoff=float(t.ppf(0.95, model["df"])),
                **record
            )
        )
        q, _ = qr(x[:, :-1], mode="economic")
        eps = y - np.einsum("ni,i->n", q, np.einsum("ni,n->i", q, y))
        residual[eligible, e] = eps
    return pd.DataFrame(records), residual


def roi_scores(a, indices):
    mask = a["mask"][:, indices]
    counts = mask.sum(1)
    scores = np.divide(
        np.where(mask, a["IR"][:, indices], 0).sum(1),
        counts,
        out=np.full(len(counts), np.nan),
        where=counts > 0,
    )
    return scores, counts


def a20_extract(waveforms, rows, training_rows, fixed_windows=None):
    """Extract amplitudes using supplied study windows or training-pooled peaks."""
    times = waveforms["times"]
    search = np.flatnonzero((times >= 0.060 - 1e-8) & (times <= 0.140 + 1e-8))
    fixed = None
    if fixed_windows is not None:
        fixed = {(row["condition"], row["electrode"]): row for row in fixed_windows}
        expected = {
            (condition, str(name))
            for condition in ("PO", "GP")
            for name in waveforms["names"]
        }
        if len(fixed) != len(fixed_windows) or set(fixed) != expected:
            raise ValueError(
                "Peak windows must contain one PO and GP row per electrode."
            )
    signed = []
    windows = []
    for condition in ["PO", "GP"]:
        wave = waveforms[condition + "_uV"][rows]
        if fixed is None:
            pooled = wave[training_rows].mean(0)
            centers = search[np.argmin(pooled[:, search], axis=1)]
        else:
            centers = []
            for name in waveforms["names"]:
                peak = float(fixed[(condition, str(name))]["peak_ms"])
                center = int(np.argmin(abs(times * 1000 - peak)))
                if center not in search or not np.isclose(
                    times[center] * 1000, peak, atol=1e-5, rtol=0
                ):
                    raise ValueError(
                        "Study peak does not match the waveform time grid."
                    )
                centers.append(center)
        values = np.empty((len(rows), 41))
        for e, c in enumerate(centers):
            jj = np.flatnonzero(abs(times - times[c]) <= 0.020 + 1e-12)
            assert len(jj) == 11
            if fixed is not None:
                row = fixed[(condition, str(waveforms["names"][e]))]
                if not np.allclose(
                    [times[jj[0]] * 1000, times[jj[-1]] * 1000],
                    [float(row["start_ms"]), float(row["end_ms"])],
                    atol=1e-5,
                    rtol=0,
                ):
                    raise ValueError(
                        "Study amplitude window does not match the time grid."
                    )
            values[:, e] = wave[:, e, jj].mean(1)
            windows.append(
                dict(
                    condition=condition,
                    electrode=str(waveforms["names"][e]),
                    peak_ms=float(times[c] * 1000),
                    start_ms=float(times[jj[0]] * 1000),
                    end_ms=float(times[jj[-1]] * 1000),
                )
            )
        signed.append(values)
    po, gp = np.abs(np.stack(signed))
    ir = 100 * (1 - gp / po)
    valid = (po > 0.1) & np.isfinite(ir) & np.isfinite(po) & np.isfinite(gp)
    return signed, po, gp, ir, valid, windows


def group_iqr_mask(ir, valid, groups, train):
    mask = valid.copy()
    for e in range(41):
        for group in [0, 1]:
            ii = train[(groups[train] == group) & valid[train, e]]
            q1, q3 = np.quantile(ir[ii, e], [0.25, 0.75], method="linear")
            mask[groups == group, e] &= ir[groups == group, e] >= q1 - 3 * (q3 - q1)
    return mask
