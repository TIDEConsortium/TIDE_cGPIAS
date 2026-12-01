"""Prepare full and age/PTA4-matched cohorts for one carrier."""

from pathlib import Path
import argparse
import os

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix
from sklearn.model_selection import StratifiedKFold

SITES = ["dublin", "ghent", "illinois", "regensburg", "tuebingen", "zuerich"]
FULL_FOLD_SEED = 3962423126
MATCHED_FOLD_SEED = 2026101691


def maximum_cardinality(valid):
    assigned = np.full(valid.shape[1], -1, dtype=int)

    def augment(row, seen):
        for column in np.flatnonzero(valid[row]):
            if seen[column]:
                continue
            seen[column] = True
            if assigned[column] < 0 or augment(int(assigned[column]), seen):
                assigned[column] = row
                return True
        return False

    for row in range(valid.shape[0]):
        augment(row, np.zeros(valid.shape[1], dtype=bool))
    return int((assigned >= 0).sum())


def flow_row(stage, frame, previous_N=None, pairs=None):
    group = frame.Group
    if pd.api.types.is_numeric_dtype(group):
        tinnitus_N = int(group.eq(1).sum())
        control_N = int(group.eq(0).sum())
    else:
        tinnitus_N = int(group.eq("T").sum())
        control_N = int(group.eq("C").sum())
    assert tinnitus_N + control_N == len(frame)
    return dict(
        stage=stage,
        N=len(frame),
        tinnitus_N=tinnitus_N,
        control_N=control_N,
        removed_from_previous=None if previous_N is None else previous_N - len(frame),
        matched_pairs=pairs,
    )


def prepare_full(metadata, qc, carrier):
    assert metadata.participant_id.is_unique and qc.participant_id.is_unique
    passed = qc.loc[qc[f"pass_{carrier}"], ["participant_id", "site"]]
    assert set(passed.participant_id).issubset(set(metadata.participant_id))
    cohort = passed.merge(
        metadata.drop(columns="site"), on="participant_id", validate="one_to_one"
    )
    flow = [flow_row("passed_session_quality", cohort)]
    previous_N = len(cohort)
    cohort = cohort.loc[cohort.PTA_AVE.notna()]
    flow.append(flow_row("full_cohort_with_bilateral_PTA4", cohort, previous_N))
    cohort["Group"] = cohort.Group.map({"C": 0, "T": 1})
    assert cohort.Group.notna().all()
    assert cohort[["Age", "Gender", "PTA_AVE", "site", "site_abbr"]].notna().all().all()
    cohort = cohort.sort_values(
        ["Group", "site", "participant_id"], ascending=[False, True, True]
    ).reset_index(drop=True)
    return cohort, flow


def prepare_matched(cohort):
    tinnitus = (
        cohort[cohort.Group == 1].sort_values("participant_id").reset_index(drop=True)
    )
    control = (
        cohort[cohort.Group == 0].sort_values("participant_id").reset_index(drop=True)
    )
    age_gap = np.abs(tinnitus.Age.to_numpy()[:, None] - control.Age.to_numpy()[None, :])
    pta_gap = np.abs(
        tinnitus.PTA_AVE.to_numpy()[:, None] - control.PTA_AVE.to_numpy()[None, :]
    )
    eligible = (age_gap <= 5 + 1e-12) & (pta_gap <= 5 + 1e-12)

    cost = np.full((len(tinnitus), len(control) + len(tinnitus)), 1e8)
    cost[:, : len(control)] = np.where(
        eligible, (age_gap / 5) ** 2 + (pta_gap / 5) ** 2, 1e8
    )
    cost[:, len(control) :] = 1e4
    rows, columns = linear_sum_assignment(cost)
    paired = columns < len(control)
    rows, columns = rows[paired], columns[paired]
    assert maximum_cardinality(eligible) == len(rows)

    records = []
    for number, (t_row, c_row) in enumerate(zip(rows, columns), 1):
        t = tinnitus.iloc[t_row]
        c = control.iloc[c_row]
        records.append(
            dict(
                pair_id=f"M{number:03d}",
                tinnitus_id=int(t.participant_id),
                control_id=int(c.participant_id),
                tinnitus_site=t.site_abbr,
                control_site=c.site_abbr,
                tinnitus_Age=float(t.Age),
                control_Age=float(c.Age),
                age_difference=float(age_gap[t_row, c_row]),
                tinnitus_PTA4=float(t.PTA_AVE),
                control_PTA4=float(c.PTA_AVE),
                PTA4_difference=float(pta_gap[t_row, c_row]),
                cross_site=bool(t.site != c.site),
                distance=float(cost[t_row, c_row]),
                age_caliper=5.0,
                PTA4_caliper=5.0,
            )
        )
    pairs = pd.DataFrame(records)
    keep = set(pairs.tinnitus_id) | set(pairs.control_id)
    matched = cohort[cohort.participant_id.isin(keep)].copy()
    pair_id = {
        int(pid): row.pair_id
        for row in pairs.itertuples()
        for pid in (row.tinnitus_id, row.control_id)
    }
    matched["pair_id"] = matched.participant_id.map(pair_id)
    assert len(matched) == 2 * len(rows) and int(matched.Group.sum()) == len(rows)
    return matched, pairs


def allocate_matched(pairs, d):
    """Allocate intact pairs across five clinically balanced folds."""
    n = len(pairs)
    targets = np.array([40, 40, 40, 40, 39])
    lookup = d.set_index("participant_id")
    t = lookup.loc[pairs.tinnitus_id]
    c = lookup.loc[pairs.control_id]
    features = []
    weights = []
    hard = []
    for group, frame in [("Tinnitus", t), ("Control", c)]:
        gender = (frame.Gender.to_numpy() == 2).astype(float)
        hard.append(
            (
                group + "_Gender2",
                gender,
                int(gender.sum()) // 5,
                (int(gender.sum()) + 4) // 5,
            )
        )
        for variable in ["Age", "PTA_AVE"]:
            v = frame[variable].to_numpy(float)
            z = (v - v.mean()) / v.std(ddof=1)
            features.extend([z, z * z])
            weights.extend([4.0, 2.0])
            cut = np.quantile(v, [1 / 3, 2 / 3])
            bins = np.digitize(v, cut)
            for j in range(3):
                features.append((bins == j).astype(float))
                weights.append(1.0)
        for site in SITES:
            v = (frame.site.to_numpy() == site).astype(float)
            features.append(v)
            weights.append(0.25)
            hard.append((group + "_" + site + "_minimum", v, 2, n))
    z = np.array(features).T
    nf = z.shape[1]
    nx = n * 5
    nv = nx + nf * 5
    ri = []
    ci = []
    vv = []
    lo = []
    hi = []

    def constraint(indices, values, lower, upper):
        r = len(lo)
        ri.extend([r] * len(indices))
        ci.extend(indices)
        vv.extend(values)
        lo.append(lower)
        hi.append(upper)

    for i in range(n):
        constraint(list(range(5 * i, 5 * i + 5)), [1] * 5, 1, 1)
    for f, target in enumerate(targets):
        constraint(list(range(f, nx, 5)), [1] * n, int(target), int(target))
    for label, v, l, u in hard:
        ii = np.flatnonzero(v)
        for f in range(5):
            constraint((5 * ii + f).tolist(), v[ii].tolist(), l, u)
    for j in range(nf):
        ii = np.flatnonzero(z[:, j])
        values = z[ii, j]
        for f, target in enumerate(targets):
            s = nx + 5 * j + f
            expected = float(target * z[:, j].mean())
            constraint(
                (5 * ii + f).tolist() + [s], values.tolist() + [-1], -np.inf, expected
            )
            constraint(
                (5 * ii + f).tolist() + [s], values.tolist() + [1], expected, np.inf
            )
    obj = np.zeros(nv)
    obj[:nx] = np.random.default_rng(MATCHED_FOLD_SEED).random(nx) * 1e-10
    for j, weight in enumerate(weights):
        obj[nx + 5 * j : nx + 5 * j + 5] = weight / targets
    mat = coo_matrix((vv, (ri, ci)), shape=(len(lo), nv)).tocsr()
    ans = milp(
        obj,
        integrality=np.r_[np.ones(nx), np.zeros(nv - nx)],
        bounds=Bounds(np.zeros(nv), np.r_[np.ones(nx), np.full(nv - nx, np.inf)]),
        constraints=LinearConstraint(mat, np.array(lo), np.array(hi)),
        options=dict(mip_rel_gap=0.01),
    )
    assert ans.x is not None, "No feasible allocation; do not launch EEG analysis"
    assignment = np.rint(ans.x[:nx]).astype(int).reshape(n, 5)
    np.testing.assert_array_equal(assignment.sum(1), np.ones(n))
    np.testing.assert_array_equal(assignment.sum(0), targets)
    for label, v, l, u in hard:
        counts = v @ assignment
        assert (counts >= l - 1e-08).all() and (counts <= u + 1e-08).all(), label
    folds = assignment.argmax(1) + 1
    return folds


def generate_folds(full, matched, pairs, output):
    """Generate site/group-stratified and pair-preserving five-fold assignments."""
    full = full.sort_values(
        ["Group", "site", "participant_id"], ascending=[False, True, True]
    ).reset_index(drop=True)
    pairs = pairs.sort_values("pair_id").reset_index(drop=True)
    labels = (full.site.astype(str) + "|" + full.Group.astype(str)).to_numpy()
    full_folds = np.zeros(len(full), dtype=int)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=FULL_FOLD_SEED)
    for number, (_, test) in enumerate(splitter.split(np.zeros(len(full)), labels), 1):
        full_folds[test] = number
    full_table = full[["participant_id", "site", "Group"]].assign(fold=full_folds)
    folds = allocate_matched(pairs, matched)
    lookup = {
        int(pid): int(fold)
        for r, fold in zip(pairs.itertuples(), folds)
        for pid in (r.tinnitus_id, r.control_id)
    }
    matched_table = matched[["participant_id", "site", "Group", "pair_id"]].copy()
    matched_table["test_fold"] = matched_table.participant_id.map(lookup)
    if matched_table.test_fold.isna().any():
        raise ValueError("A matched participant has no fold assignment.")
    full_table.sort_values("participant_id").to_csv(
        output / "full_fold_assignments.csv", index=False
    )
    matched_table.to_csv(output / "matched_fold_assignments.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--carrier", choices=("bbn", "3kHz", "8kHz"), default="bbn")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--qc", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New folder for full, matched, pair, and cohort-flow CSVs",
    )
    args = parser.parse_args()
    metadata = pd.read_csv(args.metadata)
    qc = pd.read_csv(args.qc)
    full, flow = prepare_full(metadata, qc, args.carrier)
    matched, pairs = prepare_matched(full)
    flow.append(flow_row("matched_cohort", matched, len(full), len(pairs)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(exist_ok=False)
    if args.carrier == "bbn":
        generate_folds(full, matched, pairs, args.output)
    full.to_csv(args.output / "full_clinical.csv", index=False)
    matched.to_csv(args.output / "matched_clinical.csv", index=False)
    pairs.to_csv(args.output / "matched_pairs.csv", index=False)
    pd.DataFrame(flow).to_csv(args.output / "cohort_flow.csv", index=False)
    print(
        f"{args.carrier}: {len(full)} full-cohort participants, {len(pairs)} matched pairs in {args.output}"
    )


if __name__ == "__main__":
    main()
