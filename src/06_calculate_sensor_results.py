"""Calculate BBN sensor effects and held-out results from the current cohorts."""

from pathlib import Path
import argparse
import os
import sys

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from analysis_core import (
    a20_extract,
    clusters,
    effect,
    electrode_fits,
    fit,
    group_iqr_mask,
    roi_scores,
)

EFFECT_COLUMNS = [
    "Group_beta_pp",
    "SE_pp",
    "CI95_lower_pp",
    "CI95_upper_pp",
    "adjusted_d",
    "residual_RMSE",
    "residual_df",
    "p_negative_one_sided",
    "p_two_sided",
]


class CaseNotEstimable(ValueError):
    """The selected observations cannot support the requested model."""


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def design(frame, train):
    """Construct the covariate design using training-site levels."""
    levels = sorted(frame.iloc[train].site.unique())
    x = np.column_stack(
        [
            np.ones(len(frame)),
            frame.Gender.eq(2),
            frame.Age,
            frame.PTA_AVE,
            *[frame.site.eq(site) for site in levels[1:]],
            frame.Group,
        ]
    ).astype(float)
    if len(train) <= x.shape[1] or np.linalg.matrix_rank(x[train]) != x.shape[1]:
        raise CaseNotEstimable(
            "Training observations do not support the covariate design."
        )
    return x


def prepare_case(wave, frame, train, test):
    """Extract amplitudes and eligibility thresholds using training data."""
    lookup = {int(pid): i for i, pid in enumerate(wave["ids"])}
    rows = np.array([lookup[int(pid)] for pid in frame.participant_id])
    x = design(frame, train)
    signed, po, gp, ir, valid, windows = a20_extract(wave, rows, train)
    groups = frame.Group.to_numpy(int)
    for group in (0, 1):
        selected = train[groups[train] == group]
        if not len(selected) or not valid[selected].any(axis=0).all():
            raise CaseNotEstimable(
                "A training group has no eligible observations at an electrode."
            )
    mask = group_iqr_mask(ir, valid, groups, train)
    a = dict(
        ids=frame.participant_id.to_numpy(int),
        names=wave["names"],
        adjacency=wave["adjacency"],
        Group=groups,
        site=frame.site.to_numpy(dtype=str),
        X=x,
        train=train,
        test=test,
        IR=ir,
        PO=po,
        GP=gp,
        signed_PO=signed[0],
        signed_GP=signed[1],
        PO_valid=valid,
        mask=mask,
    )
    return a, windows


def load_folds(frame, path, matched=False):
    """Read cohort five-fold assignments and validate participant alignment."""
    table = pd.read_csv(path)
    column = "fold" if "fold" in table else "test_fold"
    if "participant_id" not in table or column not in table:
        raise ValueError("Fold CSV requires participant_id and fold (or test_fold).")
    if not table.participant_id.is_unique or set(table.participant_id) != set(
        frame.participant_id
    ):
        raise ValueError("Fold assignments must match the cohort exactly.")
    table = table.set_index("participant_id").loc[frame.participant_id]
    assignment = pd.to_numeric(table[column], errors="raise").to_numpy()
    if not np.isfinite(assignment).all() or set(assignment) != {1, 2, 3, 4, 5}:
        raise ValueError("Fold labels must be integers 1 through 5.")
    if "Group" in table and not np.array_equal(
        table.Group.to_numpy(), frame.Group.to_numpy()
    ):
        raise ValueError("Fold assignment group labels disagree with the cohort.")
    for site_column in ("site", "Site"):
        if site_column in table and not np.array_equal(
            table[site_column].astype(str).to_numpy(), frame.site.astype(str).to_numpy()
        ):
            raise ValueError("Fold assignment site labels disagree with the cohort.")
    if matched:
        if "pair_id" not in frame or frame.pair_id.isna().any():
            raise ValueError("Matched cohorts require complete pair identifiers.")
        pairs = frame.groupby("pair_id")
        if not pairs.size().eq(2).all() or not pairs.Group.sum().eq(1).all():
            raise ValueError(
                "Each matched pair must contain one participant from each group."
            )
        check = frame[["pair_id"]].assign(fold=assignment)
        if not check.groupby("pair_id").fold.nunique().eq(1).all():
            raise ValueError("Folds must keep each matched pair together.")
    return [np.flatnonzero(assignment == number) for number in range(1, 6)]


def validate_training(a):
    """Check that each electrode has an estimable training model."""
    for column in range(len(a["names"])):
        rows = a["train"][a["mask"][a["train"], column]]
        if (
            len(rows) <= a["X"].shape[1]
            or np.linalg.matrix_rank(a["X"][rows]) != a["X"].shape[1]
        ):
            raise CaseNotEstimable(
                "An electrode has insufficient eligible training observations."
            )


def permutation_rows(a, components, cluster_folder, cohort):
    """Calculate full-cohort cluster probabilities from the current permutation bank."""
    bank = load(cluster_folder / "permutation_bank.npz")
    maxima = bank["maximum_cluster_mass"]
    if maxima.shape != (5000,) or not np.isfinite(maxima).all():
        raise ValueError("Expected 5,000 finite permutation maxima.")
    return [
        dict(
            cohort=cohort,
            cluster=number,
            electrodes=", ".join(a["names"][indices]),
            extent=len(indices),
            mass=mass,
            corrected_p=(1 + int((maxima >= mass).sum())) / (len(maxima) + 1),
            exceedances=int((maxima >= mass).sum()),
            permutations=len(maxima),
        )
        for number, (indices, mass) in enumerate(components, 1)
    ]


def site_effects(a, scores, rows, cohort):
    """Estimate overall and site-specific adjusted group effects."""
    x = a["X"][rows]
    records = [
        dict(
            cohort=cohort,
            site="overall",
            status="ok",
            N=len(rows),
            **effect(fit(scores[rows], x)),
        )
    ]
    levels = sorted(set(a["site"]))
    joint = np.column_stack([x, x[:, 4:-1] * a["Group"][rows, None]])
    if len(rows) <= joint.shape[1] or np.linalg.matrix_rank(joint) != joint.shape[1]:
        records.extend(
            dict(
                cohort=cohort,
                site=site,
                status="not_estimable",
                N=int(np.sum(a["site"][rows] == site)),
            )
            for site in levels
        )
        return records
    model = fit(scores[rows], joint)
    for site in levels:
        contrast = np.zeros(joint.shape[1])
        contrast[a["X"].shape[1] - 1] = 1
        if site != levels[0]:
            contrast[a["X"].shape[1] + levels[1:].index(site)] = 1
        records.append(
            dict(
                cohort=cohort,
                site=site,
                status="ok",
                N=int(np.sum(a["site"][rows] == site)),
                **effect(model, contrast),
            )
        )
    return records


def evaluate_case(a, meta, out):
    """Select a training cluster and estimate its group effect."""
    validate_training(a)
    folder = out / "data/cases" / meta["case"]
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder / "inputs.npz", **a)
    electrode, _ = electrode_fits(a)
    electrode.to_csv(folder / "electrode_results.csv", index=False)
    components = clusters(
        electrode.OLS_t.to_numpy(), electrode.cutoff.to_numpy(), a["adjacency"]
    )
    definition = {**meta, "training_N": len(a["train"]), "test_N": len(a["test"])}
    if not components:
        definition["status"] = "no_training_cluster"
        return definition, None, [], None, components
    indices, mass = components[0]
    scores, counts = roi_scores(a, indices)
    training_rows = a["train"][np.isfinite(scores[a["train"]])]
    if (
        len(training_rows) <= a["X"].shape[1]
        or np.linalg.matrix_rank(a["X"][training_rows]) != a["X"].shape[1]
    ):
        raise CaseNotEstimable(
            "The training ROI scores do not support the covariate design."
        )
    training = fit(scores[training_rows], a["X"][training_rows])
    selection = {
        **meta,
        "electrodes": ", ".join(a["names"][indices]),
        "extent": len(indices),
        "mass": mass,
    }
    if meta["kind"] == "full":
        definition["status"] = "ok"
        return (
            definition,
            selection,
            site_effects(a, scores, training_rows, meta["cohort"]),
            None,
            components,
        )
    test = a["test"][np.isfinite(scores[a["test"]])]
    nuisance_columns = 4 if meta["kind"] == "LOSO" else a["X"].shape[1] - 1
    nuisance = np.einsum(
        "ni,i->n", a["X"][test, :nuisance_columns], training["beta"][:nuisance_columns]
    )
    adjusted = scores[test] - nuisance
    np.savez_compressed(
        folder / "heldout_scores.npz",
        ids=a["ids"][test],
        raw_ROI_IR=scores[test],
        training_nuisance=nuisance,
        adjusted_IR=adjusted,
        Group=a["Group"][test],
        available_electrodes=counts[test],
    )
    heldout_design = np.column_stack([np.ones(len(test)), a["Group"][test]])
    if len(test) <= 2 or np.linalg.matrix_rank(heldout_design) != 2:
        definition["status"] = "not_estimable"
        result = {
            **meta,
            "status": "not_estimable",
            "N": len(test),
            "reason": "Insufficient eligible held-out observations in both groups.",
        }
    else:
        definition["status"] = "ok"
        result = {
            **meta,
            "status": "ok",
            "N": len(test),
            **effect(fit(adjusted, heldout_design)),
        }
    return definition, selection, [], result, components


def run_analysis(args):
    """Use study assignments to generate case inputs and sensor result tables."""
    wave = load(args.waveforms)
    if len(wave["names"]) != 41 or wave["adjacency"].shape != (41, 41):
        raise ValueError("Expected the 41-electrode sensor layout.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    definitions, selections, overall, heldout, probabilities, assignments = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for cohort, cluster_folder in [
        ("full", args.full_cluster),
        ("matched", args.matched_cluster),
    ]:
        data = load(cluster_folder / "features_design_masks.npz")
        clinical = pd.read_csv(args.prepared / f"cohorts_bbn/{cohort}_clinical.csv")
        if not clinical.participant_id.is_unique or set(clinical.participant_id) != set(
            data["ids"]
        ):
            raise ValueError(
                "Clinical and sensor participant identifiers do not agree."
            )
        frame = clinical.set_index("participant_id").loc[data["ids"]].reset_index()
        if not np.array_equal(frame.Group.to_numpy(int), data["Group"]):
            raise ValueError("Clinical and sensor group labels do not agree.")
        if not np.array_equal(frame.site.to_numpy(dtype=str), data["site"]):
            raise ValueError("Clinical and sensor site labels do not agree.")
        if not set(frame.participant_id).issubset(set(wave["ids"])):
            raise ValueError("A cohort participant has no waveform.")
        if cohort == "full" and set(frame.participant_id) != set(wave["analysis_ids"]):
            raise ValueError(
                "Waveform analysis IDs must match the full clinical cohort."
            )
        all_rows = np.arange(len(frame))
        cases = [("full", "", all_rows, np.array([], int))]
        for site in sorted(frame.site.unique()):
            test = np.flatnonzero(frame.site.eq(site).to_numpy())
            cases.append(("LOSO", site, np.setdiff1d(all_rows, test), test))
        folds = load_folds(
            frame,
            args.prepared / f"cohorts_bbn/{cohort}_fold_assignments.csv",
            matched=cohort == "matched",
        )
        for number, test in enumerate(folds, 1):
            cases.append(("5-fold", str(number), np.setdiff1d(all_rows, test), test))
        for kind, slot, train, test in cases:
            dataset = (
                cohort
                if kind == "full"
                else (f"{cohort}_loso" if kind == "LOSO" else f"{cohort}_5fold")
            )
            key = cohort if kind == "full" else f"{dataset}_{slot}"
            meta = dict(case=key, cohort=cohort, kind=kind, dataset=dataset, slot=slot)
            training_set = set(train)
            assignments.extend(
                dict(
                    case=key,
                    participant_id=int(frame.participant_id.iloc[index]),
                    role="training" if index in training_set else "heldout",
                )
                for index in all_rows
            )
            try:
                if kind == "full":
                    a = dict(data, train=train, test=test)
                    windows = pd.read_csv(cluster_folder / "amplitude_windows.csv")
                else:
                    a, windows = prepare_case(wave, frame, train, test)
                definition, selected, site_rows, result, components = evaluate_case(
                    a, meta, out
                )
                if kind == "full":
                    probabilities.extend(
                        permutation_rows(a, components, cluster_folder, cohort)
                    )
                pd.DataFrame(windows).to_csv(
                    out / "data/cases" / key / "amplitude_windows.csv", index=False
                )
                if selected is not None:
                    selections.append(selected)
                overall.extend(site_rows)
                if kind != "full":
                    heldout.append(
                        result
                        if result is not None
                        else {**meta, "status": definition["status"], "N": len(test)}
                    )
            except CaseNotEstimable as exc:
                definition = {
                    **meta,
                    "training_N": len(train),
                    "test_N": len(test),
                    "status": "not_estimable",
                    "reason": str(exc),
                }
                if kind != "full":
                    heldout.append(
                        {
                            **meta,
                            "status": "not_estimable",
                            "N": len(test),
                            "reason": str(exc),
                        }
                    )
            definitions.append(definition)
            print(f"{key}: {definition['status']}", flush=True)
    results = out / "results"
    results.mkdir()
    heldout_table = pd.DataFrame(
        heldout,
        columns=[
            "case",
            "cohort",
            "kind",
            "dataset",
            "slot",
            "status",
            "N",
            "reason",
            *EFFECT_COLUMNS,
        ],
    )
    heldout_table["q"] = np.nan
    valid = heldout_table.status.eq("ok") & np.isfinite(
        heldout_table.p_negative_one_sided
    )
    for _, subset in heldout_table.loc[valid].groupby(["cohort", "kind"]):
        heldout_table.loc[subset.index, "q"] = multipletests(
            subset.p_negative_one_sided, method="fdr_bh"
        )[1]
    heldout_table.to_csv(results / "heldout_and_LOSO_effects.csv", index=False)
    pd.DataFrame(
        overall, columns=["cohort", "site", "status", "N", *EFFECT_COLUMNS]
    ).to_csv(results / "overall_and_site_effects.csv", index=False)
    pd.DataFrame(
        selections,
        columns=[
            "case",
            "cohort",
            "kind",
            "dataset",
            "slot",
            "electrodes",
            "extent",
            "mass",
        ],
    ).to_csv(results / "selected_training_clusters.csv", index=False)
    pd.DataFrame(
        probabilities,
        columns=[
            "cohort",
            "cluster",
            "electrodes",
            "extent",
            "mass",
            "corrected_p",
            "exceedances",
            "permutations",
        ],
    ).to_csv(results / "cluster_permutation_results.csv", index=False)
    pd.DataFrame(definitions).to_csv(out / "case_definitions.csv", index=False)
    pd.DataFrame(assignments).to_csv(out / "participant_assignments.csv", index=False)
    return definitions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--waveforms", required=True, type=Path)
    parser.add_argument("--full-cluster", required=True, type=Path)
    parser.add_argument("--matched-cluster", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run_analysis(parser.parse_args())


if __name__ == "__main__":
    main()
