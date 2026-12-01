"""Run BBN source permutation inference with cortical TFCE."""

from pathlib import Path
import os, sys, json, hashlib, shutil, time, argparse, subprocess, platform

sys.dont_write_bytecode = True
P = Path(os.environ["GPIAS_SOURCE_OUTPUT_ROOT"])
for key in [
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[key] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(P / "runtime_cache/numba")
os.environ["MPLCONFIGDIR"] = str(P / "runtime_cache/matplotlib")
os.environ["XDG_CACHE_HOME"] = str(P / "runtime_cache/xdg")
import numpy as np, pandas as pd, nibabel as nib, scipy, mne
from scipy.sparse import load_npz, coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import gammaln
from numba import njit, prange, set_num_threads
from tfce_engine import positive_tfce

ROOT = Path(os.environ["GPIAS_SOURCE_INPUT_ROOT"])
GLM = ROOT / "source_Group_GLM_preparation"
CASE = "shared_PO__mean_abs"
PREFIX = Path(os.environ["GPIAS_FSL_ROOT"])
CLINICAL = Path(os.environ["GPIAS_BBN_FULL_CLINICAL"])
BANK = Path(os.environ["GPIAS_BBN_FSL_BANK"])
SITE_ABBR = {
    "dublin": "TCD",
    "ghent": "BCG",
    "illinois": "UIUC",
    "regensburg": "UR",
    "tuebingen": "UKT",
    "zuerich": "UZH",
}
SITE_ORDER = ["UIUC", "TCD", "BCG", "UZH", "UKT", "UR"]
RANDOM_DRAWS = 5000
TOTAL = RANDOM_DRAWS + 1
SEED = 2026101512
NATIVE_SEED = SEED


def dump(name, obj):
    f = P / name
    f.parent.mkdir(parents=True, exist_ok=True)
    temp = f.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(temp, f)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def mv(a, b):
    return np.einsum("ij,j->i", a, b, optimize=False)


def copy(src, dst):
    dst = P / dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        assert sha(src) == sha(dst)
    else:
        shutil.copy2(src, dst)


def progress(stage, completed, total, **kw):
    rec = dict(
        stage=stage,
        completed=completed,
        total=total,
        percentage=100 * completed / total,
        **kw,
    )
    dump("progress.json", rec)
    print(json.dumps(rec), flush=True)


def vest(name, array, contrast=False):
    f = P / name
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("w") as stream:
        stream.write(
            f"/NumWaves\t{array.shape[1]}\n"
            + (
                f"/NumContrasts\t{array.shape[0]}\n"
                if contrast
                else f"/NumPoints\t{array.shape[0]}\n"
            )
            + "\n/Matrix\n"
        )
        np.savetxt(stream, array, fmt="%.17g")


def image(name, values):
    f = P / name
    f.parent.mkdir(parents=True, exist_ok=True)
    assert not f.exists()
    nib.save(nib.Nifti1Image(np.asarray(values), np.eye(4)), str(f))


def arrays():
    data = pd.read_csv(P / "inputs/clinical_cohort.csv")
    dm = pd.read_csv(P / "inputs/full_Group_design.csv")
    np.testing.assert_array_equal(dm.Subject_id, data.Subject_id)
    x = dm.drop(columns="Subject_id").to_numpy(float)
    y = np.load(P / "inputs/IR_filtered.npy", mmap_mode="r")
    mask = np.isfinite(y)
    assert x.shape == (len(data), 10) and y.shape[0] == len(data) and y.shape[1] > 0
    assert mask.any(1).all()
    return data, x, y, mask


def prepare():
    if (P / "PREPARED.json").exists():
        return
    assert not (
        P / "configuration.json"
    ).exists(), "Incomplete preparation: inspect before resuming."
    geometry_root = Path(os.environ["GPIAS_SOURCE_GEOMETRY_REFERENCE_ROOT"])
    cohort = pd.read_csv(CLINICAL)
    assert cohort.participant_id.is_unique
    ids = cohort.participant_id.to_numpy(int)
    group = cohort.Group.to_numpy(int)
    site = cohort.site.to_numpy(str)
    source = pd.read_csv(GLM / "inputs/clinical_cohort.csv")
    source_design = pd.read_csv(GLM / "inputs/full_Group_design.csv")
    np.testing.assert_array_equal(source_design.Subject_id, source.Subject_id)
    assert len(source) == len(ids) and set(source.Subject_id) == set(ids)
    rows = source.set_index("Subject_id").index.get_indexer(ids)
    assert np.all(rows >= 0) and len(np.unique(rows)) == len(ids)
    data = source.iloc[rows].reset_index(drop=True)
    x = source_design.drop(columns="Subject_id").to_numpy(float)[rows]
    np.testing.assert_array_equal(data.Subject_id, ids)
    np.testing.assert_array_equal(data.Group.eq("T").to_numpy(int), group)
    np.testing.assert_array_equal(data.site.to_numpy(), site)
    display = data.site.map(SITE_ABBR)
    assert display.notna().all()
    if "site_abbr" in data:
        np.testing.assert_array_equal(data.site_abbr, display)
    data["site_abbr"] = display
    np.testing.assert_array_equal(data.Gender.eq(2).to_numpy(int), x[:, 1])
    np.testing.assert_allclose(data.Age, x[:, 2], atol=0, rtol=0)
    np.testing.assert_allclose(data.PTA_AVE, x[:, 3], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(x[:, -1], group)
    names = [name for name in source_design.columns if name != "Subject_id"]
    assert names == [
        "Intercept",
        "Gender==2",
        "Age",
        "PTA4",
        "Site_BCG",
        "Site_UIUC",
        "Site_UR",
        "Site_UKT",
        "Site_UZH",
        "Group_Tinnitus_minus_Control",
    ]
    sensor_config = json.loads((BANK.parent / "configuration.json").read_text())
    assert (
        sensor_config["carrier"],
        sensor_config["cohort"],
        sensor_config["seed"],
    ) == ("bbn", "full", SEED)
    with np.load(BANK.parent / "features_design_masks.npz") as sensor:
        np.testing.assert_array_equal(sensor["ids"], ids)
        np.testing.assert_allclose(sensor["X"], x, atol=1e-12, rtol=0)
    (P / "inputs").mkdir()
    data.to_csv(P / "inputs/clinical_cohort.csv", index=False)
    pd.DataFrame(x, columns=names).assign(Subject_id=ids).to_csv(
        P / "inputs/full_Group_design.csv", index=False
    )
    pd.DataFrame(x[:, :-1], columns=names[:-1]).assign(Subject_id=ids).to_csv(
        P / "inputs/linear_nuisance_design.csv", index=False
    )
    np.save(P / "inputs/source_to_sensor_row_indices.npy", rows)
    for name in ["IR_filtered.npy", "IR_unfiltered.npy", "reduced_residuals.npy"]:
        a = np.load(GLM / "results" / CASE / name, mmap_mode="r")
        np.save(P / "inputs" / name, a[rows])
    for name in ["group_vertex_IQR_fences.csv", "vertexwise_Group_GLM.csv"]:
        copy(GLM / "results" / CASE / name, "inputs/" + name)
    for name in ["peak_latencies.csv", "covariate_coding.json"]:
        copy(GLM / "inputs" / name, "inputs/" + name)
    for name in [
        "adjacency.npz",
        "vertex_coordinates.npz",
        "lh.aparc.annot",
        "rh.aparc.annot",
    ]:
        copy(GLM / "inputs/anatomy" / name, "inputs/anatomy/" + name)
    for name in [
        "fsaverage-ico-5-src.fif",
        "lh.inflated",
        "rh.inflated",
        "lh.curv",
        "rh.curv",
        "lh.pial",
        "rh.pial",
    ]:
        candidates = [geometry_root / "inputs/anatomy" / name, geometry_root / name]
        source = next((path for path in candidates if path.is_file()), None)
        assert source is not None, (name, geometry_root)
        copy(source, "inputs/anatomy/" + name)
    copy(
        BANK.parent / "configuration.json",
        "provenance/BBN_sensor_FSL_configuration.json",
    )
    with np.load(BANK) as bank:
        permutations = bank["permutations"][:TOTAL].copy()
    if permutations.min() == 1:
        permutations -= 1
    assert permutations.shape == (TOTAL, len(ids))
    np.testing.assert_array_equal(permutations[0], np.arange(len(ids)))
    orders = np.argsort(permutations, axis=1).astype("int16")
    np.testing.assert_array_equal(
        np.sort(orders, axis=1), np.tile(np.arange(len(ids)), (TOTAL, 1))
    )
    assert len({row.tobytes() for row in orders}) == TOTAL
    assert np.any(site[orders[1:]] != site[None, :])
    np.save(P / "participant_donor_mappings.npy", orders)
    np.save(P / "FSL_model_row_permutations.npy", permutations)
    mask = np.isfinite(np.load(P / "inputs/IR_filtered.npy", mmap_mode="r"))
    assert mask.shape[0] == len(data) and mask.any(1).all()
    config = dict(
        status="BBN full-cohort source analysis using conventional FSL Freedman-Lane resampling",
        sensor_FSL_bank=str(BANK),
        source_input=str(GLM),
        case=CASE,
        N=len(data),
        T=int(data.Group.eq("T").sum()),
        C=int(data.Group.eq("C").sum()),
        vertices=mask.shape[1],
        extraction="Shared pooled PO absolute peak60-140ms, +/-20ms, mean(abs(source))",
        outcome="Source IR_fraction=1-GP_amp/PO_amp; beta and SE multiplied by100 for percentage-point reporting",
        source_filter="Source numerical denominator guard and separate-Group vertex-wise two-sided3IQR, fixed within draws",
        sensor_filter="Sensor analysis uses scalp PO>.1uV and lower-tail group 3IQR",
        full_model="Group + Gender + Site + linear Age + linear PTA4",
        reduced="Same nuisance terms excluding Group",
        model="Step09 design matrix in Step03 participant order, verified by ID against source covariates",
        contrast="Tinnitus minus Control, native+Group t; negative direction for source TFCE",
        statistic="Conventional OLS Group t",
        permutation_method="FSL randomise, default-U1 Freedman-Lane, subject-specific missing-location nuisance indicators",
        blocks="None: unrestricted synchronized participant-row permutations; Site remains a covariate",
        donor_bank="All5,000 random mappings plus identity from Step05 BBN full FSL bank",
        row_order_change="Source rows aligned to Step03 participant order; every outcome, mask, and covariate follows its participant ID",
        missing="Subject-specific exclusion indicators; reduced residuals zero-filled at excluded cells",
        native_check="101 configurations at14 source vertices; unrestricted FSL mappings match the Step05 bank prefix",
        random_draws=RANDOM_DRAWS,
        total_configurations=TOTAL,
        identity=True,
        seed=SEED,
        native_seed=NATIVE_SEED,
        TFCE=dict(
            start=0,
            step=0.2,
            E=0.5,
            H=2,
            implementation="MNE1.9.0 graph threshold-step, unit vertex extent, maximum over both hemispheres",
        ),
        primary="FL+TFCE",
        sensitivity="FL+maximum-t, maximum max(-Group_t,0) across both hemispheres",
        paired_realizations=True,
        sensor_spatial_statistic_difference="Sensor analysis reports electrode cluster mass; source analysis uses cortical TFCE",
        corrected_p="(1+5000 random maximum statistics >= observed vertex statistic)/5001",
        components="Connected components of vertices with corrected p<.05",
        stopping_rule="5,000 paired source configurations",
    )
    dump("configuration.json", config)
    data.groupby("site_abbr").agg(
        N=("Subject_id", "size"),
        T=("Group", lambda g: int((g == "T").sum())),
        C=("Group", lambda g: int((g == "C").sum())),
    ).loc[SITE_ORDER].reset_index().to_csv(P / "site_composition.csv", index=False)
    cross = float(np.mean(site[orders[1:]] != site[None, :]))
    dump(
        "permutation_structure.json",
        dict(
            blocks=1,
            movable_participants=len(data),
            unrestricted_across_sites=True,
            unrestricted_across_groups=True,
            log10_admissible_full_participant_permutations=float(
                gammaln(len(data) + 1) / np.log(10)
            ),
            cross_site_donor_proportion=cross,
            shared_mapping_every_vertex=True,
            donor_mapping_definition="orders[b,recipient] = donor participant; inverse of native design-row permutation",
        ),
    )
    vest("native_check/expanded_design.mat", np.column_stack([x, np.eye(len(data))]))
    contrast = np.zeros((1, x.shape[1] + len(data)))
    contrast[0, x.shape[1] - 1] = 1
    vest("native_check/Group.con", contrast, True)
    dump(
        "software_versions.json",
        dict(
            python=sys.version,
            platform=platform.platform(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pandas=pd.__version__,
            mne=mne.__version__,
            nibabel=nib.__version__,
            native_randomise_SHA256=sha(PREFIX / "bin/randomise"),
        ),
    )
    dump(
        "PREPARED.json",
        dict(
            passed=True,
            N=len(data),
            eligible_observations=int(mask.sum()),
            all_IDs_unique=data.Subject_id.is_unique,
            all_source_vertices=mask.shape[1],
            model_full_rank=int(np.linalg.matrix_rank(x)),
        ),
    )


def native_check():
    if (P / "NATIVE_CHECK.json").exists():
        assert json.loads((P / "NATIVE_CHECK.json").read_text())["passed"]
        return
    data, x, y, mask = arrays()
    raw = np.load(P / "inputs/IR_unfiltered.npy", mmap_mode="r")
    vertices = np.unique(
        np.r_[
            np.linspace(0, y.shape[1] - 1, 12, dtype=int),
            mask.sum(0).argmin(),
            mask.sum(0).argmax(),
        ]
    )
    np.save(P / "native_check/checked_vertices.npy", vertices)
    image(
        "native_check/IR.nii.gz",
        np.asarray(raw[:, vertices]).T[:, None, None, :].astype("float64"),
    )
    image(
        "native_check/exclusion_masks.nii.gz",
        (~mask[:, vertices]).T[:, None, None, :].astype("uint8"),
    )
    image("native_check/search_mask.nii.gz", np.ones((len(vertices), 1, 1), np.uint8))
    args = [
        str(PREFIX / "bin/randomise"),
        "-i",
        str(P / "native_check/IR.nii.gz"),
        "-o",
        str(P / "native_check/run"),
        "-d",
        str(P / "native_check/expanded_design.mat"),
        "-t",
        str(P / "native_check/Group.con"),
        "--vxl=-" + str(x.shape[1] + 1),
        "--vxf=" + str(P / "native_check/exclusion_masks.nii.gz"),
        "-m",
        str(P / "native_check/search_mask.nii.gz"),
        "-n",
        "101",
        "-x",
        "--permout",
        "-P",
        "--seed=" + str(NATIVE_SEED),
        "-U",
        "1",
        "--norcmask",
    ]
    env = os.environ.copy()
    env["FSLDIR"] = str(PREFIX)
    env["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    env["PATH"] = str(PREFIX / "bin") + os.pathsep + env.get("PATH", "")
    dump(
        "native_check/command.json",
        dict(
            args=args, native_configurations=101, TFCE=False, technical_check_only=True
        ),
    )
    print(
        "Native conventional-FL implementation check started:101 configurations, fixed representative vertices",
        flush=True,
    )
    start = time.time()
    with (P / "native_check/randomise.log").open("x") as stream:
        proc = subprocess.Popen(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
        dump("native_check/process.json", dict(pid=proc.pid, started_unix=start))
        assert "-e" not in args and "-eb" not in args
        assert (
            proc.wait() == 0
        ), "Native FSL failed; inspect native_check/randomise.log."
    files = sorted((P / "native_check").glob("run_vox_perm*_tstat1.nii.gz"))
    assert len(files) == 101, len(files)
    actual = np.stack([np.asarray(nib.load(str(f)).dataobj).reshape(-1) for f in files])
    perms = np.loadtxt(P / "native_check/run_perm_tstat1.txt").astype(int)
    if perms.min() == 1:
        perms -= 1
    assert perms.shape == (101, len(data))
    np.testing.assert_array_equal(perms[0], np.arange(len(data)))
    np.testing.assert_array_equal(
        np.sort(perms, 1), np.tile(np.arange(len(data)), (101, 1))
    )
    site = data.site.to_numpy()
    assert np.any(site[perms[1:]] != site[None, :])
    reference = np.load(P / "FSL_model_row_permutations.npy")
    np.testing.assert_array_equal(perms, reference[: len(perms)])
    donors = np.argsort(perms, axis=1)
    r0 = np.load(P / "inputs/reduced_residuals.npy", mmap_mode="r")
    estimated = np.empty_like(actual, dtype=float)
    total_zero = total_assignments = 0
    for j, v in enumerate(vertices):
        keep = mask[:, v]
        ii = np.flatnonzero(keep)
        q, r = np.linalg.qr(x[keep], mode="reduced")
        df = len(ii) - 10
        zeros = np.where(mask[:, v], r0[:, v], 0.0)
        yy = zeros[donors[:, ii]].T
        proj = np.einsum("ni,nb->ib", q, yy, optimize=False)
        rr = yy - np.einsum("ni,ib->nb", q, proj, optimize=False)
        sse = np.einsum("nb,nb->b", rr, rr)
        assert np.isfinite(sse).all() and (sse > 0).all()
        estimated[:, j] = -np.sign(r[-1, -1]) * proj[-1] / np.sqrt(sse / df)
        total_zero += int((~mask[donors[1:, ii], v]).sum())
        total_assignments += donors[1:, ii].size
    error = float(np.max(np.abs(actual + estimated)))
    np.testing.assert_allclose(actual, -estimated, atol=5e-4, rtol=5e-4)
    observed_glm = pd.read_csv(P / "inputs/vertexwise_Group_GLM.csv")
    np.testing.assert_allclose(
        actual[0], observed_glm.OLS_t.to_numpy()[vertices], atol=5e-4, rtol=5e-4
    )
    np.savez_compressed(
        P / "native_check/native_vs_reconstructed_fields.npz",
        native_Group_t=actual,
        native_negative_Group_t=-actual,
        reconstructed_negative_Group_t=estimated,
        model_row_permutations=perms,
        donor_mappings=donors,
        vertices=vertices,
    )
    dump(
        "NATIVE_CHECK.json",
        dict(
            passed=True,
            software="FSL randomise2203.3, unrestricted default-U1 Freedman-Lane, setup_masks design",
            configurations=101,
            vertices=len(vertices),
            max_t_difference=error,
            observed_Group_statistics_match=True,
            participant_mappings_synchronized=True,
            native_mappings_match_sensor_FSL_bank=True,
            unrestricted_across_sites=True,
            cross_site_donor_proportion=float(
                np.mean(site[donors[1:]] != site[None, :])
            ),
            structural_zero_donor_fraction=total_zero / total_assignments,
            elapsed_seconds=time.time() - start,
        ),
    )
    print("Native-FSL equivalence passed; maximum t difference", error, flush=True)


@njit(cache=True, parallel=True)
def fields(qcache, rows, nvalid, df, sign_r, reduced_zero, orders):
    nb = orders.shape[0]
    nv = qcache.shape[0]
    out = np.empty((nb, nv), np.float64)
    for v in prange(nv):
        for b in range(nb):
            projections = np.zeros(10, np.float64)
            ss = 0.0
            for j in range(nvalid[v]):
                recipient = rows[v, j]
                donor = orders[b, recipient]
                value = reduced_zero[v, donor]
                ss += value * value
                for k in range(10):
                    projections[k] += qcache[v, j, k] * value
            for k in range(10):
                ss -= projections[k] * projections[k]
            out[b, v] = (
                -sign_r[v] * projections[9] / np.sqrt(ss / df[v]) if ss > 0 else np.nan
            )
    return out


def caches():
    cache = P / "runtime_cache"
    cache.mkdir(exist_ok=True)
    data, x, y, mask = arrays()
    nv = mask.shape[1]
    if (cache / "CACHE_COMPLETE.json").exists():
        return [
            np.load(cache / name, mmap_mode="r")
            for name in [
                "Q.npy",
                "rows.npy",
                "nvalid.npy",
                "df.npy",
                "sign_r.npy",
                "reduced_zero.npy",
            ]
        ]
    qcache = np.lib.format.open_memmap(
        cache / "Q.npy", mode="w+", dtype="float64", shape=(nv, len(data), 10)
    )
    qcache[:] = 0
    rows = np.zeros((nv, len(data)), np.int16)
    nvalid = mask.sum(0).astype(np.int16)
    df = nvalid - 10
    sign = np.empty(nv)
    reduced = np.load(P / "inputs/reduced_residuals.npy", mmap_mode="r")
    zero = np.where(mask, reduced, 0.0).T.copy()
    for v in range(nv):
        ii = np.flatnonzero(mask[:, v])
        q, r = np.linalg.qr(x[ii], mode="reduced")
        qcache[v, : len(ii)] = q
        rows[v, : len(ii)] = ii
        sign[v] = np.sign(r[-1, -1])
    qcache.flush()
    for name, array in [
        ("rows", rows),
        ("nvalid", nvalid),
        ("df", df),
        ("sign_r", sign),
        ("reduced_zero", zero),
    ]:
        np.save(cache / (name + ".npy"), array)
    dump(
        "runtime_cache/CACHE_COMPLETE.json",
        dict(passed=True, vertices=nv, full_rank=10),
    )
    return [
        np.load(cache / name, mmap_mode="r")
        for name in [
            "Q.npy",
            "rows.npy",
            "nvalid.npy",
            "df.npy",
            "sign_r.npy",
            "reduced_zero.npy",
        ]
    ]


def tfce_check(observed, adj, tfce):
    from mne.stats.cluster_level import _find_clusters

    _, scores = _find_clusters(
        observed, threshold=dict(start=0, step=0.2), tail=1, adjacency=coo_matrix(adj)
    )
    np.testing.assert_allclose(
        tfce(observed, adj.indptr, adj.indices), scores, atol=1e-9, rtol=1e-9
    )


def inference():
    if (P / "INFERENCE_COMPLETE.json").exists():
        return
    assert json.loads((P / "NATIVE_CHECK.json").read_text())["passed"]

    set_num_threads(6)
    cache = caches()
    orders = np.load(P / "participant_donor_mappings.npy")
    observed = fields(*cache, orders[:1])[0]
    observed_glm = pd.read_csv(P / "inputs/vertexwise_Group_GLM.csv")
    np.testing.assert_allclose(observed, -observed_glm.OLS_t, atol=1e-9, rtol=1e-9)
    adj = load_npz(P / "inputs/anatomy/adjacency.npz").tocsr()
    tfce_check(observed, adj, positive_tfce)
    obs_tfce = positive_tfce(observed, adj.indptr, adj.indices)
    native = np.load(P / "native_check/native_vs_reconstructed_fields.npz")
    fast = fields(*cache, native["donor_mappings"])[:, native["vertices"]]
    np.testing.assert_allclose(
        fast, native["native_negative_Group_t"], atol=5e-4, rtol=5e-4
    )
    paths = P / "results"
    paths.mkdir(exist_ok=True)
    maximum = np.full(TOTAL, np.nan)
    maximum_t = np.full(TOTAL, np.nan)
    done = 0
    if (P / "checkpoint.json").exists():
        done = json.loads((P / "checkpoint.json").read_text())["completed"]
        maximum = np.load(paths / "maximum_TFCE.npy")
        maximum_t = np.load(paths / "maximum_t.npy")
        maps = np.lib.format.open_memmap(
            paths / "negative_Group_t_all_configurations.npy", mode="r+"
        )
    else:
        maps = np.lib.format.open_memmap(
            paths / "negative_Group_t_all_configurations.npy",
            mode="w+",
            dtype="float32",
            shape=(TOTAL, len(observed)),
        )
    from concurrent.futures import ThreadPoolExecutor

    start = time.time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for begin in range(done, TOTAL, 50):
            end = min(TOTAL, begin + 50)
            tfield = fields(*cache, orders[begin:end])
            assert np.isfinite(tfield).all()
            maps[begin:end] = tfield.astype("float32")
            maximum_t[begin:end] = np.maximum(0.0, tfield.max(axis=1))
            maximum[begin:end] = list(
                pool.map(
                    lambda row: float(
                        positive_tfce(row, adj.indptr, adj.indices).max()
                    ),
                    tfield,
                )
            )
            maps.flush()
            np.save(paths / "maximum_TFCE.npy", maximum)
            np.save(paths / "maximum_t.npy", maximum_t)
            dump("checkpoint.json", dict(completed=end, total=TOTAL, seed=SEED))
            progress(
                "Source FL/TFCE configurations",
                end,
                TOTAL,
                elapsed_seconds=round(time.time() - start, 2),
            )
    np.testing.assert_allclose(maximum[0], obs_tfce.max(), atol=1e-9)
    p = (
        1 + RANDOM_DRAWS - np.searchsorted(np.sort(maximum[1:]), obs_tfce, side="left")
    ) / TOTAL
    assert (p >= 1 / TOTAL).all() and (p <= 1).all()
    p_mt = (
        1
        + RANDOM_DRAWS
        - np.searchsorted(
            np.sort(maximum_t[1:]), np.maximum(observed, 0.0), side="left"
        )
    ) / TOTAL
    out = observed_glm.copy()
    out["p_maximum_t_FWER"] = p_mt
    out["significant_maximum_t"] = p_mt < 0.05
    out["significant_both"] = (p < 0.05) & (p_mt < 0.05)
    out["TFCE_only"] = (p < 0.05) & (p_mt >= 0.05)
    out["maximum_t_only"] = (p >= 0.05) & (p_mt < 0.05)
    out["negative_Group_t"] = observed
    out["negative_TFCE"] = obs_tfce
    out["p_TFCE_FWER"] = p
    out["significant_TFCE"] = p < 0.05
    out.to_csv(paths / "vertexwise_FL_TFCE.csv", index=False)
    np.save(paths / "observed_TFCE.npy", obs_tfce)
    components = []
    active = np.flatnonzero(p < 0.05)
    from nibabel.freesurfer.io import read_annot

    parcel = np.empty(len(p), dtype=object)
    with np.load(P / "inputs/anatomy/vertex_coordinates.npz") as coordinates:
        hemi = coordinates["hemi"]
        surface = coordinates["surface_vertex"]
        for h, name in [(0, "lh"), (1, "rh")]:
            labels, _, names = read_annot(str(P / f"inputs/anatomy/{name}.aparc.annot"))
            vv = np.flatnonzero(hemi == h)
            for v in vv:
                label = labels[surface[v]]
                parcel[v] = (
                    (names[label].decode() if label >= 0 else "unknown") + "-" + name
                )
    if len(active):
        _, labels = connected_components(adj[active][:, active], directed=False)
        sets = [active[labels == label] for label in np.unique(labels)]
        sets.sort(key=lambda ix: (float(p[ix].min()), -len(ix)))
        for k, ix in enumerate(sets, 1):
            parcel_names, counts = np.unique(parcel[ix], return_counts=True)
            order = np.argsort(-counts, kind="stable")
            peak = int(ix[obs_tfce[ix].argmax()])
            components.append(
                dict(
                    component=k,
                    vertices=len(ix),
                    hemisphere=";".join(
                        sorted(set(np.where(hemi[ix] == 0, "lh", "rh")))
                    ),
                    minimum_corrected_vertex_p=float(p[ix].min()),
                    peak_vertex_idx=peak,
                    peak_surface_vertex=int(surface[peak]),
                    peak_DK_parcel=parcel[peak],
                    peak_Group_OLS_t=float(-observed[peak]),
                    peak_TFCE=float(obs_tfce[peak]),
                    mean_Group_beta_pp=float(out.beta_Group_pp.to_numpy()[ix].mean()),
                    median_adjusted_d=float(np.median(out.adjusted_d.to_numpy()[ix])),
                    parcel_vertex_counts="; ".join(
                        f"{parcel_names[j]} ({counts[j]})" for j in order
                    ),
                )
            )
    columns = [
        "component",
        "vertices",
        "hemisphere",
        "minimum_corrected_vertex_p",
        "peak_vertex_idx",
        "peak_surface_vertex",
        "peak_DK_parcel",
        "peak_Group_OLS_t",
        "peak_TFCE",
        "mean_Group_beta_pp",
        "median_adjusted_d",
        "parcel_vertex_counts",
    ]
    pd.DataFrame(components, columns=columns).to_csv(
        paths / "connected_components_DK.csv", index=False
    )
    data, _, _, mask = arrays()
    zero = np.load(P / "runtime_cache/reduced_zero.npy", mmap_mode="r")
    vv = np.arange(0, len(p), 257)
    r = zero[vv].T
    permuted = r[orders[1]]
    gram = np.einsum("ni,nj->ij", r, r, optimize=False)
    gramP = np.einsum("ni,nj->ij", permuted, permuted, optimize=False)
    np.testing.assert_allclose(gram, gramP, atol=1e-9, rtol=1e-9)
    donor_diagnostics = []
    for b in [1, 2, 3]:
        donor_diagnostics.append(float((mask & ~mask[orders[b]]).sum() / mask.sum()))
    nativeaudit = json.loads((P / "NATIVE_CHECK.json").read_text())
    result = dict(
        complete=True,
        method="Conventional FSL Freedman-Lane, unrestricted shared participant permutations, FSL missing-location nuisance indicators, source surface TFCE",
        N=len(data),
        T=int(data.Group.eq("T").sum()),
        C=int(data.Group.eq("C").sum()),
        vertices=len(p),
        eligible_observations=int(mask.sum()),
        random_draws=RANDOM_DRAWS,
        total_configurations=TOTAL,
        seed=SEED,
        minimum_corrected_vertex_p=float(p.min()),
        significant_vertices=int((p < 0.05).sum()),
        minimum_maximum_t_corrected_p=float(p_mt.min()),
        maximum_t_significant_vertices=int((p_mt < 0.05).sum()),
        maximum_t_LH=int(((p_mt < 0.05) & (hemi == 0)).sum()),
        maximum_t_RH=int(((p_mt < 0.05) & (hemi == 1)).sum()),
        significant_both=int(((p < 0.05) & (p_mt < 0.05)).sum()),
        TFCE_only=int(((p < 0.05) & (p_mt >= 0.05)).sum()),
        maximum_t_only=int(((p >= 0.05) & (p_mt < 0.05)).sum()),
        significant_LH=int(((p < 0.05) & (hemi == 0)).sum()),
        significant_RH=int(((p < 0.05) & (hemi == 1)).sum()),
        connected_components=len(components),
        components_gt100=sum(c["vertices"] > 100 for c in components),
        significant_vertices_nonnegative_Group_beta=int(
            ((p < 0.05) & (out.beta_Group_pp.to_numpy() >= 0)).sum()
        ),
        movable_participants=len(data),
        blocks=1,
        cross_site_donor_proportion=float(
            np.mean(data.site.to_numpy()[orders[1:]] != data.site.to_numpy()[None, :])
        ),
        structural_zero_donor_fraction_first3_draws=donor_diagnostics,
        native_equivalence_max_t_error=nativeaudit["max_t_difference"],
        elapsed_full_calculation_seconds=time.time() - start,
    )
    dump("INFERENCE_COMPLETE.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["prepare", "check", "inference", "all"], default="all"
    )
    args = parser.parse_args()
    prepare()
    if args.stage in ["check", "inference", "all"]:
        native_check()
    if args.stage in ["inference", "all"]:
        inference()


if __name__ == "__main__":
    main()
