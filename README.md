# TIDE-cGPIAS

Analysis of gap-mediated inhibition of cortical sound-evoked responses in the
multicenter TIDE study. The workflow prepares EEG epochs and evoked responses,
constructs analysis cohorts, and performs sensor- and source-level analyses.

## Structure

```text
TIDE-cGPIAS/
├── README.md
├── requirements.txt
├── 00_prepare_evokeds.py
├── 01_prepare_analysis.py
├── 02_sensor_analysis.py
├── 03_source_analysis.py
├── _pipeline.py
└── src/
    ├── 01_prepare_clinical_data.py
    ├── 02_check_session_quality.py
    ├── 03_prepare_cohorts.py
    ├── 04_extract_sensor_waveforms.py
    ├── 05_run_sensor_cluster_permutations.py
    ├── 06_calculate_sensor_results.py
    ├── 07_source_noise_covariance.py
    ├── 08_reconstruct_source_signals.py
    ├── 09_calculate_source_inhibition.py
    ├── 10_run_bbn_source_permutations.py
    ├── 11_calculate_source_results.py
    ├── analysis_core.py
    ├── estimate_noise_covariance.py
    └── tfce_engine.py
```

## Upstream preprocessing

Raw EEG preprocessing and epoch creation are provided by
[TIDE-EEG](https://github.com/TIDEConsortium/TIDE-EEG). The scripts
`preprocess.py` and `process.py` are available in its
[src directory](https://github.com/TIDEConsortium/TIDE-EEG/tree/main/src)
and support the `gpias` paradigm. Follow the upstream GPIAS instructions for
block order and trigger definition. The resulting input filename is
`epochs-gpias.fif`.

Download TIDE-EEG separately to process raw recordings using its published
[preprocessing, processing, and trigger configurations](https://github.com/TIDEConsortium/TIDE-EEG/tree/main/config).

Preprocessing and processing options are configured in the upstream YAML files
and supplied through `--config_file`.

## Installation

Use Python 3.10–3.13.

```bash
cd TIDE-cGPIAS
python -m pip install -r requirements.txt
```

Sensor and source inference require FSL with `fsl-randomise` version `2203.3`.
Supply the installation directory containing `bin/randomise` through
`--fsl-root`. Source inference validates its permutation calculations against
the native FSL executable.

## Workflow

Use a new output directory for each phase. All example paths are placeholders.

### 00 — EEG preparation

All six sites use the same input layout:

```text
input_epochs/<site>/Epochs/<subject>/epochs-gpias.fif
```

Site folders are `2_dublin`, `3_ghent`, `4_Illinois`, `5_regensburg`,
`6_tuebingen`, and `7_zuerich`. Subject folders use unique numeric identifiers
matching `study_id` in the clinical master file.

```bash
python 00_prepare_evokeds.py \
  --data-root /path/to/input_epochs \
  --output /path/to/results/eeg
```

This phase prepares the 64-channel target layout, applies average referencing,
and computes condition averages. Outputs include:

```text
eeg/<site>/interpolated_epochs_avgref/<subject>/epochs-gpias-interp-avgref.fif
eeg/<site>/evokeds/<subject>/evoked-gpias-interp-avgref.fif
eeg/Evokeds/<subject>/evoked-gpias-interp-avgref.fif
```

The combined collection includes all prepared participants. Clinical and
cohort selection occurs in phase 01. Use `--sites 2_dublin` to select a site or
`--skip-collection` to save site-level outputs only.

### 01 — Clinical preparation and cohorts

```bash
python 01_prepare_analysis.py \
  --master /path/to/TiDe_data_FINAL_v2.csv \
  --evokeds /path/to/results/eeg/Evokeds \
  --output /path/to/results/prepared
```

This phase prepares clinical metadata, evaluates pulse-only N100 signal quality,
and constructs full and age/hearing-threshold-matched cohorts for BBN, 3 kHz,
and 8 kHz.

The clinical master CSV requires `study_id`, `Site.x`, `Group`, `esit_a1`,
`intro_gender`, `PTA4_ALE`, `PTA4_ARE`, and `THI_SCORE`. Participant identifiers
must match the evoked-response folders.

### 02 — Sensor analysis

```bash
python 02_sensor_analysis.py \
  --prepared /path/to/results/prepared \
  --evokeds /path/to/results/eeg/Evokeds \
  --fsl-root /path/to/fsl \
  --output /path/to/results/sensor
```

Sensor analysis covers all three carriers and both cohorts. Inhibition ratios
are calculated as `100 × (1 − |GP| / |PO|)` from signed window means followed by
absolute values. Separate PO and GP negative peaks are selected for each
electrode within 60–140 ms, using ±20 ms extraction windows. BBN full-cohort
windows use the pooled reference population before the PTA4 exclusion;
participants with PTA4 >90 dB in either ear contribute only to these reference
windows and are excluded from statistical analyses. Matched-cohort windows use
the matched participants.

BBN effects use Group, Gender, Site, linear Age, and linear PTA4 covariates.
Eligibility requires PO amplitude >0.1 µV, followed by electrode-specific
lower-tail 3×IQR filtering within each group. Negative clusters contain at least
two connected electrodes, with a one-sided forming threshold of p <0.05. Cluster
mass is the sum of negative t-statistic magnitudes; inference uses 5,000 FSL
permutations with maximum-cluster correction across the 41-electrode search.

BBN results include overall and site-specific effects, leave-one-site-out estimates, 
and five-fold held-out estimates. Full-cohort folds are stratified by site and 
group (seed `3962423126`). Matched folds retain whole pairs and balance gender, 
site, age, and hearing thresholds using mixed-integer optimization (seed `2026101691`, 
relative gap target `0.01`).

LOSO and five-fold analyses estimate peak windows, eligibility thresholds,
electrode clusters, and nuisance-adjustment coefficients using training
participants only. Benjamini–Hochberg correction is applied within each cohort
and held-out analysis type.


### 03 — Source analysis

```bash
python 03_source_analysis.py \
  --prepared /path/to/results/prepared \
  --data-root /path/to/results/eeg \
  --evokeds /path/to/results/eeg/Evokeds \
  --forward /path/to/forward-model.fif \
  --anatomy /path/to/anatomy \
  --sensor /path/to/results/sensor \
  --fsl-root /path/to/fsl \
  --output /path/to/results/source
```

Source analysis covers the BBN full cohort. Use the epochs and evokeds from the 
same preparation run. Statistical inference uses 5,000 synchronized Freedman–Lane 
permutations with cortical threshold-free cluster enhancement (TFCE) and family-wise 
error correction across both hemispheres. Maximum-t correction is included as a sensitivity analysis.

Supply an EEG64 forward solution for the fsaverage ico5 cortical source space
through `--forward`. The `--anatomy` directory must contain:

```text
anatomy/
├── fsaverage-ico-5-src.fif
├── adjacency.npz
├── vertex_coordinates.npz
├── lh.aparc.annot
├── rh.aparc.annot
├── lh.inflated
├── rh.inflated
├── lh.curv
├── rh.curv
├── lh.pial
└── rh.pial
```

The adjacency matrix and vertex coordinates must match the vertex order of the 
forward solution. The coordinate archive must contain `hemi` (0 for left, 1 for 
right) and `surface_vertex` arrays. All surfaces and annotations must correspond 
to the same fsaverage anatomy.


The phase runners execute the numbered scripts in `src/`. Most individual
steps expose `--help`; source steps 10–11 use the environment initialized by
`03_source_analysis.py`.
