# TIDE-cGPIAS

Analysis of gap-mediated inhibition of cortical sound-evoked
responses in the multicenter TIDE study.

## Preprocessing

Raw EEG preprocessing and epoch creation are provided by
[TIDE-EEG](https://github.com/TIDEConsortium/TIDE-EEG).
Follow the GPIAS preprocessing instructions to generate
`epochs-gpias.fif`.

## Installation

FSL (`fsl-randomise` 2203.3) are required.

```bash
python -m pip install -r requirements.txt
```

## Analysis workflow

Run the following scripts sequentially, replacing the example
paths with the corresponding local paths.

### 00 — EEG preparation

Input directory structure:

```text
input_epochs/<site>/Epochs/<subject>/epochs-gpias.fif
```

```bash
python 00_prepare_evokeds.py \
  --data-root /path/to/input_epochs \
  --output /path/to/results/eeg
```

Prepares interpolated, average-referenced epochs and
condition-specific evoked responses.

### 01 — Clinical preparation and cohort definition

```bash
python 01_prepare_analysis.py \
  --master /path/to/clinical_data.csv \
  --evokeds /path/to/results/eeg/Evokeds \
  --output /path/to/results/prepared
```

Prepares clinical data, evaluates EEG signal quality,
and constructs full and matched cohorts.


### 02 — Sensor-level analysis

```bash
python 02_sensor_analysis.py \
  --prepared /path/to/results/prepared \
  --evokeds /path/to/results/eeg/Evokeds \
  --fsl-root /path/to/fsl \
  --output /path/to/results/sensor
```

Calculates inhibition ratios for BBN, 3 kHz, and 8 kHz
carriers and performs cluster-based permutation analyses
and held-out analyses for BBN.

### 03 — Source-level analysis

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

Performs source reconstruction and permutation-based
statistical inference using TFCE for the BBN full cohort.

An EEG64 forward solution for the fsaverage ico5 source
space and the following anatomical files are required:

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

All anatomical inputs must correspond to the same fsaverage
source space and vertex order. The coordinate archive must
contain `hemi` (0 = left, 1 = right) and `surface_vertex`.

## Implementation

Individual analysis steps are located in `src/`.
Additional command-line options are available through `--help`.