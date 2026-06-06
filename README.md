# physics-informed-stair-wear

Analysis scripts for the manuscript on physics-informed inference from geometric wear profiles of heritage staircases.

## Scope

This repository releases the scripts used to:

- generate the synthetic benchmark experiments;
- run the MCMC-based inverse analysis;
- process public staircase geometry after local `.ply` extraction;
- fit representative public-case profiles; and
- reproduce the main Chapter 5 figures.

This repository does **not** redistribute third-party staircase models, local `.ply` extracts, or derived data products from those models. Public 3D models must be obtained from their original public sources and processed locally by the user.

## Repository structure

```text
physics-informed-stair-wear/
├─ synthetic_experiment.py
├─ run_mcmc_inversion.py
├─ test_mcmc_inversion.py
├─ build_chapter5_figures.py
├─ extract_profile_from_ply.py
├─ fit_public_profile.py
├─ build_step_surface_from_ply.py
├─ inputs/
│  ├─ public_case/
│  │  └─ README.md
│  └─ surface_case/
│     └─ README.md
├─ outputs/
├─ requirements.txt
└─ .gitignore
```

## Python environment

The scripts use only the Python standard library.

```bash
python --version
```

Tested with Python 3.10+.

## Workflow

### 1. Synthetic benchmark experiments

Run:

```bash
python synthetic_experiment.py
```

This generates:

- `experiment_outputs/geometry_domain_summary.csv`
- `experiment_outputs/truth_groups.csv`
- `experiment_outputs/multi_case_recovery_summary.csv`
- `experiment_outputs/noise_robustness_summary.csv`
- synthetic field figures and per-case outputs

### 2. MCMC inversion

Run after generating the synthetic outputs:

```bash
python run_mcmc_inversion.py
```

Optional test:

```bash
python -m unittest test_mcmc_inversion.py
```

### 3. Public profile extraction

Place a locally extracted ASCII `.ply` profile-band mesh at:

```text
inputs/public_case/paestum_profile_band_01.ply
```

Then run:

```bash
python extract_profile_from_ply.py
python fit_public_profile.py
```

This generates:

- `public_case_outputs/paestum_profile_curve.csv`
- `public_case_outputs/paestum_profile_curve.svg`
- `public_case_fit_outputs/paestum_profile_fit_summary.csv`
- `public_case_fit_outputs/paestum_profile_fit_compare.svg`

### 4. Public step-surface reconstruction

Place a locally extracted ASCII `.ply` vertex mesh at:

```text
inputs/surface_case/Vertices.ply
```

Then run:

```bash
python build_step_surface_from_ply.py
```

This generates:

- `public_surface_outputs/paestum_step_surface_grid.csv`
- `public_surface_outputs/paestum_step_surface_heatmap.svg`
- `public_surface_outputs/paestum_step_surface_3d.svg`

### 5. Chapter figure generation

After the required synthetic and public-case outputs are available, run:

```bash
python build_chapter5_figures.py
```

This generates the paper-style figures in `paper_figures/`.

## Public model sources used in the manuscript

The manuscript references the following public model pages:

- Paestum old stairs  
  https://sketchfab.com/3d-models/paestum-old-stairs-0c2cf3f7048343368d14e2c798721abd
- Roman marble stairs  
  https://sketchfab.com/3d-models/roman-marble-stairs-3a26ffc0044a4ca4a41d244f2f528a5a
- Stair over an arch - Umm Qais Museum  
  https://sketchfab.com/3d-models/stair-over-an-arch-umm-qais-museum-d088a03863ad40cabbb17326e4efc0d4

The repository does not mirror these assets. Users should download them directly from the original public pages and prepare local `.ply` files independently.

## Reproducibility note

The synthetic benchmark chain is fully reproducible from the scripts in this repository. The public-case scripts are reproducible after the user supplies locally prepared `.ply` files derived from the public staircase models.
