# Data and code of the article

*Geometry-controlled thermal conductivity and directional stiffness in nanoporous silicon: molecular dynamics and prospective surrogate-guided design* (Soubai, Abouelhanoune, Taibi).

## 1. Check the numbers

```bash
python article/verify_article.py          # from the root of the repository; needs numpy and scipy
```

| Check | What it does |
|---|---|
| V0 | SHA-256 of every file of this folder |
| V1 | Checksums of the predictions recorded on 3 December 2026 and of the Tersoff criteria written on 14 December 2026 |
| V2 | Number and width of the temperature bins of 96 runs |
| V3 | κ_z of these 96 runs, recomputed from the averaged temperature profiles and the heat rate |
| V4–V5 | Tables 1 and 2 |
| V6–V7 | Stagger and orientation effects, non-dominated front, hypervolume |
| V8–V9 | Cell length (Table S2) and second potential (Table S5) |

## 2. Where each result comes from

| In the article | File |
|---|---|
| Table 1 | `data/training_paper3_24cells.csv` (means), `data/logcheck_runs.csv` (every run) |
| Table 2 | `design_frozen_2026-12-03/frozen_predictions_preMD.csv`, `design_results.csv` |
| Table 3, Figs. 7 and S3 | `design_frozen_2026-12-03/model_validation.csv` |
| Fig. 4 | `data/maps/tmap_*.csv` |
| Fig. 6 | `data/maps/stressmap_*.csv` |
| Table S1 | `data/kappa_sensitivity_*.csv` |
| Table S2, Fig. S2 | `data/length_check_runs.csv`, `data/pristine_length_runs.csv` |
| Tables S3 and S4 | `data/surrogate_*.csv` |
| Tables S5 and S6 | `data/tersoff_runs.csv`, `data/summaries/elastic_0K_*.txt` |
| Temperature and energy of the runs (Section 2.2) | `data/logcheck_runs.csv`, `data/energy_runs.csv` |

`data/summaries/` holds the text printed by the analysis scripts.

**Cell names.** E, F, G and H are the 16 cells of the main campaign; group K holds the seven cells simulated earlier (INV1, ORI25, ORI35, DES1, DES2). In `E_4x3_d2`, the pore footprint is 4 × 3 unit cells and pore B is shifted by 2 unit cells along x and y. Coordinates are in unit cells of 5.431 Å: `data/geometry_manifest.csv` for the 16 cells, `data/training_paper3_24cells.csv` for all of them.

**Main columns**

| Column | Meaning |
|---|---|
| `kappa`, `kappa_z…` | κ_z in W/m/K |
| `E_prod`, `E_wide` | E_x in GPa, fitted over 0.05–0.5 % and 0.05–1 % strain |
| `min_R2`, `mismatch_pct` | quality of the two linear fits of a temperature profile |
| `T_mean`, `T_drift` | production temperature and its change, in K |
| `phi_actual` | porosity in %, from the number of atoms |
| `projected_obstruction`, `orientation_chi`, `shift_mag_uc` | descriptors O_proj, χ and d_shift of Eq. (2) |

**`data/temperature_profiles.csv`:** temperature of every bin, averaged over 100–500 ps, with the heat rate of the run. 78 runs with N_z = 48 (20 bins of 13.03 Å) and 18 runs with N_z = 96 (40 bins of 13.03 Å or 20 bins of 26.07 Å).

## 3. Records made before the simulations

- **`design_frozen_2026-12-03/`:** design script, candidates, predictions and validation of the model. `frozen_predictions.sha256` was written before DES3 and DES4 were simulated. `design_results.csv` and `compare_design.py` came afterwards.
- **`tersoff_frozen_2026-12-14/`:** criteria (`RULES_FROZEN.md`), input files and analysis script of the second-potential check, with the checksums written before the first run (`FROZEN_MD5.txt`).
  - Six files of that list are not here: the five job scripts of our cluster, and `SiCGe.tersoff`, which is distributed with LAMMPS (`potentials/`; use the element `Si(C)`).

These files are published exactly as they were, because any change would break their checksums. They therefore contain working labels: "Paper 3" is this article and "WP1" the runs of the longer cells.

## 4. LAMMPS inputs (`inputs/`)

LAMMPS version of the runs: 2 August 2023, update 2.

| File | Runs |
|---|---|
| `in.nemd_porous_20bin` | κ_z, porous cells |
| `in.nemd_bulk_20bin_nswap100` | κ_z, pristine cell |
| `in.nemd_inv1` | κ_z, INV1 (same commands apart from the printed messages) |
| `in.nemd_nz96`, `in.nemd_nz96_s40` | κ_z, longer cells, with 20 and 40 slabs |
| `in.uniaxial_tensile_parametric` | E_x |
| `in.nemd_tmap`, `in.tensile_stressmap` | temperature and stress maps |
| `in.elastic_0K` | elastic constants at 0 K |
| `../tersoff_frozen_2026-12-14/in.*` | the same runs with the Tersoff potential |

Example: `lmp -var seed 12345 -var label E_4x3_d2 -var pAxlo 0 -var pAxhi 4 -var pAylo 0 -var pAyhi 3 -var pBxlo 2 -var pBxhi 6 -var pBylo 2 -var pByhi 5 -in in.nemd_porous_20bin`

## 5. Scripts (`analysis/`)

These are the scripts that produced the numbers and figures of the article; a few comments were reworded for this release. Their usage examples show the folders of our cluster. Four of them run on the public files alone (from the root of the repository, with the packages of `requirements.txt`):

```bash
# Figs. 1, 3, 5, 7, 8, S1 and S3 (the script numbers Figs. 5, 7 and 8 as fig4, fig5 and fig6)
python article/analysis/make_figures_p3.py --table article/data/training_paper3_24cells.csv --runs article/data/logcheck_runs.csv --validation article/design_frozen_2026-12-03/model_validation.csv --design article/design_frozen_2026-12-03 --out output/figures --no-raw

# Tables S3 and S4; also repeats the selection of DES3 and DES4
python article/analysis/p3_posthoc_surrogate.py --design article/design_frozen_2026-12-03 --repo . --newcells article/data --out output/surrogate
```

`p3_results_stats.py <folder>` prints the statistics of Sections 3.2–3.7. Its folder must hold copies of `training_paper3_24cells.csv`, `logcheck_runs.csv`, `model_validation.csv`, `design_results.csv` and `frozen_predictions_preMD.csv`.

`python article/analysis/cells.py --repo .` rebuilds the 16 cells and checks their atom counts.

The other scripts read the LAMMPS output files.

## 6. Not included

Raw trajectories and LAMMPS output files are available from the corresponding author on reasonable request.
