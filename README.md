# Thermal conductivity and directional stiffness of nanoporous silicon

Data and code to reproduce the article

> O. Soubai, Y. Abouelhanoune, M. Taibi, *Geometry-controlled thermal conductivity and directional stiffness in nanoporous silicon: molecular dynamics and prospective surrogate-guided design* (not yet published).

The study computes the thermal conductivity κ_z and Young's modulus E_x of silicon cells with two alternating rectangular pores by molecular dynamics (24 cells, three runs each). A Gaussian-process model then selects two new cells, whose predictions were recorded before they were simulated.

## Contents

| Folder | Contents |
|---|---|
| `inputs/` | LAMMPS input files, and `make_commands.py`, which prints the command of every run |
| `analysis/` | scripts that turn the LAMMPS output into the tables and figures |
| `data/` | results of every run |
| `design/` | predictions of the two designed cells, recorded on 3 December 2026 |
| `tersoff/` | criteria and inputs of the check with the Tersoff potential, recorded on 14 December 2026 |
| `verify.py` | recomputes the main numbers of the article from `data/` |

## Reproduce the results

```bash
python -m pip install -r requirements.txt
```

**1. Check the numbers of the article** (a few seconds)

```bash
python verify.py
```

**2. Repeat the Gaussian-process validation and the design** (about 10 s)

```bash
python analysis/surrogate.py
```

**3. Draw the figures and print the statistics**

```bash
python analysis/make_figures.py
python analysis/results_statistics.py
```

**4. Run the simulations again** (LAMMPS, version of 2 August 2023 in the article)

```bash
python inputs/make_commands.py --cell E_4x3_d2          # prints the commands
python analysis/reduce_run.py --profile temp_profile_E_4x3_d2_seed12345.dat --energy e_transfer_E_4x3_d2_seed12345.dat
python analysis/reduce_run.py --stress stress_strain_E_4x3_d2_seed12345.dat
```

`reduce_run.py` gives the values of one line of `data/runs.csv`. The maps of Figs. 4 and 6 come from `temperature_maps.py` and `stress_maps.py`, and the elastic constants at 0 K from `elastic_constants.py`. Each script explains its use at the top of the file.

## Data

| File | Results | In the article |
|---|---|---|
| `cells.csv` | geometry, descriptors and mean values of the 24 cells | Table 1 |
| `runs.csv` | κ_z, E_x, fit quality, temperature and energy of the 78 runs | Table 1, Sections 2.2 and 2.3 |
| `temperature_profiles.csv` | averaged temperature profile and heat rate of 96 runs | Section 2.2 |
| `kappa_conventions.csv` | κ_z with other fit windows and averaging times | Table S1 |
| `cell_length.csv` | κ_z of the longer cells | Table S2 |
| `tersoff.csv`, `elastic_constants_0K.csv` | second potential | Tables S5 and S6 |
| `maps/` | temperature and stress maps | Figs. 4 and 6 |
| `design/model_validation.csv` | cross-validation of the Gaussian process | Table 3 |
| `design/design_results.csv` | predictions against simulations | Table 2 |

**Cell names:** in `E_4x3_d2`, the pore measures 4 × 3 unit cells and the second pore is shifted by 2 unit cells along x and y. `bulk_si` is the pristine cell; DES3 and DES4 are the two designed cells. **Units:** κ_z in W m⁻¹ K⁻¹, E_x in GPa, lengths in unit cells (5.431 Å) unless the column name gives a unit.

`design/frozen_predictions.sha256` and `tersoff/FROZEN_MD5.txt` list the files recorded before the simulations. The listed files given here are unchanged, so they keep their original names and notes. There is one exception: the name of an internal file was removed from `tersoff/RULES_FROZEN.md` on 24 December 2026. Its listed checksum is that of the original, which is available on request. The others are available on request (original design script, job scripts), except `SiCGe.tersoff`, which comes with LAMMPS.

## Contact

Raw simulation output is available on reasonable request: Othman Soubai, othman.soubai@etu.uae.ac.ma, ELLIT Lab, EST Tetouan, Abdelmalek Essaadi University, Morocco.
