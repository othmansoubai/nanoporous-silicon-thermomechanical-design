# Nanoporous silicon: thermal conductivity and directional stiffness

Data, LAMMPS inputs and scripts for the article

> O. Soubai, Y. Abouelhanoune, M. Taibi, *Geometry-controlled thermal conductivity and directional stiffness in nanoporous silicon: molecular dynamics and prospective surrogate-guided design*.

The article is not published yet. Its reference will be added here.

**Everything that belongs to the article is in [`article/`](article/). Start with [`article/README.md`](article/README.md).**

## What the article studies

- 24 silicon cells of 8 × 8 × 48 unit cells: one pristine cell and 23 porous cells with two alternating rectangular pores.
- For each cell, the thermal conductivity along z (κ_z, reverse non-equilibrium molecular dynamics) and Young's modulus along x (E_x, tensile simulations), with three independent runs each.
- Two further cells, DES3 and DES4, selected by a Gaussian-process model. Their predictions were recorded with checksums on 3 December 2026, before the cells were simulated.

## Check the numbers

```bash
python -m pip install numpy scipy
python article/verify_article.py
```

The script recomputes κ_z of every run from its temperature profile, then the main numbers of the article, and ends with `ALL CHECKS PASSED`. It takes a few seconds and writes nothing.

## The other folders: earlier dataset (October–November 2026)

`analysis/`, `data/`, `docs/`, `figures/`, `geometry/` and `inputs/` hold the dataset published here before the article: 17 geometries, the cell INV1 and four orientation cells. They are kept unchanged, as a record and because the design script of the article reads some of these files. Their description is in [`README_dataset_2026-11.md`](README_dataset_2026-11.md).

- **Used in the article:** the pristine cell, INV1 and the four orientation cells (ORI25, ORI35). The predictions recorded before the simulation of the orientation cells and of DES1 and DES2 are in [`data/frozen_predictions/`](data/frozen_predictions/).
- **Not used in the article:** the 16 other porous geometries.

## Contact and reuse

ELLIT Lab, EST Tetouan, Abdelmalek Essaadi University, Morocco. Corresponding author: Othman Soubai, othman.soubai@etu.uae.ac.ma.

No licence has been chosen yet. Please contact the corresponding author before reusing the data or the code. `Si.sw` is the Stillinger–Weber parameter file distributed with LAMMPS.
