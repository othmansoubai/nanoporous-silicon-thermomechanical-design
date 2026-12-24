# Paper 3: second-potential check (Tersoff T3). Rules fixed before any run

**Written 14 Dec 2026, before any Tersoff run.** It belongs to review item A3. The checksums of every file named here are in `FROZEN_MD5.txt`, and the md5 of `FROZEN_MD5.txt` is recorded in the project.

*Note, 24 December 2026: the name of an internal file was removed from the paragraph above. Nothing else was changed. The checksum of this file in `FROZEN_MD5.txt` is that of the original.*

## Question

The paper rests on one interatomic potential (Stillinger–Weber, SW). The question is whether its two geometric levers persist with a second, independently parameterised potential:
- **The stagger lever:** diagonal pore displacement lowers κ_z at nearly constant porosity.
- **The orientation lever:** a pore elongated along the load raises E_x at identical porosity.

## Potential

**Tersoff T3:** J. Tersoff, Phys. Rev. B 38 (1988) 9902.
- The file is LAMMPS's `SiCGe.tersoff`, element `Si(C)`, unchanged.

**Validation before the runs.** At 0 K the file gives the following (local run, `elastic/`; repeated on MARWAN as a 15-s job):
- C11 = 142.5 GPa and C12 = 75.4 GPa, Tersoff's published T3 values;
- a₀ = 5.432 Å;
- E_[100] = 90.4 GPa and ν = 0.346.

For comparison, SW gives 151.4, 76.4 and 100.2 GPa.

**Cost.** Tersoff costs about 1.56× SW per time step: local benchmark, E_4x3_d0, 4000 steps.

## Runs

**Cells and seeds:**
- **Cells:** E_4x3_d0 and E_4x3_d4 (stagger series ends), and F_2x6_d2 and F_6x2_d2 (pair P2, the largest stiffness contrast). Their geometry rows are copied verbatim from the Paper 3 manifest.
- **Seeds:** 12345, 45678 and 78901, the Paper 3 seeds of these cells.
- **Count:** NEMD and tensile runs: 24 runs.

**Decks.** These are the Paper 3 release decks (`in.nemd_porous_20bin` sha256 `f12c460b…`, `in.uniaxial_tensile_parametric` sha256 `1d8c0a24…`) with exactly two lines replaced:
- `pair_style sw` becomes `pair_style tersoff`;
- `pair_coeff * * Si.sw Si` becomes `pair_coeff * * SiCGe.tersoff Si(C)`.

Everything else is identical to SW: the lattice (5.431 Å), the cell, the pores, 1-fs steps, the 50 + 20 ps equilibration of the NEMD at fixed volume, 500 ps of production, the swap rate, the 20 slabs, the tensile protocol (NPT equilibration, 10⁻⁴ ps⁻¹, y and z barostatted) and the output. `preflight.sh` re-derives both decks from the release decks and checks that they agree byte for byte.

**Job scripts and feeder.** They are the Paper 3 versions, with only these changes:
- they read the deck and potential from this folder, with checksums;
- the time limits are NEMD 1:30 h and tensile 3:00 h.

**Estimators.** `analyze_newcells.calc_kappa` (window C, 100–500 ps) and `calc_modulus` (0.05–0.5 %), imported unchanged (md5 `070c33f4…`).

## Quantities

Each is a geometric-mean ratio of three runs, with a 95 % Welch interval on the logarithm. Only ratios are compared between the potentials; absolute values are potential-specific (Tersoff is known to give higher κ for silicon).

| | Quantity | SW (Paper 3, same estimator) |
|---|---|---|
| Q1 | κ(E_4x3_d4) / κ(E_4x3_d0), stagger lever | 0.458 [0.422, 0.495] |
| Q2 | E(F_6x2_d2) / E(F_2x6_d2), orientation lever | 1.754 [1.571, 1.958] |
| Q3 | κ(F_6x2_d2) / κ(F_2x6_d2), symmetry control | 0.989 [0.887, 1.102] |
| Q4 | E(E_4x3_d4) / E(E_4x3_d0), stagger cost (descriptive) | 0.837 [0.696, 1.005] |

## Decision rules

- **R0 Integrity.**
  - Every run must be COMPLETED with the expected atom count, and its log and metadata must show the Tersoff deck and potential.
  - Each thermal run is screened with the paper's criteria (R² ≥ 0.95, mismatch ≤ 20 %). A run outside them is reported, not removed.
  - A run that crashes (no output, MPI failure) may be resubmitted once with `feeder.sh retry`, which is logged in `retries.txt`. That is a technical retry, never one based on the outcome.
- **R1 The stagger lever persists** if the Q1 interval lies entirely below 1. If the interval contains 1, it is NOT RESOLVED; if it lies above 1, REVERSED.
- **R2 The orientation lever persists** if the Q2 interval lies entirely above 1. Otherwise it is NOT RESOLVED or REVERSED.
- **R3 The symmetry control passes** if the Q3 interval contains 1. A failure means the runs must be examined before any use.
- **R4 Magnitudes.** Tersoff/SW for Q1 and Q2 (ratio of ratios, Welch interval) is reported, without pass or fail.
- **Q4** is reported descriptively.

## What the paper will say, decided now

- **R1 and R2 both PERSIST:**
  - **Section 3.7:** one paragraph.
  - **Supplement:** Table S5 with the SW and Tersoff ratios and intervals, and the 0-K constants.
  - **Abstract and conclusions** may state that both levers persist with a second potential, with the Tersoff values.
- **Either is NOT RESOLVED or REVERSED:** this is reported in Section 3.7 and in the Limitations. The abstract and conclusions say that the lever was not reproduced with the Tersoff potential, and the paper makes no claim that its results are independent of the potential.
- **In every case, these are not done:**
  - no extra seeds, cells or runs are added after seeing the results;
  - the estimators and windows are not changed;
  - absolute Tersoff values are not used in place of SW values.
