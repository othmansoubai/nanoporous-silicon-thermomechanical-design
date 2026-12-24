#!/usr/bin/env python3
"""Print the LAMMPS commands of the article.

    python inputs/make_commands.py                      # all production runs: 26 cells x 3 seeds, kappa_z and E_x
    python inputs/make_commands.py --cell E_4x3_d2      # one cell
    python inputs/make_commands.py --cell E_4x3_d2 --long 40       # longer cell (N_z = 96) with 40 (or 20) slabs
    python inputs/make_commands.py --cell E_4x3_d0 --tersoff       # same runs with the Tersoff potential
    python inputs/make_commands.py --cell E_4x3_d0 --map           # temperature and stress maps

Run each command in its own folder, with the input file and the potential file (Si.sw, or SiCGe.tersoff from the
potentials folder of LAMMPS) beside it. Add your own MPI launcher: the runs of the article used 16 processes.
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = ("pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi")


def table(path):
    with open(ROOT / path, newline="", encoding="utf8") as f:
        return {r["label"]: r for r in csv.DictReader(f)}


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--cell", help="name of one cell (default: all)")
p.add_argument("--long", choices=("20", "40"), help="longer cell, number of slabs")
p.add_argument("--tersoff", action="store_true", help="Tersoff potential")
p.add_argument("--map", action="store_true", help="temperature and stress maps")
a = p.parse_args()

cells = {**table("data/cells.csv"), **table("design/geometry_manifest.csv")}
if a.cell and a.cell not in cells:
    p.error(f"unknown cell {a.cell}; known cells: {', '.join(cells)}")
if a.cell == "bulk_si" and (a.long or a.tersoff or a.map):
    p.error("these inputs cut pores. For the longer pristine cell, use in.nemd_pristine with the box length 96 instead "
            "of 48 and, for 40 slabs, 'Nslabs equal 40' and $(lz/40)")
names = [a.cell] if a.cell else [c for c in cells if c != "bulk_si" or not (a.long or a.tersoff or a.map)]
for name in names:
    pristine = name == "bulk_si"
    geometry = " ".join(f"-var {b} {cells[name][b]}" for b in BOUNDS)
    seeds = (12345, 34567, 56789) if pristine else (12345, 45678, 78901)
    thermal, tensile, suffix = "in.nemd_pristine" if pristine else "in.nemd_porous_20bin", "in.uniaxial_tensile_parametric", ""
    if a.tersoff:
        thermal, tensile = "in.nemd_porous_20bin_tersoff", "in.uniaxial_tensile_parametric_tersoff"
    if a.map:
        thermal, tensile, seeds = "in.nemd_tmap", "in.tensile_stressmap", (12345,)
    if a.long:
        thermal, tensile, suffix = f"in.nemd_long_{a.long}slabs", None, f"_long{a.long}"
    for seed in seeds:
        start = f"lmp -var seed {seed} -var label {name}{suffix} {geometry}"
        print(f"{start} -in {thermal}")
        if tensile:
            print(f"{start} -var erate 1e-4 -var max_strain 0.10 -in {tensile}")
