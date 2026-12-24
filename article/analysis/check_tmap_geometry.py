#!/usr/bin/env python3
# =============================================================================
# check_tmap_geometry.py - self-test of tmap_manifest.csv (no MD needed)
# Re-counts the atoms of each cell with the inclusive-box rule LAMMPS uses
# (pore A in z-layers [8k, 8k+4], pore B in [8k+4, 8k+8]) and checks
#   (1) the count equals expected_remaining_atoms,
#   (2) the porosity equals the published atom-counted porosity,
#   (3) the tall/wide pair is an exact x <-> y transpose (same atom count),
#   (4) in.nemd_tmap is the production deck plus the TMAP block only.
# Usage: python check_tmap_geometry.py
# =============================================================================
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASIS = np.array([(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                  (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)])
# Paper 3 cells (training_paper3_24cells.csv, phi_actual to 2 decimals)
PUBLISHED_PHI = {"E_4x3_d0": 21.68, "E_4x3_d4": 22.35,
                 "G_3x5_d3": 27.60, "DES1_5x3_s3": 27.60}


def remaining(b):
    ix, iy, iz = np.meshgrid(np.arange(8), np.arange(8), np.arange(48), indexing="ij")
    cells = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)
    x, y, z = (cells[:, None, :] + BASIS[None]).reshape(-1, 3).T
    inA = (x >= b[0]) & (x <= b[1]) & (y >= b[2]) & (y <= b[3])
    inB = (x >= b[4]) & (x <= b[5]) & (y >= b[6]) & (y <= b[7])
    zA = np.zeros(len(z), bool)
    zB = np.zeros(len(z), bool)
    for k in range(0, 48, 8):
        zA |= (z >= k) & (z <= k + 4)
        zB |= (z >= k + 4) & (z <= k + 8)
    return int(len(z) - ((inA & zA) | (inB & zB)).sum())


rows = list(csv.DictReader((HERE / "tmap_manifest.csv").open(newline="")))
keys = ("pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi")
geo = {}
for r in rows:
    b = tuple(float(r[k]) for k in keys)
    n = remaining(b)
    phi = 100 * (24576 - n) / 24576
    assert n == int(r["expected_remaining_atoms"]), (r["label"], n)
    assert abs(phi - PUBLISHED_PHI[r["label"]]) < 0.006, (r["label"], phi)
    geo[r["label"]] = (n, b)
    print(f"{r['label']:13s} seed {r['seed']}: N = {n}, phi = {phi:.4f} %, "
          f"published kappa_z (this seed) = {float(r['published_kappa_seed_W_mK']):.3f} W/m/K")
bt, bw = geo["G_3x5_d3"][1], geo["DES1_5x3_s3"][1]          # tall / wide pair P5
assert bw == (bt[2], bt[3], bt[0], bt[1], bt[6], bt[7], bt[4], bt[5]), "tall/wide not transposes"
deck = (HERE / "in.nemd_tmap").read_text()
assert deck.count("# >>> TMAP BEGIN") == 1 and deck.count("# <<< TMAP END") == 1, "TMAP block missing"
assert "fix mp all thermal/conductivity ${Nswap} z ${Nslabs}" in deck, "production exchange missing"
print("PASS: atom counts, published porosities, exact x<->y transposition, deck structure")
