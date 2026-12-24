#!/usr/bin/env python3
# =============================================================================
# cells.py  -  the 16 new training cells of Paper 3 (approved 14 Nov 2026)
# -----------------------------------------------------------------------------
# Single source of truth for the new campaign. It
#   1. defines the 16 cells as (wx, wy, d): pore A = [0, wx] x [0, wy] uc,
#      pore B = [d, d + wx] x [d, d + wy] uc (B displaced diagonally by d);
#   2. builds each cell with the carving rule of the production inputs
#      (LAMMPS block regions, INCLUSIVE boundaries, lattice constant 5.431 A,
#      pore A in z = 0-4, 8-12, ..., pore B in z = 4-8, 12-16, ...) and counts
#      the remaining atoms;
#   3. checks every cell:
#        N1  pore B lies inside the 8 x 8 cross-section (no wrap-around);
#        N2  the cell is NOT a geometry of our earlier publications, nor its x <-> y transpose
#            (a transposed cell has the same kappa_z by symmetry);
#        N3  it duplicates no kept cell and no other new cell;
#        N4  its porosity lies in the range of the study (5-45 %);
#   4. writes geometry_manifest.csv in the exact column order read by
#      slurm_nemd.sh / slurm_tensile.sh, or checks that the shipped manifest is
#      identical to what the definitions give (default mode).
#
# Self-tests (any failure stops the script; nothing is written then)
#   G1  the builder reproduces the audited porosity of the 17 earlier training
#       geometries and INV1 (data/processed/all_18_corrected.csv), i.e. the
#       carving rule is the one of the production runs;
#   G2  the builder reproduces EXACTLY the atom counts that LAMMPS reported for
#       the 4 orientation cells (data/jobs/pass7_geometry_manifest.csv) and for
#       DES1 / DES2 (17792 and 15632 atoms, checked in their production logs);
#   G3  the N2 rule rejects every earlier geometry and its transpose and
#       accepts a known new geometry (planted test).
#
# Usage (login node, Python 3 + numpy):
#   python cells.py --repo ~/nanoporous-silicon-thermomechanical-design          # check
#   python cells.py --repo ~/nanoporous-silicon-thermomechanical-design --write  # (re)write
# The atom counts are checked again with LAMMPS itself by check_build.sh.
# =============================================================================
import argparse
import csv
import io
import sys
from pathlib import Path

import numpy as np

A_LAT = 5.431                      # Si lattice constant (A)
NX, NY, NZ = 8, 8, 48              # cell size in unit cells
N0 = NX * NY * NZ * 8              # 24 576 atoms in the pristine cell
PORE_A_Z = [(0, 4), (8, 12), (16, 20), (24, 28), (32, 36), (40, 44)]
PORE_B_Z = [(4, 8), (12, 16), (20, 24), (28, 32), (36, 40), (44, 48)]
BASIS = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0],
                  [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75],
                  [0.75, 0.75, 0.25]])

# ----------------------------------------------------------------------------
# The 16 NEW cells, in manifest order (array index = 3 * row + seed index).
#   E  stagger series of one wide 4x3 pore, d = 0 ... 4   (stagger effect)
#   F  new tall/wide pairs + the tall partner of E_4x3_d3  (orientation effect)
#   G  tall partners of the kept wide cells INV1, DES1, DES2
#   H  square pores at new sizes and shifts                 (porosity range)
# ----------------------------------------------------------------------------
NEW = [
    ("E_4x3_d0", (4, 3, 0), "E_stagger"), ("E_4x3_d1", (4, 3, 1), "E_stagger"),
    ("E_4x3_d2", (4, 3, 2), "E_stagger"), ("E_4x3_d3", (4, 3, 3), "E_stagger"),
    ("E_4x3_d4", (4, 3, 4), "E_stagger"),
    ("F_3x2_d1", (3, 2, 1), "F_orientation"), ("F_2x3_d1", (2, 3, 1), "F_orientation"),
    ("F_6x2_d2", (6, 2, 2), "F_orientation"), ("F_2x6_d2", (2, 6, 2), "F_orientation"),
    ("F_3x4_d3", (3, 4, 3), "F_orientation"),
    ("G_2x5_d3", (2, 5, 3), "G_tall_partner"), ("G_3x5_d3", (3, 5, 3), "G_tall_partner"),
    ("G_4x5_d2", (4, 5, 2), "G_tall_partner"),
    ("H_2x2_d1", (2, 2, 1), "H_square"), ("H_2.5x2.5_d4", (2.5, 2.5, 4), "H_square"),
    ("H_5x5_d3", (5, 5, 3), "H_square"),
]
# Atom counts of the proposal of 13 Nov 2026 (frozen here as a regression check).
PROPOSAL_ATOMS = {
    "E_4x3_d0": 19248, "E_4x3_d1": 19094, "E_4x3_d2": 18984, "E_4x3_d3": 18918,
    "E_4x3_d4": 19084, "F_3x2_d1": 21634, "F_2x3_d1": 21634, "F_6x2_d2": 18979,
    "F_2x6_d2": 18979, "F_3x4_d3": 18918, "G_2x5_d3": 19843, "G_3x5_d3": 17792,
    "G_4x5_d2": 15632, "H_2x2_d1": 22520, "H_2.5x2.5_d4": 21450, "H_5x5_d3": 13999,
}
# Geometries of our earlier publications: not used here (rule N2).
PUBLISHED = {
    "A_S2_d2": (2, 2, 2), "A_S2.5_d2": (2.5, 2.5, 2), "A_S3_d2": (3, 3, 2),
    "A_S4.5_d2": (4.5, 4.5, 2), "B_S2_aligned_low": (2, 2, 0), "B_S2_d4_low": (2, 2, 4),
    "B_S4_aligned_high": (4, 4, 0), "B_S4_quarter_high": (4, 4, 2),
    "C_d0_aligned": (3, 3, 0), "C_d1_12pct": (3, 3, 1), "C_d3_37pct": (3, 3, 3),
    "C_d4_50pct": (3, 3, 4), "D_AR0.5_tall": (2, 4, 2), "D_AR2.0_wide": (4, 2, 2),
    "D_AR2.5_vwide": (5, 2, 2), "P1_high_50pct": (4, 4, 4),
}
# The 7 kept cells (not in our earlier publications) and the atom counts LAMMPS reported for them.
KEPT = {
    "INV1_AR2.5_s37": (5, 2, 3), "ORI25_T_s1": (2, 5, 1), "ORI25_W_s1": (5, 2, 1),
    "ORI35_T_s2": (3, 5, 2), "ORI35_W_s2": (5, 3, 2), "DES1_5x3_s3": (5, 3, 3),
    "DES2_5x4_s2": (5, 4, 2),
}
DES_ATOMS_FROM_LOGS = {"DES1_5x3_s3": 17792, "DES2_5x4_s2": 15632}
PHI_RANGE = (5.0, 45.0)
MANIFEST = "geometry_manifest.csv"
HEADER = ["label", "pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi",
          "expected_remaining_atoms", "expected_porosity_pct", "phase"]


# ----------------------------------------------------------------------------
# Builder (same carving rule as the production inputs)
# ----------------------------------------------------------------------------
def bulk_lattice():
    """Diamond-cubic Si, NX x NY x NZ unit cells, positions in lattice units."""
    ix, iy, iz = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
    cells = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)
    return (cells[:, None, :] + BASIS[None, :, :]).reshape(-1, 3)


BULK = bulk_lattice()


def inside(xlo, xhi, ylo, yhi, zlo, zhi, tol=1e-9):
    """Atoms inside an inclusive block region given in lattice units."""
    x, y, z = BULK[:, 0], BULK[:, 1], BULK[:, 2]
    return ((x >= xlo - tol) & (x <= xhi + tol) & (y >= ylo - tol) & (y <= yhi + tol) &
            (z >= zlo - tol) & (z <= zhi + tol))


def bounds(g):
    """(pAxlo, pAxhi, pAylo, pAyhi, pBxlo, pBxhi, pBylo, pByhi) of a cell (wx, wy, d)."""
    wx, wy, d = g
    return (0, wx, 0, wy, d, d + wx, d, d + wy)


def atom_count(g):
    """Atoms left after carving the 6 A slices and the 6 B slices."""
    a0, a1, a2, a3, b0, b1, b2, b3 = bounds(g)
    removed = np.zeros(len(BULK), dtype=bool)
    for z0, z1 in PORE_A_Z:
        removed |= inside(a0, a1, a2, a3, z0, z1)
    for z0, z1 in PORE_B_Z:
        removed |= inside(b0, b1, b2, b3, z0, z1)
    return int((~removed).sum())


def porosity(n_remaining):
    return 100.0 * (N0 - n_remaining) / N0


def key(g):
    return tuple(float(v) for v in g)


def transpose(g):
    wx, wy, d = g
    return (wy, wx, d)


PUBLISHED_KEYS = {key(g) for g in PUBLISHED.values()} | {key(transpose(g)) for g in PUBLISHED.values()}


def num(v):
    """Bound as LAMMPS reads it: 4 -> '4', 2.5 -> '2.5'."""
    return str(int(v)) if float(v).is_integer() else repr(float(v))


# ----------------------------------------------------------------------------
# Self-tests
# ----------------------------------------------------------------------------
def self_tests(repo):
    # G1: audited porosity of the 17 earlier geometries + INV1
    ref = {r["label"]: float(r["porosity_pct"])
           for r in csv.DictReader((repo / "data/processed/all_18_corrected.csv").open())}
    geoms = dict(PUBLISHED)
    geoms["INV1_AR2.5_s37"] = KEPT["INV1_AR2.5_s37"]
    worst = 0.0
    for lab, g in geoms.items():
        dev = abs(porosity(atom_count(g)) - ref[lab])
        worst = max(worst, dev)
        assert dev < 0.006, f"G1: {lab} porosity {porosity(atom_count(g)):.4f} vs audited {ref[lab]:.4f}"
    print(f"[ok] G1  builder reproduces the audited porosity of the 17 earlier geometries and INV1 "
          f"(largest deviation {worst:.4f} %, i.e. the 2-decimal rounding of the table)")
    # G2: exact LAMMPS atom counts of the orientation cells and of DES1 / DES2
    p7 = list(csv.DictReader((repo / "data/jobs/pass7_geometry_manifest.csv").open()))
    for r in p7:
        b = tuple(float(r[k]) for k in HEADER[1:9])
        n = atom_count((b[1] - b[0], b[3] - b[2], b[4] - b[0]))
        assert n == int(r["expected_remaining_atoms"]), f"G2: {r['label']} {n} vs {r['expected_remaining_atoms']}"
        assert key(KEPT[r["label"]]) == key((b[1] - b[0], b[3] - b[2], b[4] - b[0])), f"G2: {r['label']} bounds"
    for lab, n_log in DES_ATOMS_FROM_LOGS.items():
        assert atom_count(KEPT[lab]) == n_log, f"G2: {lab} {atom_count(KEPT[lab])} vs {n_log}"
    print("[ok] G2  builder reproduces exactly the LAMMPS atom counts of the 4 orientation cells "
          "and of DES1 / DES2")
    # G3: the comparison rule
    for lab, g in PUBLISHED.items():
        assert key(g) in PUBLISHED_KEYS and key(transpose(g)) in PUBLISHED_KEYS, f"G3: {lab}"
    assert key((4, 3, 0)) not in PUBLISHED_KEYS, "G3: a new geometry was rejected"
    print("[ok] G3  rule N2 rejects every earlier geometry and its transpose")


# ----------------------------------------------------------------------------
def manifest_text():
    """Checks N1-N4 for every new cell and returns the manifest as text."""
    kept_keys = {key(g) for g in KEPT.values()}
    seen, failures = {}, []
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    print(f"\n{'idx':>5}  {'cell':<14} {'wx x wy':>8} {'d':>3} {'atoms':>6} {'phi %':>6}  checks")
    for row, (lab, g, phase) in enumerate(NEW):
        wx, wy, d = g
        n = atom_count(g)
        phi = porosity(n)
        flags = []
        if d + max(wx, wy) > NX:
            flags.append("N1 pore B outside the cell")
        if key(g) in PUBLISHED_KEYS:
            flags.append("N2 earlier geometry or its transpose")
        if key(g) in kept_keys or key(g) in seen:
            flags.append("N3 duplicate")
        if not PHI_RANGE[0] <= phi <= PHI_RANGE[1]:
            flags.append("N4 porosity out of range")
        if n != PROPOSAL_ATOMS[lab]:
            flags.append(f"atom count {n} differs from the proposal ({PROPOSAL_ATOMS[lab]})")
        seen[key(g)] = lab
        if flags:
            failures.append(lab)
        print(f"{3 * row:>2}-{3 * row + 2:<2}  {lab:<14} {num(wx):>3}x{num(wy):<4} {d:>3} {n:>6} "
              f"{phi:>6.2f}  {'ok' if not flags else '; '.join(flags)}")
        w.writerow([lab, *[num(v) for v in bounds(g)], n, repr(phi), phase])
    if failures:
        sys.exit(f"STOP: {len(failures)} cell(s) failed a check: {failures}")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description="Define and check the 16 new Paper 3 cells")
    ap.add_argument("--repo", required=True, help="repository clone (for self-tests G1, G2)")
    ap.add_argument("--write", action="store_true", help="(re)write geometry_manifest.csv")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    self_tests(Path(args.repo).expanduser().resolve())
    text = manifest_text()
    target = here / MANIFEST
    if args.write:
        target.write_text(text)
        print(f"\nwrote {target.name} ({len(NEW)} cells, array indices 0-{3 * len(NEW) - 1})")
    else:
        assert target.is_file(), f"{MANIFEST} not found next to cells.py (use --write once)"
        assert target.read_text() == text, (f"{MANIFEST} differs from the definitions in cells.py - "
                                            "do not edit the manifest by hand")
        print(f"\n[ok] shipped {MANIFEST} is identical to the definitions ({len(NEW)} cells)")
    print(f"PASS: all {len(NEW)} cells pass N1-N4; manifest = definitions")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        sys.exit(f"SELF-TEST FAILED: {e}")
