#!/usr/bin/env python3
# =============================================================================
# make_manifests.py - writes the two run lists of the Paper 3 map runs
# -----------------------------------------------------------------------------
# thermal_maps/tmap_manifest.csv       4 temperature-map runs (seed 12345)
#     E_4x3_d0, E_4x3_d4  : the two ends of the stagger series (family E)
#     G_3x5_d3, DES1_5x3_s3: tall/wide pair P5 (x<->y transposes)
#     reference value = kappa_z of the SAME cell and seed in the training data
#     (test T2 of analyze_tmaps.py compares the map run with it)
# stress_maps/stressmap_manifest.csv   4 stress-map runs (seed 12345)
#     G_3x5_d3, DES1_5x3_s3: pair P5;  F_2x6_d2, F_6x2_d2: pair P2
#     reference value = three-seed mean E_x of the cell (as for the v6 maps;
#     test T3 of analyze_stressmaps.py compares the hold modulus with it)
#
# No value is typed by hand: pore bounds, atom counts and E_x means come from
# training_paper3_24cells.csv (md5 pinned); the per-seed kappa_z comes from
# logcheck_runs.csv written by p3_logcheck.py, whose estimator is the one of
# the training table (checked again here: the three seeds of each thermal
# cell must reproduce the table mean).
#
# Usage (MARWAN, analysis_env, from this folder):
#   python make_manifests.py \
#       [--table ~/phase3_mech/newcells_nov2026/training_paper3_24cells.csv] \
#       [--runs  ~/phase3_mech/p3_logcheck/logcheck_runs.csv]
# Refuses to change a manifest once runs exist for it (rerunning with the
# same inputs is harmless: identical content is accepted).
# =============================================================================
import argparse
import csv
import hashlib
import io
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE_MD5 = "59b31d9c01a58982511e1b138ae0c3f0"
N0 = 24576
SEED = 12345
BOUNDS = ("pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi")

THERMAL = [  # label, role (free text kept in the manifest and the run metadata)
    ("E_4x3_d0", "stagger d = 0: pores A and B stacked (52 of 64 columns pore-free)"),
    ("E_4x3_d4", "stagger d = 4: pores A and B offset (40 of 64 columns pore-free)"),
    ("G_3x5_d3", "orientation pair P5 tall (symmetry check)"),
    ("DES1_5x3_s3", "orientation pair P5 wide (symmetry check)"),
]
STRESS = ["G_3x5_d3", "DES1_5x3_s3", "F_2x6_d2", "F_6x2_d2"]


def as_csv(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def write_guarded(path, text):
    """Write `text`; if runs already exist next to the manifest, only accept identical content."""
    if (path.parent / "runs").exists() and path.exists() and path.read_text() != text:
        sys.exit(f"STOP: {path} would change but runs/ already exists next to it")
    path.write_text(text)
    print(f"wrote {path.relative_to(HERE)}")


def main():
    ap = argparse.ArgumentParser(description="Paper 3 map runs: write the two manifests")
    ap.add_argument("--table", default="~/phase3_mech/newcells_nov2026/training_paper3_24cells.csv")
    ap.add_argument("--runs", default="~/phase3_mech/p3_logcheck/logcheck_runs.csv")
    a = ap.parse_args()
    table, runs = Path(a.table).expanduser(), Path(a.runs).expanduser()

    md5 = hashlib.md5(table.read_bytes()).hexdigest()
    if md5 != TABLE_MD5:
        sys.exit(f"STOP: {table} md5 {md5}, expected {TABLE_MD5}")
    tab = {r["label"]: r for r in csv.DictReader(table.open(newline=""))}
    per_seed = list(csv.DictReader(runs.open(newline="")))
    print(f"[ok] training table pinned (md5 {TABLE_MD5[:8]}); per-seed values from {runs.name}")

    def geometry(label):
        r = tab[label]
        n = int(r["atoms"])
        return [r[k] for k in BOUNDS], n, 100 * (N0 - n) / N0

    # ---- thermal manifest: kappa_z of seed 12345, after checking the 3-seed mean
    rows = []
    for label, role in THERMAL:
        mine = [r for r in per_seed if r["label"] == label and r.get("kappa")]
        seeds = sorted(int(r["seed"]) for r in mine)
        assert len(mine) == 3 and SEED in seeds, (label, seeds)
        mean = st.mean(float(r["kappa"]) for r in mine)
        ref = float(tab[label]["kappa_z_mean_W_mK"])
        tol = 1e-9 if tab[label]["role"] not in ("kept", "reference") else 1e-3
        assert abs(mean / ref - 1) < tol, (label, mean, ref)
        k_seed = next(float(r["kappa"]) for r in mine if int(r["seed"]) == SEED)
        b, n, phi = geometry(label)
        rows.append([label, *b, n, repr(phi), SEED, repr(k_seed), role])
        print(f"  tmap  {label:12s} N = {n}, phi = {phi:.2f} %, kappa_z seed {SEED} = {k_seed:.3f} W/m/K "
              f"(3-seed mean {mean:.3f} = table)")
    write_guarded(HERE / "thermal_maps" / "tmap_manifest.csv",
                  as_csv(["label", *BOUNDS, "expected_remaining_atoms", "expected_porosity_pct",
                          "seed", "published_kappa_seed_W_mK", "role"], rows))

    # ---- stress manifest: three-seed mean E_x (as for the v6 stress maps)
    rows = []
    for label in STRESS:
        b, n, phi = geometry(label)
        e_mean = float(tab[label]["E_x_mean_GPa"])
        rows.append([label, *b, n, repr(phi), SEED, repr(e_mean)])
        print(f"  smap  {label:12s} N = {n}, phi = {phi:.2f} %, E_x three-seed mean = {e_mean:.2f} GPa")
    write_guarded(HERE / "stress_maps" / "stressmap_manifest.csv",
                  as_csv(["label", *BOUNDS, "expected_remaining_atoms", "expected_porosity_pct",
                          "seed", "published_E_GPa"], rows))
    print("PASS: both manifests written from the training table and the per-seed values")


if __name__ == "__main__":
    main()
