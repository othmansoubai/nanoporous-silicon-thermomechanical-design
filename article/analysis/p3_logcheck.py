#!/usr/bin/env python3
# =============================================================================
# p3_logcheck.py (v2, 7 Dec 2026: also reads INV1's 20-bin runs, file label
#                  INV1_AR2.5_s37_20bin) - numbers for the red [Pending] marks of the Paper 3 Methods,
#                  computed from runs that already exist (no new MD).
# -----------------------------------------------------------------------------
# What it computes, for the 23 porous training cells + pristine (+ DES3/DES4):
#   Q  quality checks of every thermal run (minimum branch R^2, branch-slope
#      mismatch), with the extremes over group K + pristine and over all runs;
#   T  production temperature: count-weighted mean of the 20 slab temperatures
#      over 100-500 ps (the kappa window), and its drift = mean over 400-500 ps
#      minus mean over 100-200 ps;
#   W  E_x from a wider strain window (0.05-1 %) next to the production window
#      (0.05-0.5 %), per cell (three-seed means) - for the SI sensitivity check;
#   N  transverse contractions nu_y, nu_z = -d(e_yy)/d(e_xx), -d(e_zz)/d(e_xx)
#      over the production window, per cell.
#
# Estimators: kappa_z, R^2, mismatch and E_x come from analyze_newcells.py
# (imported unchanged from --newcells), i.e. exactly the functions that produced
# training_paper3_24cells.csv. Only T, W and N are new code (below).
#
# Where the runs are:
#   - 16 new cells: <newcells>/runs/{nemd,tensile}/<label>/seed<s>/ (as reduced)
#   - DES3/DES4   : <design>/runs/...                               (optional)
#   - group K (INV1, ORI x4, DES1, DES2) and the pristine cell: searched under
#     --search (default: your home folder) by file name
#     temp_profile_<label>_seed<s>.dat / e_transfer_... / stress_strain_... .
#     Several copies of a run may exist. Only complete profiles with 20 bins
#     are read, and the three seeds kept for a cell are the ones whose mean
#     REPRODUCES the training-table mean (within 0.1 %). A cell with no such
#     triple is reported as "not identified" and left out of the statistics.
#
# Self-tests (stop on failure):
#   S0  training table = the pinned one (md5 59b31d9c01a58982511e1b138ae0c3f0)
#   S1  the 16 new cells reproduce their table kappa and E means from the raw
#       files to 1e-9 (same files, same estimator)
#
# Usage (MARWAN, analysis_env):
#   python p3_logcheck.py --newcells ~/phase3_mech/newcells_nov2026 \
#                         --design ~/phase3_mech/design_nov2026
# Writes logcheck_runs.csv (one row per run) and logcheck_summary.txt.
# =============================================================================
import argparse
import csv
import hashlib
import itertools
import os
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

TABLE_MD5 = "59b31d9c01a58982511e1b138ae0c3f0"
KEPT = ["bulk_si", "INV1_AR2.5_s37", "ORI25_T_s1", "ORI25_W_s1", "ORI35_T_s2",
        "ORI35_W_s2", "DES1_5x3_s3", "DES2_5x4_s2"]
DESIGN = ["DES3_5x4_s3", "DES4_3x2_s3"]
PROD_WIN = (0.0005, 0.005)       # production E_x window (analyze_newcells.calc_modulus)
WIDE_WIN = (0.0005, 0.010)       # wider window for the sensitivity check
MATCH_TOL = 1e-3                 # 0.1 % relative: identifies the published seed triple
# File labels: the files of INV1's thermal runs carry the label ..._20bin.
FILE_ALIASES = {"INV1_AR2.5_s37_20bin": "INV1_AR2.5_s37"}


# ----------------------------------------------------------------- new code
def slab_temperatures(profile_file):
    """Count-weighted mean temperature of each 10-ps block (steps >= 110000).

    Same file layout as analyze_newcells.profile_average: a header line
    'step nchunk total' followed by 20 lines 'chunk z count T'.
    Returns {step: T_mean}; requires 20 bins and 40 production blocks.
    """
    lines = Path(profile_file).read_text().splitlines()
    out, i = {}, 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        step, n = (int(v) for v in s.split()[:2])
        if n != 20:
            raise ValueError("not a 20-bin profile")
        a = np.array([[float(v) for v in lines[j].split()] for j in range(i + 1, i + 21)])
        if step >= 110000:
            out[step] = float(np.sum(a[:, 2] * a[:, 3]) / np.sum(a[:, 2]))
        i += 21
    if len(out) != 40:
        raise ValueError(f"{len(out)} production blocks instead of 40")
    return out


def temperature_stats(profile_file):
    """Mean T over 100-500 ps and drift (mean 400-500 ps minus mean 100-200 ps)."""
    t = slab_temperatures(profile_file)
    early = [v for s, v in t.items() if s <= 200000]          # blocks ending 110..200 ps
    late = [v for s, v in t.items() if s > 400000]            # blocks ending 410..500 ps
    assert len(early) == 10 and len(late) == 10
    return float(np.mean(list(t.values()))), float(np.mean(late) - np.mean(early))


def tensile_stats(stress_file):
    """E_x in the production and wider windows, and nu_y, nu_z (production window).

    Columns: step temp exx eyy ezz sxx_GPa syy_GPa szz_GPa evol.
    """
    a = np.loadtxt(stress_file, comments="#")
    exx, eyy, ezz, sxx = a[:, 2], a[:, 3], a[:, 4], a[:, 5]
    res = {}
    for name, (lo, hi) in (("E_prod", PROD_WIN), ("E_wide", WIDE_WIN)):
        ok = (exx >= lo) & (exx <= hi)
        assert ok.sum() >= 10, (stress_file, name, ok.sum())
        res[name] = float(np.polyfit(exx[ok], sxx[ok], 1)[0])
    ok = (exx >= PROD_WIN[0]) & (exx <= PROD_WIN[1])
    res["nu_y"] = float(-np.polyfit(exx[ok], eyy[ok], 1)[0])
    res["nu_z"] = float(-np.polyfit(exx[ok], ezz[ok], 1)[0])
    return res


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def find_files(root, labels):
    """One walk of `root` (hidden folders skipped): every profile / energy /
    stress file of the given labels, grouped as {label: {kind: {seed: [paths]}}}."""
    pat = re.compile(r"^(temp_profile|e_transfer|stress_strain)_(.+)_seed(\d+)\.dat$")
    found = {l: {"temp_profile": {}, "e_transfer": {}, "stress_strain": {}} for l in labels}
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        for f in files:
            m = pat.match(f)
            label = FILE_ALIASES.get(m.group(2), m.group(2)) if m else None
            if label in found:
                found[label][m.group(1)].setdefault(int(m.group(3)), []).append(Path(d) / f)
    return found


def pick_triple(candidates, target):
    """candidates: list of (seed, value, payload). Return the 3 entries with
    distinct seeds whose mean equals `target` within MATCH_TOL, or None."""
    for trio in itertools.combinations(candidates, 3):
        if len({c[0] for c in trio}) == 3 and \
                abs(st.mean(c[1] for c in trio) / target - 1) < MATCH_TOL:
            return sorted(trio, key=lambda c: c[0])
    return None


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Paper 3: pending Methods numbers from existing runs")
    ap.add_argument("--newcells", required=True, help="folder with analyze_newcells.py and runs/")
    ap.add_argument("--design", help="design_nov2026 folder (DES3/DES4 runs), optional")
    ap.add_argument("--table", help="training table (default: <newcells>/training_paper3_24cells.csv)")
    ap.add_argument("--search", default=str(Path.home()),
                    help="where to look for the group-K and pristine runs (default: home)")
    args = ap.parse_args()

    nc = Path(args.newcells).expanduser().resolve()
    sys.path.insert(0, str(nc))
    import analyze_newcells as A                    # estimators, unchanged

    table = Path(args.table).expanduser() if args.table else nc / "training_paper3_24cells.csv"
    if md5(table) != TABLE_MD5:
        sys.exit(f"S0 FAILED: {table} md5 {md5(table)} (expected {TABLE_MD5})")
    print(f"[ok] S0 training table pinned: {table.name} md5 {TABLE_MD5[:8]}")
    tab = {r["label"]: r for r in A.read_csv(table)}
    new_labels = [l for l, r in tab.items() if r["role"] not in ("kept", "reference")]
    assert len(new_labels) == 16, new_labels

    rows = []   # one dict per run (thermal and tensile values of one seed of one cell)

    # --- 16 new cells (and DES3/DES4): fixed folders, all three seeds --------
    def folder_runs(root, labels, group):
        for label in labels:
            for seed in A.SEEDS:
                f = A.run_files(root, label, seed)
                k, r2, mis = A.calc_kappa(f["profile"], f["energy"])
                tm, dr = temperature_stats(f["profile"])
                ts = tensile_stats(f["stress"])
                assert abs(ts["E_prod"] - A.calc_modulus(f["stress"])) < 1e-9   # same estimator
                rows.append(dict(label=label, group=group, seed=seed, kappa=k, min_R2=r2,
                                 mismatch_pct=mis, T_mean=tm, T_drift=dr, **ts,
                                 profile=str(f["profile"]), stress=str(f["stress"])))

    folder_runs(nc, new_labels, "new")
    worst = 0.0
    for label in new_labels:                        # S1: reproduce the table means
        r = [x for x in rows if x["label"] == label]
        for key, col in (("kappa", "kappa_z_mean_W_mK"), ("E_prod", "E_x_mean_GPa")):
            worst = max(worst, abs(st.mean(x[key] for x in r) / float(tab[label][col]) - 1))
    if worst > 1e-9:
        sys.exit(f"S1 FAILED: new-cell means differ from the table (max rel. {worst:.2e})")
    print(f"[ok] S1 16 new cells reproduce the table kappa and E means (max rel. diff {worst:.1e})")

    if args.design:
        folder_runs(Path(args.design).expanduser().resolve(), DESIGN, "design")
        print("[ok] DES3/DES4 runs read from the design folder")

    # --- group K and pristine: search, then keep the seed triple that reproduces the table
    print(f"searching {args.search} for the group-K and pristine runs ...")
    found = find_files(Path(args.search).expanduser(), KEPT)
    for label in KEPT:
        th, me, skipped = [], [], 0
        for seed, profs in found[label]["temp_profile"].items():
            for p in profs:
                e = p.with_name(p.name.replace("temp_profile_", "e_transfer_", 1))
                if not e.is_file():
                    continue
                try:
                    k, r2, mis = A.calc_kappa(p, e)
                    tm, dr = temperature_stats(p)
                except (AssertionError, ValueError):
                    skipped += 1                    # not a complete 20-bin run
                    continue
                th.append((seed, k, dict(min_R2=r2, mismatch_pct=mis, T_mean=tm, T_drift=dr,
                                         profile=str(p))))
        for seed, files in found[label]["stress_strain"].items():
            for p in files:
                try:
                    ts = tensile_stats(p)
                except (AssertionError, ValueError):
                    continue
                me.append((seed, ts["E_prod"], dict(ts, stress=str(p))))
        # identical copies of one run give identical values: keep one of each
        th = list({(c[0], round(c[1], 12)): c for c in th}.values())
        me = list({(c[0], round(c[1], 12)): c for c in me}.values())
        t3 = pick_triple(th, float(tab[label]["kappa_z_mean_W_mK"]))
        m3 = pick_triple(me, float(tab[label]["E_x_mean_GPa"]))
        print(f"  {label:16s} thermal: {len(th)} usable 20-bin runs ({skipped} skipped) -> "
              f"{'identified' if t3 else 'NOT identified'};  tensile: {len(me)} runs -> "
              f"{'identified' if m3 else 'NOT identified'}")
        if t3 and m3 and [c[0] for c in t3] != [c[0] for c in m3]:
            print(f"    note: thermal seeds {[c[0] for c in t3]}, tensile seeds {[c[0] for c in m3]}")
        for i in range(3):
            row = dict(label=label, group="reference" if label == "bulk_si" else "K")
            if t3:
                row.update(seed=t3[i][0], kappa=t3[i][1], **t3[i][2])
            if m3:
                row.update(seed_tensile=m3[i][0], **m3[i][2])
            if t3 or m3:
                rows.append(row)

    # --- outputs --------------------------------------------------------------
    cols = ["label", "group", "seed", "seed_tensile", "kappa", "min_R2", "mismatch_pct",
            "T_mean", "T_drift", "E_prod", "E_wide", "nu_y", "nu_z", "profile", "stress"]
    with open("logcheck_runs.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    out = []
    def say(s=""):
        print(s)
        out.append(s)

    def vals(key, groups):
        return [r[key] for r in rows if r["group"] in groups and key in r]

    say("\n=== Q  thermal-run quality checks (fixed criteria: R2 >= 0.95, mismatch <= 20 %)")
    for name, g in (("group K + pristine", ("K", "reference")), ("new cells (E-H)", ("new",)),
                    ("all 24 training cells", ("K", "reference", "new")), ("design cells", ("design",))):
        r2, mi = vals("min_R2", g), vals("mismatch_pct", g)
        if r2:
            say(f"  {name:22s} {len(r2):2d} runs: lowest R2 {min(r2):.4f}, largest mismatch {max(mi):.1f} %")

    say("\n=== T  production temperature (count-weighted slab mean, 100-500 ps)")
    porous = [r for r in rows if r["group"] in ("K", "new") and "T_mean" in r]
    ref = [r for r in rows if r["group"] == "reference" and "T_mean" in r]
    if porous:
        tm = [r["T_mean"] for r in porous]
        hot = max(porous, key=lambda r: r["T_mean"])
        say(f"  porous training runs ({len(tm)}): {min(tm):.1f}-{max(tm):.1f} K, median {st.median(tm):.1f} K"
            f"  (warmest {hot['label']} seed {hot['seed']})")
    if ref:
        say(f"  pristine ({len(ref)} runs): mean {st.mean(r['T_mean'] for r in ref):.1f} K")
    dr = [r["T_drift"] for r in porous + ref]
    if dr:
        say(f"  drift 400-500 ps minus 100-200 ps: {min(dr):+.2f} to {max(dr):+.2f} K, median {st.median(dr):+.2f} K")

    say("\n=== W  E_x: production window 0.05-0.5 % vs wider window 0.05-1 % (three-seed means)")
    say(f"  {'cell':16s} {'E prod':>8s} {'SD':>5s} {'E wide':>8s} {'SD':>5s} {'change':>7s}")
    changes = []
    for label in list(tab) + DESIGN:
        r = [x for x in rows if x["label"] == label and "E_wide" in x]
        if len(r) != 3:
            continue
        ep, ew = [x["E_prod"] for x in r], [x["E_wide"] for x in r]
        ch = 100 * (st.mean(ew) / st.mean(ep) - 1)
        changes.append((abs(ch), label, ch))
        say(f"  {label:16s} {st.mean(ep):8.2f} {st.stdev(ep):5.2f} {st.mean(ew):8.2f} {st.stdev(ew):5.2f} {ch:+6.1f} %")
    if changes:
        big = max(changes)
        say(f"  largest change of a three-seed mean: {big[2]:+.1f} % ({big[1]})")

    say("\n=== N  transverse contractions over 0.05-0.5 % (three-seed means)")
    nus = []
    for label in list(tab) + DESIGN:
        r = [x for x in rows if x["label"] == label and "nu_y" in x]
        if len(r) == 3:
            ny, nz = st.mean(x["nu_y"] for x in r), st.mean(x["nu_z"] for x in r)
            nus.append((abs(ny - nz), label, ny, nz))
    for d, label, ny, nz in sorted(nus, reverse=True)[:4] + [n for n in nus if n[1] == "bulk_si"]:
        say(f"  {label:16s} nu_y {ny:.3f}  nu_z {nz:.3f}  |nu_y - nu_z| {d:.3f}")

    Path("logcheck_summary.txt").write_text("\n".join(out) + "\n", encoding="utf8")
    print("\nwrote logcheck_runs.csv and logcheck_summary.txt")
    print("DONE")


if __name__ == "__main__":
    main()
