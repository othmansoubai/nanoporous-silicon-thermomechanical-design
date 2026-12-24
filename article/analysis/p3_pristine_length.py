#!/usr/bin/env python3
# =============================================================================
# p3_pristine_length.py - Paper 3: how does the PRISTINE cell's
#   conductivity, and with it the reduction of the porous cells relative to
#   pristine, change when the cell length is doubled?
# -----------------------------------------------------------------------------
# No new simulation. Existing runs only:
#   N_z = 48, 20 slabs : Paper 3's pristine runs (seeds 12345, 34567, 56789; the
#                        kappa_0 of Table 1), paths from logcheck_runs.csv
#   N_z = 48, 20 slabs : WP1's bulk_nz48 runs            (consistency check)
#   N_z = 96, 40 slabs : WP1's bulk_nz96_s40 runs        <- primary comparison
#   N_z = 96, 20 slabs : WP1's bulk_nz96 runs            (reported check)
#   and, for the reductions, the E_4x3_d0/d2/d4 runs of the length check
#   (Paper 3 at N_z = 48, WP1 at N_z = 96 with 40 slabs).
#
# The estimator, the readers, the protocol fingerprint and the statistics are
# IMPORTED from the length-check script (p3_length_check.py v1.1, pinned by md5),
# so the pristine cell is analysed exactly like the porous cells of Table S2.
#
# Checks (the script stops on any failure, before writing anything):
#   T     the length-check self-tests T1-T4, plus T5 (this script's run finder
#         and the reduction contrast on synthetic data)
#   S0    training table and length-check script are the pinned files
#   P0    the Paper 3 pristine reference log shows the Methods protocol
#   P1    every log has Paper 3's protocol; only slab count and bin width differ
#   B/A1  bins (count, width) and atom counts (24576 at N_z = 48, 49152 at 96)
#   S1/S2 Paper 3 pristine: estimator = analyze_newcells.calc_kappa, and the
#         three-seed mean = kappa_0 of Table 1
#
# Usage (MARWAN, analysis_env, login node, about a minute):
#   python p3_pristine_length.py \
#       --runs     ~/phase3_mech/p3_logcheck/logcheck_runs.csv \
#       --p3-runs  ~/phase3_mech/newcells_nov2026/runs/nemd \
#       --wp1-nemd ~/wp1_bte/nemd \
#       --newcells ~/phase3_mech/newcells_nov2026 \
#       --lcheck   ~/phase3_mech/p3_length_check/p3_length_check.py
# Writes pristine_length_runs.csv and pristine_length_summary.txt (current folder).
# =============================================================================
import argparse
import csv
import hashlib
import importlib.util
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

LCHECK_MD5 = "01c8508182b931a91ce9fa227baee9b4"      # p3_length_check.py v1.1
ATOMS = {48: 24576, 96: 49152}                       # pristine 8 x 8 x N_z cell, 8 atoms per uc
# run types: key -> (N_z, slabs, WP1 label or None, description)
RUNS = {"p3_nz48":   (48, 20, None,            "N_z = 48, 20 slabs (Paper 3, Table 1)"),
        "wp1_nz48":  (48, 20, "bulk_nz48",     "N_z = 48, 20 slabs (WP1)"),
        "nz96_s40":  (96, 40, "bulk_nz96_s40", "N_z = 96, 40 slabs (WP1)"),
        "nz96_s20":  (96, 20, "bulk_nz96",     "N_z = 96, 20 slabs (WP1)")}
ALLOWED = {"p3_nz48": set(), "wp1_nz48": {"bins: dim origin width units"},
           "nz96_s40": {"swap: Nevery dim slabs", "bins: dim origin width units"},
           "nz96_s20": {"bins: dim origin width units"}}
SLABS_TXT = {"p3_nz48": "100 z 20", "wp1_nz48": "100 z 20", "nz96_s40": "100 z 40", "nz96_s20": "100 z 20"}
KREF_FRACTION = 0.40                                  # region of interest: kappa < 0.40 kappa_0
LC = None                                             # length-check module, loaded in main()


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def stop(msg):
    sys.exit(f"CHECK FAILED: {msg}")


def wp1_files(wp1, label):
    """(seed, profile, energy, log) of every WP1 run with this exact label. The
    profile name fixes the label (bulk_nz96_seed* does not match bulk_nz96_s40);
    the log must be the single logs/ file containing '<label>_seed<s>'."""
    res, logs = wp1 / "results", wp1 / "logs"
    out = []
    for prof in sorted(res.glob(f"temp_profile_{label}_seed*.dat")):
        seed = prof.stem.split("_seed")[-1]
        en = res / f"e_transfer_{label}_seed{seed}.dat"
        cand = [p for p in logs.glob(f"*{label}_seed{seed}*") if p.is_file()]
        if not en.is_file():
            stop(f"{label} seed {seed}: no energy record {en}")
        if len(cand) != 1:
            near = sorted(p.name for p in logs.glob("*bulk*"))[:12]
            stop(f"{label} seed {seed}: {len(cand)} LAMMPS logs match '*{label}_seed{seed}*' in {logs}; "
                 f"bulk logs present: {near}")
        out.append((int(seed), prof, en, cand[0]))
    return out


def analyse(key, seed, prof, en, log, ref_fp):
    """kappa, R2, mismatch of one run after the B, A1 and P1 checks."""
    nz, nslab = RUNS[key][0], RUNS[key][1]
    fp = LC.fingerprint(log)
    bad = [f"{it}: '{fp.get(it)}' vs Paper 3 '{ref_fp.get(it)}'" for it in set(ref_fp) | set(fp)
           if fp.get(it) != ref_fp.get(it) and it not in ALLOWED[key]]
    if fp.get("swap: Nevery dim slabs") != SLABS_TXT[key]:
        bad.append(f"slabs '{fp.get('swap: Nevery dim slabs')}', expected '{SLABS_TXT[key]}'")
    if bad:
        stop(f"P1 {key} seed {seed} ({log}): PROTOCOL DIFFERENCE: " + "; ".join(bad))
    blocks = LC.read_profile(prof)
    if blocks[0][1] != nslab:
        stop(f"B {prof}: {blocks[0][1]} bins, expected {nslab}")
    width = np.diff(blocks[0][3][:, 1])
    if np.max(np.abs(width - nz * 5.431 / nslab)) > 0.05:
        stop(f"B {prof}: bin spacing {width.min():.3f}-{width.max():.3f} A, expected {nz * 5.431 / nslab:.3f} A")
    tot = np.array([b[2] for b in blocks])
    if np.max(np.abs(tot - ATOMS[nz])) > 0.01:
        stop(f"A1 {prof}: atom counts {tot.min():.3f}-{tot.max():.3f}, expected {ATOMS[nz]}")
    k, r2, mis = LC.kappa(blocks, LC.read_energy(en), LC.dt_of(fp), LC.block_ps_of(fp))
    return dict(key=key, seed=seed, kappa=k, r2=r2, mis=mis, prof=prof, log=log)


def selftest_t5():
    """T5: the run finder picks the exact label and refuses an ambiguous log;
    the reduction contrast recovers a planted change."""
    with tempfile.TemporaryDirectory() as d:
        wp1 = Path(d)
        (wp1 / "results").mkdir()
        (wp1 / "logs").mkdir()
        for lab in ("bulk_nz96", "bulk_nz96_s40"):
            for s in (12345, 45678):
                (wp1 / "results" / f"temp_profile_{lab}_seed{s}.dat").write_text("x")
                (wp1 / "results" / f"e_transfer_{lab}_seed{s}.dat").write_text("x")
                (wp1 / "logs" / f"lammps_{lab}_seed{s}.log").write_text("x")
        got = [(s, p.name) for s, p, _, _ in wp1_files(wp1, "bulk_nz96")]
        assert got == [(12345, "temp_profile_bulk_nz96_seed12345.dat"),
                       (45678, "temp_profile_bulk_nz96_seed45678.dat")], got
        (wp1 / "logs" / "copy_of_lammps_bulk_nz96_s40_seed12345.log").write_text("x")
        try:
            wp1_files(wp1, "bulk_nz96_s40")
            raise AssertionError("ambiguous log not refused")
        except SystemExit:
            pass
    # planted: reduction r = k/k0 = 0.5 at 48 and 0.4 at 96 -> change -20 %
    k0a, k0b = np.array([10.0, 10.2, 9.8]), np.array([15.0, 15.3, 14.7])
    ka, kb = 0.5 * k0a, 0.4 * k0b
    dd = LC.diff_of_contrasts(k0a, ka, k0b, kb)[0]
    assert abs(LC.pct(dd) + 20.0) < 1e-9, LC.pct(dd)
    print("[ok] T5 run finder (exact label, ambiguous log refused); reduction contrast recovers -20.0 %")


def main():
    global LC
    ap = argparse.ArgumentParser(description="Paper 3: pristine cell at doubled length")
    ap.add_argument("--runs", required=True, help="logcheck_runs.csv (paths of the Paper 3 pristine runs)")
    ap.add_argument("--p3-runs", required=True, help="Paper 3 thermal runs of the new cells: <cell>/seed<s>/")
    ap.add_argument("--wp1-nemd", required=True, help="WP1 nemd folder with results/ and logs/")
    ap.add_argument("--newcells", required=True, help="folder with analyze_newcells.py and the training table")
    ap.add_argument("--lcheck", required=True, help="p3_length_check.py (v1.1)")
    a = ap.parse_args()

    lpath = Path(a.lcheck).expanduser()
    if md5(lpath) != LCHECK_MD5:
        stop(f"S0 {lpath} is not the length-check script v1.1 (md5 {md5(lpath)})")
    spec = importlib.util.spec_from_file_location("p3_length_check", lpath)
    LC = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LC)
    nc = Path(a.newcells).expanduser().resolve()
    sys.path.insert(0, str(nc))
    import analyze_newcells
    LC.A = analyze_newcells
    LC.selftests()
    selftest_t5()

    table = nc / "training_paper3_24cells.csv"
    if md5(table) != LC.TABLE_MD5:
        stop(f"S0 training table md5 {md5(table)}")
    tab = {r["label"]: r for r in analyze_newcells.read_csv(table)}
    print(f"[ok] S0 training table and length-check script are the pinned files")

    # ---------------------------------------------------------------- pristine runs
    p3 = [r for r in csv.DictReader(open(Path(a.runs).expanduser(), encoding="utf8"))
          if r["label"] == "bulk_si" and r.get("profile")]
    if len(p3) != 3:
        stop(f"{len(p3)} Paper 3 pristine runs in {a.runs}, expected 3")
    found = []
    for r in p3:
        prof = Path(r["profile"])
        en = prof.with_name(prof.name.replace("temp_profile_", "e_transfer_", 1))
        found.append(("p3_nz48", int(r["seed"]), prof, en, prof.parent / "lammps.log"))
    wp1 = Path(a.wp1_nemd).expanduser()
    for key in ("wp1_nz48", "nz96_s40", "nz96_s20"):
        lst = wp1_files(wp1, RUNS[key][2])
        if len(lst) < 3:
            stop(f"{RUNS[key][2]}: {len(lst)} runs found in {wp1 / 'results'}, at least 3 needed")
        found += [(key, s, p, e, l) for s, p, e, l in lst]
    for key in RUNS:
        seeds = sorted(s for k, s, *_ in found if k == key)
        print(f"     {RUNS[key][3]:38s} seeds {seeds}")

    ref_log = next(f[4] for f in found if f[0] == "p3_nz48" and f[1] == 12345)
    ref_fp = LC.fingerprint(ref_log)
    off = {k: (ref_fp.get(k), v) for k, v in LC.P3_PROTOCOL.items() if ref_fp.get(k) != v}
    if off:
        stop(f"P0 the Paper 3 pristine reference log differs from the Methods protocol: {off}")
    print("[ok] P0 the Paper 3 pristine reference run has the protocol of the Methods")
    runs = [analyse(k, s, p, e, l, ref_fp) for k, s, p, e, l in found]
    print("[ok] P1 every pristine run has Paper 3's protocol (only slab count / bin width differ)")
    print("[ok] B/A1 bins and atom counts as expected (24576 at N_z = 48, 49152 at N_z = 96)")

    worst = 0.0
    for r in runs:
        if r["key"] == "p3_nz48":
            want = LC.A.calc_kappa(r["prof"], r["prof"].with_name(
                r["prof"].name.replace("temp_profile_", "e_transfer_", 1)))
            for got, w in zip((r["kappa"], r["r2"], r["mis"]), want):
                worst = max(worst, abs(got - w) / max(abs(w), 1e-300))
    k0 = {key: np.array([r["kappa"] for r in runs if r["key"] == key]) for key in RUNS}
    s2 = abs(k0["p3_nz48"].mean() / float(tab["bulk_si"]["kappa_z_mean_W_mK"]) - 1)
    if worst > 1e-12 or s2 > 1e-9:
        stop(f"S1/S2 Paper 3 pristine: estimator diff {worst:.1e}, mean vs Table 1 {s2:.1e}")
    print(f"[ok] S1/S2 Paper 3 pristine: estimator = calc_kappa; mean {k0['p3_nz48'].mean():.3f} = Table 1")

    # ---------------------------------------------------------------- porous E cells (as Table S2)
    p3dir = Path(a.p3_runs).expanduser()
    K = {"nz48": {}, "nz96_s40": {}}
    for key in K:
        for c in LC.CELLS:
            ks = []
            for s in LC.SEEDS:
                prof, en, log = LC.find_run(key, c, s, p3dir, wp1)
                fp = LC.fingerprint(log)
                ks.append(LC.kappa(LC.read_profile(prof), LC.read_energy(en), LC.dt_of(fp), LC.block_ps_of(fp))[0])
            K[key][c] = np.array(ks)
    if max(abs(K["nz48"][c].mean() / float(tab[c]["kappa_z_mean_W_mK"]) - 1) for c in LC.CELLS) > 1e-9:
        stop("S2 E cells at N_z = 48 differ from Table 1")
    print("[ok] E cells recomputed exactly as in the length check (N_z = 48 means = Table 1)")

    # ---------------------------------------------------------------- results
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("\n=== Q  run quality (screening criteria R2 >= 0.95, mismatch <= 20 %)")
    for key in RUNS:
        rr = [r for r in runs if r["key"] == key]
        say(f"  {RUNS[key][3]:38s} lowest R2 {min(r['r2'] for r in rr):.4f}, largest mismatch "
            f"{max(r['mis'] for r in rr):5.1f} %, outside: {sum(r['r2'] < 0.95 or r['mis'] > 20 for r in rr)}"
            f" of {len(rr)}")
    say("\n=== K0 pristine kappa (W/m/K), mean +/- SD")
    for key in RUNS:
        say(f"  {RUNS[key][3]:38s} {k0[key].mean():7.3f} +/- {k0[key].std(ddof=1):.3f}  (n = {len(k0[key])})")
    dd, lo, hi, df = LC.welch_log(k0["p3_nz48"], k0["wp1_nz48"])
    say(f"\n  consistency at N_z = 48, WP1 / Paper 3: {LC.pct(dd):+.1f} % (interval {LC.pct(lo):+.1f} to "
        f"{LC.pct(hi):+.1f} %; contains 0: {'yes' if lo <= 0 <= hi else 'NO'})")
    say("\n=== L0 pristine length dependence: kappa_0(N_z = 96) / kappa_0(N_z = 48, Paper 3)")
    for key in ("nz96_s40", "nz96_s20"):
        dd, lo, hi, df = LC.welch_log(k0["p3_nz48"], k0[key])
        say(f"  {RUNS[key][3]:38s} x{math.exp(dd):.3f} ({LC.pct(dd):+.1f} %; interval {LC.pct(lo):+.1f} "
            f"to {LC.pct(hi):+.1f} %)")
    say("  porous E cells, same comparison (40 slabs, Table S2):")
    for c in LC.CELLS:
        dd, lo, hi, df = LC.welch_log(K["nz48"][c], K["nz96_s40"][c])
        say(f"    {c}: {LC.pct(dd):+.1f} % (interval {LC.pct(lo):+.1f} to {LC.pct(hi):+.1f} %)")
    say("\n=== R  reduction relative to pristine, kappa/kappa_0, at both lengths (40 slabs at N_z = 96)")
    for c in LC.CELLS:
        r48 = K["nz48"][c].mean() / k0["p3_nz48"].mean()
        r96 = K["nz96_s40"][c].mean() / k0["nz96_s40"].mean()
        dd, lo, hi, df = LC.diff_of_contrasts(k0["p3_nz48"], K["nz48"][c], k0["nz96_s40"], K["nz96_s40"][c])
        say(f"  {c}: {r48:.3f} -> {r96:.3f} (reduction {100 * (1 - r48):.1f} % -> {100 * (1 - r96):.1f} %); "
            f"change of kappa/kappa_0 {LC.pct(dd):+.1f} % (interval {LC.pct(lo):+.1f} to {LC.pct(hi):+.1f} %)")
    kr48, kr96 = KREF_FRACTION * k0["p3_nz48"].mean(), KREF_FRACTION * k0["nz96_s40"].mean()
    say(f"\n  region-of-interest threshold 0.40 kappa_0: {kr48:.3f} (N_z = 48) -> {kr96:.3f} W/m/K (N_z = 96)")
    for c in LC.CELLS:
        say(f"    {c}: inside at N_z = 48: {'yes' if K['nz48'][c].mean() < kr48 else 'no'}; "
            f"at N_z = 96: {'yes' if K['nz96_s40'][c].mean() < kr96 else 'no'}")

    with open("pristine_length_runs.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run_type", "N_z", "slabs", "seed", "kappa_z", "min_R2", "mismatch_pct", "profile", "log"])
        for r in runs:
            w.writerow([r["key"], RUNS[r["key"]][0], RUNS[r["key"]][1], r["seed"], f"{r['kappa']:.6g}",
                        f"{r['r2']:.5f}", f"{r['mis']:.3f}", str(r["prof"]), str(r["log"])])
    Path("pristine_length_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\nwrote pristine_length_runs.csv and pristine_length_summary.txt")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
