#!/usr/bin/env python3
# =============================================================================
# p3_tersoff_check.py - Paper 3, review item A3: do the two geometric levers
#   persist with a second interatomic potential (Tersoff T3)?
# -----------------------------------------------------------------------------
# The rules are those of RULES_FROZEN.md, fixed before any Tersoff run; this
# script implements them and prints a verdict per rule. Nothing is decided
# after the results are seen.
#
# Data
#   Tersoff : runs/nemd/<cell>/seed<s>/ and runs/tensile/<cell>/seed<s>/ of this
#             folder (4 cells x 3 seeds x 2 kinds = 24 runs)
#   SW      : the same cells and seeds from Paper 3 (per-seed kappa and E of
#             logcheck_runs.csv; their means must equal Table 1)
# Estimators: analyze_newcells.calc_kappa and calc_modulus, imported unchanged
#             (pinned by md5), exactly as for every Paper 3 value.
#
# Quantities (geometric-mean ratio of the three runs, 95 % Welch interval on ln)
#   Q1  kappa(E_4x3_d4) / kappa(E_4x3_d0)       stagger lever, heat
#   Q2  E(F_6x2_d2) / E(F_2x6_d2)               orientation lever, stiffness
#   Q3  kappa(F_6x2_d2) / kappa(F_2x6_d2)       symmetry control (must contain 1)
#   Q4  E(E_4x3_d4) / E(E_4x3_d0)               stagger cost in stiffness (descriptive)
# Rules
#   R0  integrity: every run COMPLETED, atom count, Tersoff deck and potential
#       (from the log and metadata); screening R2 >= 0.95, mismatch <= 20 %
#       reported (no run is removed)
#   R1  stagger lever persists  <=> Q1 interval entirely below 1
#   R2  orientation lever persists <=> Q2 interval entirely above 1
#   R3  symmetry control passes  <=> Q3 interval contains 1
#   R4  Tersoff / SW for Q1 and Q2 (difference of ln contrasts, Welch interval):
#       reported, no pass/fail
# Checks: F0 frozen files (FROZEN_MD5.txt), A0 analyze_newcells.py and the
#   training table pinned, S0 SW per-seed values = Table 1; self-tests T1-T4.
#
# Usage (MARWAN, analysis_env, login node):
#   python p3_tersoff_check.py --camp ~/phase3_mech/tersoff_dec2026 \
#       --newcells ~/phase3_mech/newcells_nov2026 \
#       --logcheck ~/phase3_mech/p3_logcheck/logcheck_runs.csv  [--partial]
# Writes tersoff_runs.csv, tersoff_summary.txt and tableS5_rows.tex in --camp.
# =============================================================================
import argparse
import csv
import hashlib
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

MD5_ANALYZE = "070c33f4a5bff505db5f4fa995d9d629"      # analyze_newcells.py (Paper 3 estimators)
MD5_TABLE = "59b31d9c01a58982511e1b138ae0c3f0"        # training_paper3_24cells.csv
SHA_DECK = {"nemd": "9e6f18cd7075531c4ee47cf51eecccca5751ab30ad6c3317eebdeefcc80654d0",
            "tensile": "97055c77332751954faf1b77c1e785eda786b9d90d4f205ffb346c30a43071f3"}
SHA_POT = "c2c065fa75d7946f16e0f867de2d77da77e2b5515a9919ce9950bc23e107cd80"
CELLS = ["E_4x3_d0", "E_4x3_d4", "F_2x6_d2", "F_6x2_d2"]
SEEDS = [12345, 45678, 78901]
Q = {  # name: (property, denominator cell, numerator cell, description)
    "Q1": ("kappa", "E_4x3_d0", "E_4x3_d4", "stagger lever, kappa(d4)/kappa(d0)"),
    "Q2": ("E", "F_2x6_d2", "F_6x2_d2", "orientation lever, E(wide)/E(tall), pair P2"),
    "Q3": ("kappa", "F_2x6_d2", "F_6x2_d2", "symmetry control, kappa(wide)/kappa(tall), pair P2"),
    "Q4": ("E", "E_4x3_d0", "E_4x3_d4", "stagger cost, E(d4)/E(d0)"),
}
A = None   # analyze_newcells, loaded in main()


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def stop(msg):
    sys.exit(f"CHECK FAILED: {msg}")


# ============================================================================ statistics
def welch_log(a, b):
    """Geometric-mean ratio b/a, its 95 % Welch interval (on ln) and the dof."""
    la, lb = np.log(a), np.log(b)
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
    t = stats.t.ppf(0.975, df)
    d = lb.mean() - la.mean()
    h = t * math.sqrt(va + vb)
    return math.exp(d), math.exp(d - h), math.exp(d + h), df


def ratio_of_ratios(x0, x1, y0, y1):
    """(y1/y0) / (x1/x0) as a geometric-mean ratio with a Welch-Satterthwaite
    95 % interval: how the Tersoff contrast (y) compares with the SW one (x)."""
    g = [np.log(v) for v in (x0, x1, y0, y1)]
    var = [v.var(ddof=1) / len(v) for v in g]
    d = (g[3].mean() - g[2].mean()) - (g[1].mean() - g[0].mean())
    df = sum(var) ** 2 / sum(vi ** 2 / (len(v) - 1) for vi, v in zip(var, g))
    h = stats.t.ppf(0.975, df) * math.sqrt(sum(var))
    return math.exp(d), math.exp(d - h), math.exp(d + h), df


def verdict(rule, lo, hi):
    """Rule verdicts as fixed in RULES_FROZEN.md."""
    if rule == "R1":
        return "PERSISTS" if hi < 1 else ("REVERSED" if lo > 1 else "NOT RESOLVED")
    if rule == "R2":
        return "PERSISTS" if lo > 1 else ("REVERSED" if hi < 1 else "NOT RESOLVED")
    if rule == "R3":
        return "PASS" if lo <= 1 <= hi else "FAIL"
    raise ValueError(rule)


# ============================================================================ self-tests
def synthetic_thermal(folder, kappa, rate_ev_ps=0.7):
    """Profile + energy file in the production format with an exact kappa."""
    grad = rate_ev_ps * A.EV_TO_J / 1e-12 / (2 * A.AREA * kappa)
    z = (np.arange(20) + 0.5) * 48 * 5.431 / 20
    shape = np.where(np.arange(20) <= 10, z - z[0], (z[10] - z[0]) - (z - z[10])) * 1e-10
    T = 290 + grad * shape
    rows = ["# Chunk-averaged data", "# Timestep Number-of-chunks Total-count", "# Chunk Coord1 Ncount temp"]
    for k in range(1, 51):
        rows.append(f"{k * 10000} 20 19248")
        rows += [f"{i + 1} {z[i]:.6f} 962.4 {T[i]:.10f}" for i in range(20)]
    p, e = Path(folder) / "p.dat", Path(folder) / "e.dat"
    p.write_text("\n".join(rows) + "\n")
    e.write_text("# t\n" + "\n".join(f"{k * 10000} {rate_ev_ps * k * 10:.10f}" for k in range(51)) + "\n")
    return p, e


def self_tests():
    with tempfile.TemporaryDirectory() as d:
        p, e = synthetic_thermal(d, 2.345)
        k, r2, mis = A.calc_kappa(p, e)
        assert abs(k / 2.345 - 1) < 1e-9 and r2 > 0.999999 and mis < 1e-6, (k, r2, mis)
        s = Path(d) / "s.dat"
        eps = np.arange(0, 0.02, 1e-5)
        s.write_text("# step temp exx eyy ezz sxx syy szz evol\n" + "\n".join(
            f"{i} 300 {x:.8f} 0 0 {63.21 * x:.10f} 0 0 0" for i, x in enumerate(eps)) + "\n")
        assert abs(A.calc_modulus(s) / 63.21 - 1) < 1e-9
    print("[ok] T1 the imported estimators return planted kappa and E exactly")
    a = np.array([1.0, 1.1, 0.9])
    r, lo, hi, _ = welch_log(a, a)
    assert abs(r - 1) < 1e-12 and lo < 1 < hi
    r, lo, hi, _ = welch_log(a, 0.5 * a)
    assert abs(r - 0.5) < 1e-12 and hi < 1
    r, lo, hi, _ = ratio_of_ratios(a, 0.5 * a, 2 * a, a)
    assert abs(r - 1) < 1e-12
    print("[ok] T2 Welch ratios: planted 1, 0.5 and an unchanged contrast recovered")
    assert verdict("R1", 0.4, 0.5) == "PERSISTS" and verdict("R1", 0.9, 1.1) == "NOT RESOLVED" \
        and verdict("R1", 1.1, 1.2) == "REVERSED"
    assert verdict("R2", 1.5, 1.9) == "PERSISTS" and verdict("R2", 0.9, 1.1) == "NOT RESOLVED"
    assert verdict("R3", 0.9, 1.1) == "PASS" and verdict("R3", 1.05, 1.2) == "FAIL"
    print("[ok] T3 rule verdicts behave as written in RULES_FROZEN.md")


# ============================================================================ main
def main():
    global A
    ap = argparse.ArgumentParser(description="Paper 3: Tersoff second-potential check (review A3)")
    ap.add_argument("--camp", required=True, help="this folder (~/phase3_mech/tersoff_dec2026)")
    ap.add_argument("--newcells", required=True, help="~/phase3_mech/newcells_nov2026 (analyze_newcells.py, table)")
    ap.add_argument("--logcheck", required=True, help="logcheck_runs.csv (per-seed SW values)")
    ap.add_argument("--partial", action="store_true", help="report the cells finished so far, no verdict")
    a = ap.parse_args()
    camp = Path(a.camp).expanduser().resolve()
    nc = Path(a.newcells).expanduser().resolve()

    # F0 frozen files
    r = subprocess.run(["md5sum", "-c", "--quiet", "FROZEN_MD5.txt"], cwd=camp, capture_output=True, text=True)
    if r.returncode != 0:
        stop(f"F0 frozen files changed:\n{r.stdout}{r.stderr}")
    print(f"[ok] F0 every frozen file unchanged (FROZEN_MD5.txt md5 {md5(camp / 'FROZEN_MD5.txt')})")
    if md5(nc / "analyze_newcells.py") != MD5_ANALYZE:
        stop(f"A0 {nc / 'analyze_newcells.py'} is not the Paper 3 estimator file (md5 {md5(nc / 'analyze_newcells.py')})")
    if md5(nc / "training_paper3_24cells.csv") != MD5_TABLE:
        stop("A0 training table differs from the pinned file")
    sys.path.insert(0, str(nc))
    import analyze_newcells
    A = analyze_newcells
    print("[ok] A0 analyze_newcells.py and the training table are the pinned Paper 3 files")
    self_tests()

    # ------------------------------------------------------------ SW reference
    tab = {r["label"]: r for r in A.read_csv(nc / "training_paper3_24cells.csv")}
    sw = {c: {"kappa": [], "E": []} for c in CELLS}
    for r in csv.DictReader(open(Path(a.logcheck).expanduser(), encoding="utf8")):
        if r["label"] in sw and int(r["seed"]) in SEEDS:
            sw[r["label"]]["kappa"].append(float(r["kappa"]))
            sw[r["label"]]["E"].append(float(r["E_prod"]))
    for c in CELLS:
        if len(sw[c]["kappa"]) != 3:
            stop(f"S0 {c}: {len(sw[c]['kappa'])} SW runs in logcheck_runs.csv")
        for q, col in (("kappa", "kappa_z_mean_W_mK"), ("E", "E_x_mean_GPa")):
            if abs(np.mean(sw[c][q]) / float(tab[c][col]) - 1) > 1e-9:
                stop(f"S0 {c} {q}: SW mean {np.mean(sw[c][q])} differs from Table 1 {tab[c][col]}")
        sw[c] = {q: np.array(v) for q, v in sw[c].items()}
    print("[ok] S0 SW per-seed values of the four cells reproduce Table 1")

    # ------------------------------------------------------------ Tersoff runs
    manifest = {r["label"]: r for r in A.read_csv(camp / "geometry_manifest.csv")}
    rows, missing = [], []
    for c in CELLS:
        n_exp = int(manifest[c]["expected_remaining_atoms"])
        for s in SEEDS:
            f = A.run_files(camp, c, s)
            if not (f["t_done"].is_file() and f["m_done"].is_file()):
                missing.append(f"{c} seed {s}")
                continue
            for kind, d, marker in (("nemd", f["profile"].parent, f">>> ATOMS: bulk=24576  remaining={n_exp}"),
                                    ("tensile", f["stress"].parent, f">>> ATOMS_FINAL: {n_exp}")):
                log = (d / "lammps.log").read_text(errors="replace").splitlines()
                meta = (d / "metadata.txt").read_text()
                if "pair_style tersoff" not in log or "pair_coeff * * SiCGe.tersoff Si(C)" not in log:
                    stop(f"R0 {d}: the log does not show the Tersoff potential lines")
                if marker not in log:
                    stop(f"R0 {d}: atom count line '{marker}' missing")
                if SHA_DECK[kind] not in meta or SHA_POT not in meta:
                    stop(f"R0 {d}: metadata does not record the frozen deck and potential checksums")
            k, r2, mis = A.calc_kappa(f["profile"], f["energy"])
            rows.append(dict(cell=c, seed=s, kappa=k, r2=r2, mis=mis, E=A.calc_modulus(f["stress"])))
    if missing and not a.partial:
        stop(f"R0 runs not complete: {', '.join(missing)} (use --partial to look at finished cells)")
    print(f"[ok] R0 {len(rows)} cell-seed pairs complete: Tersoff deck and potential in every log and "
          f"metadata, expected atom counts" + (f"; not yet complete: {len(missing)}" if missing else ""))

    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("\n=== R0 screening of the Tersoff thermal runs (R2 >= 0.95, mismatch <= 20 %; nothing removed)")
    say(f"  lowest R2 {min(r['r2'] for r in rows):.4f}, largest mismatch {max(r['mis'] for r in rows):.1f} %, "
        f"outside the criteria: {sum(r['r2'] < 0.95 or r['mis'] > 20 for r in rows)} of {len(rows)}")
    ts = {c: {q: np.array([r[q] for r in rows if r["cell"] == c]) for q in ("kappa", "E")} for c in CELLS}
    say("\n=== M  three-run means +/- SD (absolute values are potential-specific; only ratios are compared)")
    say(f"  {'cell':10s} {'kappa SW':>16s} {'kappa Tersoff':>16s} {'E SW (GPa)':>15s} {'E Tersoff':>15s}")
    for c in CELLS:
        t = ts[c]
        tk = f"{t['kappa'].mean():.3f} +/- {t['kappa'].std(ddof=1):.3f}" if len(t["kappa"]) > 1 else "-"
        te = f"{t['E'].mean():.1f} +/- {t['E'].std(ddof=1):.1f}" if len(t["E"]) > 1 else "-"
        say(f"  {c:10s} {sw[c]['kappa'].mean():8.3f} +/- {sw[c]['kappa'].std(ddof=1):.3f} {tk:>16s} "
            f"{sw[c]['E'].mean():7.1f} +/- {sw[c]['E'].std(ddof=1):.1f} {te:>15s}")
    complete = all(len(ts[c]["kappa"]) == 3 for c in CELLS)
    if not complete:
        say("\n(partial data: ratios and verdicts are printed only when all 24 runs are complete)")
        Path(camp / "tersoff_summary_partial.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
        print("PARTIAL REPORT (no verdict)")
        return

    say("\n=== Q  ratios: geometric mean of three runs, 95 % Welch interval")
    res, tex = {}, []
    for name, (q, den, num, desc) in Q.items():
        rs = welch_log(sw[den][q], sw[num][q])
        rt = welch_log(ts[den][q], ts[num][q])
        rr = ratio_of_ratios(sw[den][q], sw[num][q], ts[den][q], ts[num][q])
        res[name] = (rs, rt, rr)
        say(f"  {name} {desc}")
        say(f"     SW      {rs[0]:.3f}  [{rs[1]:.3f}, {rs[2]:.3f}]")
        say(f"     Tersoff {rt[0]:.3f}  [{rt[1]:.3f}, {rt[2]:.3f}]")
        say(f"     Tersoff / SW {rr[0]:.3f}  [{rr[1]:.3f}, {rr[2]:.3f}]")
        tex.append(f"{desc.split(',')[0].capitalize()} & {rs[0]:.3f} [{rs[1]:.3f}, {rs[2]:.3f}] & "
                   f"{rt[0]:.3f} [{rt[1]:.3f}, {rt[2]:.3f}] & {rr[0]:.3f} [{rr[1]:.3f}, {rr[2]:.3f}] \\\\")
    say("\n=== VERDICTS (rules of RULES_FROZEN.md)")
    v1 = verdict("R1", res["Q1"][1][1], res["Q1"][1][2])
    v2 = verdict("R2", res["Q2"][1][1], res["Q2"][1][2])
    v3 = verdict("R3", res["Q3"][1][1], res["Q3"][1][2])
    say(f"  R1 stagger lever (Q1 interval below 1):        {v1}")
    say(f"  R2 orientation lever (Q2 interval above 1):    {v2}")
    say(f"  R3 symmetry control (Q3 interval contains 1):  {v3}")
    say(f"  R4 magnitudes, Tersoff/SW: Q1 {res['Q1'][2][0]:.3f} [{res['Q1'][2][1]:.3f}, {res['Q1'][2][2]:.3f}], "
        f"Q2 {res['Q2'][2][0]:.3f} [{res['Q2'][2][1]:.3f}, {res['Q2'][2][2]:.3f}] (reported, no pass/fail)")

    with open(camp / "tersoff_runs.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["cell", "seed", "kappa_z_W_mK", "min_R2", "mismatch_pct", "E_x_GPa"])
        for r in rows:
            w.writerow([r["cell"], r["seed"], f"{r['kappa']:.6g}", f"{r['r2']:.5f}", f"{r['mis']:.3f}", f"{r['E']:.4f}"])
    (camp / "tersoff_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    (camp / "tableS5_rows.tex").write_text("\n".join(tex) + "\n", encoding="utf8")
    print("\nwrote tersoff_runs.csv, tersoff_summary.txt, tableS5_rows.tex")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
