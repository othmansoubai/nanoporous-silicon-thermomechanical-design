#!/usr/bin/env python3
# =============================================================================
# p3_kappa_sensitivity.py  -  Paper 3, Section 3.7 (Numerical robustness):
#   sensitivity of kappa_z to the analysis conventions, computed from the
#   EXISTING temperature profiles and energy logs (no new MD).
# -----------------------------------------------------------------------------
# Conventions compared (bins numbered 1-20 as in the paper; slabs 1 and 11 are
# the exchange slabs; production = Eq. (2) of the draft):
#   prod    bins 3-9 and 13-19 (window C), 100-500 ps     <- production
#   narrow  bins 4-8 and 14-18,            100-500 ps
#   late    bins 3-9 and 13-19,            300-500 ps     (last 50 % of production)
#   both    bins 4-8 and 14-18,            300-500 ps
# In 'late' and 'both', the heat rate dQ/dt is fitted over the same 300-500 ps
# as the profile, exactly as production uses 100-500 ps for both.
#
# Everything else is the production estimator of analyze_newcells.py (imported
# unchanged from --newcells, constants included): mean of the 10-ps profile
# blocks, separate linear fit of each branch, kappa = |dQ/dt| / (2 A mean|g|),
# A = (8a)^2. With the 'prod' settings the code below reproduces
# analyze_newcells.calc_kappa exactly (self-test S1).
#
# Inputs
#   --runs      logcheck_runs.csv written by p3_logcheck v2 (one row per run,
#               with the path of each temperature profile). The energy log of a
#               run is the file of the same name with e_transfer_ instead of
#               temp_profile_ (the same rule as the log check).
#   --newcells  folder with analyze_newcells.py and training_paper3_24cells.csv
# Outputs (in --out, default: the current folder)
#   kappa_sensitivity_runs.csv     one row per run: kappa, min R^2, mismatch per convention
#   kappa_sensitivity_cells.csv    one row per cell: three-seed mean, SD, change vs prod
#   kappa_sensitivity_summary.txt  the numbers for Section 3.7 and the SI
#
# Self-tests (the script stops on any failure)
#   T1  noise-free linear profile, constant heat rate: all four conventions
#       return the exact kappa, and so does analyze_newcells.calc_kappa
#   T2  gradient and heat rate change at 300 ps: 'late' and 'both' return the
#       exact late-time kappa; 'prod' and 'narrow' agree (the profile is linear)
#   T3  perturbation confined to bins 3, 9, 13 and 19: 'narrow' returns the
#       exact kappa and 'prod' does not (checks the 1-based bin numbering)
#   S0  training table = the pinned one (md5 59b31d9c01a58982511e1b138ae0c3f0)
#   S1  'prod' reproduces analyze_newcells.calc_kappa (kappa, R^2, mismatch)
#       for every run
#   S2  'prod' reproduces the kappa column of logcheck_runs.csv for every run
#       (same files as the log check)
#   S3  three-seed 'prod' means reproduce the training table: the 16 new cells
#       to 1e-9, group K and the pristine cell to 0.1 % (the log-check
#       identification tolerance)
#
# Usage (MARWAN, analysis_env; a few seconds on the login node)
#   python p3_kappa_sensitivity.py \
#       --runs ~/phase3_mech/p3_logcheck/logcheck_runs.csv \
#       --newcells ~/phase3_mech/newcells_nov2026
#   Self-tests T1-T3 only:
#   python p3_kappa_sensitivity.py --newcells ~/phase3_mech/newcells_nov2026 --selftest
# =============================================================================
import argparse
import csv
import hashlib
import math
import statistics as st
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

TABLE_MD5 = "59b31d9c01a58982511e1b138ae0c3f0"
T_END_PS = 500             # end of the production run
BLOCK_PS = 10              # length of one profile block = energy-log interval
STEPS_PER_PS = 1000        # timestep 1 fs (analyze_newcells uses step * 1e-15 s)
NEW_TOL, KEPT_TOL = 1e-9, 1e-3     # S3 tolerances (relative)

# name -> fit branches (first bin, last bin; 1-based, inclusive) and start of
# the averaging interval in ps (the interval always ends at T_END_PS).
CONV = {
    "prod":   dict(branches=((3, 9), (13, 19)), t0=100, text="bins 3-9 / 13-19, 100-500 ps (production)"),
    "narrow": dict(branches=((4, 8), (14, 18)), t0=100, text="bins 4-8 / 14-18, 100-500 ps"),
    "late":   dict(branches=((3, 9), (13, 19)), t0=300, text="bins 3-9 / 13-19, 300-500 ps"),
    "both":   dict(branches=((4, 8), (14, 18)), t0=300, text="bins 4-8 / 14-18, 300-500 ps"),
}
NAMES = list(CONV)
VARIANTS = NAMES[1:]

# The eight x<->y transpose pairs (pair, wide, tall), as in Table 1, and the stagger series.
PAIRS = [("P1", "F_3x2_d1", "F_2x3_d1"), ("P2", "F_6x2_d2", "F_2x6_d2"), ("P3", "E_4x3_d3", "F_3x4_d3"),
         ("P4", "INV1_AR2.5_s37", "G_2x5_d3"), ("P5", "DES1_5x3_s3", "G_3x5_d3"),
         ("P6", "DES2_5x4_s2", "G_4x5_d2"), ("P7", "ORI25_W_s1", "ORI25_T_s1"),
         ("P8", "ORI35_W_s2", "ORI35_T_s2")]
STAGGER = [f"E_4x3_d{d}" for d in range(5)]

A = None   # the analyze_newcells module, loaded in main()


# ----------------------------------------------------------------- estimator
def read_profile_blocks(path):
    """All blocks of a 20-bin LAMMPS fix ave/chunk file, in file order.

    Layout (as analyze_newcells.profile_average): comment lines starting with
    '#', then per block a header 'step nchunk total' and 20 lines
    'chunk z count T'. Returns a list of (step, array(20, 4)).
    """
    lines = Path(path).read_text().splitlines()
    blocks, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        head = s.split()
        if len(head) != 3 or int(head[1]) != 20:
            raise ValueError(f"{path}: not a 20-bin profile (block header {head})")
        blocks.append((int(head[0]),
                       np.array([[float(v) for v in lines[j].split()] for j in range(i + 1, i + 21)])))
        i += 21
    steps = [b[0] for b in blocks]
    if len(set(steps)) != len(steps):
        raise ValueError(f"{path}: repeated block steps (restarted run?)")
    if max(steps) != T_END_PS * STEPS_PER_PS:
        raise ValueError(f"{path}: last block at step {max(steps)}, expected {T_END_PS * STEPS_PER_PS}")
    return blocks


def kappa_conv(blocks, energy, conv):
    """kappa_z (W/m/K), minimum branch R^2 and branch-slope mismatch (%) for
    one convention. blocks: read_profile_blocks(); energy: array (step, E_eV)."""
    c = CONV[conv]
    n_blocks = (T_END_PS - c["t0"]) // BLOCK_PS
    first = (c["t0"] + BLOCK_PS) * STEPS_PER_PS          # block ending t0 + 10 ps covers t0..t0+10
    sel = [a for s, a in blocks if s >= first]
    if len(sel) != n_blocks:
        raise ValueError(f"{conv}: {len(sel)} profile blocks instead of {n_blocks}")
    a = np.mean(sel, axis=0)                             # columns: chunk, z (A), count, T (K)
    slopes, r2 = [], []
    for lo, hi in c["branches"]:
        sl = np.arange(lo - 1, hi)                       # bins lo..hi (1-based) -> rows lo-1..hi-1
        x, y = a[sl, 1] * 1e-10, a[sl, 3]
        m, b = np.polyfit(x, y, 1)
        ss_res = float(np.sum((y - (m * x + b)) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        slopes.append(m)
        r2.append(1 - ss_res / ss_tot)
    if slopes[0] * slopes[1] >= 0:
        raise ValueError(f"{conv}: branch gradients must have opposite signs")
    en = energy[energy[:, 0] >= c["t0"] * STEPS_PER_PS]
    if len(en) != n_blocks + 1:
        raise ValueError(f"{conv}: {len(en)} energy points instead of {n_blocks + 1}")
    rate = np.polyfit(en[:, 0] * 1e-15, en[:, 1] * A.EV_TO_J, 1)[0]     # J/s
    kappa = abs(rate) / (2 * A.AREA * np.mean(np.abs(slopes)))
    mismatch = 200 * abs(abs(slopes[0]) - abs(slopes[1])) / (abs(slopes[0]) + abs(slopes[1]))
    return float(kappa), min(r2), float(mismatch)


def all_conventions(profile, energy_file):
    """{convention: (kappa, min R^2, mismatch)} for one run (files read once)."""
    blocks = read_profile_blocks(profile)
    energy = np.loadtxt(energy_file, comments="#")
    return {c: kappa_conv(blocks, energy, c) for c in NAMES}


# ----------------------------------------------------------------- statistics
def welch(a, b):
    """95 % Welch interval for mean(b) - mean(a) (as p3_results_stats.py)."""
    ma, mb, va, vb = st.mean(a), st.mean(b), st.variance(a), st.variance(b)
    se = math.sqrt(va / 3 + vb / 3)
    df = (va / 3 + vb / 3) ** 2 / ((va / 3) ** 2 / 2 + (vb / 3) ** 2 / 2)
    t = stats.t.ppf(0.975, df)
    return mb - ma, mb - ma - t * se, mb - ma + t * se


def front(points):
    """Non-dominated labels (minimise kappa, maximise E), as p3_results_stats.py."""
    return sorted([l for l, p in points.items()
                   if not any(q[0] <= p[0] and q[1] >= p[1] and q != p for q in points.values())],
                  key=lambda l: points[l][0])


# ----------------------------------------------------------------- self-tests T1-T3
LZ_A = 48 * 5.431                       # cell length (A), 20 bins of L_z/20
Z = (np.arange(20) + 0.5) * LZ_A / 20   # bin centres (A)


def shape():
    """Profile shape with unit gradient (K per m): rises from bin 1 to bin 11,
    falls from bin 11 to bin 20, so branch 1 (bins 3-9) has slope +1 and
    branch 2 (bins 13-19) slope -1."""
    s = np.where(np.arange(20) <= 10, Z - Z[0], (Z[10] - Z[0]) - (Z - Z[10])) * 1e-10
    return s


def write_case(folder, name, grad, rate, perturb=None):
    """Write a synthetic temp_profile_/e_transfer_ pair in the LAMMPS layout.
    grad(t_ps) -> gradient magnitude (K/m) of the block ending at t_ps;
    rate(t_ps) -> heat rate (eV/fs) during the 10 ps ending at t_ps;
    perturb: optional array (20,) of K added to every block."""
    p = Path(folder) / f"temp_profile_{name}_seed1.dat"
    e = Path(folder) / f"e_transfer_{name}_seed1.dat"
    lines = ["# Chunk-averaged data for fix tprof and group all",
             "# Timestep Number-of-chunks Total-count", "# Chunk Coord1 Ncount temp"]
    for t in range(BLOCK_PS, T_END_PS + 1, BLOCK_PS):
        T = 290.0 + grad(t) * shape() + (0 if perturb is None else perturb)
        lines.append(f"{t * STEPS_PER_PS} 20 20000")
        lines += [f"{i + 1} {Z[i]:.6f} 1000 {T[i]:.10f}" for i in range(20)]
    p.write_text("\n".join(lines) + "\n")
    E, rows = 0.0, ["# Time-averaged data for fix E_log", "# TimeStep v_E_xfr", "0 0"]
    for t in range(BLOCK_PS, T_END_PS + 1, BLOCK_PS):
        E += rate(t) * BLOCK_PS * STEPS_PER_PS           # eV
        rows.append(f"{t * STEPS_PER_PS} {E:.10f}")
    e.write_text("\n".join(rows) + "\n")
    return p, e


def exact_kappa(rate_ev_fs, grad):
    return rate_ev_fs * A.EV_TO_J / 1e-15 / (2 * A.AREA * grad)


def selftests():
    def close(a, b, tol):
        return abs(a / b - 1) < tol
    with tempfile.TemporaryDirectory() as d:
        g0, r0 = 1.5e9, 7.0e-4
        # T1: linear, stationary
        p, e = write_case(d, "T1", lambda t: g0, lambda t: r0)
        res, k0 = all_conventions(p, e), exact_kappa(r0, g0)
        assert all(close(res[c][0], k0, 1e-7) for c in NAMES), ("T1", res, k0)
        assert close(A.calc_kappa(p, e)[0], k0, 1e-7), "T1: analyze_newcells differs"
        print(f"[ok] T1 linear stationary profile: all conventions = exact kappa {k0:.4f}")
        # T2: gradient and rate change at 300 ps
        g1, g2, r1, r2 = 1.2e9, 1.5e9, 7.0e-4, 8.0e-4
        p, e = write_case(d, "T2", lambda t: g1 if t <= 300 else g2, lambda t: r1 if t <= 300 else r2)
        res, kl = all_conventions(p, e), exact_kappa(r2, g2)
        assert close(res["late"][0], kl, 1e-7) and close(res["both"][0], kl, 1e-7), ("T2", res, kl)
        assert close(res["prod"][0], res["narrow"][0], 1e-7), ("T2 prod/narrow", res)
        assert not close(res["prod"][0], kl, 1e-3), "T2: prod should differ from the late value"
        print(f"[ok] T2 change at 300 ps: late = both = exact late kappa {kl:.4f}; "
              f"prod = narrow = {res['prod'][0]:.4f}")
        # T3: perturbation only in bins 3, 9, 13, 19 (1-based), lowering both branch slopes
        pert = np.zeros(20)
        pert[[2, 8, 12, 18]] = [+2.0, -2.0, -2.0, +2.0]
        p, e = write_case(d, "T3", lambda t: g0, lambda t: r0, perturb=pert)
        res = all_conventions(p, e)
        assert close(res["narrow"][0], k0, 1e-7) and close(res["both"][0], k0, 1e-7), ("T3", res, k0)
        assert res["prod"][0] > k0 * 1.01 and close(res["prod"][0], res["late"][0], 1e-7), ("T3 prod", res)
        assert close(A.calc_kappa(p, e)[0], res["prod"][0], 1e-12), "T3: prod differs from analyze_newcells"
        print(f"[ok] T3 perturbed bins 3/9/13/19: narrow = exact {k0:.4f}; prod {res['prod'][0]:.4f} "
              f"(+{100 * (res['prod'][0] / k0 - 1):.1f} %, as expected)")


# ----------------------------------------------------------------- main
def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    global A
    ap = argparse.ArgumentParser(description="Paper 3: kappa_z sensitivity to the analysis conventions")
    ap.add_argument("--runs", help="logcheck_runs.csv of p3_logcheck v2")
    ap.add_argument("--newcells", required=True, help="folder with analyze_newcells.py and the training table")
    ap.add_argument("--table", help="training table (default: <newcells>/training_paper3_24cells.csv)")
    ap.add_argument("--out", default=".", help="output folder (default: current folder)")
    ap.add_argument("--selftest", action="store_true", help="run T1-T3 only")
    args = ap.parse_args()

    nc = Path(args.newcells).expanduser().resolve()
    sys.path.insert(0, str(nc))
    import analyze_newcells                         # estimators and constants, unchanged
    A = analyze_newcells

    selftests()
    if args.selftest:
        print("DONE (self-tests only)")
        return
    if not args.runs:
        sys.exit("--runs is required (path of logcheck_runs.csv)")

    table = Path(args.table).expanduser() if args.table else nc / "training_paper3_24cells.csv"
    if md5(table) != TABLE_MD5:
        sys.exit(f"S0 FAILED: {table} md5 {md5(table)} (expected {TABLE_MD5})")
    print(f"[ok] S0 training table pinned: {table.name} md5 {TABLE_MD5[:8]}")
    tab = {r["label"]: r for r in A.read_csv(table)}

    # --- every run, every convention ------------------------------------------
    runs_csv = Path(args.runs).expanduser().resolve()
    runs = [r for r in csv.DictReader(open(runs_csv, encoding="utf8")) if r.get("profile")]
    worst_s1, worst_s2 = 0.0, 0.0
    for r in runs:
        prof = Path(r["profile"]).expanduser()
        if not prof.is_absolute():                    # written relative to the log-check folder
            prof = runs_csv.parent / prof
        en = prof.with_name(prof.name.replace("temp_profile_", "e_transfer_", 1))
        for f in (prof, en):
            if not f.is_file():
                sys.exit(f"missing file for {r['label']} seed {r['seed']}: {f}")
        r["res"] = all_conventions(prof, en)
        ref = A.calc_kappa(prof, en)                  # S1: the production estimator itself
        for got, want in zip(r["res"]["prod"], ref):
            worst_s1 = max(worst_s1, abs(got - want) / max(abs(want), 1e-300))
        worst_s2 = max(worst_s2, abs(r["res"]["prod"][0] / float(r["kappa"]) - 1))
    if worst_s1 > 1e-12:
        sys.exit(f"S1 FAILED: prod differs from analyze_newcells.calc_kappa (max rel. {worst_s1:.1e})")
    print(f"[ok] S1 {len(runs)} runs: prod = analyze_newcells.calc_kappa (max rel. diff {worst_s1:.1e})")
    if worst_s2 > 1e-9:
        sys.exit(f"S2 FAILED: prod differs from logcheck_runs.csv (max rel. {worst_s2:.1e})")
    print(f"[ok] S2 prod = kappa column of logcheck_runs.csv (max rel. diff {worst_s2:.1e})")

    # --- per cell ------------------------------------------------------------
    labels = list(tab) + sorted({r["label"] for r in runs if r["group"] == "design"})
    cell = {}
    for lab in labels:
        rr = [r for r in runs if r["label"] == lab]
        if len(rr) != 3:
            sys.exit(f"{lab}: {len(rr)} thermal runs in {args.runs} (expected 3)")
        cell[lab] = {c: [r["res"][c][0] for r in rr] for c in NAMES}
        cell[lab]["group"] = rr[0]["group"]
    worst_new, worst_kept = 0.0, 0.0
    for lab in tab:
        d = abs(st.mean(cell[lab]["prod"]) / float(tab[lab]["kappa_z_mean_W_mK"]) - 1)
        if tab[lab]["role"] in ("kept", "reference"):
            worst_kept = max(worst_kept, d)
        else:
            worst_new = max(worst_new, d)
    if worst_new > NEW_TOL or worst_kept > KEPT_TOL:
        sys.exit(f"S3 FAILED: prod means vs table: new cells {worst_new:.1e}, group K + pristine {worst_kept:.1e}")
    print(f"[ok] S3 prod three-seed means reproduce the table (new cells {worst_new:.1e}, "
          f"group K + pristine {worst_kept:.1e})")

    m = lambda lab, c: st.mean(cell[lab][c])        # noqa: E731
    sd = lambda lab, c: st.stdev(cell[lab][c])      # noqa: E731
    ch = lambda lab, c: 100 * (m(lab, c) / m(lab, "prod") - 1)   # noqa: E731
    train = list(tab)
    porous = [l for l in train if l != "bulk_si"]
    design = [l for l in labels if l not in tab]

    # --- outputs: per-run and per-cell CSV --------------------------------------
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "kappa_sensitivity_runs.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["label", "group", "seed"] + [f"{q}_{c}" for c in NAMES for q in ("kappa", "min_R2", "mismatch_pct")])
        for r in runs:
            w.writerow([r["label"], r["group"], r["seed"]] +
                       [f"{v:.6g}" for c in NAMES for v in r["res"][c]])
    with open(out / "kappa_sensitivity_cells.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["label", "group"] + [f"{q}_{c}" for c in NAMES for q in ("mean", "sd", "change_pct")])
        for lab in labels:
            w.writerow([lab, cell[lab]["group"]] +
                       [f"{v:.6g}" for c in NAMES for v in (m(lab, c), sd(lab, c), ch(lab, c))])

    # --- summary --------------------------------------------------------------
    lines = []
    def say(s=""):
        print(s)
        lines.append(s)

    say("\n=== Conventions")
    for c in NAMES:
        say(f"  {c:7s} {CONV[c]['text']}")

    say("\n=== A  three-seed means: change relative to prod (24 training cells)")
    for c in VARIANTS:
        v = [(ch(l, c), l) for l in train]
        lo, hi = min(v), max(v)
        nsd = sum(sd(l, c) < sd(l, "prod") for l in train)
        say(f"  {c:7s} {lo[0]:+5.1f} % ({lo[1]}) to {hi[0]:+5.1f} % ({hi[1]}); median {np.median([x[0] for x in v]):+5.1f} %; "
            f"mean |change| {np.mean([abs(x[0]) for x in v]):4.1f} %; seed SD smaller in {nsd}/24 cells")
    for l in design:
        say(f"  {l}: " + ", ".join(f"{c} {ch(l, c):+.1f} %" for c in VARIANTS))

    say("\n=== B  run quality per convention (criteria: R2 >= 0.95, mismatch <= 20 %)")
    for c in NAMES:
        for name, grp in (("training", ("new", "K", "reference")), ("design", ("design",))):
            rr = [r for r in runs if r["group"] in grp]
            if not rr:
                continue
            r2 = [r["res"][c][1] for r in rr]
            mi = [r["res"][c][2] for r in rr]
            nfail = sum(a < 0.95 or b > 20 for a, b in zip(r2, mi))
            say(f"  {c:7s} {name:8s} {len(rr):2d} runs: lowest R2 {min(r2):.4f}, largest mismatch {max(mi):5.1f} %, "
                f"outside the criteria: {nfail}")

    say("\n=== C  conclusions of Results 3.2-3.6 under each convention")
    say(f"  {'quantity':44s}" + "".join(f"{c:>17s}" for c in NAMES))
    def row(name, f):
        say(f"  {name:44s}" + "".join(f"{f(c):>17s}" for c in NAMES))
    phi = [float(tab[l]["phi_actual"]) for l in porous]
    row("Spearman(phi, kappa), 23 porous cells", lambda c: f"{stats.spearmanr(phi, [m(l, c) for l in porous])[0]:.3f}")
    row("Spearman(kappa, kappa_prod), 24 cells",
        lambda c: f"{stats.spearmanr([m(l, c) for l in train], [m(l, 'prod') for l in train])[0]:.3f}")
    def rank_shift(c):
        rp = stats.rankdata([m(l, "prod") for l in train])
        rc = stats.rankdata([m(l, c) for l in train])
        return f"{int(max(abs(rp - rc)))}"
    row("largest change of rank, 24 cells", rank_shift)
    row("stagger d0 -> d4 change of kappa",
        lambda c: f"{100 * (m(STAGGER[4], c) / m(STAGGER[0], c) - 1):+.1f} %")
    def d34(c):
        dk, lo, hi = welch(cell[STAGGER[3]][c], cell[STAGGER[4]][c])
        return f"[{lo:+.3f},{hi:+.3f}]"
    row("stagger d3 -> d4 Welch 95 % interval", d34)
    row("  ... contains 0", lambda c: "yes" if welch(cell[STAGGER[3]][c], cell[STAGGER[4]][c])[1] <= 0
        <= welch(cell[STAGGER[3]][c], cell[STAGGER[4]][c])[2] else "no")
    row("orientation kappa_T / kappa_W, 8 pairs",
        lambda c: f"{min(m(t, c) / m(w, c) for _, w, t in PAIRS):.3f}-{max(m(t, c) / m(w, c) for _, w, t in PAIRS):.3f}")
    def zero_pairs(c):
        n = 0
        for _, w, t in PAIRS:
            _, lo, hi = welch(cell[t][c], cell[w][c])
            n += lo <= 0 <= hi
        return f"{n}/8"
    row("pairs whose kappa interval contains 0", zero_pairs)
    E = {l: float(tab[l]["E_x_mean_GPa"]) for l in train}
    fronts = {c: front({l: (m(l, c), E[l]) for l in train}) for c in NAMES}
    row("non-dominated cells (E_x of Table 1)", lambda c: f"{len(fronts[c])}/24")
    for c in VARIANTS:
        gone = [l for l in fronts["prod"] if l not in fronts[c]]
        new = [l for l in fronts[c] if l not in fronts["prod"]]
        if gone or new:
            say(f"    front under {c}: leaves {gone or '-'}, joins {new or '-'}")

    say("\n=== D  three-seed means per cell (W/m/K) and change relative to prod")
    say(f"  {'cell':16s} {'prod':>15s}" + "".join(f"{c:>18s}" for c in VARIANTS))
    for lab in labels:
        say(f"  {lab:16s} {m(lab, 'prod'):7.3f}+/-{sd(lab, 'prod'):.3f}" +
            "".join(f"{m(lab, c):9.3f} ({ch(lab, c):+5.1f}%)" for c in VARIANTS))

    (out / "kappa_sensitivity_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"\nwrote kappa_sensitivity_runs.csv, kappa_sensitivity_cells.csv and "
          f"kappa_sensitivity_summary.txt in {out.resolve()}")
    print("DONE")


if __name__ == "__main__":
    main()
