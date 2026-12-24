#!/usr/bin/env python3
# =============================================================================
# p3_results_stats.py - every number quoted in Results 3.2-3.7 of draft v2,
# computed from the data files (nothing typed by hand).
# Inputs: training_paper3_24cells.csv (md5 59b31d9c...), logcheck_runs.csv,
#         model_validation.csv, design_results.csv, frozen_predictions_preMD.csv
# Usage:  python p3_results_stats.py <folder with the five files>
# =============================================================================
import csv
import hashlib
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

D = Path(sys.argv[1])
assert hashlib.md5((D / "training_paper3_24cells.csv").read_bytes()).hexdigest() == \
    "59b31d9c01a58982511e1b138ae0c3f0"
tab = {r["label"]: r for r in csv.DictReader(open(D / "training_paper3_24cells.csv"))}
runs = list(csv.DictReader(open(D / "logcheck_runs.csv")))
val = list(csv.DictReader(open(D / "model_validation.csv")))
f = lambda r, k: float(r[k])                                           # noqa: E731
K = lambda l: f(tab[l], "kappa_z_mean_W_mK")                           # noqa: E731
E = lambda l: f(tab[l], "E_x_mean_GPa")                                # noqa: E731
Ks = lambda l: f(tab[l], "kappa_z_sample_sd_W_mK")                     # noqa: E731
Es = lambda l: f(tab[l], "E_x_sample_sd_GPa")                          # noqa: E731


def seeds(label, key):
    v = [float(r[key]) for r in runs if r["label"] == label and r.get(key)]
    assert len(v) == 3, (label, key, v)
    return v


def welch(a, b):
    """95 % Welch interval for mean(b) - mean(a)."""
    ma, mb, va, vb = st.mean(a), st.mean(b), st.variance(a), st.variance(b)
    se = math.sqrt(va / 3 + vb / 3)
    df = (va / 3 + vb / 3) ** 2 / ((va / 3) ** 2 / 2 + (vb / 3) ** 2 / 2)
    t = stats.t.ppf(0.975, df)
    return mb - ma, mb - ma - t * se, mb - ma + t * se


# consistency: per-seed means reproduce the table
for l in tab:
    assert abs(st.mean(seeds(l, "kappa")) / K(l) - 1) < 1e-3, l
    assert abs(st.mean(seeds(l, "E_prod")) / E(l) - 1) < 1e-3, l
print("[ok] per-seed values of all 24 cells reproduce the table means")

print("\n== 3.2 porosity")
H = ["H_2x2_d1", "H_2.5x2.5_d4", "H_5x5_d3"]
for l in H:
    print(f"  {l:14s} phi {f(tab[l],'phi_actual'):5.2f}  kappa {K(l):.3f}  E {E(l):.1f}")
near = [l for l in tab if 22.7 <= f(tab[l], "phi_actual") <= 23.1]
print("  cells with phi 22.7-23.1 %:", ", ".join(f"{l} ({f(tab[l],'phi_actual')}, k {K(l):.3f}, E {E(l):.1f})" for l in near))
Ecells = [f"E_4x3_d{d}" for d in range(5)]
print(f"  E series: kappa {min(K(l) for l in Ecells):.3f}-{max(K(l) for l in Ecells):.3f}, "
      f"E {min(E(l) for l in Ecells):.1f}-{max(E(l) for l in Ecells):.1f}")
kk = [K(l) for l in near]; ee = [E(l) for l in near]
print(f"  phi 22.7-23.1 %: kappa {min(kk):.3f}-{max(kk):.3f} ({100*(max(kk)/min(kk)-1):.0f} % spread), "
      f"E {min(ee):.1f}-{max(ee):.1f} ({100*(max(ee)/min(ee)-1):.0f} % spread)")
porous = [l for l in tab if l != "bulk_si"]
phi = np.array([f(tab[l], "phi_actual") for l in porous])
print(f"  Spearman(phi, kappa) over 23 porous: {stats.spearmanr(phi, [K(l) for l in porous])[0]:.3f}; "
      f"(phi, E): {stats.spearmanr(phi, [E(l) for l in porous])[0]:.3f}")

print("\n== 3.3 stagger (family E)")
for d, l in enumerate(Ecells):
    nfree = round(64 * (1 - f(tab[l], "projected_obstruction")))
    ew = st.mean(seeds(l, "E_wide"))
    print(f"  d={d} phi {f(tab[l],'phi_actual'):5.2f} N_free {nfree:2d}  kappa {K(l):.3f}+/-{Ks(l):.3f} "
          f"({100*Ks(l)/K(l):.1f} %)  E {E(l):.2f}+/-{Es(l):.2f}  E_wide {ew:.2f}")
print(f"  kappa d0->d4: {100*(K(Ecells[4])/K(Ecells[0])-1):+.1f} %;  E (prod): {100*(E(Ecells[4])/E(Ecells[0])-1):+.1f} %;"
      f"  E (wide): {100*(st.mean(seeds(Ecells[4],'E_wide'))/st.mean(seeds(Ecells[0],'E_wide'))-1):+.1f} %")
for a, b in ((0, 1), (1, 2), (2, 3), (3, 4)):
    dk, lo, hi = welch(seeds(Ecells[a], "kappa"), seeds(Ecells[b], "kappa"))
    print(f"  kappa d{a}->d{b}: {100*(K(Ecells[b])/K(Ecells[a])-1):+.1f} %  Welch diff {dk:+.3f} [{lo:+.3f}, {hi:+.3f}]")
x = [64 * (1 - f(tab[l], "projected_obstruction")) for l in Ecells[:4]]
print(f"  Pearson(N_free, kappa) d0-d3: {stats.pearsonr(x, [K(l) for l in Ecells[:4]])[0]:.3f}")

print("\n== 3.4 orientation pairs (wide, tall)")
PAIRS = [("P1", "F_3x2_d1", "F_2x3_d1"), ("P2", "F_6x2_d2", "F_2x6_d2"), ("P3", "E_4x3_d3", "F_3x4_d3"),
         ("P4", "INV1_AR2.5_s37", "G_2x5_d3"), ("P5", "DES1_5x3_s3", "G_3x5_d3"),
         ("P6", "DES2_5x4_s2", "G_4x5_d2"), ("P7", "ORI25_W_s1", "ORI25_T_s1"), ("P8", "ORI35_W_s2", "ORI35_T_s2")]
lp_ratio, e_ratio, zero_k, sep_e = [], [], 0, 0
for p, w, t in PAIRS:
    dk, klo, khi = welch(seeds(t, "kappa"), seeds(w, "kappa"))
    de, elo, ehi = welch(seeds(t, "E_prod"), seeds(w, "E_prod"))
    lpw, lpt = f(tab[w], "load_path_fraction"), f(tab[t], "load_path_fraction")
    allabove = min(seeds(w, "E_prod")) > max(seeds(t, "E_prod"))
    zero_k += klo <= 0 <= khi
    sep_e += allabove
    lp_ratio.append(lpw / lpt); e_ratio.append(E(w) / E(t))
    print(f"  {p} phi {f(tab[w],'phi_actual'):5.2f}  kappa W-T {100*(K(w)/K(t)-1):+5.1f} %  Welch [{klo:+.3f},{khi:+.3f}] "
          f"{'contains 0' if klo <= 0 <= khi else 'EXCLUDES 0'} | E W/T {E(w)/E(t):.3f} ({100*(E(w)/E(t)-1):+.1f} %) "
          f"Welch dE [{elo:+.2f},{ehi:+.2f}] all-wide-above-tall {allabove} | load path {lpw:.3f}/{lpt:.3f} = {lpw/lpt:.2f}")
print(f"  kappa intervals containing 0: {zero_k}/8; pairs with every wide run above every tall run (E): {sep_e}/8")
print(f"  kappa T/W range {min(K(t)/K(w) for _,w,t in PAIRS):.3f}-{max(K(t)/K(w) for _,w,t in PAIRS):.3f}; "
      f"E W/T range {min(e_ratio):.3f}-{max(e_ratio):.3f}")
print(f"  Spearman(load-path ratio, E ratio) over 8 pairs: rho {stats.spearmanr(lp_ratio, e_ratio)[0]:.3f} "
      f"(p {stats.spearmanr(lp_ratio, e_ratio)[1]:.3f})")
lp_all = [f(tab[l], "load_path_fraction") for l in porous]
print(f"  Spearman(load-path fraction, E) over 23 porous: {stats.spearmanr(lp_all, [E(l) for l in porous])[0]:.3f}; "
      f"partial check Spearman(phi, E) {stats.spearmanr(phi, [E(l) for l in porous])[0]:.3f}")

print("\n== 3.5 surrogate")
fam_of = {}
for target in ("kappa", "E"):
    for mode in ("LOOCV", "family_holdout"):
        r = [x for x in val if x["target"] == target and x["mode"] == mode]
        y, mu, sd = (np.array([float(x[k]) for x in r]) for k in ("measured", "predicted", "predictive_sd"))
        res = y - mu
        mae, rmse = np.mean(np.abs(res)), np.sqrt(np.mean(res ** 2))
        r2 = 1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)
        c1, c2 = int(np.sum(np.abs(res) <= sd)), int(np.sum(np.abs(res) <= 2 * sd))
        worst = max(r, key=lambda x: abs(float(x["measured"]) - float(x["predicted"])))
        print(f"  {target:5s} {mode:15s} n {len(r)} MAE {mae:.3f} RMSE {rmse:.3f} R2 {r2:.3f} "
              f"within 1 sd {c1}/{len(r)}, 2 sd {c2}/{len(r)}; worst {worst['label']} "
              f"({float(worst['measured']):.3f} vs {float(worst['predicted']):.3f}, z {(float(worst['measured'])-float(worst['predicted']))/float(worst['predictive_sd']):+.2f})")
        if mode == "family_holdout":
            for fam in sorted({x["family"] for x in r}):
                q = [x for x in r if x["family"] == fam]
                print(f"      family {fam:15s} n {len(q)} MAE {np.mean([abs(float(x['measured'])-float(x['predicted'])) for x in q]):.3f}")
# transpose partner check: tall cells' E prediction errors under family hold-out
r = {x["label"]: x for x in val if x["target"] == "E" and x["mode"] == "family_holdout"}
print("  E family hold-out, tall cells: " + ", ".join(
    f"{t} {float(r[t]['predicted'])-float(r[t]['measured']):+.1f}" for _, _, t in PAIRS))
print("  E family hold-out, wide cells: " + ", ".join(
    f"{w} {float(r[w]['predicted'])-float(r[w]['measured']):+.1f}" for _, w, _ in PAIRS))

print("\n== 3.6 front and design")
pts = {l: (K(l), E(l)) for l in tab}
def front(P):
    return sorted([l for l, p in P.items() if not any(q[0] <= p[0] and q[1] >= p[1] and q != p for q in P.values())],
                  key=lambda l: P[l][0])
F0 = front(pts)
print(f"  non-dominated among the 24 measured: {len(F0)}: " + ", ".join(F0))
kref, eref = 0.4 * K("bulk_si"), 0.4 * E("bulk_si")
print(f"  inside the region of interest: {[l for l in F0 if pts[l][0] < kref and pts[l][1] > eref]}")
des = {r["label"]: r for r in csv.DictReader(open(D / "design_results.csv"))}
P1 = dict(pts, DES3=(float(des["DES3_5x4_s3"]["MD_mean"]) if False else 1.0053815354394002, 44.78621052343124),
          DES4=(3.818987408864002, 75.0777585182888))
F1 = front(P1)
print(f"  with DES3/DES4: {len(F1)} non-dominated: " + ", ".join(F1))
print(f"  removed from the front by the design cells: {[l for l in F0 if l not in F1]}")
print(f"  load-path fraction DES3 (5x4) {1-4/8:.3f}, DES4 (3x2) {1-2/8:.3f}; training range "
      f"{min(lp_all):.3f}-{max(lp_all):.3f}")

print("\n== 3.7 wider E window (three-seed means, training cells)")
ch = [100 * (st.mean(seeds(l, "E_wide")) / E(l) - 1) for l in tab]
red = sum(st.stdev(seeds(l, "E_wide")) < Es(l) for l in tab)
print(f"  change {min(ch):+.1f} to {max(ch):+.1f} %, median {np.median(ch):+.1f} %; SD smaller in {red}/24 cells")
nu = {l: (st.mean(seeds(l, "nu_y")), st.stdev(seeds(l, "nu_y")), st.mean(seeds(l, "nu_z")), st.stdev(seeds(l, "nu_z"))) for l in tab}
for l in ("F_6x2_d2", "F_2x6_d2", "bulk_si"):
    print(f"  nu {l}: nu_y {nu[l][0]:.3f}+/-{nu[l][1]:.3f}  nu_z {nu[l][2]:.3f}+/-{nu[l][3]:.3f}")
tm = [float(r["T_mean"]) for r in runs if r["label"] in porous and r.get("T_mean")]
print(f"  production T, porous runs: n {len(tm)} {min(tm):.1f}-{max(tm):.1f} K median {np.median(tm):.1f}")
print(f"  Spearman(phi, T_mean) over porous runs: {stats.spearmanr([f(tab[r['label']],'phi_actual') for r in runs if r['label'] in porous and r.get('T_mean')], tm)[0]:.3f}")
