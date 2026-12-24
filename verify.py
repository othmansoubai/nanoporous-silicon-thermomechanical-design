#!/usr/bin/env python3
"""Recompute the main numbers of the article from the files of this repository.

    python verify.py          # needs numpy and scipy; takes a few seconds; writes nothing

Each line compares a recomputed value with the one printed in the article.
"""
import csv
import hashlib
import math
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
DESIGN = HERE / "design"
TERSOFF = HERE / "tersoff"

A_LAT = 5.431                                  # lattice constant (A)
AREA = (8 * A_LAT * 1e-10) ** 2                # cross-section of the cell (m^2)
EV = 1.602176634e-19                           # J

# Values quoted in the article (rounded as printed there)
ARTICLE = {
    "kappa_pristine": (10.807, 3), "E_pristine": (97.6, 1),
    "stagger_kappa_pct": (-54.3, 1), "stagger_E_pct": (-16.5, 1),
    "orientation_max_pct": (75, 0),
    "HV_before": (79.26, 2), "HV_after": (82.58, 2),
    "pristine_96_s40": (19.870, 3), "pristine_96_s20": (22.226, 3),
    "Q1_SW": (0.458, 3), "Q1_T": (0.491, 3), "Q2_SW": (1.754, 3), "Q2_T": (2.058, 3),
    "Q3_SW": (0.989, 3), "Q3_T": (0.997, 3), "Q4_SW": (0.837, 3), "Q4_T": (0.941, 3),
}
failed = []


def check(ok, text):
    """Print one result line and remember the failures."""
    print(("  [ok]   " if ok else "  [FAIL] ") + text)
    if not ok:
        failed.append(text)


def same(key, value):
    """Does a recomputed value round to the one printed in the article?"""
    ref, nd = ARTICLE[key]
    check(abs(round(value, nd) - ref) < 1e-9, f"{key:20s} recomputed {value:.{nd + 1}f}   article {ref:.{nd}f}")


def table(path):
    with open(path, newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def digest(path, kind):
    return hashlib.new(kind, Path(path).read_bytes()).hexdigest()


def welch(a, b):
    """Ratio b/a of the geometric means with its 95 % Welch interval (logarithms)."""
    x, y = np.log(a), np.log(b)
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    d, se = y.mean() - x.mean(), math.sqrt(vx + vy)
    dof = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h = stats.t.ppf(0.975, dof) * se
    return math.exp(d), math.exp(d - h), math.exp(d + h)



print("1  Records made before the simulations (checksums)")
for name in ("frozen_predictions.sha256", "geometry_manifest.sha256"):
    lines = [ln.split() for ln in (DESIGN / name).read_text().splitlines() if ln.strip()]
    lines = [(s, f) for s, f in lines if (DESIGN / f).is_file()]
    check(all(digest(DESIGN / f, "sha256") == s for s, f in lines), f"design predictions, 3 December 2026: {len(lines)} file(s) of {name}")
frozen = [ln.split() for ln in (TERSOFF / "FROZEN_MD5.txt").read_text().splitlines() if ln.strip()]
EDITED = "RULES_FROZEN.md"                     # one internal file name removed on 24 December 2026 (see README.md)
here = [(s, f) for s, f in frozen if (TERSOFF / f).is_file() and f != EDITED]
check(all(digest(TERSOFF / f, "md5") == s for s, f in here),
      f"inputs of the Tersoff check, 14 December 2026: {len(here)} files of FROZEN_MD5.txt")
print(f"  [note] {EDITED}: the name of an internal file was removed on 24 December 2026;")
print("         its listed checksum is that of the original (see README.md)")


print("2  Temperature bins")
prof = {}
for r in table(DATA / "temperature_profiles.csv"):
    prof.setdefault((r["cell"], r["seed"], int(r["N_z"]), int(r["bins"])), []).append(r)
kinds = {}
for (cell, seed, nz, n), rows in prof.items():
    z = np.array([float(r["z_centre_A"]) for r in rows])
    width = nz * A_LAT / n
    good = len(rows) == n and np.max(np.abs(np.diff(z) - width)) < 0.01
    kinds.setdefault((nz, n, round(width, 2)), []).append(good)
for (nz, n, w), flags in sorted(kinds.items()):
    check(all(flags), f"N_z = {nz}: {len(flags)} runs with {n} bins of {w:.2f} A")

print("3  kappa_z of every run, recomputed from its temperature profile")
kappa = {}
for key, rows in prof.items():
    n = key[3]
    z = np.array([float(r["z_centre_A"]) for r in rows]) * 1e-10
    t = np.array([float(r["T_K"]) for r in rows])
    # fit bins: all except the two exchange bins (1 and n/2 + 1) and their neighbours
    left, right = slice(2, n // 2 - 1), slice(n // 2 + 2, n - 1)
    g = [abs(np.polyfit(z[s], t[s], 1)[0]) for s in (left, right)]
    rate = float(rows[0]["heat_rate_eV_per_ps"]) * EV / 1e-12            # W
    kappa[key] = rate / (2 * AREA * np.mean(g))
runs = table(DATA / "runs.csv")
dev = max(abs(kappa[(r["cell"], r["seed"], 48, 20)] / float(r["kappa_z_W_mK"]) - 1) for r in runs)
check(len(runs) == 78 and dev < 1e-4, f"{len(runs)} runs at N_z = 48: largest difference {100 * dev:.4f} %")
length = table(DATA / "cell_length.csv")
long_ = [r for r in length if r["cell"] != "bulk_si"]
dev = max(abs(kappa[(r["cell"], r["seed"], 96, int(r["slabs"]))] / float(r["kappa_z_W_mK"]) - 1) for r in long_)
check(len(long_) == 18 and dev < 1e-4, f"{len(long_)} runs at N_z = 96: largest difference {100 * dev:.4f} %")


print("4  Table 1")
K, E = {}, {}
for r in runs:
    K.setdefault(r["cell"], []).append(float(r["kappa_z_W_mK"]))
    E.setdefault(r["cell"], []).append(float(r["E_x_GPa"]))
tab = {r["label"]: r for r in table(DATA / "cells.csv")}
worst = 0.0
for lab, r in tab.items():
    for vals, m, s in ((K[lab], "kappa_z_mean_W_mK", "kappa_z_sample_sd_W_mK"), (E[lab], "E_x_mean_GPa", "E_x_sample_sd_GPa")):
        worst = max(worst, abs(st.mean(vals) / float(r[m]) - 1), abs(st.stdev(vals) / float(r[s]) - 1))
check(len(tab) == 24 and worst < 1e-6, f"means and SD of kappa_z and E_x of the {len(tab)} cells follow from the runs")
same("kappa_pristine", st.mean(K["bulk_si"]))
same("E_pristine", st.mean(E["bulk_si"]))


print("5  Table 2: prediction recorded before the simulation, against MD")
for p in table(DESIGN / "frozen_predictions_preMD.csv"):
    lab = p["label"]
    for name, vals, unit, col in (("kappa_z", K[lab], "W/m/K", "kappa_z_W_mK"), ("E_x", E[lab], "GPa", "E_x_GPa")):
        mean, sd = float(p["GP_pred_" + col]), float(p["GP_model_sd_" + col])
        z = (st.mean(vals) - mean) / math.sqrt(sd ** 2 + st.variance(vals) / 3)
        check(abs(z) <= 1, f"{lab} {name:7s} GP {mean:.3f} +/- {sd:.3f}   MD {st.mean(vals):.3f} +/- {st.stdev(vals):.3f} {unit}   z = {z:+.2f}")


print("6  Effects of the pore geometry")
same("stagger_kappa_pct", 100 * (st.mean(K["E_4x3_d4"]) / st.mean(K["E_4x3_d0"]) - 1))
same("stagger_E_pct", 100 * (st.mean(E["E_4x3_d4"]) / st.mean(E["E_4x3_d0"]) - 1))
pairs = [("F_2x3_d1", "F_3x2_d1"), ("F_2x6_d2", "F_6x2_d2"), ("F_3x4_d3", "E_4x3_d3"), ("G_2x5_d3", "INV1_AR2.5_s37"),
         ("G_3x5_d3", "DES1_5x3_s3"), ("G_4x5_d2", "DES2_5x4_s2"), ("ORI25_T_s1", "ORI25_W_s1"), ("ORI35_T_s2", "ORI35_W_s2")]
gain = [100 * (st.mean(E[w]) / st.mean(E[t]) - 1) for t, w in pairs]
same("orientation_max_pct", max(gain))
check(min(gain) > 0, f"the wide cell is the stiffer one in all {len(pairs)} pairs ({min(gain):.0f} to {max(gain):.0f} %)")
zero = 0
for t, w in pairs:                                                       # Welch interval of the kappa_z difference
    a, b = np.array(K[t]), np.array(K[w])
    va, vb = a.var(ddof=1) / 3, b.var(ddof=1) / 3
    h = stats.t.ppf(0.975, (va + vb) ** 2 / (va ** 2 / 2 + vb ** 2 / 2)) * math.sqrt(va + vb)
    zero += abs(b.mean() - a.mean()) <= h
check(zero == 8, f"kappa_z: the 95 % interval of wide - tall contains 0 in {zero} of 8 pairs")


print("7  Design region kappa_z < 0.40 kappa_0, E_x > 0.40 E_0")
k_ref, e_ref = 0.4 * st.mean(K["bulk_si"]), 0.4 * st.mean(E["bulk_si"])


def hypervolume(cells):
    """Area dominated by the cells (low kappa_z, high E_x) inside the design region."""
    pts = sorted((st.mean(K[c]), st.mean(E[c])) for c in cells if st.mean(K[c]) < k_ref and st.mean(E[c]) > e_ref)
    area, top = 0.0, e_ref
    for k, e in pts:                                                     # increasing kappa_z
        if e > top:
            area += (k_ref - k) * (e - top)
            top = e
    return area


designs = ["DES3_5x4_s3", "DES4_3x2_s3"]
same("HV_before", hypervolume(tab))
same("HV_after", hypervolume(list(tab) + designs))
for d in designs:
    dominated = [c for c in list(tab) + designs if c != d and st.mean(K[c]) <= st.mean(K[d]) and st.mean(E[c]) >= st.mean(E[d])]
    check(not dominated, f"{d} is on the front (no cell has both a lower kappa_z and a higher E_x)")


print("8  Cell length (Table S2)")
for cell, k48, k40, k20 in (("E_4x3_d0", 4.628, 6.229, 6.686), ("E_4x3_d2", 2.509, 3.030, 3.069), ("E_4x3_d4", 2.117, 2.480, 2.575)):
    got = [st.mean([kappa[(cell, s, nz, n)] for s in ("12345", "45678", "78901")]) for nz, n in ((48, 20), (96, 40), (96, 20))]
    check(all(abs(g - v) < 6e-4 for g, v in zip(got, (k48, k40, k20))), f"{cell}: " + ", ".join(f"{g:.3f}" for g in got) + " W/m/K")
for slabs, name in (("40", "pristine_96_s40"), ("20", "pristine_96_s20")):
    same(name, st.mean(float(r["kappa_z_W_mK"]) for r in length if r["cell"] == "bulk_si" and r["slabs"] == slabs))


print("9  Second potential (Table S5): ratio [95 % interval]")
ters = table(DATA / "tersoff.csv")
TK = {c: [float(r["kappa_z_W_mK"]) for r in ters if r["cell"] == c] for c in {r["cell"] for r in ters}}
TE = {c: [float(r["E_x_GPa"]) for r in ters if r["cell"] == c] for c in TK}
quest = [("Q1", "stagger, kappa_z d4/d0", "K", "E_4x3_d0", "E_4x3_d4"), ("Q2", "orientation, E_x wide/tall", "E", "F_2x6_d2", "F_6x2_d2"),
         ("Q3", "symmetry, kappa_z wide/tall", "K", "F_2x6_d2", "F_6x2_d2"), ("Q4", "stagger cost, E_x d4/d0", "E", "E_4x3_d0", "E_4x3_d4")]
res = {}
for q, text, prop, a, b in quest:
    print(f"         {q} {text}")
    for pot, src in (("SW", K if prop == "K" else E), ("T", TK if prop == "K" else TE)):
        res[q, pot] = welch(src[a], src[b])
        same(f"{q}_{pot}", res[q, pot][0])
        print(f"                {'Stillinger-Weber' if pot == 'SW' else 'Tersoff'} interval [{res[q, pot][1]:.3f}, {res[q, pot][2]:.3f}]")
check(res["Q1", "T"][2] < 1, "criterion R1: the stagger effect persists with Tersoff (interval below 1)")
check(res["Q2", "T"][1] > 1, "criterion R2: the orientation effect persists with Tersoff (interval above 1)")
check(res["Q3", "T"][1] < 1 < res["Q3", "T"][2], "criterion R3: the symmetry control passes (interval contains 1)")

print("\n" + ("ALL CHECKS PASSED" if not failed else f"{len(failed)} CHECK(S) FAILED:\n  " + "\n  ".join(failed)))
sys.exit(1 if failed else 0)
