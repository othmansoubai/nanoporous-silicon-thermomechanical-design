#!/usr/bin/env python3
# =============================================================================
# analyze_newcells.py - reduce the 96 runs of the new Paper 3 cells.
# -----------------------------------------------------------------------------
# Estimators: IDENTICAL to the published Paper 3 dataset, Pass 7 and the
# DES1/DES2 campaign (functions copied unchanged from analyze_campaign.py):
#   kappa_z : mean temperature profile over the last 40 of 50 blocks
#             (100-500 ps); window C = linear fits over bins 3-9 and 13-19
#             (1-based); heat rate = slope of the cumulative swapped energy over
#             100-500 ps; kappa = |dE/dt| / (2 A <|dT/dz|>), A = (8 x 5.431 A)^2.
#   E_x     : slope of sigma_xx vs eps_xx over 0.0005 <= eps <= 0.005.
#
# Modes
#   selftest <pass7_dir>
#       re-reduces the 12 Pass-7 runs and compares with pass7_seed_results_all12.csv
#       -> must match exactly (proves the estimator is the published one).
#   reduce <this_folder> [--partial]
#       reduces the 16 new cells x 3 seeds (thermal + tensile); prints every run
#       with its QC numbers; writes newcells_seed_results.csv and
#       newcells_summary.csv. Without --partial it stops if any run is missing;
#       with --partial it summarises only the cells whose 6 runs are complete.
#   merge <this_folder> <repo> <des_campaign_dir>
#       builds the new training table (16 new + 7 kept porous cells + pristine
#       reference) with the four GP features of the release, after checking
#       every kept value against Table 1, and prints the stagger series and the
#       orientation pairs. Writes training_paper3_24cells.csv.
# Nothing is ever written into run folders.
# =============================================================================
import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np

EV_TO_J = 1.602176634e-19
AREA = (8 * 5.431e-10) ** 2          # m^2, transverse cross-section
SEEDS = [12345, 45678, 78901]
N0 = 24576
QC_R2_MIN, QC_MISMATCH_MAX = 0.95, 20.0   # review thresholds (51 published runs: R2 >= 0.969, mismatch <= 15 %)


# ----------------------------------------------------------------- estimators
# (copied unchanged from analyze_campaign.py of the November 2026 campaign)
def profile_average(path):
    """Mean temperature profile over the last 40 of 50 blocks (steps >= 110000)."""
    lines = Path(path).read_text().splitlines()
    blocks, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        head = s.split()
        assert len(head) == 3, (path, head)
        step, n = int(head[0]), int(head[1])
        assert n == 20, (path, n)
        a = np.array([[float(v) for v in lines[j].split()] for j in range(i + 1, i + 21)])
        if step >= 110000:
            blocks.append(a)
        i += 21
    assert len(blocks) == 40, (path, len(blocks))
    return np.mean(blocks, axis=0)          # columns: chunk, z (A), count, T (K)


def calc_kappa(profile_file, energy_file):
    """Window-C kappa_z, minimum branch R^2 and branch-slope mismatch (%)."""
    a = profile_average(profile_file)
    slopes, r2 = [], []
    for sl in (np.arange(2, 9), np.arange(12, 19)):        # bins 3-9 and 13-19
        x, y = a[sl, 1] * 1e-10, a[sl, 3]
        m, c = np.polyfit(x, y, 1)
        ss_res = float(np.sum((y - (m * x + c)) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        slopes.append(m)
        r2.append(1 - ss_res / ss_tot)
    assert slopes[0] * slopes[1] < 0, "branch gradients must have opposite signs"
    en = np.loadtxt(energy_file, comments="#")
    en = en[en[:, 0] >= 100000]                            # 100-500 ps
    assert len(en) == 41, (energy_file, len(en))
    rate = np.polyfit(en[:, 0] * 1e-15, en[:, 1] * EV_TO_J, 1)[0]   # J/s
    kappa = abs(rate) / (2 * AREA * np.mean(np.abs(slopes)))
    mismatch = 200 * abs(abs(slopes[0]) - abs(slopes[1])) / (abs(slopes[0]) + abs(slopes[1]))
    return float(kappa), min(r2), float(mismatch)


def calc_modulus(stress_file):
    """Young's modulus (GPa) from the 0.05-0.5 % strain window."""
    a = np.loadtxt(stress_file, comments="#")
    x, y = a[:, 2], a[:, 5]
    ok = (x >= 0.0005) & (x <= 0.005)
    assert ok.sum() >= 10, (stress_file, ok.sum())
    return float(np.polyfit(x[ok], y[ok], 1)[0])


# ----------------------------------------------------------------- helpers
def read_csv(p):
    with Path(p).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def write_csv(path, header, rows):
    with Path(path).open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {Path(path).name}")


def run_files(root, label, seed):
    t = root / "runs" / "nemd" / label / f"seed{seed}"
    m = root / "runs" / "tensile" / label / f"seed{seed}"
    return dict(profile=t / f"temp_profile_{label}_seed{seed}.dat",
                energy=t / f"e_transfer_{label}_seed{seed}.dat", t_done=t / "COMPLETED",
                stress=m / f"stress_strain_{label}_seed{seed}.dat", m_done=m / "COMPLETED")


def reduce_folder(root, labels, partial=False):
    """Per-seed reductions; a cell is used only when its 6 runs are complete."""
    rows, missing = [], []
    for label in labels:
        files = {s: run_files(root, label, s) for s in SEEDS}
        absent = [(label, s) for s, f in files.items()
                  if not all(q.is_file() and q.stat().st_size > 0 for q in f.values())]
        if absent:
            missing += absent
            continue
        for seed, f in files.items():
            k, r2min, mis = calc_kappa(f["profile"], f["energy"])
            E = calc_modulus(f["stress"])
            flag = []
            if r2min < QC_R2_MIN:
                flag.append(f"R2<{QC_R2_MIN}")
            if mis > QC_MISMATCH_MAX:
                flag.append(f"mismatch>{QC_MISMATCH_MAX:.0f}%")
            rows.append(dict(label=label, seed=seed, kappa=k, E=E, r2min=r2min, mismatch=mis,
                             qc="; ".join(flag) or "ok"))
            print(f"  {label:14s} seed={seed}: kappa_z={k:.4f}  E_x={E:.3f}  "
                  f"min branch R2={r2min:.4f}  mismatch={mis:5.2f}%  {rows[-1]['qc']}")
    if missing:
        msg = f"{len(missing)} run pair(s) missing or incomplete: {missing}"
        if not partial:
            sys.exit(f"STOP: {msg} - nothing summarised (use --partial to see finished cells).")
        print(f"\n(partial) {msg}")
    return rows


def summarise(rows, labels, key):
    out = {}
    for l in labels:
        v = [r[key] for r in rows if r["label"] == l]
        if v:
            out[l] = (statistics.mean(v), statistics.stdev(v))
    return out


def features(b, n_remaining):
    """The four GP features of the release (same code as the design campaign).

    b = (pAxlo, pAxhi, pAylo, pAyhi, pBxlo, pBxhi, pBylo, pByhi) in uc;
    phi is rounded to 2 decimals as in physical_descriptors_18.csv.
    """
    dx, dy = b[1] - b[0], b[3] - b[2]
    if dx == 0:                                            # pristine reference
        return [0.0, 0.0, 0.0, 0.0]
    assert abs(dx - (b[5] - b[4])) < 1e-12 and abs(dy - (b[7] - b[6])) < 1e-12
    ox = max(0.0, min(b[1], b[5]) - max(b[0], b[4]))       # x-overlap of A and B
    oy = max(0.0, min(b[3], b[7]) - max(b[2], b[6]))       # y-overlap of A and B
    obstruction = (2 * dx * dy - ox * oy) / 64.0           # |A u B| / 64
    chi = (dx - dy) / (dx + dy)                            # in-plane orientation
    shift = math.hypot(b[4] - b[0], b[6] - b[2])           # displacement of B
    phi = round(100.0 * (N0 - n_remaining) / N0, 2)
    return [phi, obstruction, chi, shift]


# ----------------------------------------------------------------------- modes
def mode_selftest(pass7):
    ref = read_csv(pass7 / "pass7_seed_results_all12.csv")
    for r in ref:
        f = run_files(pass7, r["label"], int(r["seed"]))
        k, _, _ = calc_kappa(f["profile"], f["energy"])
        E = calc_modulus(f["stress"])
        assert abs(k - float(r["kappa_z_W_mK"])) < 1e-9, (r["label"], r["seed"], k)
        assert abs(E - float(r["E_x_GPa"])) < 1e-6, (r["label"], r["seed"], E)
    print(f"PASS: all {len(ref)} Pass-7 reductions reproduced exactly - estimator verified")


def mode_reduce(camp, partial):
    import subprocess
    subprocess.run(["sha256sum", "-c", "--quiet", "geometry_manifest.sha256"], cwd=camp, check=True)
    manifest = read_csv(camp / "geometry_manifest.csv")
    labels = [r["label"] for r in manifest]
    rows = reduce_folder(camp, labels, partial)
    done = [l for l in labels if any(r["label"] == l for r in rows)]
    k, E = summarise(rows, done, "kappa"), summarise(rows, done, "E")
    write_csv(camp / "newcells_seed_results.csv",
              ["label", "seed", "kappa_z_W_mK", "E_x_GPa", "thermal_min_R2", "branch_mismatch_pct", "qc"],
              [[r["label"], r["seed"], r["kappa"], r["E"], r["r2min"], r["mismatch"], r["qc"]] for r in rows])
    phi = {r["label"]: float(r["expected_porosity_pct"]) for r in manifest}
    write_csv(camp / "newcells_summary.csv",
              ["label", "porosity_pct", "kappa_mean", "kappa_sample_sd", "E_mean", "E_sample_sd"],
              [[l, phi[l], k[l][0], k[l][1], E[l][0], E[l][1]] for l in done])
    print(f"\n{'cell':14s} {'phi %':>6}  {'kappa_z (W/m/K)':>17}  {'E_x (GPa)':>13}")
    for l in done:
        print(f"{l:14s} {phi[l]:6.2f}  {k[l][0]:8.3f} +/- {k[l][1]:5.3f}  {E[l][0]:6.1f} +/- {E[l][1]:4.1f}")
    nflag = sum(r["qc"] != "ok" for r in rows)
    print(f"\n{len(done)}/{len(labels)} cells summarised; {nflag} run(s) flagged for review "
          f"(R2 < {QC_R2_MIN} or branch mismatch > {QC_MISMATCH_MAX:.0f} %)")
    if len(done) == len(labels):
        print("PASS: all 16 new cells reduced (48 thermal + 48 tensile runs)")


# Table 1 of the archived manuscript (v6): kept cells, kappa to 3 decimals, E to 1.
TABLE1 = {"bulk_si": (10.807, 97.6), "INV1_AR2.5_s37": (2.535, 68.4), "ORI35_T_s2": (1.924, 42.2),
          "ORI35_W_s2": (1.916, 59.5), "ORI25_T_s1": (3.863, 46.3), "ORI25_W_s1": (3.661, 70.9),
          "DES1_5x3_s3": (1.586, 58.9), "DES2_5x4_s2": (1.264, 46.8)}
KEPT_BOUNDS = {   # pAxlo pAxhi pAylo pAyhi pBxlo pBxhi pBylo pByhi, LAMMPS atom count
    "bulk_si": ((0, 0, 0, 0, 0, 0, 0, 0), 24576),
    "INV1_AR2.5_s37": ((0, 5, 0, 2, 3, 8, 3, 5), 19843),
    "ORI35_T_s2": ((0, 3, 0, 5, 2, 5, 2, 7), 17692), "ORI35_W_s2": ((0, 5, 0, 3, 2, 7, 2, 5), 17692),
    "ORI25_T_s1": ((0, 2, 0, 5, 1, 3, 1, 6), 19862), "ORI25_W_s1": ((0, 5, 0, 2, 1, 6, 1, 3), 19862),
    "DES1_5x3_s3": ((0, 5, 0, 3, 3, 8, 3, 6), 17792), "DES2_5x4_s2": ((0, 5, 0, 4, 2, 7, 2, 6), 15632),
}


def mode_merge(camp, repo, des):
    new = read_csv(camp / "newcells_summary.csv")
    manifest = {r["label"]: r for r in read_csv(camp / "geometry_manifest.csv")}
    assert len(new) == 16, "run 'reduce' first, with all 16 cells complete"
    table = {}
    # kept cells: pristine and INV1 from the corrected 18-geometry table ...
    for r in read_csv(repo / "data/processed/all_18_corrected.csv"):
        if r["label"] in ("bulk_si", "INV1_AR2.5_s37"):
            table[r["label"]] = (float(r["kappa_z_mean_W_mK"]), float(r["kappa_z_sample_sd_W_mK"]),
                                 float(r["E_x_mean_GPa"]), float(r["E_x_sample_sd_GPa"]))
    # ... the 4 orientation cells from the Pass 7 summary ...
    for r in read_csv(repo / "data/processed/pass7_summary_all4.csv"):
        table[r["label"]] = (float(r["kappa_mean"]), float(r["kappa_sample_sd"]),
                             float(r["E_mean"]), float(r["E_sample_sd"]))
    # ... and DES1 / DES2 re-reduced from their raw runs (full precision),
    # checked against the summary written by the design campaign.
    print("DES1 / DES2 re-reduced from the raw runs:")
    des_rows = reduce_folder(des, ["DES1_5x3_s3", "DES2_5x4_s2"])
    kd, Ed = summarise(des_rows, ["DES1_5x3_s3", "DES2_5x4_s2"], "kappa"), \
        summarise(des_rows, ["DES1_5x3_s3", "DES2_5x4_s2"], "E")
    for r in read_csv(des / "design_results_summary.csv"):
        l = r["label"]
        assert abs(kd[l][0] - float(r["kappa_mean"])) < 6e-4 and abs(Ed[l][0] - float(r["E_mean"])) < 6e-3, \
            f"{l}: re-reduction differs from design_results_summary.csv"
        table[l] = (kd[l][0], kd[l][1], Ed[l][0], Ed[l][1])
    for l, (k_tab, E_tab) in TABLE1.items():
        assert l in table, f"kept cell {l} not found"
        assert round(table[l][0], 3) == k_tab and round(table[l][2], 1) == E_tab, \
            f"{l}: {table[l][0]:.4f} / {table[l][2]:.2f} differs from Table 1 ({k_tab} / {E_tab})"
    print("[ok] the 7 kept cells and the pristine reference equal Table 1 (kappa to 3 decimals, E to 1)")

    out = []
    for l, (b, n) in KEPT_BOUNDS.items():
        k, ks, E, Es = table[l]
        role = "reference" if l == "bulk_si" else "kept"
        dy = b[3] - b[2]
        out.append([l, role, *(f"{v:g}" for v in b), n, *features(b, n), 1 - dy / 8, k, ks, E, Es])
    for r in new:
        m = manifest[r["label"]]
        b = tuple(float(m[c]) for c in ("pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi"))
        n = int(m["expected_remaining_atoms"])
        out.append([r["label"], "new", *(f"{v:g}" for v in b), n, *features(b, n), 1 - (b[3] - b[2]) / 8,
                    float(r["kappa_mean"]), float(r["kappa_sample_sd"]), float(r["E_mean"]), float(r["E_sample_sd"])])
    header = ["label", "role", "pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi",
              "atoms", "phi_actual", "projected_obstruction", "orientation_chi", "shift_mag_uc",
              "load_path_fraction", "kappa_z_mean_W_mK", "kappa_z_sample_sd_W_mK",
              "E_x_mean_GPa", "E_x_sample_sd_GPa"]
    write_csv(camp / "training_paper3_24cells.csv", header, out)
    print(f"  {sum(r[1] != 'reference' for r in out)} porous training cells "
          f"({sum(r[1] == 'new' for r in out)} new + {sum(r[1] == 'kept' for r in out)} kept) + pristine reference")

    val = {r[0]: r for r in out}
    print("\nStagger series E (4x3 pore, phi 21.7-23.0 %):")
    for d in range(5):
        r = val[f"E_4x3_d{d}"]
        print(f"  d={d}: phi={r[11]:5.2f} %  kappa_z={r[16]:.3f} +/- {r[17]:.3f}  E_x={r[18]:5.1f} +/- {r[19]:.1f}")
    print("\nTall/wide pairs at equal porosity (tall / wide):")
    for t, w in (("F_2x3_d1", "F_3x2_d1"), ("F_2x6_d2", "F_6x2_d2"), ("F_3x4_d3", "E_4x3_d3"),
                 ("G_2x5_d3", "INV1_AR2.5_s37"), ("G_3x5_d3", "DES1_5x3_s3"), ("G_4x5_d2", "DES2_5x4_s2"),
                 ("ORI25_T_s1", "ORI25_W_s1"), ("ORI35_T_s2", "ORI35_W_s2")):
        a, b = val[t], val[w]
        assert a[10] == b[10], f"{t}/{w}: atom counts differ"
        print(f"  {t:12s}/{w:15s} phi={a[11]:5.2f} %  kappa ratio={a[16] / b[16]:.3f}  E ratio={a[18] / b[18]:.3f}")
    print("PASS: training table written (24 rows)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit("usage: see the header of this file")
    mode = args[0]
    try:
        if mode == "selftest":
            mode_selftest(Path(args[1]).expanduser().resolve())
        elif mode == "reduce":
            mode_reduce(Path(args[1]).expanduser().resolve(), "--partial" in sys.argv)
        elif mode == "merge":
            mode_merge(*(Path(a).expanduser().resolve() for a in args[1:4]))
        else:
            sys.exit(f"unknown mode {mode}")
    except AssertionError as e:
        sys.exit(f"CHECK FAILED: {e}")
