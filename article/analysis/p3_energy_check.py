#!/usr/bin/env python3
# =============================================================================
# p3_energy_check.py - energy bookkeeping of the NEMD production runs
# -----------------------------------------------------------------------------
# The porous cells warm by a few kelvin during the 500-ps NVE production
# (Section 2.2: median +2.2 K between the first and the last 100 ps of the
# averaging window). In NVE with Mueller-Plathe swaps the total energy is
# conserved (a swap exchanges the velocities of two atoms of equal mass), so a
# rise of the kinetic energy must be paid by the potential energy: structural
# relaxation. Integration drift would instead change the total energy.
# This script reads the thermo output that every production run already printed
# (step, elapsed ps, temp, pe, ke, etotal, press, f_mp every 10 ps) and reports,
# for each run, the change of ke, pe and etotal between 100-200 ps and 400-500 ps.
# It only reads files; it writes nothing into run folders. No MD.
#
# Runs: the 72 training runs listed in logcheck_runs.csv (written by
# p3_logcheck.py on 7 Dec; one row per run with the path of its profile file),
# and optionally the 6 design runs (--design). The log of a run is identified
# by CONTENT: its f_mp column must equal the run's e_transfer file (written by
# the same fix, every 10 ps). Logs are looked for next to the profile file
# first, then under --search.
#
# Checks (the script stops if one fails):
#   C1  every training run is matched to its log (copies with identical thermo rows,
#       e.g. lammps.log and the slurm screen output, count once)
#   C2  each production block has 51 rows, 0 to 500 ps, and an atom count
#   C3  the thermo temperature averaged over 100-500 ps agrees with the
#       profile temperature of logcheck_runs.csv within 1.5 K (same run)
# Self-tests (synthetic): T1 parser; T2 matching rejects a perturbed record;
#   T3 a constant-etotal block with ke up and pe down gives ratio 1, drift 0.
#
# Usage (MARWAN login node, analysis environment):
#   python p3_energy_check.py --runs ~/phase3_mech/p3_logcheck/logcheck_runs.csv \
#       --design ~/phase3_mech/design_nov2026 --out ~/phase3_mech/posthoc_dec2026/energy
# Also reports the hot-minus-cold slab temperature difference of each run (from
# its profile file), the temperature range over which kappa_z is averaged.
# Writes energy_runs.csv and energy_summary.txt in --out.
# =============================================================================
import argparse
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np

EARLY, LATE = (100.0, 200.0), (400.0, 500.0)    # ps, ends of the averaging window
REL_TOL_EMP = 1e-5                               # e_transfer is printed with 6 significant digits
T_TOL = 1.5                                      # K, check C3
DESIGN = ["DES3_5x4_s3", "DES4_3x2_s3"]
SEEDS = [12345, 45678, 78901]
LOG_NAME = re.compile(r"(^log\.lammps$|^lammps\.log$|\.log$|^slurm-.*\.out$)")   # LAMMPS log or screen output


def fail(msg):
    sys.exit(f"CHECK FAILED: {msg}")


# ============================================================================ parsing
def production_block(text):
    """Thermo rows of the NEMD production (header with v_elapsed_ps and f_mp) and
    the atom count from the 'Loop time ... with N atoms' line that closes it."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        cols = line.split()
        if cols[:2] == ["Step", "v_elapsed_ps"] and "f_mp" in cols:
            rows, n_atoms = [], None
            for nxt in lines[i + 1:]:
                if nxt.startswith("Loop time"):
                    m = re.search(r"with (\d+) atoms", nxt)
                    n_atoms = int(m.group(1)) if m else None
                    break
                f = nxt.split()
                if len(f) == len(cols):
                    try:
                        rows.append([float(v) for v in f])
                    except ValueError:
                        pass                               # warnings inside the block
            if not rows:
                return None
            a = np.array(rows)
            return dict(cols=cols, data={c: a[:, k] for k, c in enumerate(cols)}, atoms=n_atoms)
    return None


def hot_cold_difference(profile_file):
    """Mean temperature of the hot slab (bin 11) minus the cold slab (bin 1), over the
    40 production blocks (steps >= 110000) of a 20-bin profile ('step nchunk total'
    header, then 20 lines 'chunk z count T'), as in p3_logcheck.slab_temperatures."""
    lines = Path(profile_file).read_text().splitlines()
    blocks, i = [], 0
    while i < len(lines):
        s_ = lines[i].strip()
        if not s_ or s_.startswith("#"):
            i += 1
            continue
        step, n = (int(v) for v in s_.split()[:2])
        if n != 20:
            raise ValueError("not a 20-bin profile")
        a = np.array([[float(v) for v in lines[j].split()] for j in range(i + 1, i + 21)])
        if step >= 110000:
            blocks.append(a[:, 3])
        i += 21
    if len(blocks) != 40:
        raise ValueError(f"{len(blocks)} production blocks instead of 40")
    t = np.mean(blocks, axis=0)
    return float(t[10] - t[0])


def read_energy_file(path):
    """(steps, cumulative exchanged energy) of an e_transfer file."""
    a = np.loadtxt(path, comments="#", ndmin=2)
    return a[:, 0], a[:, 1]


def matches(block, steps, emp):
    d = block["data"]
    if len(d["Step"]) != len(steps) or not np.array_equal(d["Step"], steps):
        return False
    return bool(np.all(np.abs(d["f_mp"] - emp) <= REL_TOL_EMP * np.maximum(1.0, np.abs(emp))))


def window_mean(t, v, lohi):
    ok = (t >= lohi[0] - 1e-9) & (t <= lohi[1] + 1e-9)
    return float(np.mean(v[ok]))


def bookkeeping(block):
    """Changes between 100-200 ps and 400-500 ps and the etotal drift over 100-500 ps."""
    d, n = block["data"], block["atoms"]
    t = d["v_elapsed_ps"]
    res = dict(atoms=n)
    for c, name in (("Temp", "T"), ("PotEng", "pe"), ("KinEng", "ke"), ("TotEng", "etot"), ("Press", "P")):
        res[f"d_{name}"] = window_mean(t, d[c], LATE) - window_mean(t, d[c], EARLY)
    w = (t >= EARLY[0] - 1e-9) & (t <= LATE[1] + 1e-9)
    res["T_mean_100_500"] = float(np.mean(d["Temp"][w]))
    res["etot_slope_eV_per_ns"] = float(np.polyfit(t[w], d["TotEng"][w], 1)[0] * 1000.0)
    res["etot_span_eV"] = float(np.ptp(d["TotEng"][w]))
    res["ratio_mpe_over_ke"] = -res["d_pe"] / res["d_ke"] if abs(res["d_ke"]) > 1e-12 else float("nan")
    return res


# ============================================================================ self-tests
SYN_LOG = """LAMMPS (2 Aug 2023)
   Step          Temp          PotEng
         0   300   -100
Loop time of 1 on 1 procs for 10 steps with 8 atoms
   Step      v_elapsed_ps       Temp          PotEng         KinEng         TotEng         Press           f_mp
{rows}Loop time of 99.0 on 16 procs for 500000 steps with 1000 atoms
"""


def synthetic(ke_rise=1.0):
    rows, steps, emp = "", [], []
    for k in range(51):
        t = 10.0 * k
        ke = 38.0 + ke_rise * t / 500.0
        pe = -4000.0 - ke_rise * t / 500.0
        rows += f"{10000 * k:10d} {t:6.0f} {300 + t / 100:10.4f} {pe:12.5f} {ke:10.5f} {pe + ke:12.5f} -7000 {2.2 * k:10.6f}\n"
        steps.append(10000 * k)
        emp.append(float(f"{2.2 * k:.6g}"))
    return SYN_LOG.format(rows=rows), np.array(steps, float), np.array(emp)


def self_tests():
    text, steps, emp = synthetic()
    b = production_block(text)
    if b is None or b["atoms"] != 1000 or len(b["data"]["Step"]) != 51:
        fail("T1 parser")
    print("[ok] T1 the parser reads the production block and the atom count of a synthetic log")
    bad = emp.copy()
    bad[30] *= 1.001
    if not matches(b, steps, emp) or matches(b, steps, bad):
        fail("T2 matching")
    print("[ok] T2 a log matches its own energy record and rejects a record perturbed by 0.1 %")
    r = bookkeeping(b)
    if abs(r["ratio_mpe_over_ke"] - 1) > 1e-6 or abs(r["d_etot"]) > 1e-6 or abs(r["etot_slope_eV_per_ns"]) > 1e-6:
        fail("T3 bookkeeping")
    print("[ok] T3 constant total energy with ke up and pe down gives ratio 1 and zero drift")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description="Paper 3: NVE energy bookkeeping of the NEMD runs")
    ap.add_argument("--runs", required=True, help="logcheck_runs.csv written by p3_logcheck.py")
    ap.add_argument("--design", help="design_nov2026 folder (adds the 6 design runs)")
    ap.add_argument("--search", default=str(Path.home()), help="where to look for logs not next to a profile")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    self_tests()

    runs = []
    with open(Path(a.runs).expanduser(), newline="", encoding="utf8") as fh:
        for r in csv.DictReader(fh):
            if r.get("profile"):
                runs.append(dict(label=r["label"], group=r["group"], seed=r["seed"],
                                 profile=Path(r["profile"]), T_profile=float(r["T_mean"])))
    if a.design:
        root = Path(a.design).expanduser().resolve()
        for lab in DESIGN:
            for s in SEEDS:
                p = root / "runs/nemd" / lab / f"seed{s}" / f"temp_profile_{lab}_seed{s}.dat"
                runs.append(dict(label=lab, group="design", seed=str(s), profile=p, T_profile=None))
    print(f"     {len(runs)} runs listed")

    cache, index = {}, None

    def blocks_in(paths):
        for p in paths:
            if p not in cache:
                try:
                    cache[p] = production_block(p.read_text(errors="replace")) if p.stat().st_size < 50e6 else None
                except OSError:
                    cache[p] = None
            if cache[p] is not None:
                yield p, cache[p]

    rows, unmatched = [], []
    for r in runs:
        efile = r["profile"].with_name(r["profile"].name.replace("temp_profile_", "e_transfer_", 1))
        if not efile.is_file():
            unmatched.append(f"{r['label']} seed {r['seed']}: no e_transfer file next to {r['profile']}")
            continue
        steps, emp = read_energy_file(efile)
        near = [p for p in efile.parent.iterdir() if p.is_file() and LOG_NAME.search(p.name)]
        hit = [(p, b) for p, b in blocks_in(near) if matches(b, steps, emp)]
        if not hit:
            if index is None:                       # one walk of --search, only when needed
                index = []
                for d, dirs, files in os.walk(Path(a.search).expanduser()):
                    dirs[:] = [x for x in dirs if not x.startswith(".")]
                    index += [Path(d) / f for f in files if LOG_NAME.search(f)]
                print(f"     searched {a.search}: {len(index)} log files")
            hit = [(p, b) for p, b in blocks_in(index) if matches(b, steps, emp)]
        # copies of one run (log file, screen output, duplicates) carry the same thermo rows
        if len({tuple(np.round(b["data"]["TotEng"], 6)) for _, b in hit}) > 1:
            unmatched.append(f"{r['label']} seed {r['seed']}: {len(hit)} logs with different thermo match")
            continue
        if not hit:
            unmatched.append(f"{r['label']} seed {r['seed']}: no log matches {efile.name}")
            continue
        path, block = hit[0]
        t = block["data"]["v_elapsed_ps"]
        if len(t) != 51 or t[0] != 0 or t[-1] != 500 or not block["atoms"]:
            fail(f"C2 {r['label']} seed {r['seed']}: production block of {len(t)} rows, atoms {block['atoms']}")
        res = bookkeeping(block)
        res["dT_hot_cold"] = hot_cold_difference(r["profile"])
        if r["T_profile"] is not None and abs(res["T_mean_100_500"] - r["T_profile"]) > T_TOL:
            fail(f"C3 {r['label']} seed {r['seed']}: thermo T {res['T_mean_100_500']:.2f} K vs profile "
                 f"{r['T_profile']:.2f} K")
        rows.append(dict(label=r["label"], group=r["group"], seed=r["seed"], log=str(path), **res))

    training = [x for x in runs if x["group"] != "design"]
    n_train = sum(1 for x in rows if x["group"] != "design")
    if unmatched:
        print("\n".join("     not matched: " + u for u in unmatched))
    if n_train != len(training):
        fail(f"C1 {n_train} of {len(training)} training runs matched to a log")
    print(f"[ok] C1 all {n_train} training runs matched to their log by the exchanged-energy record"
          + (f"; {len(rows) - n_train} design runs" if a.design else ""))
    print("[ok] C2 every production block has 51 rows (0-500 ps) and an atom count")
    print(f"[ok] C3 thermo temperature (100-500 ps) agrees with the profile temperature within {T_TOL} K")

    # ---------------------------------------------------------------- summary
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    por = [x for x in rows if x["group"] not in ("reference",)]
    ref = [x for x in rows if x["group"] == "reference"]
    dke = np.array([x["d_ke"] for x in por])
    dpe = np.array([x["d_pe"] for x in por])
    det = np.array([x["d_etot"] for x in por])
    n_at = np.array([x["atoms"] for x in por], float)
    slope_all = np.array([x["etot_slope_eV_per_ns"] for x in rows])
    say("\nENERGY BOOKKEEPING, change between 100-200 ps and 400-500 ps of the NVE production")
    say(f"   porous runs: {len(por)}  (pristine runs: {len(ref)})")
    say(f"   temperature change      : median {np.median([x['d_T'] for x in por]):+.2f} K, "
        f"range {min(x['d_T'] for x in por):+.2f} to {max(x['d_T'] for x in por):+.2f} K")
    say(f"   kinetic energy change   : median {1e3 * np.median(dke / n_at):+.4f} meV/atom")
    say(f"   potential energy change : median {1e3 * np.median(dpe / n_at):+.4f} meV/atom")
    say(f"   total energy change     : largest |.| {1e3 * np.max(np.abs(det / n_at)):.5f} meV/atom "
        f"({np.max(np.abs(det)):.4f} eV per run)")
    say(f"   total energy drift      : largest |slope| {np.max(np.abs(slope_all)):.4f} eV/ns over 100-500 ps (all runs)")
    big = np.abs(dke) > 5 * np.abs(det) + 1e-12
    fit = np.polyfit(dke, -dpe, 1)[0]
    say(f"   -d(pe) against d(ke), least-squares slope over the porous runs: {fit:.4f} "
        "(1 = every kelvin gained is paid by potential energy)")
    say(f"   runs whose ke rose and pe fell by the same amount within 5x the etotal change: "
        f"{int(np.sum(big & (dke > 0) & (dpe < 0)))} of {int(np.sum(dke > 0))} warming runs")
    dth = np.array([x["dT_hot_cold"] for x in por])
    say(f"   hot minus cold exchange slab (100-500 ps): porous runs {dth.min():.1f} to {dth.max():.1f} K, "
        f"median {np.median(dth):.1f} K" + (f"; pristine {min(x['dT_hot_cold'] for x in ref):.1f} to "
                                            f"{max(x['dT_hot_cold'] for x in ref):.1f} K" if ref else ""))
    for x in ref:
        say(f"   pristine seed {x['seed']}: dT {x['d_T']:+.2f} K, d(pe) {x['d_pe']:+.3f} eV, "
            f"d(etot) {x['d_etot']:+.4f} eV")
    cols = ["label", "group", "seed", "atoms", "T_mean_100_500", "dT_hot_cold", "d_T", "d_ke", "d_pe", "d_etot", "d_P",
            "ratio_mpe_over_ke", "etot_slope_eV_per_ns", "etot_span_eV", "log"]
    with (out / "energy_runs.csv").open("w", newline="", encoding="utf8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out / "energy_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"\nwrote energy_runs.csv and energy_summary.txt in {out}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
