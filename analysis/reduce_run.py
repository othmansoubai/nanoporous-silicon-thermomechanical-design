#!/usr/bin/env python3
"""Reduce the LAMMPS output of one run to the quantities of data/runs.csv.

Thermal run (input in.nemd_*):
    python analysis/reduce_run.py --profile temp_profile_X_seedN.dat --energy e_transfer_X_seedN.dat
Tensile run (input in.uniaxial_tensile_parametric):
    python analysis/reduce_run.py --stress stress_strain_X_seedN.dat

Thermal conductivity (Section 2.2 of the article)
    The temperature profile is averaged over 100-500 ps. A line is fitted in each
    half of the cell over all bins except the two exchange bins (1 and n/2 + 1)
    and their neighbours: bins 3-9 and 13-19 of 20, or 3-19 and 23-39 of 40.
    The heat rate is the slope of the exchanged energy over the same interval, and
        kappa_z = heat rate / (2 A <|dT/dz|>),  A = (8 x 5.431 A)^2.
    Options --margin 3 (bins 4-8 / 14-18) and --start 300 (300-500 ps) give the
    other conventions of Table S1.
    With --log lammps.log, the changes of the kinetic, potential and total energy between
    100-200 ps and 400-500 ps are given as well.
Young's modulus (Section 2.3)
    E_x is the slope of sigma_xx against eps_xx between 0.05 and 0.5 % strain
    (E_x_wide: 0.05-1 %); nu_y and nu_z come from the lateral strains.
"""
import argparse

import numpy as np

EV = 1.602176634e-19                     # J
AREA = (8 * 5.431e-10) ** 2              # cross-section of the cell (m^2)
STEPS_PER_PS = 1000                      # time step 1 fs
END, BLOCK = 500, 10                     # production length and length of one profile block (ps)


def read_profile(path):
    """Blocks of a LAMMPS 'fix ave/chunk' file: [(step, array(n, 4))], columns bin, z (A), atoms, T (K)."""
    with open(path, encoding="utf8") as f:
        lines = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
    blocks, i = [], 0
    while i < len(lines):
        step, n = int(lines[i][0]), int(lines[i][1])
        blocks.append((step, np.array(lines[i + 1:i + 1 + n], float)))
        i += n + 1
    return blocks


def window(blocks, start):
    """The blocks recorded between start and the end of the run (ps)."""
    sel = [a for step, a in blocks if step >= (start + BLOCK) * STEPS_PER_PS]
    if len(sel) != (END - start) // BLOCK:
        raise ValueError(f"{len(sel)} profile blocks between {start} and {END} ps, expected {(END - start) // BLOCK}")
    return sel


def thermal(profile, energy, start=100, margin=2):
    """kappa_z and the quality of its fits. margin: bins left out next to each exchange bin, plus one."""
    blocks = read_profile(profile)
    a = np.mean(window(blocks, start), axis=0)
    n = len(a)
    slopes, r2 = [], []
    for s in (slice(margin, n // 2 + 1 - margin), slice(n // 2 + margin, n + 1 - margin)):
        z, t = a[s, 1] * 1e-10, a[s, 3]
        m, c = np.polyfit(z, t, 1)
        slopes.append(m)
        r2.append(1 - np.sum((t - (m * z + c)) ** 2) / np.sum((t - t.mean()) ** 2))
    e = np.loadtxt(energy, comments="#")
    e = e[e[:, 0] >= start * STEPS_PER_PS]
    rate = abs(np.polyfit(e[:, 0] * 1e-15, e[:, 1] * EV, 1)[0])          # W
    g = np.abs(slopes)
    out = {"bins": n, "bin_width_A": a[1, 1] - a[0, 1],
           "kappa_z_W_mK": rate / (2 * AREA * g.mean()), "min_R2": min(r2),
           "mismatch_pct": 200 * abs(g[0] - g[1]) / g.sum()}
    out["T_hot_minus_cold_K"] = a[n // 2, 3] - a[0, 3]
    # temperature of the cell (atom-weighted mean of the bins) and its change during the window
    t = {step: np.sum(b[:, 2] * b[:, 3]) / np.sum(b[:, 2]) for step, b in blocks if step > 100 * STEPS_PER_PS}
    early = [v for s, v in t.items() if s <= 200 * STEPS_PER_PS]
    late = [v for s, v in t.items() if s > 400 * STEPS_PER_PS]
    out["T_mean_K"] = np.mean(list(t.values()))
    out["T_drift_K"] = np.mean(late) - np.mean(early)
    return {k: float(v) for k, v in out.items()}


def energies(log):
    """Energy changes per atom (meV) between 100-200 ps and 400-500 ps of the production run."""
    with open(log, encoding="utf8", errors="replace") as f:
        lines = f.read().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.split()[:2] == ["Step", "v_elapsed_ps"])
    cols, rows, atoms = lines[i].split(), [], 0
    for ln in lines[i + 1:]:
        if ln.startswith("Loop time"):
            atoms = int(ln.split(" with ")[1].split()[0])
            break
        try:
            rows.append([float(v) for v in ln.split()])
        except ValueError:                                   # a warning printed inside the table
            pass
    a = np.array([r for r in rows if len(r) == len(cols)])
    t = a[:, 1]
    early, late = (t >= 100) & (t <= 200), (t >= 400) & (t <= 500)
    return {f"d_{name}_meV_atom": float(1000 * (a[late, cols.index(c)].mean() - a[early, cols.index(c)].mean()) / atoms)
            for name, c in (("kinetic", "KinEng"), ("potential", "PotEng"), ("total", "TotEng"))}


def tensile(stress):
    """E_x and the lateral contractions. Columns: step temp exx eyy ezz sxx syy szz (GPa) evol."""
    a = np.loadtxt(stress, comments="#")
    exx, eyy, ezz, sxx = a[:, 2], a[:, 3], a[:, 4], a[:, 5]
    ok, wide = (exx >= 0.0005) & (exx <= 0.005), (exx >= 0.0005) & (exx <= 0.010)
    return {"E_x_GPa": float(np.polyfit(exx[ok], sxx[ok], 1)[0]),
            "E_x_wide_GPa": float(np.polyfit(exx[wide], sxx[wide], 1)[0]),
            "nu_y": float(-np.polyfit(exx[ok], eyy[ok], 1)[0]),
            "nu_z": float(-np.polyfit(exx[ok], ezz[ok], 1)[0])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", help="temperature profile of a thermal run")
    p.add_argument("--energy", help="exchanged energy of the same run")
    p.add_argument("--log", help="LAMMPS log of the same run (energy changes)")
    p.add_argument("--start", type=int, default=100, help="start of the averaging interval in ps (default 100)")
    p.add_argument("--margin", type=int, default=2, help="2: production fit window (default); 3: one bin narrower at each end")
    p.add_argument("--stress", help="stress-strain file of a tensile run")
    a = p.parse_args()
    if not (a.stress or (a.profile and a.energy)):
        p.error("give --profile and --energy, or --stress")
    res = thermal(a.profile, a.energy, a.start, a.margin) if a.profile else {}
    if a.log:
        res.update(energies(a.log))
    if a.stress:
        res.update(tensile(a.stress))
    for k, v in res.items():
        print(f"{k:14s} {v:.6g}")
