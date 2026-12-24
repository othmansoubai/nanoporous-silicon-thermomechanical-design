#!/usr/bin/env python3
# =============================================================================
# p3_length_check.py  -  Paper 3, Section 2.4 / 3.7 and Fig. S2:
#   does kappa_z, and the stagger effect, depend on the cell length?
# -----------------------------------------------------------------------------
# Data (all existing runs, nothing is submitted):
#   N_z = 48, 20 slabs : Paper 3's runs of E_4x3_d0, E_4x3_d2, E_4x3_d4
#                        (~/phase3_mech/newcells_nov2026/runs/nemd/<cell>/seed<s>/)
#   N_z = 96, 40 slabs : WP1's runs, same cells and seeds   <- primary comparison
#   N_z = 96, 20 slabs : WP1's runs, same cells and seeds   <- reported check
#                        (~/wp1_bte/nemd/results/, logs in ~/wp1_bte/nemd/logs/)
#   Seeds 12345, 45678, 78901 for every cell and length.
#
# Why the 40-slab runs are the primary comparison: with 40 slabs at N_z = 96
# the slabs (and the exchange layers) are 2.4 unit cells thick, exactly as with
# 20 slabs at N_z = 48, and both exchange layers sit inside pore-A layers at
# both lengths. Only the length changes. With 20 slabs at N_z = 96 the
# exchange layers are twice as thick and reach into a pore-B layer.
#
# Estimator: the production estimator of analyze_newcells.py (imported
# unchanged from --newcells, constants included), generalised to any even
# number of slabs n with ONE rule: each branch is fitted over all bins except
# the two exchange bins (1 and n/2 + 1) and their nearest neighbours.
#   n = 20 -> bins 3-9 and 13-19 (window C of the paper)
#   n = 40 -> bins 3-19 and 23-39
# Profile and heat rate are averaged / fitted over 100-500 ps, as in production.
#
# Inputs
#   --p3-runs   folder with <cell>/seed<seed>/ of the Paper 3 thermal runs
#   --wp1-nemd  WP1 folder with results/ and logs/
#   --newcells  folder with analyze_newcells.py and training_paper3_24cells.csv
#   --fig-out   where figS2_cell_length.pdf/.png go (default ~/phase3_mech/figures_p3)
# Outputs (current folder): length_check_runs.csv, length_check_summary.txt;
#   figure figS2_cell_length.pdf / .png (300 DPI) in --fig-out.
#
# Checks (the script stops on any failure, before writing anything)
#   T1-T4  synthetic profiles with a known answer (20 and 40 bins, the window
#          rule, a planted perturbation, another timestep)
#   S0     training table = the pinned one (md5 59b31d9c...)
#   P0     the Paper 3 reference log shows the protocol stated in the Methods
#   P1     the deck commands echoed in every LAMMPS log (timestep, potential,
#          equilibration, run lengths, swap interval, sampling) are compared
#          with Paper 3's; any difference other than the slab count and the bin
#          width is printed as PROTOCOL DIFFERENCE and stops the script
#   B      every profile has the expected bins (count and width, from the file)
#   A1     every profile block holds the expected number of atoms (to 0.01 atom:
#          LAMMPS writes the block average, e.g. 19247.999999999996)
#          (N_z = 48: 19248 / 18984 / 19084; N_z = 96: 38496 / 37944 / 38140)
#   S1     for the Paper 3 runs the generalised estimator gives exactly the
#          kappa_z of analyze_newcells.calc_kappa
#   S2     their three-seed means equal Table 1 (training table) to 1e-9
#
# Usage (MARWAN, analysis_env; about a minute on the login node)
#   python p3_length_check.py \
#       --p3-runs  ~/phase3_mech/newcells_nov2026/runs/nemd \
#       --wp1-nemd ~/wp1_bte/nemd \
#       --newcells ~/phase3_mech/newcells_nov2026
#   Self-tests only:  python p3_length_check.py --newcells ~/phase3_mech/newcells_nov2026 --selftest
# =============================================================================
import argparse
import csv
import hashlib
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import stats

TABLE_MD5 = "59b31d9c01a58982511e1b138ae0c3f0"
CELLS = ["E_4x3_d0", "E_4x3_d2", "E_4x3_d4"]
SHIFT = {"E_4x3_d0": 0, "E_4x3_d2": 2, "E_4x3_d4": 4}
SEEDS = [12345, 45678, 78901]
# Expected atoms (WP1 freeze record: manifest counts at N_z = 48; WP1's expected
# deletions of 49152 at N_z = 96: 10656 / 11208 / 11012)
ATOMS = {(48, "E_4x3_d0"): 19248, (48, "E_4x3_d2"): 18984, (48, "E_4x3_d4"): 19084,
         (96, "E_4x3_d0"): 38496, (96, "E_4x3_d2"): 37944, (96, "E_4x3_d4"): 38140}
# Run types: key -> (N_z, slabs, label suffix of WP1, description)
RUNS = {"nz48":     (48, 20, None, "N_z = 48, 20 slabs (Paper 3)"),
        "nz96_s40": (96, 40, "_nz96_s40", "N_z = 96, 40 slabs (WP1)"),
        "nz96_s20": (96, 20, "_nz96", "N_z = 96, 20 slabs (WP1)")}
T0_PS, T_END_PS = 100.0, 500.0          # production averaging window (ps)
R2_MIN, MISMATCH_MAX = 0.95, 20.0       # screening criteria of the paper (Section 2.2)
A = None                                # analyze_newcells module, loaded in main()


# =============================================================================
# 1. Reading the files
# =============================================================================
def read_profile(path):
    """All blocks of a LAMMPS fix ave/chunk file: list of (step, nbins, total,
    array(nbins, 4)) in file order (columns chunk, z [A], count, T [K])."""
    lines = Path(path).read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        head = s.split()
        if len(head) != 3:
            raise ValueError(f"{path}: unexpected block header {head}")
        step, nb, total = int(head[0]), int(head[1]), float(head[2])
        arr = np.array([[float(v) for v in lines[j].split()[:4]] for j in range(i + 1, i + 1 + nb)])
        out.append((step, nb, total, arr))
        i += 1 + nb
    steps = [b[0] for b in out]
    if len(set(steps)) != len(steps):
        raise ValueError(f"{path}: repeated block steps (restarted run?)")
    if len({b[1] for b in out}) != 1:
        raise ValueError(f"{path}: the number of bins changes between blocks")
    return out


def read_energy(path):
    """(step, cumulative exchanged energy in eV) rows of the fix ave/time file."""
    return np.loadtxt(path, comments="#", ndmin=2)[:, :2]


def fit_bins(n):
    """1-based bins of the two branches for n slabs: everything except the two
    exchange bins (1, n/2 + 1) and their nearest neighbours."""
    if n % 2 or n < 12:
        raise ValueError(f"unexpected number of slabs {n}")
    h = n // 2
    return (3, h - 1), (h + 3, n - 1)


def kappa(blocks, energy, dt_ps, block_ps):
    """kappa_z (W/m/K), min branch R^2 and branch mismatch (%) from one run,
    with the production estimator generalised to any slab count (see header)."""
    n = blocks[0][1]
    t_end = [b[0] * dt_ps for b in blocks]
    if abs(max(t_end) - T_END_PS) > 1e-6:
        raise ValueError(f"last profile block ends at {max(t_end):.3f} ps, not {T_END_PS} ps")
    sel = [b[3] for b, t in zip(blocks, t_end) if t >= T0_PS + block_ps - 1e-9]
    n_exp = int(round((T_END_PS - T0_PS) / block_ps))
    if len(sel) != n_exp:
        raise ValueError(f"{len(sel)} profile blocks in {T0_PS:g}-{T_END_PS:g} ps, expected {n_exp}")
    a = np.mean(sel, axis=0)
    slopes, r2 = [], []
    for lo, hi in fit_bins(n):
        idx = np.arange(lo - 1, hi)
        x, y = a[idx, 1] * 1e-10, a[idx, 3]
        m, b = np.polyfit(x, y, 1)
        ss_res = float(np.sum((y - (m * x + b)) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        slopes.append(m)
        r2.append(1 - ss_res / ss_tot)
    if slopes[0] * slopes[1] >= 0:
        raise ValueError("branch gradients must have opposite signs")
    en = energy[energy[:, 0] * dt_ps >= T0_PS - 1e-9]
    if len(en) < 3:
        raise ValueError("fewer than 3 energy points in the production window")
    rate = np.polyfit(en[:, 0] * dt_ps * 1e-12, en[:, 1] * A.EV_TO_J, 1)[0]      # J/s
    k = abs(rate) / (2 * A.AREA * np.mean(np.abs(slopes)))
    mis = 200 * abs(abs(slopes[0]) - abs(slopes[1])) / (abs(slopes[0]) + abs(slopes[1]))
    return float(k), min(r2), float(mis)


# =============================================================================
# 2. Protocol fingerprint from a LAMMPS log
# =============================================================================
CMD = re.compile(r"^(units|pair_style|pair_coeff|timestep|minimize|velocity|fix|unfix|run|"
                 r"compute|reset_timestep)\s")


def fingerprint(log):
    """The physics commands of a run, as LAMMPS echoed them after substituting
    every variable (the last echo of each command has no '${' or '$(').
    Returns dict item -> value (strings), comparable between runs."""
    cmds = []
    for line in Path(log).read_text(errors="replace").splitlines():
        if CMD.match(line) and "${" not in line and "$(" not in line:
            cmds.append(" ".join(line.split("#")[0].split()))
    fp, runs, ensembles = {}, [], []
    for c in cmds:
        w = c.split()
        if w[0] in ("units", "pair_style", "minimize", "reset_timestep"):
            fp[w[0]] = " ".join(w[1:])
        elif w[0] == "pair_coeff":
            fp["pair_coeff"] = " ".join(w[1:])
        elif w[0] == "timestep":
            fp["timestep"] = w[1]
        elif w[0] == "velocity" and "create" in w:
            i = w.index("create")
            fp["velocity"] = " ".join(w[i:i + 2] + ["<seed>"] + w[i + 3:])
        elif w[0] == "run":
            runs.append(w[1])
        elif w[0] == "fix" and len(w) > 3:
            style = w[3]
            if style in ("nvt", "npt", "nve", "langevin", "temp/rescale", "temp/berendsen", "nph"):
                ensembles.append(" ".join(w[3:]))
            elif style == "thermal/conductivity":
                fp["swap: Nevery dim slabs"] = " ".join(w[4:7])
            elif style == "ave/chunk":
                fp["profile: Nevery Nrepeat Nfreq value"] = " ".join(w[4:7] + w[8:9])
            elif style == "ave/time":
                fp["energy log: Nevery Nrepeat Nfreq"] = " ".join(w[4:7])
        elif w[0] == "compute" and "chunk/atom" in w and "bin/1d" in w:
            i = w.index("bin/1d")
            fp["bins: dim origin width units"] = (f"{w[i + 1]} {w[i + 2]} {float(w[i + 3]):.4f} A "
                                                  f"{' '.join(w[i + 4:])}")
    fp.setdefault("timestep", "0.001 (metal default)" if fp.get("units") == "metal" else "?")
    fp["ensembles (in order)"] = " | ".join(ensembles)
    fp["run steps (in order)"] = " | ".join(runs)
    return fp


def dt_of(fp):
    return float(fp["timestep"].split()[0])


def block_ps_of(fp):
    return int(fp["profile: Nevery Nrepeat Nfreq value"].split()[2]) * dt_of(fp)


# Paper 3's protocol as stated in the Methods (Section 2.2): the reference run
# must show exactly these values (check P0)
P3_PROTOCOL = {"units": "metal", "pair_style": "sw", "pair_coeff": "* * Si.sw Si",
               "timestep": "0.001 (metal default)",
               "ensembles (in order)": "nvt temp 300 300 0.1 | nve",
               "run steps (in order)": "50000 | 20000 | 500000",
               "swap: Nevery dim slabs": "100 z 20",
               "profile: Nevery Nrepeat Nfreq value": "100 100 10000 temp",
               "energy log: Nevery Nrepeat Nfreq": "10000 1 10000"}

# Items allowed to differ from Paper 3's N_z = 48 runs, per run type. The
# binning command is printed but judged from the files themselves (check B):
# the same 2.4-uc bins can be written in box or reduced units.
ALLOWED = {"nz48": {"bins: dim origin width units"},
           "nz96_s40": {"swap: Nevery dim slabs", "bins: dim origin width units"},   # 40 slabs
           "nz96_s20": {"bins: dim origin width units"}}


# =============================================================================
# 3. Statistics
# =============================================================================
def welch_log(a, b):
    """mean ln b - mean ln a, its 95 % Welch interval and the Welch dof."""
    la, lb = np.log(a), np.log(b)
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
    t = stats.t.ppf(0.975, df)
    d = lb.mean() - la.mean()
    return d, d - t * math.sqrt(va + vb), d + t * math.sqrt(va + vb), df


def diff_of_contrasts(x0, x1, y0, y1):
    """(mean ln y1 - mean ln y0) - (mean ln x1 - mean ln x0): the change of the
    stagger contrast between lengths, with a Welch-Satterthwaite 95 % interval."""
    groups = [np.log(g) for g in (x0, x1, y0, y1)]
    v = [g.var(ddof=1) / len(g) for g in groups]
    d = (groups[3].mean() - groups[2].mean()) - (groups[1].mean() - groups[0].mean())
    df = sum(v) ** 2 / sum(vi ** 2 / (len(g) - 1) for vi, g in zip(v, groups))
    t = stats.t.ppf(0.975, df)
    return d, d - t * math.sqrt(sum(v)), d + t * math.sqrt(sum(v)), df


def pct(x):
    """ln ratio -> signed percentage change."""
    return 100 * (math.exp(x) - 1)


# =============================================================================
# 4. Self-tests T1-T4 (synthetic files with a known answer)
# =============================================================================
def write_synthetic(folder, name, n, nz, grad, rate, dt_ps=0.001, perturb=None, total=1000):
    """A LAMMPS-format profile + energy file: linear branches of slope +/-grad
    (K/m) between the exchange bins 1 and n/2 + 1, 50 blocks of 10 ps, heat rate
    `rate` (eV/ps), with optional per-bin perturbation (K)."""
    lz = nz * 5.431
    z = (np.arange(n) + 0.5) * lz / n
    h = n // 2
    shape = np.where(np.arange(n) <= h, z - z[0], (z[h] - z[0]) - (z - z[h])) * 1e-10
    T = 290 + grad * shape + (0 if perturb is None else perturb)
    nfreq = int(round(10.0 / dt_ps))
    p, e = Path(folder) / f"temp_profile_{name}.dat", Path(folder) / f"e_transfer_{name}.dat"
    rows = ["# Chunk-averaged data", "# Timestep Number-of-chunks Total-count", "# Chunk Coord1 Ncount temp"]
    for k in range(1, 51):
        rows.append(f"{k * nfreq} {n} {total}")
        rows += [f"{i + 1} {z[i]:.6f} {total / n:.3f} {T[i]:.10f}" for i in range(n)]
    p.write_text("\n".join(rows) + "\n")
    e.write_text("# energy\n# TimeStep v_E_xfr\n" +
                 "\n".join(f"{k * nfreq} {rate * k * 10.0:.10f}" for k in range(0, 51)) + "\n")
    return p, e


def exact(rate_ev_ps, grad):
    return rate_ev_ps * A.EV_TO_J / 1e-12 / (2 * A.AREA * grad)


def selftests():
    close = lambda a, b, tol: abs(a / b - 1) < tol      # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        g, r = 1.5e9, 0.7
        k0 = exact(r, g)
        # T1: 20 bins, N_z = 48: exact, and equal to analyze_newcells.calc_kappa
        p, e = write_synthetic(d, "t1", 20, 48, g, r)
        k = kappa(read_profile(p), read_energy(e), 0.001, 10.0)[0]
        assert close(k, k0, 1e-7) and close(A.calc_kappa(p, e)[0], k, 1e-12), ("T1", k, k0)
        print(f"[ok] T1 20 bins: exact kappa {k0:.4f} and = analyze_newcells.calc_kappa")
        # T2: 40 bins, N_z = 96: exact
        p, e = write_synthetic(d, "t2", 40, 96, g, r)
        k = kappa(read_profile(p), read_energy(e), 0.001, 10.0)[0]
        assert close(k, k0, 1e-7), ("T2", k, k0)
        print(f"[ok] T2 40 bins: exact kappa {k0:.4f}; fit bins {fit_bins(40)}")
        # T3: 40 bins, perturbation only in the excluded bins 2, 20, 22, 40 -> exact;
        #     the same perturbation in bin 3 (included) -> not exact
        pert = np.zeros(40)
        pert[[1, 19, 21, 39]] = [+3.0, -3.0, +3.0, -3.0]
        p, e = write_synthetic(d, "t3a", 40, 96, g, r, perturb=pert)
        k = kappa(read_profile(p), read_energy(e), 0.001, 10.0)[0]
        pert2 = np.zeros(40)
        pert2[2] = 3.0
        p, e = write_synthetic(d, "t3b", 40, 96, g, r, perturb=pert2)
        k2 = kappa(read_profile(p), read_energy(e), 0.001, 10.0)[0]
        assert close(k, k0, 1e-7) and not close(k2, k0, 1e-3), ("T3", k, k2, k0)
        print(f"[ok] T3 window rule: perturbed excluded bins -> exact; perturbed bin 3 -> "
              f"{100 * (k2 / k0 - 1):+.1f} %")
        # T4: timestep 0.5 fs (twice the steps): exact
        p, e = write_synthetic(d, "t4", 40, 96, g, r, dt_ps=0.0005)
        k = kappa(read_profile(p), read_energy(e), 0.0005, 10.0)[0]
        assert close(k, k0, 1e-7), ("T4", k, k0)
        print("[ok] T4 timestep 0.5 fs: exact kappa (the timestep from the log is used)")


# =============================================================================
# 5. Figure S2
# =============================================================================
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#f1f0ec"
MM = 1 / 25.4


def setup_fonts(script_dir):
    """Liberation Sans, as in every Paper 3 figure (fonts/ next to this script,
    else ~/phase3_mech/fonts); DejaVu Sans otherwise (a note is printed)."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    found = None
    for d in (script_dir / "fonts", Path.home() / "phase3_mech" / "fonts"):
        files = sorted(d.glob("LiberationSans-*.ttf")) if d.is_dir() else []
        if files:
            for f in files:
                font_manager.fontManager.addfont(str(f))
            found = d
            break
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
        "xtick.major.size": 3, "ytick.major.size": 3, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300})
    if found:
        plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                             "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold"})
    return plt, (f"Liberation Sans ({found})" if found else "DejaVu Sans (Liberation Sans not found)")


def draw_figure(K, out_dir, script_dir):
    """(a) kappa_z of d = 0, 2, 4 at N_z = 48 and 96; (b) kappa_z(d) / kappa_z(0)."""
    plt, font = setup_fonts(script_dir)
    from matplotlib.lines import Line2D
    from matplotlib.text import Text
    fig, axs = plt.subplots(1, 2, figsize=(190 * MM, 72 * MM), gridspec_kw=dict(wspace=0.32))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.9, bottom=0.25)
    style = {"nz48": dict(marker="o", color=INK, mfc=INK, off=-0.18, lab="$N_z=48$, 20 slabs"),
             "nz96_s40": dict(marker="s", color=INK2, mfc=INK2, off=0.0, lab="$N_z=96$, 40 slabs"),
             "nz96_s20": dict(marker="s", color=INK2, mfc="white", off=0.18, lab="$N_z=96$, 20 slabs")}
    d = np.array([SHIFT[c] for c in CELLS])
    ax = axs[0]
    for key, s in style.items():
        for i, c in enumerate(CELLS):
            v = K[key][c]
            ax.plot(np.full(3, d[i] + s["off"]), v, "o", ms=2.2, color=MUTED, zorder=2)
        m = [np.mean(K[key][c]) for c in CELLS]
        sd = [np.std(K[key][c], ddof=1) for c in CELLS]
        ax.errorbar(d + s["off"], m, yerr=sd, marker=s["marker"], color=s["color"], mfc=s["mfc"],
                    mec=s["color"], ms=4.5, lw=1.0, elinewidth=0.8, capsize=0, zorder=3,
                    ls="-" if key != "nz96_s20" else ":")
    ax.set_ylabel(r"$\kappa_z$ (W m$^{-1}$ K$^{-1}$)")
    ax.set_ylim(0, None)
    ax.set_title("thermal conductivity", fontsize=7, pad=3)
    ax = axs[1]
    ax.axhline(1.0, color=AXIS, lw=0.8, zorder=1)
    for key, s in style.items():
        rr, lo, hi = [], [], []
        for c in CELLS:
            if c == "E_4x3_d0":
                rr.append(1.0); lo.append(1.0); hi.append(1.0)
                continue
            dd, a, b, _ = welch_log(K[key]["E_4x3_d0"], K[key][c])
            rr.append(math.exp(dd)); lo.append(math.exp(a)); hi.append(math.exp(b))
        rr, lo, hi = map(np.array, (rr, lo, hi))
        ax.errorbar(d + s["off"], rr, yerr=[rr - lo, hi - rr], marker=s["marker"], color=s["color"],
                    mfc=s["mfc"], mec=s["color"], ms=4.5, lw=1.0, elinewidth=0.8, capsize=0, zorder=3,
                    ls="-" if key != "nz96_s20" else ":")
    ax.set_ylabel(r"$\kappa_z(d)\,/\,\kappa_z(0)$")
    ax.set_ylim(0, 1.15)
    ax.set_title("stagger effect", fontsize=7, pad=3)
    for i, ax in enumerate(axs):
        ax.set_xticks(d)
        ax.set_xticklabels([f"{k}\n{100 * k / 8:g}" for k in d])
        ax.set_xlim(-0.6, 4.6)
        ax.set_xlabel("diagonal shift d (uc)\nstagger (%)", labelpad=1, linespacing=1.1)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.text(-0.2, 1.04, f"({'ab'[i]})", transform=ax.transAxes, fontsize=9, fontweight="bold",
                ha="left", va="bottom", color=INK)
    handles = [Line2D([], [], color=s["color"], marker=s["marker"], mfc=s["mfc"], mec=s["color"], ms=4.5,
                      lw=1.0, ls="-" if k != "nz96_s20" else ":") for k, s in style.items()]
    handles.append(Line2D([], [], ls="none", marker="o", ms=2.2, color=MUTED))
    labels = [s["lab"] for s in style.values()] + ["individual seeds"]
    axs[1].legend(handles, labels, loc="lower left", frameon=False, fontsize=7, handlelength=2.2)
    # print-size check: the canvas is saved at its exact size (no tight bbox)
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_text().strip()]
    w_mm = fig.get_size_inches()[0] / MM
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"figS2_cell_length.{ext}", dpi=300)
    plt.close(fig)
    ok = min(sizes) >= 7.0 and abs(w_mm - 190) < 0.5
    return font, w_mm, min(sizes), ok


# =============================================================================
# 6. Main
# =============================================================================
def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def find_run(key, cell, seed, p3, wp1):
    """(profile, energy, log) of one run; stops with a listing if not unique."""
    if key == "nz48":
        d = p3 / cell / f"seed{seed}"
        prof, en, log = (sorted(d.glob(f"temp_profile_{cell}_seed{seed}*.dat")),
                         sorted(d.glob(f"e_transfer_{cell}_seed{seed}*.dat")), [d / "lammps.log"])
    else:
        lab = cell + RUNS[key][2]
        res, logs = wp1 / "results", wp1 / "logs"
        prof = sorted(res.glob(f"temp_profile_{lab}_seed{seed}.dat"))
        en = sorted(res.glob(f"e_transfer_{lab}_seed{seed}.dat"))
        log = [logs / f"lammps_{lab}_seed{seed}.log"]
    for what, lst in (("temperature profile", prof), ("energy record", en)):
        if len(lst) != 1:
            sys.exit(f"STOP: {key} {cell} seed {seed}: {len(lst)} {what} files found "
                     f"(expected 1); looked in {prof[0].parent if prof else (p3 if key == 'nz48' else wp1 / 'results')}")
    if not log[0].is_file():
        sys.exit(f"STOP: {key} {cell} seed {seed}: LAMMPS log not found: {log[0]}")
    return prof[0], en[0], log[0]


def main():
    global A
    ap = argparse.ArgumentParser(description="Paper 3 cell-length check (Section 3.7, Fig. S2)")
    ap.add_argument("--p3-runs", help="Paper 3 thermal runs: <cell>/seed<seed>/")
    ap.add_argument("--wp1-nemd", help="WP1 nemd folder with results/ and logs/")
    ap.add_argument("--newcells", required=True, help="folder with analyze_newcells.py and the training table")
    ap.add_argument("--fig-out", default=str(Path.home() / "phase3_mech" / "figures_p3"))
    ap.add_argument("--selftest", action="store_true", help="run T1-T4 only")
    args = ap.parse_args()

    nc = Path(args.newcells).expanduser().resolve()
    sys.path.insert(0, str(nc))
    import analyze_newcells
    A = analyze_newcells

    selftests()
    if args.selftest:
        print("DONE (self-tests only)")
        return
    if not (args.p3_runs and args.wp1_nemd):
        sys.exit("--p3-runs and --wp1-nemd are required")
    p3, wp1 = Path(args.p3_runs).expanduser(), Path(args.wp1_nemd).expanduser()

    table = nc / "training_paper3_24cells.csv"
    if md5(table) != TABLE_MD5:
        sys.exit(f"S0 FAILED: {table} md5 {md5(table)} (expected {TABLE_MD5})")
    tab = {r["label"]: r for r in A.read_csv(table)}
    print(f"[ok] S0 training table pinned (md5 {TABLE_MD5[:8]})")

    # --- locate every run and read its protocol ------------------------------
    runs = []
    for key in RUNS:
        for cell in CELLS:
            for seed in SEEDS:
                prof, en, log = find_run(key, cell, seed, p3, wp1)
                runs.append(dict(key=key, cell=cell, seed=seed, prof=prof, en=en, log=log, fp=fingerprint(log)))
    print(f"[ok] found all {len(runs)} runs (3 run types x 3 cells x 3 seeds)")

    # --- P1: protocol comparison with Paper 3 ----------------------------------
    ref = runs[0]["fp"]
    items = list(ref)
    off = {k: (ref.get(k), v) for k, v in P3_PROTOCOL.items() if ref.get(k) != v}
    if off:
        sys.exit(f"P0 FAILED: the Paper 3 reference run ({runs[0]['log']}) differs from the "
                 f"protocol of the Methods: {off}")
    print("[ok] P0 the Paper 3 reference run has the protocol of the Methods (1 fs; 50 ps NVT + 20 ps NVE; "
          "500 ps production; swap every 100 steps; 10-ps profile blocks)")
    print("\n=== P1  protocol, as echoed in the LAMMPS logs (first run of each type)")
    first = {key: next(r for r in runs if r["key"] == key)["fp"] for key in RUNS}
    print(f"  {'item':34s}" + "".join(f"{k:>33s}" for k in RUNS))
    for it in items:
        print(f"  {it:34s}" + "".join(f"{first[k].get(it, '-'):>33s}" for k in RUNS))
    bad = []
    for r in runs:
        for it in set(ref) | set(r["fp"]):
            if r["fp"].get(it) != ref.get(it) and it not in ALLOWED[r["key"]]:
                bad.append(f"{r['key']} {r['cell']} seed {r['seed']}: {it}: "
                           f"'{r['fp'].get(it)}' vs Paper 3 '{ref.get(it)}'")
    exp_slabs = {"nz48": "100 z 20", "nz96_s40": "100 z 40", "nz96_s20": "100 z 20"}
    for r in runs:
        if r["fp"].get("swap: Nevery dim slabs") != exp_slabs[r["key"]]:
            bad.append(f"{r['key']} {r['cell']} seed {r['seed']}: slabs "
                       f"'{r['fp'].get('swap: Nevery dim slabs')}', expected '{exp_slabs[r['key']]}'")
    if bad:
        print("\nPROTOCOL DIFFERENCE (nothing written):")
        for b in bad[:30]:
            print("  " + b)
        sys.exit(1)
    print("[ok] P1 every run has Paper 3's protocol; only the slab count (40-slab runs) "
          "and the bin width (20-slab runs at N_z = 96) differ, as intended")

    # --- read, A1 atom counts, kappa ---------------------------------------------
    for r in runs:
        nz = RUNS[r["key"]][0]
        blocks = read_profile(r["prof"])
        nb = blocks[0][1]
        if nb != RUNS[r["key"]][1]:
            sys.exit(f"STOP: {r['prof']}: {nb} bins, expected {RUNS[r['key']][1]}")
        width = np.diff(blocks[0][3][:, 1])
        w_exp = nz * 5.431 / nb
        if np.max(np.abs(width - w_exp)) > 0.05:
            sys.exit(f"B FAILED: {r['prof']}: bin centres {width.min():.3f}-{width.max():.3f} A apart, "
                     f"expected {w_exp:.3f} A (N_z = {nz}, {nb} bins)")
        # The Total-count of a block is an average over its 100 samples, so it
        # carries rounding in the last digits (e.g. 19247.999999999996): compare
        # to within 0.01 atom; one missing or extra atom (a difference of 1) fails.
        tot = np.array([b[2] for b in blocks])
        n_exp = ATOMS[(nz, r['cell'])]
        if np.max(np.abs(tot - n_exp)) > 0.01:
            bad = tot[np.abs(tot - n_exp) > 0.01]
            sys.exit(f"A1 FAILED: {r['prof']}: {len(bad)} block(s) with atom counts "
                     f"{', '.join(f'{v:.3f}' for v in bad[:3])}, expected {n_exp}")
        r["kappa"], r["r2"], r["mis"] = kappa(blocks, read_energy(r["en"]), dt_of(r["fp"]), block_ps_of(r["fp"]))
        r["nbins"] = nb
    print("[ok] B  every profile has the expected bins: 20 x 13.03 A (N_z = 48), "
          "40 x 13.03 A (N_z = 96, 40 slabs), 20 x 26.07 A (N_z = 96, 20 slabs)")
    print("[ok] A1 every profile block holds the expected number of atoms, to 0.01 atom "
          "(N_z = 48: 19248 / 18984 / 19084; N_z = 96: 38496 / 37944 / 38140)")

    # --- S1, S2: the Paper 3 runs --------------------------------------------
    worst = 0.0
    for r in runs:
        if r["key"] == "nz48":
            ref_k = A.calc_kappa(r["prof"], r["en"])
            for got, want in zip((r["kappa"], r["r2"], r["mis"]), ref_k):
                worst = max(worst, abs(got - want) / max(abs(want), 1e-300))
    if worst > 1e-12:
        sys.exit(f"S1 FAILED: the generalised estimator differs from analyze_newcells.calc_kappa ({worst:.1e})")
    print(f"[ok] S1 N_z = 48: estimator = analyze_newcells.calc_kappa (max rel. diff {worst:.1e})")
    K = {key: {c: np.array([r["kappa"] for r in runs if r["key"] == key and r["cell"] == c]) for c in CELLS}
         for key in RUNS}
    worst = max(abs(K["nz48"][c].mean() / float(tab[c]["kappa_z_mean_W_mK"]) - 1) for c in CELLS)
    if worst > 1e-9:
        sys.exit(f"S2 FAILED: N_z = 48 means differ from Table 1 ({worst:.1e})")
    print(f"[ok] S2 N_z = 48 three-seed means = Table 1 (max rel. diff {worst:.1e})")

    # --- outputs ----------------------------------------------------------------
    with open("length_check_runs.csv", "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["run_type", "N_z", "slabs", "cell", "seed", "kappa_z", "min_R2", "mismatch_pct", "profile"])
        for r in runs:
            w.writerow([r["key"], RUNS[r["key"]][0], r["nbins"], r["cell"], r["seed"], f"{r['kappa']:.6g}",
                        f"{r['r2']:.5f}", f"{r['mis']:.3f}", str(r["prof"])])

    lines = []
    def say(s=""):
        print(s)
        lines.append(s)

    say("\n=== Q  run quality (fit bins " + ", ".join(f"{k}: {fit_bins(RUNS[k][1])}" for k in RUNS) + ")")
    for key in RUNS:
        rr = [r for r in runs if r["key"] == key]
        nfail = sum(r["r2"] < R2_MIN or r["mis"] > MISMATCH_MAX for r in rr)
        say(f"  {RUNS[key][3]:32s} lowest R2 {min(r['r2'] for r in rr):.4f}, largest mismatch "
            f"{max(r['mis'] for r in rr):5.1f} %, outside the criteria: {nfail} of {len(rr)}")

    say("\n=== K  kappa_z (W/m/K), mean +/- SD of 3 seeds")
    say(f"  {'cell':10s}" + "".join(f"{RUNS[k][3]:>34s}" for k in RUNS))
    for c in CELLS:
        say(f"  {c:10s}" + "".join(f"{K[k][c].mean():>27.3f} +/- {K[k][c].std(ddof=1):.3f}" for k in RUNS))

    say("\n=== L  length dependence: kappa_z(N_z = 96) / kappa_z(N_z = 48), 95 % Welch interval")
    for key in ("nz96_s40", "nz96_s20"):
        for c in CELLS:
            dd, lo, hi, df = welch_log(K["nz48"][c], K[key][c])
            say(f"  {RUNS[key][3]:28s} {c}: x{math.exp(dd):.3f}  ({pct(dd):+.1f} %; interval "
                f"{pct(lo):+.1f} to {pct(hi):+.1f} %, dof {df:.1f})")

    say("\n=== R  stagger effect at each length: kappa_z(d) / kappa_z(0), 95 % Welch interval")
    for key in RUNS:
        for c in CELLS[1:]:
            dd, lo, hi, df = welch_log(K[key]["E_4x3_d0"], K[key][c])
            say(f"  {RUNS[key][3]:32s} d = {SHIFT[c]}: {math.exp(dd):.3f}  ({pct(dd):+.1f} %; "
                f"interval {pct(lo):+.1f} to {pct(hi):+.1f} %)")

    say("\n=== D  does the stagger effect change with length? change of ln[kappa(d)/kappa(0)] "
        "from N_z = 48 to 96")
    for key in ("nz96_s40", "nz96_s20"):
        for c in CELLS[1:]:
            dd, lo, hi, df = diff_of_contrasts(K["nz48"]["E_4x3_d0"], K["nz48"][c], K[key]["E_4x3_d0"], K[key][c])
            say(f"  {RUNS[key][3]:28s} d = {SHIFT[c]}: {pct(dd):+.1f} %  (interval {pct(lo):+.1f} to "
                f"{pct(hi):+.1f} %, dof {df:.1f}; contains 0: {'yes' if lo <= 0 <= hi else 'NO'})")

    say("\n=== S  slab count at N_z = 96: kappa_z(20 slabs) / kappa_z(40 slabs), 95 % Welch interval")
    for c in CELLS:
        dd, lo, hi, df = welch_log(K["nz96_s40"][c], K["nz96_s20"][c])
        say(f"  {c}: x{math.exp(dd):.3f}  ({pct(dd):+.1f} %; interval {pct(lo):+.1f} to {pct(hi):+.1f} %)")

    Path("length_check_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    font, w_mm, smallest, ok = draw_figure(K, Path(args.fig_out).expanduser(), Path(__file__).resolve().parent)
    print(f"\n  figure font: {font}")
    print(f"[{'ok' if ok else 'CHECK'}] print size: figS2_cell_length is {w_mm:.0f} mm wide, smallest text "
          f"{smallest:.1f} pt")
    print(f"wrote length_check_runs.csv, length_check_summary.txt (here) and "
          f"figS2_cell_length.pdf / .png in {Path(args.fig_out).expanduser()}")
    print("DONE")


if __name__ == "__main__":
    main()
