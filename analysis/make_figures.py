#!/usr/bin/env python3
"""Draw the figures of the article from the files of data/ and design/.

    python analysis/make_figures.py                  # Figs. 1, 3, 5, 7, 8, S1, S2 and S3
    python analysis/make_figures.py --raw FOLDER     # also Fig. 2, from the LAMMPS output files in FOLDER

Fig. 4 is drawn by temperature_maps.py and Fig. 6 by stress_maps.py, from the LAMMPS output.
The files go to output/figures (PDF, PNG 300 dpi, TIFF).

Before drawing, the script checks the data: atom counts of the footprints (A), means of the runs (B), raw files
of Fig. 2 (C), non-dominated front (D), errors of the Gaussian process (E) and design cells (F). After drawing, it
checks the printed width and the text size of every figure (G).
"""
import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt            # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.patches import Rectangle   # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
import matplotlib.patheffects as pe        # noqa: E402
from matplotlib.lines import Line2D        # noqa: E402
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (12345, 45678, 78901)
DESIGN_LABELS = ("DES3_5x4_s3", "DES4_3x2_s3")
# The eight x<->y transpose pairs (Table 1): label, wide cell, tall cell
PAIRS = [("P1", "F_3x2_d1", "F_2x3_d1"), ("P2", "F_6x2_d2", "F_2x6_d2"),
         ("P3", "E_4x3_d3", "F_3x4_d3"), ("P4", "INV1_AR2.5_s37", "G_2x5_d3"),
         ("P5", "DES1_5x3_s3", "G_3x5_d3"), ("P6", "DES2_5x4_s2", "G_4x5_d2"),
         ("P7", "ORI25_W_s1", "ORI25_T_s1"), ("P8", "ORI35_W_s2", "ORI35_T_s2")]
E_SERIES = [f"E_4x3_d{d}" for d in range(5)]
BOUNDS = ("pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi")
# Numbers quoted in the article, checked before drawing
FRONT_24 = {"H_5x5_d3", "G_4x5_d2", "DES2_5x4_s2", "DES1_5x3_s3", "ORI35_W_s2", "E_4x3_d3",
            "F_6x2_d2", "ORI25_W_s1", "H_2.5x2.5_d4", "F_3x2_d1", "H_2x2_d1", "bulk_si"}
HOLDOUT_MAE = {"kappa": 0.100, "E": 2.500}          # family hold-out, 3 decimals
HOLDOUT_COVER = {"kappa": (13, 20), "E": (17, 21)}  # within 1 sigma, 2 sigma (of 23)


def orientation(b):
    """'tall', 'wide' or 'square' from a footprint (w_x vs w_y)."""
    wx, wy = b[1] - b[0], b[3] - b[2]
    return "square" if abs(wx - wy) < 1e-9 else ("wide" if wx > wy else "tall")


def fmt_uc(v):
    """2.5 -> '2.5', 4.0 -> '4' (footprint sizes in unit cells)."""
    return f"{v:g}"



# =============================================================================
# 1. Visual style - one set of constants for every figure
# =============================================================================
# Ink and chrome (light print surface)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#f1f0ec"
# Data colours - validated set (light mode, white surface, all pairs):
# worst CVD dE 9.2, worst normal-vision dE 24.0. Each colour has ONE meaning
# in the whole paper:
TALL = "#2a78d6"     # blue   - tall pore (elongated along y, across the load)
WIDE = "#eb6834"     # orange - wide pore (elongated along x, along the load)
DESIGN = "#1baf7a"   # aqua   - GP-designed cells (always with square markers)
CONTEXT = MUTED      # grey   - all other measured cells (context)
# Schematics: silicon, pore A (solid grey), pore B (hatched outline) and the
# A-B overlap (darker grey under the hatch): columns that are void in BOTH
# layer types, i.e. an open channel along the whole length in z
SI_FILL, PORE_A, PORE_B_EDGE, OVERLAP = "#ecebe6", "#9b9a93", INK2, "#6f6e69"
# Mueller-Plathe exchange layers (whole cross-section slices): blue = cold,
# red = hot. Drawn the same way in Figs 1, 2 and 4:
#   - a solid bar on top of the layer and its name, "cold layer" / "hot layer";
#   - in a profile (temperature against z): a light band over the full height;
#   - in a geometry view or map: the solid part of the slice is outlined, the
#     outline stops at the pore (no atoms there), so no line crosses a pore.
COLD_TINT, HOT_TINT = "#5b9bd5", "#e0655a"          # bars
COLD_BAND, HOT_BAND = "#c6dcf0", "#f4c9c5"          # the same two colours at 35 % (bands)

MM = 1 / 25.4                       # millimetres -> inches
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM   # Elsevier 1, 1.5 and 2 columns

# Liberation Sans is metric-compatible with Arial (Elsevier recommends Arial or
# Helvetica) and free (SIL Open Font License). Put its .ttf files in analysis/fonts/
# to obtain exactly the text of the article; otherwise a system font is used.
FONT_DIR = Path(__file__).resolve().parent / "fonts"


def _register_fonts():
    try:
        from matplotlib import font_manager
        files = sorted(FONT_DIR.glob("LiberationSans-*.ttf"))
        for f in files:
            font_manager.fontManager.addfont(str(f))
        return len(files) >= 4
    except Exception:                      # keep the system font
        return False


BUNDLED_FONT = _register_fonts()

# Printed sizes (Elsevier): normal text >= 7 pt, sub/superscripts >= 6 pt. Every
# figure is saved at its exact print width (PRINT_WIDTH), so these are final sizes.
MIN_PT = 7.0
_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
    "axes.axisbelow": True,
    "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.3,
    "lines.linewidth": 1.5, "lines.markersize": 5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300,
}
if BUNDLED_FONT:                           # maths (κ_z, E_x, m^-1) in the same font
    _RC.update({"mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
                "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans",
                "mathtext.tt": "Liberation Sans"})
# Apply only the settings that the installed matplotlib knows.
plt.rcParams.update({k: v for k, v in _RC.items() if k in plt.rcParams})

# Print width of every figure (Elsevier: 90 / 140 / 190 mm). The canvas of each
# figure is scaled (SCALE, found by two measuring passes in main) so that the
# saved file has exactly this width: the font sizes in this script are then the
# printed sizes.
PRINT_WIDTH = {"fig1_geometry": W2, "fig2_raw_evidence": W2, "fig3_stagger": W2,
               "fig5_orientation": W2, "fig7_gp_parity": W15, "fig8_pareto": W15,
               "figS1_window_sensitivity": W2, "figS2_cell_length": W2, "figS3_gp_calibration": W2}
SCALE = {}
MEASURE = None            # dict while measuring, None when writing files
PRINT_REPORT = []


def canvas(name, w, h):
    """Figure size for 'name': design size times the print-width scale."""
    s = SCALE.get(name, 1.0)
    return (w * s, h * s)

KAPPA_LABEL = r"$\kappa_z$ (W m$^{-1}$ K$^{-1}$)"
E_LABEL = r"$E_x$ (GPa)"



def panel(ax, letter, x=-0.16, y=1.02):
    """Bold panel letter, top-left, outside the plot area."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom", color=INK)


def heading(ax, letter, text, x=0.0, y=1.03):
    """Bold panel letter followed by a left-aligned plain heading - avoids the
    letter/title collisions of a centred title on narrow panels."""
    t = ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9,
                fontweight="bold", ha="left", va="bottom", color=INK)
    ax.annotate(text, xy=(1, 0), xycoords=t, xytext=(4, 0), textcoords="offset points",
                fontsize=7, ha="left", va="bottom", color=INK, linespacing=1.15)


def signed(v, nd=1):
    """'+26.5' / '−2.6' with a true minus sign (U+2212) for print."""
    s = f"{v:+.{nd}f}"
    return s.replace("-", "−")


PAD_IN = 0.03                                # white margin of the saved files (inches)


def saved_width(fig):
    """Width (inches) of the file savefig(bbox_inches='tight') will write."""
    fig.canvas.draw()
    return fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * PAD_IN


def save(fig, out, name):
    """While measuring: record the width. Otherwise: audit the printed sizes and
    write PDF (vector; dots rasterised at 600 dpi), PNG (300 dpi, previews) and
    TIFF (1000 dpi, LZW; Elsevier's bitmap line-art resolution)."""
    w = saved_width(fig)
    if MEASURE is not None:
        MEASURE[name] = w
        plt.close(fig)
        return
    from matplotlib.text import Text
    sizes = [tx.get_fontsize() for tx in fig.findobj(Text)
             if tx.get_visible() and tx.get_text().strip()]
    PRINT_REPORT.append((name, w / MM, PRINT_WIDTH[name] / MM, min(sizes)))
    fig.savefig(out / f"{name}.pdf", dpi=600, bbox_inches="tight", facecolor="white",
                pad_inches=PAD_IN)
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white",
                pad_inches=PAD_IN)
    try:
        fig.savefig(out / f"{name}.tif", dpi=1000, bbox_inches="tight", facecolor="white",
                    pad_inches=PAD_IN, pil_kwargs={"compression": "tiff_lzw"})
        tif = " / .tif"
    except Exception:                       # TIFF needs Pillow
        tif = ""
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png{tif}  ({w / MM:.0f} mm wide)")


# =============================================================================
# 2. Data helpers
# =============================================================================
def rows(path):
    """CSV -> list of dicts (all values as strings)."""
    with Path(path).open(newline="", encoding="utf8") as fh:
        return list(csv.DictReader(fh))


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


# Atom positions of the pristine 8 x 8 x 48 diamond-cubic cell (lattice units)
BASIS = np.array([(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                  (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)])


def remaining_atoms(b, nz=48):
    """Atoms left after carving pores A and B (LAMMPS 'block' is inclusive).
    b = (Axlo, Axhi, Aylo, Ayhi, Bxlo, Bxhi, Bylo, Byhi); A slices occupy
    z in [8k, 8k+4], B slices z in [8k+4, 8k+8]."""
    ix, iy, iz = np.meshgrid(np.arange(8), np.arange(8), np.arange(nz), indexing="ij")
    cells = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)
    x, y, z = (cells[:, None, :] + BASIS[None]).reshape(-1, 3).T
    inA = (x >= b[0]) & (x <= b[1]) & (y >= b[2]) & (y <= b[3])
    inB = (x >= b[4]) & (x <= b[5]) & (y >= b[6]) & (y <= b[7])
    zA = np.zeros(len(z), bool)
    zB = np.zeros(len(z), bool)
    for k in range(0, nz, 8):
        zA |= (z >= k) & (z <= k + 4)
        zB |= (z >= k + 4) & (z <= k + 8)
    return int(len(z) - ((inA & zA) | (inB & zB)).sum())


# =============================================================================
# 3. Thermal and mechanical estimators (as in reduce_run.py)
# =============================================================================
EV_TO_J = 1.602176634e-19
AREA = (8 * 5.431e-10) ** 2          # m^2, transverse cross-section


def profile_average(path):
    """Mean 20-bin profile over the last 40 of 50 blocks (steps >= 110 000).
    Returns an array with columns: chunk id, z (Angstrom), count, T (K)."""
    lines = Path(path).read_text().splitlines()
    blocks, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        step, n = int(s.split()[0]), int(s.split()[1])
        assert n == 20, (path, n)
        a = np.array([[float(v) for v in lines[j].split()] for j in range(i + 1, i + 21)])
        if step >= 110000:
            blocks.append(a)
        i += 21
    assert len(blocks) == 40, (path, len(blocks))
    return np.mean(blocks, axis=0)


def reduce_thermal(profile_file, energy_file):
    """Window-C conductivity and the two branch fits (for plotting).
    Branches: 1-based bins 3-9 and 13-19; heat rate from the cumulative
    exchanged energy over 100-500 ps; kappa = |dE/dt| / (2 A <|dT/dz|>)."""
    a = profile_average(profile_file)
    fits = []
    for sl in (np.arange(2, 9), np.arange(12, 19)):
        z = a[sl, 1] * 1e-10
        m, c = np.polyfit(z, a[sl, 3], 1)
        fits.append((sl, m, c))
    assert fits[0][1] * fits[1][1] < 0, "branch gradients must have opposite signs"
    en = np.loadtxt(energy_file, comments="#")
    en = en[en[:, 0] >= 100000]
    assert len(en) == 41, (energy_file, len(en))
    rate = np.polyfit(en[:, 0] * 1e-15, en[:, 1] * EV_TO_J, 1)[0]
    kappa = abs(rate) / (2 * AREA * np.mean([abs(f[1]) for f in fits]))
    return dict(z=a[:, 1], T=a[:, 3], fits=fits, kappa=float(kappa))


def read_stress_strain(path):
    """LAMMPS tensile output: columns step temp exx eyy ezz sxx syy szz evol."""
    a = np.loadtxt(path, comments="#")
    return a[:, 2], a[:, 5]          # engineering strain (-), axial stress (GPa)


def modulus_fit(strain, stress):
    """Linear fit over 0.05 % <= strain <= 0.5 %."""
    ok = (strain >= 0.0005) & (strain <= 0.005)
    return np.polyfit(strain[ok], stress[ok], 1)      # slope (GPa), intercept


def pareto_labels(points):
    """Mean-value non-dominated labels for (min kappa, max E)."""
    keep = []
    for l, k, e in points:
        dominated = any(k2 <= k and e2 >= e and (k2 < k or e2 > e)
                        for l2, k2, e2 in points if l2 != l)
        if not dominated:
            keep.append(l)
    return keep



# =============================================================================
# 4. Load the data
# =============================================================================
def load(args):
    D = {}
    D["tab"] = {r["label"]: r for r in rows(ROOT / "data/cells.csv")}
    D["geo"] = {l: tuple(float(r[k]) for k in BOUNDS) for l, r in D["tab"].items()}
    names = {"cell": "label", "kappa_z_W_mK": "kappa", "E_x_GPa": "E_prod", "E_x_wide_GPa": "E_wide"}
    D["runs"] = [{names.get(k, k): v for k, v in r.items()} for r in rows(ROOT / "data/runs.csv")]
    D["length"] = rows(ROOT / "data/cell_length.csv")
    D["val"] = rows(ROOT / "design/model_validation.csv")
    dd = ROOT / "design"
    D["frozen"] = {r["label"]: r for r in rows(dd / "frozen_predictions_preMD.csv")}
    D["desres"] = rows(dd / "design_results.csv")
    for r in rows(dd / "geometry_manifest.csv"):
        D["geo"][r["label"]] = tuple(float(r[k]) for k in BOUNDS)
        D.setdefault("des_atoms", {})[r["label"]] = int(r["expected_remaining_atoms"])
    D["raw"] = Path(args.raw).expanduser().resolve() if args.raw else None
    return D


def K(D, l):
    return float(D["tab"][l]["kappa_z_mean_W_mK"])


def E(D, l):
    return float(D["tab"][l]["E_x_mean_GPa"])


def Ksd(D, l):
    return float(D["tab"][l]["kappa_z_sample_sd_W_mK"])


def Esd(D, l):
    return float(D["tab"][l]["E_x_sample_sd_GPa"])


def phi_of(D, l):
    return float(D["tab"][l]["phi_actual"])


def seeds_of(D, l, key):
    """Per-seed values of one cell from data/runs.csv (key: kappa, E_prod, E_wide)."""
    v = [float(r[key]) for r in D["runs"] if r["label"] == l and r.get(key)]
    assert len(v) == 3, (l, key, v)
    return v


def run_row(D, l, seed, kind):
    """The row of data/runs.csv of one thermal (kind 'kappa') or tensile (kind 'E') run."""
    for r in D["runs"]:
        if r["label"] != l:
            continue
        if int(r["seed"]) == seed and r.get("kappa" if kind == "kappa" else "E_prod"):
            return r
    raise KeyError((l, seed, kind))


def raw_file(D, kind, l, seed):
    """LAMMPS output file of one run: kind 'temp_profile', 'e_transfer' or 'stress_strain'."""
    found = sorted(D["raw"].rglob(f"{kind}_{l}*seed{seed}.dat"))
    if len(found) != 1:
        sys.exit(f"STOP: {len(found)} files {kind}_{l}*seed{seed}.dat in {D['raw']}, exactly one is needed")
    return found[0]


def design_md(D, l):
    """MD mean and sample SD of a design cell from design_results.csv."""
    out = {}
    for r in D["desres"]:
        if r["label"] == l and r["quantity"] in ("kappa_z", "E_x"):
            out[r["quantity"]] = (float(r["MD_mean"]), float(r["MD_sample_sd"]), float(r["z"]))
    return out


# =============================================================================
# 5. Self-tests - the figures must show the numbers of the paper
# =============================================================================
def self_tests(D):
    # A. atom counts of every drawn footprint
    for l, b in D["geo"].items():
        if l == "bulk_si":                     # no pores (degenerate bounds): nothing to carve
            continue
        n = remaining_atoms(b)
        ref = int(D["tab"][l]["atoms"]) if l in D["tab"] else D["des_atoms"][l]
        assert n == ref, f"SELF-TEST A FAILED: {l} {n} vs {ref}"
    print(f"[ok] SELF-TEST A: {len(D['geo']) - 1} footprints reproduce their atom counts")

    # B. per-seed values reproduce the table means
    for l in D["tab"]:
        for key, col in (("kappa", "kappa_z_mean_W_mK"), ("E_prod", "E_x_mean_GPa")):
            m = statistics.mean(seeds_of(D, l, key))
            assert abs(m / float(D["tab"][l][col]) - 1) < 1e-3, f"SELF-TEST B FAILED: {l} {key}"
    print("[ok] SELF-TEST B: per-seed values reproduce all 24 table means")

    # C. raw files of Fig 2 reproduce their per-seed values exactly
    if D["raw"]:
        for l in ("bulk_si", "E_4x3_d0", "E_4x3_d4"):
            r = run_row(D, l, 12345, "kappa")
            out = reduce_thermal(raw_file(D, "temp_profile", l, 12345), raw_file(D, "e_transfer", l, 12345))
            assert abs(out["kappa"] / float(r["kappa"]) - 1) < 1e-9, f"SELF-TEST C FAILED: {l}"
        for l in ("F_2x6_d2", "F_6x2_d2"):
            for s in SEEDS:
                r = run_row(D, l, s, "E")
                sl, _ = modulus_fit(*read_stress_strain(raw_file(D, "stress_strain", l, s)))
                assert abs(sl / float(r["E_prod"]) - 1) < 1e-9, f"SELF-TEST C FAILED: {l} {s}"
        print("[ok] SELF-TEST C: the raw files of Fig 2 reproduce their kappa_z and E_x")
    else:
        print("[--] SELF-TEST C and Fig. 2 need the LAMMPS output (--raw FOLDER)")

    # D. mean-value front of the 24 measured cells
    pts = [(l, K(D, l), E(D, l)) for l in D["tab"]]
    front = set(pareto_labels(pts))
    assert front == FRONT_24, f"SELF-TEST D FAILED: {sorted(front ^ FRONT_24)}"
    print(f"[ok] SELF-TEST D: {len(front)}-member front of the 24 measured cells reproduced")

    # E. GP family hold-out: MAE and coverage quoted in the paper
    for tgt in ("kappa", "E"):
        r = [x for x in D["val"] if x["target"] == tgt and x["mode"] == "family_holdout"]
        res = [float(x["measured"]) - float(x["predicted"]) for x in r]
        sd = [float(x["predictive_sd"]) for x in r]
        mae = statistics.mean(abs(v) for v in res)
        c1 = sum(abs(v) <= s for v, s in zip(res, sd))
        c2 = sum(abs(v) <= 2 * s for v, s in zip(res, sd))
        assert len(r) == 23 and round(mae, 3) == HOLDOUT_MAE[tgt] and (c1, c2) == HOLDOUT_COVER[tgt], \
            f"SELF-TEST E FAILED: {tgt} MAE {mae:.4f}, coverage {c1}/{c2}"
    print("[ok] SELF-TEST E: family hold-out MAE 0.100 W/m/K and 2.500 GPa, coverage 13/20 and 17/21")

    # F. design record
    for l in DESIGN_LABELS:
        f, md = D["frozen"][l], design_md(D, l)
        for q, gk, sk in (("kappa_z", "GP_pred_kappa_z_W_mK", "GP_model_sd_kappa_z_W_mK"),
                          ("E_x", "GP_pred_E_x_GPa", "GP_model_sd_E_x_GPa")):
            m, s, z = md[q]
            key = "kappa" if q == "kappa_z" else "E_prod"
            assert abs(m / statistics.mean(seeds_of(D, l, key)) - 1) < 1e-9, f"SELF-TEST F FAILED: {l} {q}"
            zz = (m - float(f[gk])) / math.sqrt(float(f[sk]) ** 2 + s ** 2 / 3)
            assert abs(zz - z) < 1e-9, f"SELF-TEST F FAILED: z of {l} {q}"
    print("[ok] SELF-TEST F: design MD means = per-seed runs; z recomputed from the frozen predictions")


# =============================================================================
# 6. Shared drawing pieces
# =============================================================================
def draw_footprint(ax, b, title=None, show_y=True, small=False):
    """Plan view of the 8 x 8 transverse cell: pore A solid grey, pore B
    hatched outline, unit-cell grid as hairlines."""
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), 8, 8, facecolor=SI_FILL, edgecolor="none", zorder=0))
    for v in range(1, 8):
        ax.axhline(v, color="white", lw=0.6, zorder=1)
        ax.axvline(v, color="white", lw=0.6, zorder=1)
    ax.add_patch(Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2],
                           facecolor=PORE_A, edgecolor="none", alpha=0.85, zorder=2))
    # overlap of the two footprints = void in every layer (open channel along z)
    ox0, ox1 = max(b[0], b[4]), min(b[1], b[5])
    oy0, oy1 = max(b[2], b[6]), min(b[3], b[7])
    if ox1 > ox0 and oy1 > oy0:
        ax.add_patch(Rectangle((ox0, oy0), ox1 - ox0, oy1 - oy0, facecolor=OVERLAP,
                               edgecolor="none", zorder=2.5))
    ax.add_patch(Rectangle((b[4], b[6]), b[5] - b[4], b[7] - b[6], facecolor="none",
                           edgecolor=PORE_B_EDGE, hatch="////", lw=0.9, zorder=3))
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(AXIS)
        sp.set_linewidth(0.6)
    ax.set_xticks([0, 4, 8])
    ax.set_yticks([0, 4, 8])
    ax.tick_params(length=2, labelsize=6 if small else 7)
    if small:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.tick_params(length=0)
    else:
        ax.set_xlabel("x (uc)", labelpad=1)
        if show_y:
            ax.set_ylabel("y (uc)", labelpad=1)
        else:
            ax.set_yticklabels([])
    if title:
        ax.set_title(title, fontsize=7, color=INK, pad=3, linespacing=1.15)


def count_covered(fig, ax, artist, pts, avoid=(), inside=False, clearance_pt=None):
    """Number of data points (with their error bars) lying under `artist`
    (a legend or a text box), plus the number of other boxes in `avoid` that
    it overlaps. pts = list of (x, y, xerr, yerr) in data coordinates.
    The box is measured after drawing, so the count is right for whatever
    font and matplotlib version the machine has."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pad = 2 if clearance_pt is None else clearance_pt * fig.dpi / 72.0
    box = artist.get_window_extent(renderer).padded(pad)
    hits = 0
    for x, y, xe, ye in pts:
        corners = ax.transData.transform([(x - xe, y - ye), (x + xe, y + ye)])
        (x0, y0), (x1, y1) = corners.min(axis=0), corners.max(axis=0)
        if x1 >= box.x0 and x0 <= box.x1 and y1 >= box.y0 and y0 <= box.y1:
            hits += 1
    for other in avoid:
        if box.overlaps(other.get_window_extent(renderer)):
            hits += 1
    if inside:                       # a direct label must not cross the axes frame
        frame = ax.get_window_extent(renderer)
        if box.x0 < frame.x0 or box.x1 > frame.x1 or box.y0 < frame.y0 or box.y1 > frame.y1:
            hits += 1
    return hits


def place_clear(fig, ax, pts, name, makers, avoid=(), inside=False, quiet=False,
                clearance_pt=None):
    """Layout self-check with automatic fall-back.
    makers = list of zero-argument functions; each draws the legend (or text
    box) in one candidate form and returns it. The first is the designed
    layout; the others are smaller-type or shifted versions, used only when a
    machine's font or matplotlib version makes the text wider than expected.
    The first candidate that covers no data point (and no box in `avoid`) is
    kept. If none is clear, the one covering the fewest is kept and a
    LAYOUT WARNING is printed."""
    best = None
    for i, make in enumerate(makers):
        art = make()
        hits = count_covered(fig, ax, art, pts, avoid, inside, clearance_pt)
        if hits == 0:
            note = "" if i == 0 else f" (fall-back layout {i})"
            if not quiet or i > 0:
                what = f"all {len(pts)} data points" if pts else "the labels and titles around it"
                print(f"  [layout ok] {name}: clear of {what}{note}")
            return art
        if best is None or hits < best[0]:
            best = (hits, i)
        art.remove()
    art = makers[best[1]]()
    print(f"  LAYOUT WARNING: {name} covers {best[0]} data point(s) in every layout tried")
    return art


def legend_box(ax, handles, labels, **kw):
    """In-plot legend: small type on a white, borderless box so gridlines do
    not run through the text."""
    leg = ax.legend(handles, labels, fontsize=kw.pop("fontsize", 7), frameon=True,
                    facecolor="white", edgecolor="none", framealpha=0.95,
                    borderpad=kw.pop("borderpad", 0.35), labelspacing=0.3,
                    handletextpad=kw.pop("handletextpad", 0.4),
                    handlelength=kw.pop("handlelength", 1.2), **kw)
    return leg


def coincident_halves(tall, wide, span, tol=0.012):
    """Tall and wide markers that would hide each other.
    tall, wide : lists of (label, x, y); span : length of the (common) axis range.
    Two points closer than tol * span in x AND in y are drawn as the two halves
    of ONE diamond, each half at its own exact position: left half = tall
    (blue), right half = wide (orange). Returns {label: "left" | "right"}."""
    half = {}
    for lt, xt, yt in tall:
        for lw, xw, yw in wide:
            if abs(xt - xw) < tol * span and abs(yt - yw) < tol * span:
                half[lt], half[lw] = "left", "right"
    return half


def diamond(ax, x, y, col, ms, mew, half=None, zorder=3):
    """One diamond marker; half = "left" / "right" fills only that half
    (the other half stays empty for the partner drawn at the same place)."""
    if half is None:
        ax.plot([x], [y], "D", ms=ms, color=col, mec="white", mew=mew, zorder=zorder)
    else:
        ax.plot([x], [y], marker="D", ls="none", ms=ms, fillstyle=half, markerfacecolor=col,
                markerfacecoloralt="none", markeredgecolor="white", markeredgewidth=mew,
                zorder=zorder)


def label_ab(ax, b, fontsize=7.0):
    """Direct 'A' / 'B' labels inside the part of each footprint that the other
    pore does not cover (centre of that part, snapped to a unit-cell centre)."""
    def inside(px, py, r):
        return r[0] <= px <= r[1] and r[2] <= py <= r[3]
    A, B = b[0:4], b[4:8]
    for name, own, other, style in (
            ("A", A, B, dict(color="white", fontweight="bold")),
            ("B", B, A, dict(color=INK, fontweight="bold",
                             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none")))):
        cand = [(i + 0.5, j + 0.5) for i in range(8) for j in range(8)
                if inside(i + 0.5, j + 0.5, own) and not inside(i + 0.5, j + 0.5, other)]
        if not cand:
            continue
        cx, cy = np.mean(cand, axis=0)
        px, py = min(cand, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2)
        ax.text(px, py, name, ha="center", va="center", fontsize=fontsize, zorder=6, **style)


def footprint_legend():
    """Handles and labels explaining the footprint schematics (Figs 1 and 4)."""
    handles = [Rectangle((0, 0), 1, 1, facecolor=PORE_A, edgecolor="none"),
               Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=PORE_B_EDGE, hatch="////"),
               Rectangle((0, 0), 1, 1, facecolor=OVERLAP, edgecolor=PORE_B_EDGE, hatch="////"),
               Rectangle((0, 0), 1, 1, facecolor=SI_FILL, edgecolor="none")]
    labels = ["pore A (layers 0–4, 8–12, …)", "pore B (layers 4–8, 12–16, …)",
              "A ∩ B: void in every layer (open along z)", "silicon"]
    return handles, labels



def coverage(rows, k):
    """Number of rows whose MD value lies within k GP standard deviations."""
    return sum(abs(obs - mu) <= k * s for _, obs, _, mu, s in rows)


def style_errorbar_kwargs():
    return dict(fmt="none", ecolor=AXIS, elinewidth=0.7, capsize=0, zorder=1)




# =============================================================================
# 7. Figures
# =============================================================================
def colour_of(D, l):
    """Data colour of a cell: blue tall, orange wide, grey square / pristine."""
    o = orientation(D["geo"][l])
    return TALL if o == "tall" else (WIDE if o == "wide" else CONTEXT)


def fig1_geometry(D, out):
    """Cell geometry, heat-flow and loading directions, footprint catalogue."""
    fig = plt.figure(figsize=canvas("fig1_geometry", W2, 3.45))
    gs = GridSpec(2, 5, figure=fig, height_ratios=[0.9, 1.25], hspace=0.80, wspace=0.28)

    # (a) side projection of E_4x3_d4 (pores A and B do not overlap in x): z horizontal, x vertical
    ax = fig.add_subplot(gs[0, :])
    b = D["geo"]["E_4x3_d4"]
    ax.add_patch(Rectangle((0, 0), 48, 8, facecolor=SI_FILL, edgecolor="none", zorder=0))
    for k in range(0, 48, 8):
        ax.add_patch(Rectangle((k, b[0]), 4, b[1] - b[0], facecolor=PORE_A,
                               edgecolor="none", alpha=0.85, zorder=2))
        ax.add_patch(Rectangle((k + 4, b[4]), 4, b[5] - b[4], facecolor="none",
                               edgecolor=PORE_B_EDGE, hatch="////", lw=0.8, zorder=3))
    ax.text(10, (b[0] + b[1]) / 2, "pore A", ha="center", va="center", fontsize=7,
            color="white", fontweight="bold", zorder=6)
    ax.text(14, (b[4] + b[5]) / 2, "pore B", ha="center", va="center", fontsize=7,
            color=INK, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    # Mueller-Plathe exchange layers: whole slices (2.4 uc), cold = slab 1, hot = slab 11
    for z0, name, col, band in ((0, "cold", COLD_TINT, COLD_BAND), (24, "hot", HOT_TINT, HOT_BAND)):
        for lo, hi in ((0.0, b[0]), (b[1], 8.0)):            # x-ranges not taken by pore A
            if hi - lo > 1e-9:
                ax.add_patch(Rectangle((z0, lo), 2.4, hi - lo, facecolor=band, edgecolor="none",
                                       zorder=4))
                ax.add_patch(Rectangle((z0, lo), 2.4, hi - lo, fill=False, edgecolor=INK, lw=0.9,
                                       zorder=6, clip_on=False,
                                       path_effects=[pe.withStroke(linewidth=2.3,
                                                                   foreground="white")]))
        ax.plot([z0, z0 + 2.4], [8.55, 8.55], color=col, lw=3.2, solid_capstyle="butt",
                clip_on=False, zorder=5)
        ax.text(z0 + 2.9, 8.55, f"{name} layer (whole slice)", ha="left", va="center",
                fontsize=7, color=INK2)
    arrow = dict(arrowstyle="-|>", color=INK, lw=0.9, mutation_scale=8)
    for x0, x1, txt in ((22.5, 4.0, "heat flux"), (27.5, 46.0, "heat flux")):
        ax.annotate("", xy=(x1, 9.9), xytext=(x0, 9.9), arrowprops=arrow, annotation_clip=False)
        ax.text((x0 + x1) / 2, 10.25, txt, ha="center", va="bottom", fontsize=7, color=INK2)
    ax.annotate("", xy=(50.5, 9.9), xytext=(50.5, 4), arrowprops=arrow, annotation_clip=False)
    ax.annotate("", xy=(50.5, -1.4), xytext=(50.5, 4), arrowprops=arrow, annotation_clip=False)
    ax.text(51.6, 4, "tension\nalong x", ha="left", va="center", fontsize=7)
    ax.set_xlim(0, 48)
    ax.set_ylim(0, 8)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks(range(0, 49, 8))
    ax.set_yticks([0, 4, 8])
    ax.set_xlabel("z (unit cells; 1 uc = 0.543 nm; cell length 26.1 nm)", labelpad=2)
    ax.set_ylabel("x (uc)", labelpad=1)
    heading(ax, "a", "cell (c) projected along y: pore-A and pore-B layers alternate every 4 uc",
            x=-0.045, y=1.62)

    # (b)-(f) footprint catalogue
    cat = [("E_4x3_d0", "aligned 4×3, d = 0"), ("E_4x3_d4", "staggered 4×3, d = 4"),
           ("F_2x6_d2", "tall 2×6, d = 2"), ("F_6x2_d2", "wide 6×2, d = 2"),
           ("H_5x5_d3", "square 5×5, d = 3")]
    for i, (lab, name) in enumerate(cat):
        axf = fig.add_subplot(gs[1, i])
        draw_footprint(axf, D["geo"][lab], f"{name}\nφ = {phi_of(D, lab):.2f} %", show_y=(i == 0))
        g = D["geo"][lab]
        if g[0:4] == g[4:8]:
            axf.text((g[0] + g[1]) / 2, (g[2] + g[3]) / 2, "A = B", ha="center", va="center",
                     fontsize=7, color="white", fontweight="bold", zorder=5)
        else:
            label_ab(axf, g)
        panel(axf, "bcdef"[i], x=0.0, y=1.30)
    save(fig, out, "fig1_geometry")


def fig2_raw_evidence(D, out):
    """(a-c) 20-bin temperature profiles and window-C fits (seed 12345) for the
    pristine cell and the two ends of the stagger series; (d) small-strain
    stress-strain response of the tall/wide pair P2 (three seeds each)."""
    fig = plt.figure(figsize=canvas("fig2_raw_evidence", W2, 2.65))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[1, 1, 1, 1.25], wspace=0.42)
    cases = [("bulk_si", "pristine Si", "no pores"),
             ("E_4x3_d0", "E_4x3_d0", "4×3 pores, d = 0"),
             ("E_4x3_d4", "E_4x3_d4", "4×3 pores, d = 4")]
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    HEAD_Y = 1.10
    fitted = np.r_[np.arange(2, 9), np.arange(12, 19)]        # 0-based bins in window C
    panels = []
    for i, ((lab, name, shape), ax) in enumerate(zip(cases, axes)):
        r = reduce_thermal(raw_file(D, "temp_profile", lab, 12345), raw_file(D, "e_transfer", lab, 12345))
        z_nm = r["z"] / 10
        L = 48 * 0.5431
        for z0, bar, band, word in ((0, COLD_TINT, COLD_BAND, "cold layer"),
                                    (L / 2, HOT_TINT, HOT_BAND, "hot layer")):
            ax.axvspan(z0, z0 + L / 20, color=band, zorder=0, lw=0)
            ax.plot([z0, z0 + L / 20], [1.0, 1.0], color=bar, lw=3.2, solid_capstyle="butt",
                    transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)
            ax.text(z0, 1.025, word, transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                    fontsize=7, color=INK2)
        excl = np.setdiff1d(np.arange(20), fitted)
        ax.plot(z_nm[fitted], r["T"][fitted], "o", ms=3.2, color=INK2, zorder=3,
                mec="white", mew=0.4)
        ax.plot(z_nm[excl], r["T"][excl], "o", ms=3.2, mfc="white", mec=INK2, mew=0.8, zorder=3)
        for sl, m, c in r["fits"]:
            zz = np.array([r["z"][sl[0]], r["z"][sl[-1]]]) * 1e-10
            ax.plot(zz * 1e9, m * zz + c, "-", color=INK, lw=1.2, zorder=2)
        ax.set_xlim(0, L)
        ax.set_xlabel("z (nm)", labelpad=1)
        if i == 0:
            ax.set_ylabel("temperature (K)", labelpad=2)
        heading(ax, "abc"[i], name, y=HEAD_Y)
        lo, hi = ax.get_ylim()
        phi_txt = "φ = 0" if lab == "bulk_si" else f"φ = {phi_of(D, lab):.2f} %"
        panels.append(dict(ax=ax, lo=lo, hi=hi, labels=[],
                           pts=[(z, tt, 0.3, 0.3) for z, tt in zip(z_nm, r["T"])],
                           box=f"{shape}\n{phi_txt}\nκ$_z$ = {r['kappa']:.2f} W m$^{{-1}}$ K$^{{-1}}$"))
        print(f"  Fig 2 {lab} seed 12345: kappa_z = {r['kappa']:.4f}")

    trials = [(7.0, extra) for extra in (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)]
    TOP_ROOM = 0.24
    chosen = None
    for n, (fs, extra) in enumerate(trials):
        texts, clear = [], True
        for pnl in panels:
            R = pnl["hi"] - pnl["lo"]
            pnl["ax"].set_ylim(pnl["lo"] - extra * R, pnl["hi"] + TOP_ROOM * R)
            tx = pnl["ax"].text(0.5, 0.03, pnl["box"], transform=pnl["ax"].transAxes, fontsize=fs,
                                color=INK2, ha="center", va="bottom", linespacing=1.2)
            texts.append(tx)
            if count_covered(fig, pnl["ax"], tx, pnl["pts"], inside=True):
                clear = False
        if clear:
            chosen = (fs, extra)
            break
        if n < len(trials) - 1:
            for tx in texts:
                tx.remove()
    if chosen is None:
        print("  LAYOUT WARNING: Fig 2(a-c) value boxes still touch a profile point")
    else:
        print(f"  [layout ok] Fig 2(a-c) value boxes: clear of all profile points "
              f"({chosen[0]} pt, extra bottom margin {100 * chosen[1]:.0f} % of the data range)")

    ax = axes[0]
    h = [Line2D([], [], ls="none", marker="o", ms=3.0, color=INK2, mec="white"),
         Line2D([], [], ls="none", marker="o", ms=3.0, mfc="white", mec=INK2, mew=0.8),
         Line2D([], [], color=INK, lw=1.2)]
    keys = [dict(loc="upper right", bbox_to_anchor=(1.0, 0.985)),
            dict(loc="upper left", bbox_to_anchor=(0.065, 0.985))]
    place_clear(fig, ax, panels[0]["pts"], "Fig 2(a) key",
                [lambda fs=fs, k=k: legend_box(ax, h, ["fitted", "excluded", "linear fit"],
                                               fontsize=fs, handlelength=0.8, handletextpad=0.3,
                                               borderpad=0.2, borderaxespad=0.1, **k)
                 for fs in (7.0,) for k in keys], avoid=panels[0]["labels"])

    # (d) stress-strain of pair P2: stress increment from the per-seed fit intercept
    ax = fig.add_subplot(gs[0, 3])
    ax.axvspan(0.05, 0.5, color=BAND, zorder=0, lw=0)
    ax.text(0.275, 1.025, "fit window", transform=ax.get_xaxis_transform(), fontsize=7,
            color=INK2, ha="center", va="bottom")
    slopes_all, noise = [], []
    for lab, col, name in (("F_2x6_d2", TALL, "tall 2×6"), ("F_6x2_d2", WIDE, "wide 6×2")):
        slopes, icpts = [], []
        for s in SEEDS:
            eps, sig = read_stress_strain(raw_file(D, "stress_strain", lab, s))
            sl, ic = modulus_fit(eps, sig)
            m = eps <= 0.01
            ax.plot(100 * eps[m], sig[m] - ic, "o", ms=0.9, mew=0, color=col, alpha=0.3,
                    zorder=1, rasterized=True)
            noise.append(float(np.std(sig[m] - ic - sl * eps[m])))
            slopes.append(sl)
            icpts.append(ic)
        e_mean = statistics.mean(slopes)
        slopes_all.append(e_mean)
        xx = np.array([0, 0.01])
        ax.plot(100 * xx, e_mean * xx, "-", color=col, lw=1.8, zorder=3,
                label=f"{name}: $E_x$ = {e_mean:.1f} GPa")
        print(f"  Fig 2 {lab}: E_x = {e_mean:.3f} GPa; residual sigma_xx(0) per seed = "
              + ", ".join(f"{v:+.3f}" for v in icpts) + " GPa")
    ax.set_xlim(0, 1.0)
    ax.set_xlabel("strain $\\varepsilon_{xx}$ (%)", labelpad=1)
    ax.set_ylabel("$\\sigma_{xx}-\\sigma_{xx}(0)$ (GPa)", labelpad=2)
    heading(ax, "d", f"tall vs wide (P2), φ = {phi_of(D, 'F_2x6_d2'):.2f} %", y=HEAD_Y)
    hd, lb = ax.get_legend_handles_labels()
    hd.append((Line2D([], [], ls="none", marker="o", ms=2.4, color=TALL, mew=0),
               Line2D([], [], ls="none", marker="o", ms=2.4, color=WIDE, mew=0)))
    lb.append("MD samples (3 seeds each)")
    band = 2 * max(noise)
    print(f"  Fig 2(d): stress-sample noise (SD about each fit) up to {max(noise):.3f} GPa")
    pts = [(100 * e, s * e, 0.01, band) for s in slopes_all for e in np.linspace(0, 0.01, 41)]

    def key_2d(top):
        ax.set_ylim(-0.1, top)
        return legend_box(ax, hd, lb, loc="upper left", bbox_to_anchor=(0.0, 0.92),
                          fontsize=7.0, handlelength=1.0,
                          handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    place_clear(fig, ax, pts, "Fig 2(d) legend",
                [lambda top=top: key_2d(top) for top in (1.2, 1.35, 1.5, 1.65, 1.8)])
    save(fig, out, "fig2_raw_evidence")


def fig3_stagger(D, out):
    """Family E: identical 4x3 footprints, diagonal shift d = 0..4."""
    d = np.arange(5)
    nfree = np.array([round(64 * (1 - float(D["tab"][l]["projected_obstruction"]))) for l in E_SERIES])
    kap = [seeds_of(D, l, "kappa") for l in E_SERIES]
    Ex = [seeds_of(D, l, "E_prod") for l in E_SERIES]
    Ew = [statistics.mean(seeds_of(D, l, "E_wide")) for l in E_SERIES]
    fig, axs = plt.subplots(1, 3, figsize=canvas("fig3_stagger", W2, 2.15), gridspec_kw=dict(wspace=0.38))
    ax = axs[0]
    ax.plot(d, nfree, "-o", color=INK2, ms=4, lw=1.2, mec="white", mew=0.5)
    ax.axvspan(2.5, 4.4, color=BAND, zorder=0, lw=0)
    ax.text(3.45, 53.5, "count\nsaturates", fontsize=7, color=MUTED, ha="center", va="top")
    ax.set_ylabel("free axial columns (of 64)")
    ax.set_ylim(36, 55)
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.set_title("geometry", fontsize=7, pad=3)
    print("  Fig 3 free columns: " + ", ".join(str(int(v)) for v in nfree))
    pts_b, pts_c = [], []
    for ax, vals, lab, title in ((axs[1], kap, KAPPA_LABEL, "thermal (z)"),
                                 (axs[2], Ex, E_LABEL, "mechanical (x)")):
        for k, v in zip(d, vals):
            ax.plot(k - 0.17 + np.array([-0.04, 0, 0.04]), v, "o", ms=2.6, color=MUTED, zorder=2)
        m = [statistics.mean(v) for v in vals]
        s = [statistics.stdev(v) for v in vals]
        pts = [(k - 0.17, vv, 0.08, 0) for k, v in zip(d, vals) for vv in v]
        pts += [(k, mm, 0.06, ss) for k, mm, ss in zip(d, m, s)]
        if ax is axs[1]:
            pts_b = pts
        else:
            pts_c = pts
        ax.errorbar(d, m, yerr=s, fmt="-o", color=INK, ms=4, lw=1.2, capsize=0,
                    elinewidth=0.8, mec="white", mew=0.5, zorder=3)
        ax.set_ylabel(lab)
        ax.set_title(title, fontsize=7, pad=3)
        ax.axvspan(2.5, 4.4, color=BAND, zorder=0, lw=0)
    # wider strain window: open symbols beside the means of (c)
    axs[2].plot(d + 0.17, Ew, "o", ms=4, mfc="white", mec=INK, mew=0.9, zorder=3, ls="none")
    pts_c += [(k + 0.17, w, 0.06, 0) for k, w in zip(d, Ew)]
    axs[1].set_ylim(0, 5.6)
    axs[2].set_ylim(0, 92)
    for ax, vals, ytxt, name in ((axs[1], kap, 5.45, "kappa_z"), (axs[2], Ex, 30, "E_x")):
        m0, m4 = statistics.mean(vals[0]), statistics.mean(vals[4])
        ax.text(4.3, ytxt, f"d = 0 → 4: {signed(100 * (m4 / m0 - 1), 0)} %", fontsize=7,
                color=INK2, ha="right", va="top")
        print(f"  Fig 3 {name}: d=0 {m0:.3f} -> d=4 {m4:.3f} ({100 * (m4 / m0 - 1):+.1f} %)")
    print(f"  Fig 3 E_x wider window: d=0 {Ew[0]:.2f} -> d=4 {Ew[4]:.2f} ({100 * (Ew[4] / Ew[0] - 1):+.1f} %)")
    kh = [Line2D([], [], color=INK, marker="o", ms=4, lw=1.2, mec="white", mew=0.5),
          Line2D([], [], ls="none", marker="o", ms=2.6, color=MUTED)]
    kl = ["mean ± SD of 3 seeds", "individual seeds"]
    place_clear(fig, axs[1], pts_b, "Fig 3 key (shared, in panel b)",
                [lambda k=k: legend_box(axs[1], kh, kl, fontsize=7.0, **k)
                 for k in (dict(loc="lower left", bbox_to_anchor=(0.01, 0.02)),
                           dict(loc="lower right", bbox_to_anchor=(0.99, 0.02)))])
    kw = [Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=INK, mew=0.9)]
    place_clear(fig, axs[2], pts_c, "Fig 3(c) key",
                [lambda k=k: legend_box(axs[2], kw, ["wider window (0.05–1 %)"], fontsize=7.0, **k)
                 for k in (dict(loc="lower left", bbox_to_anchor=(0.01, 0.02)),
                           dict(loc="lower right", bbox_to_anchor=(0.99, 0.02)))])
    for i, ax in enumerate(axs):
        ax.set_xticks(d)
        ax.set_xticklabels([f"{k}\n{s}" for k, s in zip(d, ["0", "12.5", "25", "37.5", "50"])])
        ax.set_xlim(-0.4, 4.4)
        ax.set_xlabel("diagonal shift d (uc)\nstagger (%)", labelpad=1, linespacing=1.1)
        panel(ax, "abc"[i], x=-0.28)
    save(fig, out, "fig3_stagger")


def fig5_orientation(D, out):
    """The eight tall/wide pairs P1-P8 (x<->y transposes), ordered by porosity:
    (a) footprints, (b) kappa_z, (c) E_x."""
    pairs = sorted(PAIRS, key=lambda p: phi_of(D, p[1]))
    n = len(pairs)
    fig = plt.figure(figsize=canvas("fig5_orientation", W2, 5.6))
    outer = GridSpec(3, 1, figure=fig, height_ratios=[1.35, 1.5, 1.5], hspace=0.62)
    top = GridSpecFromSubplotSpec(2, n, subplot_spec=outer[0], wspace=0.25, hspace=0.30)
    for j, (pname, w, t) in enumerate(pairs):
        for row, lab in enumerate((t, w)):                    # row 0 tall, row 1 wide
            ax = fig.add_subplot(top[row, j])
            g = D["geo"][lab]
            draw_footprint(ax, g, small=True)
            label_ab(ax, g, fontsize=7.0)
            for sp in ax.spines.values():
                sp.set_color(TALL if row == 0 else WIDE)
                sp.set_linewidth(1.4)
            if row == 0:
                ax.set_title(f"{pname}\nφ = {phi_of(D, t):.2f} %", fontsize=7, pad=2, color=INK,
                             linespacing=1.1)
            ax.text(0.5, -0.06, f"{fmt_uc(g[1] - g[0])}×{fmt_uc(g[3] - g[2])}, d = {fmt_uc(g[4] - g[0])}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=7, color=INK2)
            if j == 0:
                ax.text(-0.18, 0.5, "tall" if row == 0 else "wide", transform=ax.transAxes,
                        rotation=90, ha="right", va="center", fontsize=7,
                        color=TALL if row == 0 else WIDE, fontweight="bold")
                if row == 0:
                    panel(ax, "a", x=-0.75, y=1.25)
    x = np.arange(n)
    off = 0.17
    for p, (key, ylab, ylim, title) in enumerate(
            (("kappa", KAPPA_LABEL, (0, 6.6), "heat flow along z: tall ≈ wide in every pair (within seed scatter)"),
             ("E_prod", E_LABEL, (0, 92), "tension along x: the wide cell is stiffer in every pair"))):
        ax = fig.add_subplot(outer[p + 1])
        pts = []
        for i, (pname, w, t) in enumerate(pairs):
            vt, vw = seeds_of(D, t, key), seeds_of(D, w, key)
            mt, st = mean_sd(vt)
            mw, sw = mean_sd(vw)
            ax.plot([i - off, i + off], [mt, mw], "-", color=AXIS, lw=1.0, zorder=1)
            for xc, v, m, s, col, mk, side in ((i - off, vt, mt, st, TALL, "o", -1),
                                               (i + off, vw, mw, sw, WIDE, "s", +1)):
                ax.plot(xc + side * 0.09 + np.array([-0.022, 0, 0.022]), v, mk, ms=3.0,
                        color=col, alpha=0.6, mec="none", zorder=2)
                ax.errorbar([xc], [m], yerr=[s], fmt=mk, ms=6.0, color=col, mec="white",
                            mew=0.8, elinewidth=1.0, capsize=0, zorder=3)
                pts += [(xc, m, 0.06, s)] + [(xc + side * 0.09, vv, 0.05, 0) for vv in v]
            delta = 100 * (mw / mt - 1)
            ytxt = max(mt + st, mw + sw, max(vt), max(vw)) + (0.15 if key == "kappa" else 2.6)
            ax.text(i, ytxt, f"{signed(delta, 1)} %", ha="center", va="bottom", fontsize=7,
                    color=INK, fontweight="bold" if key == "E_prod" else "normal")
            print(f"  Fig 5 {pname} {t}/{w} {key}: tall {mt:.4f}±{st:.4f}  wide {mw:.4f}±{sw:.4f}  ({delta:+.2f} %)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{pn}\n{phi_of(D, w):.2f} %" for pn, w, _ in pairs], linespacing=1.1)
        ax.set_xlim(-0.55, n - 0.45)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=7.5, pad=4)
        ax.grid(axis="x", visible=False)
        panel(ax, "bc"[p], x=-0.075, y=1.02)
        if p == 1:
            ax.set_xlabel("tall/wide pair (atom-counted φ), wide-relative-to-tall change above each pair",
                          labelpad=2)
        else:
            dh = [Line2D([], [], ls="none", marker="o", ms=5, color=TALL, mec="white"),
                  Line2D([], [], ls="none", marker="s", ms=5, color=WIDE, mec="white"),
                  Line2D([], [], ls="none", marker="o", ms=3.0, color=MUTED, alpha=0.7)]
            lab_b = ["tall pore: long axis along y (mean ± SD)",
                     "wide pore: long axis along x, the tensile axis (mean ± SD)",
                     "small symbols: individual seeds"]
            place_clear(fig, ax, pts, "Fig 5(b) legend",
                        [lambda k=k: legend_box(ax, dh, lab_b, fontsize=7.0, **k)
                         for k in (dict(loc="upper right", bbox_to_anchor=(0.995, 0.99)),
                                   dict(loc="lower left", bbox_to_anchor=(0.01, 0.02)),
                                   dict(loc="lower right", bbox_to_anchor=(0.99, 0.02)))])
    save(fig, out, "fig5_orientation")


def fig7_gp_parity(D, out):
    """GP prediction vs MD: family hold-out (23 training cells) and the two
    design cells predicted before their MD."""
    fig, axs = plt.subplots(1, 2, figsize=canvas("fig7_gp_parity", W15, 2.95), gridspec_kw=dict(wspace=0.36))
    for ax, tgt, lab, lims, unit in ((axs[0], "kappa", KAPPA_LABEL, (0.4, 6.6), "W m$^{-1}$ K$^{-1}$"),
                                     (axs[1], "E", E_LABEL, (30, 90), "GPa")):
        lo, hi = lims
        xx = np.linspace(lo, hi, 50)
        ax.fill_between(xx, 0.9 * xx, 1.1 * xx, color=BAND, lw=0, zorder=0)
        ax.plot(xx, xx, "-", color=AXIS, lw=0.8, zorder=1)
        tr = [r for r in D["val"] if r["target"] == tgt and r["mode"] == "family_holdout"]
        pts, err = [], []
        for r in tr:
            l = r["label"]
            xo, yp, s = float(r["measured"]), float(r["predicted"]), (Ksd(D, l) if tgt == "kappa" else Esd(D, l))
            ax.errorbar([xo], [yp], xerr=[s], **style_errorbar_kwargs())
            ax.plot([xo], [yp], "o", ms=4.5, color=colour_of(D, l), mec="white", mew=0.5, zorder=2)
            pts.append((xo, yp, s, 0))
            err.append(abs(yp - xo))
        errd = []
        for l in DESIGN_LABELS:
            f, md = D["frozen"][l], design_md(D, l)
            m, s, _ = md["kappa_z" if tgt == "kappa" else "E_x"]
            yg = float(f["GP_pred_kappa_z_W_mK" if tgt == "kappa" else "GP_pred_E_x_GPa"])
            ax.errorbar([m], [yg], xerr=[s], **style_errorbar_kwargs())
            ax.plot([m], [yg], "s", ms=5.5, color=DESIGN, mec="white", mew=0.6, zorder=3)
            pts.append((m, yg, s, 0))
            errd.append(abs(yg - m))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("MD " + lab, labelpad=2)
        ax.set_ylabel("GP " + lab, labelpad=2)
        ax.set_title("thermal conductivity" if tgt == "kappa" else "Young's modulus", fontsize=7.5, pad=4)
        panel(ax, "ab"[tgt == "E"], x=-0.26)
        maes = [f"family hold-out {np.mean(err):.2f}", f"design, frozen {np.mean(errd):.2f}"]
        print(f"  Fig 7 {tgt}: MAE " + "; ".join(maes))
        boxes = []
        if tgt == "E":
            handles = [Line2D([], [], ls="none", marker="o", ms=4.5, color=TALL, mec="white"),
                       Line2D([], [], ls="none", marker="o", ms=4.5, color=WIDE, mec="white"),
                       Line2D([], [], ls="none", marker="o", ms=4.5, color=CONTEXT, mec="white"),
                       Line2D([], [], ls="none", marker="s", ms=5.5, color=DESIGN, mec="white")]
            names = ["tall pore, hold-out", "wide pore, hold-out", "square pore, hold-out",
                     "design, frozen before MD"]
            boxes.append(place_clear(fig, ax, pts, "Fig 7 legend (shared, in panel b)",
                                     [lambda k=k: legend_box(ax, handles, names, fontsize=7.0, handlelength=0.8,
                                                             borderaxespad=0.15, handletextpad=0.3, **k)
                                      for k in (dict(loc="upper left"),
                                                dict(loc="upper left", bbox_to_anchor=(-0.02, 1.0)),
                                                dict(loc="center left", bbox_to_anchor=(0.0, 0.62)))]))
        mae_text = "MAE (" + unit + "):\n" + "\n".join(maes) + "\nshaded: ±10 %"
        place_clear(fig, ax, pts, f"Fig 7 {tgt} MAE box",
                    [lambda x=x, y=y, ha=ha, va=va: ax.text(x, y, mae_text, transform=ax.transAxes,
                                                            fontsize=7.0, color=INK2, ha=ha, va=va,
                                                            linespacing=1.2)
                     for x, y, ha, va in ((0.98, 0.03, "right", "bottom"), (0.03, 0.97, "left", "top"))],
                    avoid=boxes)
    save(fig, out, "fig7_gp_parity")


def fig8_pareto(D, out):
    """Measured kappa_z - E_x plane (mean +/- SD), the mean-value front of all
    26 measured cells, the region of interest and the design batch."""
    pts = [(l, K(D, l), E(D, l), Ksd(D, l), Esd(D, l), "pristine" if l == "bulk_si" else orientation(D["geo"][l]))
           for l in D["tab"]]
    for l in DESIGN_LABELS:
        md = design_md(D, l)
        pts.append((l, md["kappa_z"][0], md["E_x"][0], md["kappa_z"][1], md["E_x"][1], "design"))
    k0, E0 = K(D, "bulk_si"), E(D, "bulk_si")
    kref, eref = 0.40 * k0, 0.40 * E0
    fig, ax = plt.subplots(figsize=canvas("fig8_pareto", W15, 3.55))
    ax.set_xscale("log")
    XL, YT = (0.5, 13), 100
    ax.add_patch(Rectangle((XL[0], eref), kref - XL[0], YT - eref, facecolor=BAND, edgecolor="none", zorder=0))
    ax.text(0.53, YT - 1.5, f"region of interest\nκ$_z$ < 0.40 κ$_0$ = {kref:.3f} W m$^{{-1}}$ K$^{{-1}}$\n"
            f"$E_x$ > 0.40 $E_0$ = {eref:.2f} GPa", fontsize=7, color=MUTED, ha="left", va="top", linespacing=1.2)
    front = pareto_labels([(p[0], p[1], p[2]) for p in pts])
    fp = sorted([p for p in pts if p[0] in front], key=lambda p: p[1])
    ax.step([p[1] for p in fp] + [XL[1]], [p[2] for p in fp] + [fp[-1][2]], where="post",
            color=INK2, lw=0.9, zorder=1)
    print(f"  Fig 8: {len(front)} non-dominated of {len(pts)} measured cells: " + ", ".join(p[0] for p in fp))
    for p in pts:
        ax.errorbar([p[1]], [p[2]], xerr=[p[3]], yerr=[p[4]], **style_errorbar_kwargs())
    style = {"tall": ("o", TALL, 4.8), "wide": ("o", WIDE, 4.8), "square": ("o", CONTEXT, 4.8),
             "pristine": ("o", INK, 5.2), "design": ("s", DESIGN, 6.2)}
    for p in pts:
        mk, col, ms = style[p[5]]
        ax.plot([p[1]], [p[2]], mk, ms=ms, color=col, mec="white", mew=0.6, zorder=3)
    frozen = []
    for l in DESIGN_LABELS:
        f, md = D["frozen"][l], design_md(D, l)
        kg, eg = float(f["GP_pred_kappa_z_W_mK"]), float(f["GP_pred_E_x_GPa"])
        frozen.append((l, kg, eg))
        ax.plot([kg], [eg], "s", ms=6.2, mfc="white", mec=DESIGN, mew=1.2, zorder=2)
        ax.plot([kg, md["kappa_z"][0]], [eg, md["E_x"][0]], "-", color=DESIGN, lw=0.8, zorder=2)
    ax.set_xlim(*XL)
    ax.set_ylim(30, YT)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 3, 5, 10]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(KAPPA_LABEL + ", log scale")
    ax.set_ylabel(E_LABEL)

    def seg(x0, y0, x1, y1, n=25):
        xs = np.geomspace(x0, x1, n) if x0 != x1 else np.full(n, x0)
        return [(x, y, 0, 0) for x, y in zip(xs, np.linspace(y0, y1, n))]
    marks = {p[0]: (p[1], p[2], p[3], p[4]) for p in pts}
    marks.update({"frozen:" + l: (kg, eg, 0, 0) for l, kg, eg in frozen})
    lines = []
    sx = [p[1] for p in fp] + [XL[1]]
    for i, p in enumerate(fp):
        lines += seg(sx[i], p[2], sx[i + 1], p[2])
        if i + 1 < len(fp):
            lines += seg(sx[i + 1], p[2], sx[i + 1], fp[i + 1][2])
    for l, kg, eg in frozen:
        md = design_md(D, l)
        lines += seg(kg, eg, md["kappa_z"][0], md["E_x"][0])
    handles = [Line2D([], [], ls="none", marker="o", ms=4.8, color=TALL, mec="white"),
               Line2D([], [], ls="none", marker="o", ms=4.8, color=WIDE, mec="white"),
               Line2D([], [], ls="none", marker="o", ms=4.8, color=CONTEXT, mec="white"),
               Line2D([], [], ls="none", marker="o", ms=5.2, color=INK, mec="white"),
               Line2D([], [], ls="none", marker="s", ms=6.2, mfc="white", mec=DESIGN, mew=1.2),
               Line2D([], [], ls="none", marker="s", ms=6.2, color=DESIGN, mec="white"),
               Line2D([], [], color=INK2, lw=0.9)]
    names = ["tall pore", "wide pore", "square pore", "pristine Si", "design: frozen GP prediction",
             "design: MD", f"measured front ({len(front)} cells)"]

    def key_6(bottom):
        ax.set_ylim(bottom, YT)
        return legend_box(ax, handles, names, loc="lower right", bbox_to_anchor=(0.995, 0.02), fontsize=7.0)
    leg = place_clear(fig, ax, list(marks.values()) + lines, "Fig 8 legend",
                      [lambda b=b: key_6(b) for b in (30, 25, 20, 15, 10)])
    R, L_, C = "right", "left", "center"
    around = [((-7, 3), R, "bottom"), ((-7, -3), R, "top"), ((7, 3), L_, "bottom"),
              ((7, -3), L_, "top"), ((0, 8), C, "bottom"), ((0, -8), C, "top"),
              ((-9, 0), R, C), ((9, 0), L_, C)]
    around += [((2 * dx, 2 * dy), ha, va) for (dx, dy), ha, va in around]
    spec = [("bulk_si", "pristine Si", [((-6, -4), R, "top")]),
            ("DES3_5x4_s3", "DES3", [((-7, -3), R, "top")]),
            ("DES4_3x2_s3", "DES4", [((0, 8), C, "bottom")]),
            ("G_4x5_d2", "G_4x5_d2", [((0, -8), C, "top")])]
    spec = [(k, txt, first + around) for k, txt, first in spec]
    placed = [leg] + [tx for tx in ax.texts]
    for key, txt, options in spec:
        x0, y0 = marks[key][:2]
        others = [v for k, v in marks.items() if k != key] + lines
        placed.append(place_clear(
            fig, ax, others, f"Fig 8 label {txt}",
            [lambda o=o, ha=ha, va=va: ax.annotate(txt, (x0, y0), xytext=o, textcoords="offset points",
                                                   fontsize=7, color=INK2, ha=ha, va=va)
             for o, ha, va in options],
            avoid=placed, inside=True, quiet=True))
    save(fig, out, "fig8_pareto")


def figS1_window(D, out):
    """E_x of every cell from the production window (0.05-0.5 %) and from the
    wider window (0.05-1 %): (a) three-seed means, (b) seed SDs."""
    labs = list(D["tab"]) + list(DESIGN_LABELS)
    ep = np.array([statistics.mean(seeds_of(D, l, "E_prod")) for l in labs])
    ew = np.array([statistics.mean(seeds_of(D, l, "E_wide")) for l in labs])
    sp = np.array([statistics.stdev(seeds_of(D, l, "E_prod")) for l in labs])
    sw = np.array([statistics.stdev(seeds_of(D, l, "E_wide")) for l in labs])
    cols = [DESIGN if l in DESIGN_LABELS else (INK if l == "bulk_si" else colour_of(D, l)) for l in labs]
    fig, axs = plt.subplots(1, 2, figsize=canvas("figS1_window_sensitivity", W2, 3.0), gridspec_kw=dict(wspace=0.34))
    for i, (ax, x, y, lim, xl, yl) in enumerate((
            (axs[0], ep, ew, (30, 100), "$E_x$, 0.05–0.5 % (GPa)", "$E_x$, 0.05–1 % (GPa)"),
            (axs[1], sp, sw, (0, 8), "seed SD, 0.05–0.5 % (GPa)", "seed SD, 0.05–1 % (GPa)"))):
        ax.plot(lim, lim, "-", color=AXIS, lw=0.8, zorder=1)
        if i == 0:
            xx = np.linspace(*lim, 50)
            ax.fill_between(xx, 0.95 * xx, 1.05 * xx, color=BAND, lw=0, zorder=0)
        for xv, yv, c, l in zip(x, y, cols, labs):
            ax.plot([xv], [yv], "s" if l in DESIGN_LABELS else "o", ms=4.5, color=c, mec="white", mew=0.5, zorder=2)
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        panel(ax, "ab"[i], x=-0.24)
    ch = 100 * (ew / ep - 1)
    tr = np.array([l in D["tab"] for l in labs])
    axs[0].set_title(f"training cells: change {ch[tr].min():+.1f} to {ch[tr].max():+.1f} %, "
                     f"median {np.median(ch[tr]):+.1f} %".replace("-", "−"), fontsize=7, pad=3)
    axs[1].set_title(f"seed SD smaller with the wider window in {int(np.sum((sw < sp)[tr]))} of 24 cells",
                     fontsize=7, pad=3)
    print(f"  Fig S1: change {ch[tr].min():+.1f} to {ch[tr].max():+.1f} %, median {np.median(ch[tr]):+.1f} %; "
          f"SD smaller in {int(np.sum((sw < sp)[tr]))}/24")
    handles = [Line2D([], [], ls="none", marker="o", ms=4.5, color=c, mec="white") for c in (TALL, WIDE, CONTEXT, INK)]
    handles.append(Line2D([], [], ls="none", marker="s", ms=4.5, color=DESIGN, mec="white"))
    names = ["tall pore", "wide pore", "square pore", "pristine Si", "design cells"]
    pts = [(a, b, 0.6, 0.6) for a, b in zip(ep, ew)]
    place_clear(fig, axs[0], pts, "Fig S1 legend",
                [lambda k=k: legend_box(axs[0], handles, names, fontsize=7.0, **k)
                 for k in (dict(loc="upper left", bbox_to_anchor=(0.0, 1.0)),
                           dict(loc="lower right", bbox_to_anchor=(1.0, 0.0)))])
    save(fig, out, "figS1_window_sensitivity")


def welch_log(a, b):
    """ln(mean ratio b / a) of geometric means and its 95 % Welch interval."""
    from scipy import stats
    la, lb = np.log(a), np.log(b)
    va, vb = la.var(ddof=1) / len(la), lb.var(ddof=1) / len(lb)
    df = (va + vb) ** 2 / (va ** 2 / (len(la) - 1) + vb ** 2 / (len(lb) - 1))
    h = stats.t.ppf(0.975, df) * math.sqrt(va + vb)
    d = lb.mean() - la.mean()
    return d, d - h, d + h, df


def figS2_cell_length(D, out):
    """(a) kappa_z of d = 0, 2, 4 at N_z = 48 and 96; (b) kappa_z(d) / kappa_z(0)."""
    cells = ["E_4x3_d0", "E_4x3_d2", "E_4x3_d4"]
    K = {"nz48": {c: seeds_of(D, c, "kappa") for c in cells}}
    for key, slabs in (("nz96_s40", "40"), ("nz96_s20", "20")):
        K[key] = {c: [float(r["kappa_z_W_mK"]) for r in D["length"] if r["cell"] == c and r["slabs"] == slabs] for c in cells}
    fig, axs = plt.subplots(1, 2, figsize=canvas("figS2_cell_length", 190 * MM, 72 * MM), gridspec_kw=dict(wspace=0.32))
    fig.subplots_adjust(left=0.08, right=0.985, top=0.9, bottom=0.25)
    style = {"nz48": dict(marker="o", color=INK, mfc=INK, off=-0.18, lab="$N_z=48$, 20 slabs"),
             "nz96_s40": dict(marker="s", color=INK2, mfc=INK2, off=0.0, lab="$N_z=96$, 40 slabs"),
             "nz96_s20": dict(marker="s", color=INK2, mfc="white", off=0.18, lab="$N_z=96$, 20 slabs")}
    d = np.array([0, 2, 4])
    ax = axs[0]
    for key, s in style.items():
        for i, c in enumerate(cells):
            v = K[key][c]
            ax.plot(np.full(3, d[i] + s["off"]), v, "o", ms=2.2, color=MUTED, zorder=2)
        m = [np.mean(K[key][c]) for c in cells]
        sd = [np.std(K[key][c], ddof=1) for c in cells]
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
        for c in cells:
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
    save(fig, out, "figS2_cell_length")


def figS3_gp_calibration(D, out):
    """GP mean +/- 1 sigma (vertical bars) against the MD mean +/- SD of three
    seeds (horizontal bars) for every prediction made without the cell in the
    training set: family hold-out (23) and the frozen design cells (2)."""
    fig, axs = plt.subplots(1, 2, figsize=canvas("figS3_gp_calibration", W2, 3.1), gridspec_kw=dict(wspace=0.34))
    for i, (ax, tgt, lab, title) in enumerate(((axs[0], "kappa", r"$\kappa_z$", "thermal conductivity"),
                                               (axs[1], "E", r"$E_x$", "Young's modulus"))):
        hold = []
        for r in D["val"]:
            if r["target"] == tgt and r["mode"] == "family_holdout":
                l = r["label"]
                hold.append((l, float(r["measured"]), Ksd(D, l) if tgt == "kappa" else Esd(D, l),
                             float(r["predicted"]), float(r["predictive_sd"])))
        des = []
        for l in DESIGN_LABELS:
            f, md = D["frozen"][l], design_md(D, l)
            m, s, _ = md["kappa_z" if tgt == "kappa" else "E_x"]
            des.append((l, m, s, float(f["GP_pred_kappa_z_W_mK" if tgt == "kappa" else "GP_pred_E_x_GPa"]),
                        float(f["GP_model_sd_kappa_z_W_mK" if tgt == "kappa" else "GP_model_sd_E_x_GPa"])))
        every = hold + des
        lo = min(min(o - s, m - s_) for _, o, s, m, s_ in every)
        hi = max(max(o + s, m + s_) for _, o, s, m, s_ in every)
        lo, hi = lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo)
        ax.plot([lo, hi], [lo, hi], "-", color=AXIS, lw=0.8, zorder=1)
        pts = []
        for group, mk, ms in ((hold, "o", 4.5), (des, "s", 5.5)):
            for cell, o, s, m, s_ in group:
                col = DESIGN if mk == "s" else colour_of(D, cell)
                ax.errorbar([o], [m], xerr=[s], fmt="none", ecolor=AXIS, elinewidth=0.7, capsize=0, zorder=1)
                ax.errorbar([o], [m], yerr=[s_], fmt="none", ecolor=col, elinewidth=1.0, capsize=0,
                            zorder=2, alpha=0.85)
                ax.plot([o], [m], mk, ms=ms, color=col, mec="white", mew=0.5, zorder=3)
                pts.append((o, m, s, s_))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        unit = KAPPA_LABEL.split(" ", 1)[1] if tgt == "kappa" else "(GPa)"
        ax.set_xlabel(f"MD {lab} {unit}")
        ax.set_ylabel(f"GP {lab} ± 1σ {unit}")
        panel(ax, "ab"[i], x=-0.24)
        ax.set_title(title, fontsize=8, pad=4)
        h1, h2, d1, d2 = coverage(hold, 1), coverage(hold, 2), coverage(des, 1), coverage(des, 2)
        lines = ["MD within GP ±1σ / ±2σ:", f"family hold-out {h1}/{len(hold)} / {h2}/{len(hold)}",
                 f"design, frozen {d1}/{len(des)} / {d2}/{len(des)}", "calibrated model: 68 % / 95 %"]
        print(f"  Fig S3 {tgt}: hold-out {h1}/{len(hold)} within 1σ, {h2}/{len(hold)} within 2σ; "
              f"design {d1}/{len(des)} and {d2}/{len(des)}")
        boxes = []
        if i == 0:
            handles = [Line2D([], [], ls="none", marker="o", ms=4.5, color=c, mec="white") for c in (TALL, WIDE, CONTEXT)]
            handles.append(Line2D([], [], ls="none", marker="s", ms=5.5, color=DESIGN, mec="white"))
            names = ["tall pore (hold-out)", "wide pore (hold-out)", "square pore (hold-out)",
                     "design cell, frozen before MD"]
            boxes.append(place_clear(fig, ax, pts, "Fig S3 legend (shared, in panel a)",
                                     [lambda k=k: legend_box(ax, handles, names, fontsize=7.0, handlelength=0.9, **k)
                                      for k in (dict(loc="upper left", bbox_to_anchor=(0.0, 1.0)),
                                                dict(loc="lower right", bbox_to_anchor=(1.0, 0.0)))]))
        place_clear(fig, ax, pts, f"Fig S3 {tgt} coverage box",
                    [lambda x=x, y=y, ha=ha, va=va: ax.text(x, y, "\n".join(lines), transform=ax.transAxes,
                                                            fontsize=7.0, color=INK2, ha=ha, va=va, linespacing=1.25,
                                                            bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))
                     for x, y, ha, va in ((0.98, 0.02, "right", "bottom"), (0.02, 0.98, "left", "top"))],
                    avoid=boxes)
    save(fig, out, "figS3_gp_calibration")


# =============================================================================
# 8. Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", help="folder with the LAMMPS output files (searched with its subfolders), for Fig. 2")
    ap.add_argument("--out", default=str(ROOT / "output" / "figures"), help="output folder")
    args = ap.parse_args()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    D = load(args)
    self_tests(D)

    global MEASURE
    import contextlib
    import io
    for _ in range(2):
        MEASURE = {}
        with contextlib.redirect_stdout(io.StringIO()):
            draw_all(D, out)
        for name, w in MEASURE.items():
            SCALE[name] = SCALE.get(name, 1.0) * PRINT_WIDTH[name] / w
    MEASURE = None
    font = ("Liberation Sans (bundled, Arial metrics)" if BUNDLED_FONT
            else "system font")
    print(f"Drawing figures -> {out}   [font: {font}]")
    draw_all(D, out)

    bad = []
    for name, w_mm, target_mm, fmin in PRINT_REPORT:
        if abs(w_mm / target_mm - 1) > 0.02 or fmin < MIN_PT - 1e-6:
            bad.append(f"{name}: {w_mm:.0f} mm (target {target_mm:.0f}), smallest text {fmin:.1f} pt")
    if bad:
        print("PRINT-SIZE WARNING:\n  " + "\n  ".join(bad))
    else:
        print(f"[ok] SELF-TEST G: {len(PRINT_REPORT)} figures at their print width (±2 %), "
              f"all text ≥ {MIN_PT:.0f} pt")
    print("DONE")


def draw_all(D, out):
    """Every figure the available data allow."""
    fig1_geometry(D, out)
    if D["raw"]:
        fig2_raw_evidence(D, out)
    fig3_stagger(D, out)
    fig5_orientation(D, out)
    fig7_gp_parity(D, out)
    fig8_pareto(D, out)
    figS1_window(D, out)
    figS2_cell_length(D, out)
    figS3_gp_calibration(D, out)


if __name__ == "__main__":
    main()
