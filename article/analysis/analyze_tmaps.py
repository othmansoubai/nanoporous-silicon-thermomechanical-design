#!/usr/bin/env python3
# =============================================================================
# analyze_tmaps.py - temperature maps from the NEMD runs of tmap_manifest.csv
# -----------------------------------------------------------------------------
# For every finished run (runs/<label>/seed<seed>/COMPLETED):
#   * kappa_z from the 20-bin profile and the exchanged energy, with the
#     paper's estimator (window C = 1-based bins 3-9 and 13-19, profile over
#     the last 400 ps, heat rate over 100-500 ps);
#   * the temperature of every unit cell, T(ix, iy, iz), as the mean of the
#     four 100-ps blocks covering 100-500 ps (the same window), with its
#     standard error from the block-to-block scatter;
#   * the cross-section profile Tbar(z) at one-unit-cell resolution (atom-
#     weighted mean of the 64 cells of each layer) and kappa_z recomputed
#     from it over the z ranges of window C;
#   * the JUNCTION SHARE: the fraction of the temperature difference across
#     the fitted region (window C) that occurs in the one-cell steps crossing
#     a junction between a pore-A and a pore-B layer (planes z = 4k uc). One
#     step in four crosses such a plane, so a uniform gradient gives 25 %;
#     larger values mean that the resistance sits where heat must change
#     path. Signed steps are used (unbiased by noise) and the uncertainty is
#     the standard error over the four 100-ps blocks;
#   * the scatter between the cells of one layer, compared with the
#     statistical noise of one cell: it tells whether the maps resolve any
#     temperature difference ACROSS the cross-section, or only along z.
#
# Self-tests (a failure stops the script):
#   T0  the junction-share estimator returns 25 % for a uniform gradient and
#       the exact value for a staircase, with and without noise
#   T1  every block: at most 3072 bins and atoms in the bins = expected count
#   T2  kappa_z of this run within 25 % of the published value for the same
#       cell and seed (warning above 10 %)
#   T3  kappa_z from the one-cell profile within 10 % of kappa_z from the
#       20-bin profile (same atoms, same time window, finer bins)
#   T4  the atom-weighted mean temperature of the map equals that of the
#       20-bin profile (same atoms, same window) within 0.5 K. The absolute
#       value is reported only: the published runs average 298-314 K over
#       100-500 ps (pore surfaces keep relaxing after equilibration).
#
# Writes tmap_summary.csv, tmap_profiles.csv, tmap_cells.csv and, once all
# four runs are finished, fig8_temperature_maps.pdf/.png/.tif.
#
# Version of 11 Nov 2026 (drawing and junction share only; kappa_z, the maps
# and the layer profiles are unchanged):
#   - junction share from signed steps, with its standard error;
#   - cold and hot exchange layers: each is a WHOLE slice of the cell (all x,
#     all y). In the maps (a, b) the slice is outlined over the full height
#     of the solid (the outline stops at the pore, which holds no atoms) and
#     named above the map; in the profiles (c, d) it is a band over the full
#     height, as in Figs 1 and 2. Pore layers lettered A and B, junction
#     shares given in the legends;
#   - lateral-scatter check printed for every run.
# 12 Nov 2026, evening: the legends of (c, d) give the junction share and its
#   standard error with one decimal, as in the text of the paper (drawing only).
#
# Usage (MARWAN, analysis_env active, from campaign_nov2026/thermal_maps):
#   python analyze_tmaps.py .  [--out ~/phase3_mech/figures_v2]
# (--steps-scale is for the shortened local test only; leave it at 1.)
# =============================================================================
import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import ListedColormap         # noqa: E402
from matplotlib.gridspec import GridSpec              # noqa: E402
from matplotlib.lines import Line2D                   # noqa: E402
from matplotlib.patches import Rectangle              # noqa: E402
import matplotlib.patheffects as pe                   # noqa: E402

NX, NY, NZ = 8, 8, 48
NBINS = NX * NY * NZ
A_UC = 5.431e-10                       # m, lattice constant (box = 8 x 8 x 48 uc, fixed)
AREA = (NX * A_UC) ** 2                # m^2, transverse cross-section
EV_TO_J = 1.602176634e-19
# window C of the paper, in unit cells along z (20 bins of 2.4 uc):
# 1-based bins 3-9 -> [4.8, 21.6] uc, bins 13-19 -> [28.8, 45.6] uc
WINDOW_C_UC = ((4.8, 21.6), (28.8, 45.6))

# style: same constants as make_figures.py
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, BAND = "#e1e0d9", "#c3c2b7", "#f1f0ec"
TALL, WIDE = "#2a78d6", "#eb6834"
PORE = "#9b9a93"
COLD, HOT = "#5b9bd5", "#e0655a"       # exchange layers, same colours as in Figs 1 and 2
COLD_BAND, HOT_BAND = "#c6dcf0", "#f4c9c5"   # the same two colours at 35 % (bands in c, d)
LAYER_UC = 2.4                         # thickness of an exchange layer: 48 uc / 20 slices


# =============================================================================
# Print-size rules (Elsevier artwork), as in make_figures.py: the figure is
# saved exactly 190 mm wide (double column), so the font sizes below are the
# printed sizes, and every text is >= 7 pt. Font: the bundled Liberation Sans
# (Arial metrics) from ~/phase3_mech/fonts. Files: PDF (vector, the one to
# submit), PNG 300 dpi (preview) and TIFF 1000 dpi LZW (bitmap line art).
# Only the drawing changed in Nov 2026; every analysed number is unchanged.
# =============================================================================
import contextlib                                     # noqa: E402
import io                                             # noqa: E402
from matplotlib.text import Text                      # noqa: E402

PRINT_W_MM = 190.0
# A bulk unit-cell bin holds 8 atoms and a pore bin none. A few pore bins hold a
# single surface atom that had relaxed into the pore when the bins were assigned
# (start of production). One atom gives no meaningful cell temperature, so bins
# with fewer than MIN_ATOMS_DRAWN atoms are DRAWN as pore. The analysis (layer
# profiles, kappa_z, interface share, CSV files) still uses every atom.
MIN_ATOMS_DRAWN = 4
MIN_PT = 7.0
PAD_IN = 0.03


def register_font():
    """Load Liberation Sans from a fonts/ folder next to the script, one or two
    levels up (~/phase3_mech/fonts), or in ~/phase3_mech/fonts."""
    from matplotlib import font_manager
    here = Path(__file__).resolve().parent
    for d in (here / "fonts", here.parent / "fonts", here.parent.parent / "fonts",
              Path.home() / "phase3_mech" / "fonts"):
        files = sorted(d.glob("LiberationSans-*.ttf")) if d.is_dir() else []
        if len(files) >= 4:
            for f in files:
                font_manager.fontManager.addfont(str(f))
            plt.rcParams.update({k: v for k, v in {
                "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
                "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
                "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
                "mathtext.sf": "Liberation Sans", "mathtext.cal": "Liberation Sans",
                "mathtext.tt": "Liberation Sans"}.items() if k in plt.rcParams})
            return f"Liberation Sans (bundled, {d})"
    return "system fallback (no fonts/ folder found)"


def saved_width_mm(fig):
    """Width of the file that savefig(bbox_inches='tight') will write."""
    fig.canvas.draw()
    return 25.4 * (fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * PAD_IN)


def build_at_print_width(build, *args):
    """Call build(*args, scale=s), adjusting s until the saved file is exactly
    PRINT_W_MM wide; text sizes do not change with s. Trial drawings are silent."""
    s = 1.0
    for _ in range(4):
        with contextlib.redirect_stdout(io.StringIO()):
            fig = build(*args, scale=s)
            w = saved_width_mm(fig)
        plt.close(fig)
        if abs(w / PRINT_W_MM - 1) < 0.002:
            break
        s *= PRINT_W_MM / w
    return build(*args, scale=s)


def save_print(fig, out, name):
    """Write PDF / PNG / TIFF and check the printed size (width +-2 %, text >= 7 pt)."""
    w = saved_width_mm(fig)
    fmin = min(t.get_fontsize() for t in fig.findobj(Text)
               if t.get_visible() and t.get_text().strip())
    kw = dict(bbox_inches="tight", facecolor="white", pad_inches=PAD_IN)
    fig.savefig(out / f"{name}.pdf", dpi=600, **kw)
    fig.savefig(out / f"{name}.png", dpi=300, **kw)
    tif = ""
    try:
        fig.savefig(out / f"{name}.tif", dpi=1000, pil_kwargs={"compression": "tiff_lzw"}, **kw)
        tif = " / .tif"
    except Exception:                                 # old matplotlib without pil_kwargs
        pass
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png{tif}")
    if abs(w / PRINT_W_MM - 1) <= 0.02 and fmin >= MIN_PT - 1e-6:
        print(f"[ok] print size: {name} is {w:.0f} mm wide (target {PRINT_W_MM:.0f} mm), "
              f"smallest text {fmin:.1f} pt")
    else:
        print(f"PRINT-SIZE WARNING: {name} is {w:.0f} mm wide (target {PRINT_W_MM:.0f} mm), "
              f"smallest text {fmin:.1f} pt")


# -----------------------------------------------------------------------------
# readers and the paper's kappa estimator
# -----------------------------------------------------------------------------
def chunk_blocks(path):
    """All blocks of a fix ave/chunk file: list of (step, array of rows)."""
    lines = Path(path).read_text().splitlines()
    out, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        step, n = int(s.split()[0]), int(s.split()[1])
        rows = np.array([[float(v) for v in lines[j].split()] for j in range(i + 1, i + 1 + n)])
        out.append((step, rows))
        i += 1 + n
    return out


def kappa_20bin(profile_file, energy_file, scale):
    """Paper estimator: profile over the last 40 of 50 blocks (step >= 110 000),
    heat rate from the exchanged energy over 100-500 ps (41 points),
    kappa = |dE/dt| / (2 A <|dT/dz|>) with the two window-C branches."""
    blocks = [a for st, a in chunk_blocks(profile_file) if st >= 110000 // scale]
    assert len(blocks) == 40 and all(len(a) == 20 for a in blocks), (profile_file, len(blocks))
    a = np.mean(blocks, axis=0)                         # chunk, z (A), count, T
    slopes = [np.polyfit(a[sl, 1] * 1e-10, a[sl, 3], 1)[0]
              for sl in (np.arange(2, 9), np.arange(12, 19))]
    en = np.loadtxt(energy_file, comments="#")
    en = en[en[:, 0] >= 100000 // scale]
    assert len(en) == 41, (energy_file, len(en))
    rate = np.polyfit(en[:, 0] * 1e-15, en[:, 1] * EV_TO_J, 1)[0]
    t_mean = float(np.average(a[:, 3], weights=a[:, 2]))        # atom-weighted mean T
    return abs(rate) / (2 * AREA * np.mean(np.abs(slopes))), rate, t_mean


def read_map(path, n_expected, scale):
    """Per-cell count and temperature, blocks of 100-500 ps (step >= 200 000).
    Chunk id = 1 + ix + 8 iy + 64 iz (assigned once, see in.nemd_tmap)."""
    blocks = [(st, a) for st, a in chunk_blocks(path) if st >= 200000 // scale]
    assert len(blocks) == 4, (path, len(blocks))
    counts, temps = [], []
    for st, a in blocks:
        ids = a[:, 0].astype(int) - 1
        # T1: no id beyond the 8 x 8 x 48 grid, every atom in a bin
        assert ids.max() < NBINS, f"T1 FAILED: chunk id {ids.max() + 1} > {NBINS} ({path})"
        assert abs(a[:, 1].sum() - n_expected) < 0.5, \
            f"T1 FAILED: {a[:, 1].sum():.1f} atoms in the bins, expected {n_expected} ({path})"
        c = np.zeros(NBINS)
        t = np.full(NBINS, np.nan)
        c[ids] = a[:, 1]
        t[ids] = np.where(a[:, 1] > 0, a[:, 2], np.nan)
        counts.append(c)
        temps.append(t)
    count = np.mean(counts, axis=0)
    temps = np.array(temps)
    T = np.full(NBINS, np.nan)
    se = np.full(NBINS, np.nan)
    full = np.all(np.isfinite(temps), axis=0)        # bins holding atoms in every block
    T[full] = temps[:, full].mean(axis=0)
    se[full] = temps[:, full].std(axis=0, ddof=1) / np.sqrt(len(temps))
    # id - 1 = ix + 8 iy + 64 iz  ->  arrays indexed [ix, iy, iz]
    shape = lambda v: v.reshape(NZ, NY, NX).transpose(2, 1, 0)       # noqa: E731
    return shape(count), shape(T), shape(se)


def layer_profile(count, T):
    """Atom-weighted cross-section mean of every one-cell layer."""
    w = np.where(count > 0, count, 0.0)
    Tw = np.where(count > 0, T, 0.0)
    return (w * Tw).sum(axis=(0, 1)) / w.sum(axis=(0, 1))


def z_layer_uc():
    """Centre of each one-cell layer: bin iz spans [iz - 1/8, iz + 7/8] uc."""
    return np.arange(NZ) + 0.375


def kappa_from_layers(Tbar, rate):
    """kappa_z from the one-cell profile over the z ranges of window C."""
    z = z_layer_uc()
    slopes = []
    for lo, hi in WINDOW_C_UC:
        m = (z >= lo) & (z <= hi)
        slopes.append(np.polyfit(z[m] * A_UC, Tbar[m], 1)[0])
    return abs(rate) / (2 * AREA * np.mean(np.abs(slopes))), slopes


def junction_share(Tbar):
    """Fraction of the temperature difference across the two fitted regions
    (window C) that occurs in the steps crossing a junction between a pore-A
    and a pore-B layer (planes z = 4k uc). A uniform gradient gives 25 %.

    SIGNED steps are used: in each branch the steps are counted along the
    direction of the mean gradient, so the denominator is simply the
    temperature difference between the two ends of the fitted region. Noise in
    the layer temperatures then averages out. (The first version of this script
    summed |steps|, which noise pushes towards 25 %; it is still printed for
    comparison as 'absolute-step estimator'.)"""
    z = z_layer_uc()
    num = den = 0.0
    for lo, hi in WINDOW_C_UC:
        idx = np.where((z >= lo) & (z <= hi))[0]
        total = Tbar[idx[-1]] - Tbar[idx[0]]          # signed difference across the region
        sign = 1.0 if total >= 0 else -1.0
        den += sign * total
        num += sign * sum(Tbar[i + 1] - Tbar[i] for i in idx[:-1] if (i + 1) % 4 == 0)
    return num / den


def self_test_junction_share():
    """T0: the junction-share estimator on profiles with a known answer."""
    def two_branch(step_j, step_in):       # cold at z = 0, hot at z = 24
        T = np.zeros(NZ)
        for i in range(1, 25):
            T[i] = T[i - 1] + (step_j if i % 4 == 0 else step_in)
        for i in range(25, NZ):
            T[i] = T[i - 1] - (step_j if i % 4 == 0 else step_in)
        return 280.0 + T
    uniform, stairs = two_branch(1.0, 1.0), two_branch(3.0, 0.5)
    exact = 4 * 3.0 / (4 * 3.0 + 12 * 0.5)                # 2/3
    assert abs(junction_share(uniform) - 0.25) < 1e-12, "T0: uniform gradient must give 25 %"
    assert abs(junction_share(stairs) - exact) < 1e-12, "T0: staircase must give 2/3"
    rng = np.random.default_rng(1)
    noisy = [stairs + rng.normal(0, 0.6, NZ) for _ in range(2000)]
    signed = np.mean([junction_share(t) for t in noisy])
    absolute = np.mean([interface_share(t) for t in noisy])
    assert abs(signed - exact) < 0.02, f"T0: signed estimator biased ({signed:.3f})"
    print(f"[ok] T0: junction share on test profiles: uniform 25 %, staircase {100 * exact:.0f} %; "
          f"with noise the signed estimator stays at {100 * signed:.0f} % "
          f"(absolute-step estimator drifts to {100 * absolute:.0f} %)")


def lateral_scatter(count, T, se):
    """Is any temperature difference ACROSS the cross-section resolved?
    For the layers of the fitted region (window C), compares
      sd_cells : SD of the cell temperatures within one layer (rms over layers)
      noise    : statistical uncertainty of one cell temperature (rms of the
                 four-block standard errors of the same cells)
    If sd_cells = noise, the cells of a layer differ only by statistical noise.
    Returns (sd_cells, noise, excess, ratio_error): the first three in K, with
    excess = sqrt(sd^2 - noise^2) or 0; ratio_error is the statistical
    uncertainty of sd_cells / noise for this number of cells (the noise
    variance of each cell comes from four blocks, i.e. three degrees of freedom)."""
    z = z_layer_uc()
    var_layers, noise_sq = [], []
    for lo, hi in WINDOW_C_UC:
        for iz in np.where((z >= lo) & (z <= hi))[0]:
            solid = (count[:, :, iz] >= MIN_ATOMS_DRAWN) & np.isfinite(se[:, :, iz])
            var_layers.append(T[:, :, iz][solid].var(ddof=1))
            noise_sq.append(se[:, :, iz][solid] ** 2)
    v, n = float(np.mean(var_layers)), float(np.mean(np.concatenate(noise_sq)))
    n_cells = len(np.concatenate(noise_sq))
    ratio_error = 0.5 * np.sqrt(2.0 / n_cells + 2.0 / (3.0 * n_cells))
    return np.sqrt(v), np.sqrt(n), np.sqrt(max(v - n, 0.0)), ratio_error


def self_test_lateral_scatter():
    """T0: the lateral-scatter check on synthetic maps with a known answer:
    (i) cells that differ only by noise -> ratio 1; (ii) the same noise plus an
    8 K difference between the two halves of the cross-section (SD 4 K) -> found."""
    rng = np.random.default_rng(2)
    count = np.full((NX, NY, NZ), 8.0)
    layer = 300.0 + 0.5 * np.arange(NZ)                       # any axial profile
    out = []
    for offset in (0.0, 8.0):
        truth = np.broadcast_to(layer, (NX, NY, NZ)).copy()
        truth[: NX // 2] += offset / 2                        # half the cross-section warmer
        truth[NX // 2:] -= offset / 2                         # -> lateral SD = offset / 2
        blocks = truth + rng.normal(0.0, 8.0, (4, NX, NY, NZ))        # 4 blocks, 8 K noise each
        T, se = blocks.mean(axis=0), blocks.std(axis=0, ddof=1) / 2.0
        out.append(lateral_scatter(count, T, se))
    (sd0, n0, _, err0), (_, _, ex1, _) = out
    assert abs(sd0 / n0 - 1) < 4 * err0, f"T0: noise-only map gives ratio {sd0 / n0:.2f}, not 1"
    assert abs(ex1 - 4.0) < 0.4, f"T0: lateral difference not recovered ({ex1:.2f} K, expected 4)"
    print(f"[ok] T0: lateral-scatter check on test maps: noise only -> ratio {sd0 / n0:.2f} "
          f"(+/- {err0:.2f}); with a known 4.0 K lateral spread -> {ex1:.1f} K beyond noise")


def block_layer_profiles(path, count_shape_fn, scale):
    """Layer profile of each of the four 100-ps blocks (for the uncertainty of
    the junction share): array [4, NZ]."""
    out = []
    for st, a in chunk_blocks(path):
        if st < 200000 // scale:
            continue
        ids = a[:, 0].astype(int) - 1
        c = np.zeros(NBINS)
        t = np.zeros(NBINS)
        c[ids] = a[:, 1]
        t[ids] = np.where(a[:, 1] > 0, a[:, 2], 0.0)
        c, t = count_shape_fn(c), count_shape_fn(t)
        out.append((c * t).sum(axis=(0, 1)) / c.sum(axis=(0, 1)))
    return np.array(out)


def to_grid(v):
    """Flat chunk array (id - 1 = ix + 8 iy + 64 iz) -> array [ix, iy, iz]."""
    return v.reshape(NZ, NY, NX).transpose(2, 1, 0)


def interface_share(Tbar):
    """First version (kept for comparison): share of the |steps| between
    consecutive layers that occurs across an A/B junction, inside window C."""
    z = z_layer_uc()
    tot = inter = 0.0
    for lo, hi in WINDOW_C_UC:
        idx = np.where((z >= lo) & (z <= hi))[0]
        for i in idx[:-1]:
            d = abs(Tbar[i + 1] - Tbar[i])
            tot += d
            if (i + 1) % 4 == 0:            # interface at z = 4k lies between layer i and i + 1
                inter += d
    return inter / tot


# -----------------------------------------------------------------------------
# layout self-check (same rule as make_figures.py)
# -----------------------------------------------------------------------------
def count_covered(fig, ax, artist, pts):
    fig.canvas.draw()
    box = artist.get_window_extent(fig.canvas.get_renderer()).padded(2)
    hits = 0
    for x, y in pts:
        px, py = ax.transData.transform((x, y))
        if box.x0 <= px <= box.x1 and box.y0 <= py <= box.y1:
            hits += 1
    return hits


def legend_clear(fig, ax, handles, labels, pts, name):
    """Put the legend where it covers no data point; if no position is free,
    lower the axis floor (empty strip under the data) and try again."""
    y0, y1 = ax.get_ylim()
    for extra in (0.0, 0.35, 0.7, 1.0, 1.4):          # never smaller type: open room instead
        ax.set_ylim(y0 - extra * (y1 - y0), y1)
        for loc in ("lower center", "lower right", "lower left", "upper right", "upper left"):
            for fs in (7.0,):
                leg = ax.legend(handles, labels, loc=loc, fontsize=fs, frameon=True,
                                facecolor="white", edgecolor="none", framealpha=0.95,
                                borderpad=0.35, labelspacing=0.3, handletextpad=0.4,
                                handlelength=1.6)
                if count_covered(fig, ax, leg, pts) == 0:
                    print(f"  [layout ok] {name}: clear of all {len(pts)} data points "
                          f"({loc}, {fs} pt)")
                    return leg
                leg.remove()
    leg = ax.legend(handles, labels, loc="lower center", fontsize=7.0)
    print(f"  LAYOUT WARNING: {name} covers data in every position tried")
    return leg


# -----------------------------------------------------------------------------
# figure
# -----------------------------------------------------------------------------
def build_fig8(res, scale=1.0):
    """Draw Fig 8 at canvas scale 'scale' (text sizes fixed) and return it."""
    plt.rcParams.update({k: v for k, v in {
        "font.family": "sans-serif",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300}.items()
        if k in plt.rcParams})
    by = {r["label"]: r for r in res}
    fig = plt.figure(figsize=(190 / 25.4 * scale, 4.9 * scale))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1, 1, 2.2], width_ratios=[1, 1, 0.025],
                  hspace=0.62, wspace=0.28)
    # one sequential scale (single hue, light = cold, dark = hot) for both maps,
    # from the 1st-99th percentile so one noisy cell cannot stretch it
    cmap = ListedColormap(plt.get_cmap("Reds")(np.linspace(0.06, 0.95, 256))).with_extremes(bad=PORE)
    diag = {lab: np.array([by[lab]["T"][s, s, :] for s in range(NX)])
            for lab in ("E_4x3_d0", "E_4x3_d4")}
    allv = np.concatenate([m[np.isfinite(m)] for m in diag.values()])
    vmin, vmax = np.floor(np.percentile(allv, 1) / 5) * 5, np.ceil(np.percentile(allv, 99) / 5) * 5
    # pore-free axial columns (of 64) = 64 (1 - O_proj): 52 for d = 0 (O_proj 0.1875),
    # 40 for d = 4 (O_proj 0.375), from training_paper3_24cells.csv
    titles = {"E_4x3_d0": "4×3 pores A and B stacked (d = 0), 52 of 64 columns pore-free",
              "E_4x3_d4": "4×3 pores A and B offset (d = 4), 40 of 64 columns pore-free"}
    for row, lab in enumerate(("E_4x3_d0", "E_4x3_d4")):
        ax = fig.add_subplot(gs[row, 0:2])
        m = np.ma.masked_invalid(np.where(by[lab]["count"][range(NX), range(NX), :] >= MIN_ATOMS_DRAWN,
                                          diag[lab], np.nan))
        im = ax.imshow(m, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                       extent=(-0.125, NZ - 0.125, -0.125, NX - 0.125), interpolation="nearest")
        # Mueller-Plathe exchange layers: WHOLE slices of the cell (all x, all y),
        # 2.4 uc thick. So that the reader does not take them for a local spot:
        #   - the slice is outlined over the full height of the solid; the outline
        #     stops at the pore (no atoms there), so no line crosses a pore and
        #     no colour is laid over the temperatures;
        #   - a coloured bar above the map carries the name, "(whole slice)".
        solid = by[lab]["count"][range(NX), range(NX), :] >= MIN_ATOMS_DRAWN     # [row, iz]
        for z0, col, word in ((0.0, COLD, "cold layer (whole slice)"),
                              (24.0, HOT, "hot layer (whole slice)")):
            bins = [iz for iz in range(NZ) if iz - 0.125 < z0 + LAYER_UC and iz + 0.875 > z0]
            rows = np.all(solid[:, bins], axis=1)       # rows that are solid across the layer
            start = None
            for srow in range(NX + 1):                  # one outline per run of solid rows
                inside = srow < NX and rows[srow]
                if inside and start is None:
                    start = srow
                if not inside and start is not None:
                    ax.add_patch(Rectangle((z0, start - 0.125), LAYER_UC, srow - start, fill=False,
                                           edgecolor=INK, lw=0.9, zorder=6, clip_on=False,
                                           path_effects=[pe.withStroke(linewidth=2.3,
                                                                       foreground="white")]))
                    start = None
            ax.plot([z0, z0 + LAYER_UC], [NX + 0.55, NX + 0.55], color=col, lw=3.2,
                    solid_capstyle="butt", clip_on=False, zorder=5)
            ax.text(z0 + LAYER_UC + 0.5, NX + 0.55, word, ha="left", va="center", fontsize=7,
                    color=INK2)
        # letter the first pore-A and pore-B layer (footprints from the manifest)
        b = by[lab]["bounds"]
        for zc, lo, hi, word in ((1.875, b[0], b[1], "A"), (5.875, b[4], b[5], "B")):
            ax.text(zc, 0.5 * (lo + hi) - 0.125, word, ha="center", va="center", fontsize=7,
                    fontweight="bold", color="white")
        ax.set_xlim(-0.125, NZ - 0.125)
        ax.set_yticks([0, 4, 8])
        ax.set_xticks(range(0, 49, 8))
        ax.set_ylabel("x = y\n(uc)", linespacing=1.1)
        ax.grid(False)
        ax.text(0.0, 1.21, f"({'ab'[row]})", transform=ax.transAxes, fontsize=9, fontweight="bold",
                ha="left", va="bottom")
        ax.text(0.045, 1.21, f"{lab}: {titles[lab]};  κ$_z$ = {by[lab]['kappa_run']:.2f} "
                f"W m$^{{-1}}$ K$^{{-1}}$ (this run)", transform=ax.transAxes, fontsize=7,
                ha="left", va="bottom")
        if row == 1:
            ax.set_xlabel("z (uc; 1 uc = 0.543 nm)", labelpad=1)
    cax = fig.add_subplot(gs[0:2, 2])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("T (K)", fontsize=7)
    cb.ax.tick_params(labelsize=7)

    z = z_layer_uc()
    for col, (pair, styles, title) in enumerate((
            (("E_4x3_d0", "E_4x3_d4"),
             ((INK, "o", "-", "d = 0"), (MUTED, "s", "--", "d = 4")),
             "stagger pair: aligned vs offset pores"),
            (("G_3x5_d3", "DES1_5x3_s3"),
             ((TALL, "o", "-", "tall 3×5"), (WIDE, "s", "--", "wide 5×3")),
             "orientation pair: tall vs wide, φ = 27.60 %"))):
        ax = fig.add_subplot(gs[2, col])
        for k in range(0, NZ, 8):                       # pore-A layers shaded
            ax.axvspan(k - 0.125, k + 3.875, color=BAND, lw=0, zorder=0)
        pts, handles, labels = [], [], []
        for lab, (c, mk, ls, name) in zip(pair, styles):
            Tb = by[lab]["Tbar"]
            ax.plot(z, Tb, ls=ls, marker=mk, ms=2.6, lw=0.9, color=c,
                    mfc=c if mk == "o" else "white", mec=c, zorder=3)
            pts += list(zip(z, Tb))
            handles.append(Line2D([], [], ls=ls, marker=mk, ms=3, lw=0.9, color=c,
                                  mfc=c if mk == "o" else "white", mec=c))
            labels.append(f"{name}: ΔT = {Tb.max() - Tb.min():.1f} K, "
                          f"{100 * by[lab]['jshare']:.1f} ± {100 * by[lab]['jse']:.1f} % at junctions")
        handles.append(Rectangle((0, 0), 1, 1, facecolor=BAND, edgecolor=AXIS, lw=0.6))
        labels.append("pore-A layers (junctions at the band edges)")

        # exchange layers: bands over the FULL height (a layer is a range of z,
        # whatever the temperature), as in Fig 2; the bar on top repeats (a, b)
        for z0, colr, band, word, ha in ((0.0, COLD, COLD_BAND, "cold layer", "left"),
                                         (24.0, HOT, HOT_BAND, "hot layer", "center")):
            ax.axvspan(z0, z0 + LAYER_UC, color=band, lw=0, zorder=0.5)
            ax.plot([z0, z0 + LAYER_UC], [1.0, 1.0], color=colr, lw=3.2, solid_capstyle="butt",
                    transform=ax.get_xaxis_transform(), clip_on=False, zorder=5)
            ax.text(z0 if ha == "left" else z0 + LAYER_UC / 2, 1.025, word,
                    transform=ax.get_xaxis_transform(), ha=ha, va="bottom", fontsize=7, color=INK2)
        y0, y1 = ax.get_ylim()                          # clear strip under the two bars
        ax.set_ylim(y0, y1 + 0.03 * (y1 - y0))
        ax.set_xlim(-0.5, NZ)
        ax.set_xticks(range(0, 49, 8))
        ax.set_xlabel("z (uc)", labelpad=1)
        ax.set_ylabel("layer temperature (K)" if col == 0 else "")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.text(0.0, 1.10, f"({'cd'[col]})", transform=ax.transAxes, fontsize=9, fontweight="bold",
                ha="left", va="bottom")
        ax.text(0.09, 1.10, title, transform=ax.transAxes, fontsize=7, ha="left", va="bottom")
        legend_clear(fig, ax, handles, labels, pts, f"Fig 8({'cd'[col]}) legend")
    return fig


def draw_figure(res, out):
    """Fig 8 at its exact print width (190 mm), every text >= 7 pt."""
    font = register_font()
    print(f"  drawing Fig 8  [font: {font}]")
    save_print(build_at_print_width(build_fig8, res), out, "fig8_temperature_maps")


# -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="campaign_nov2026/thermal_maps folder")
    ap.add_argument("--out", help="figure folder (default: the root folder)")
    ap.add_argument("--steps-scale", type=int, default=1,
                    help="test only: run lengths were divided by this factor")
    a = ap.parse_args()
    root = Path(a.root).expanduser().resolve()
    out = Path(a.out).expanduser() if a.out else root
    out.mkdir(parents=True, exist_ok=True)
    test = a.steps_scale != 1
    if test:
        print(f"TEST MODE (steps / {a.steps_scale}): T2-T4 reported, not enforced")

    self_test_junction_share()
    self_test_lateral_scatter()
    rows = list(csv.DictReader((root / "tmap_manifest.csv").open(newline="")))
    res, missing = [], []
    for r in rows:
        lab, seed, n = r["label"], r["seed"], int(r["expected_remaining_atoms"])
        d = root / "runs" / lab / f"seed{seed}"
        if not (d / "COMPLETED").is_file():
            missing.append(lab)
            continue
        k_run, rate, t20 = kappa_20bin(d / f"temp_profile_{lab}_seed{seed}.dat",
                                     d / f"e_transfer_{lab}_seed{seed}.dat", a.steps_scale)
        count, T, se = read_map(d / f"tmap_{lab}_seed{seed}.dat", n, a.steps_scale)
        print(f"{lab} seed {seed}")
        print(f"  [ok] T1: 4 blocks, every atom in a bin ({n} atoms)")
        sparse = (count > 0) & (count < MIN_ATOMS_DRAWN)
        if sparse.any():
            where = ", ".join(f"(x={ix}, y={iy}, z={iz}: {count[ix, iy, iz]:.0f} atom)"
                              for ix, iy, iz in np.argwhere(sparse)[:6])
            print(f"  note: {int(sparse.sum())} bin(s) with fewer than {MIN_ATOMS_DRAWN} atoms "
                  f"({count[sparse].sum():.0f} atom(s) in total, surface atoms relaxed into a "
                  f"pore) are drawn as pore: {where}{' ...' if sparse.sum() > 6 else ''}")
        Tbar = layer_profile(count, T)
        k_map, _ = kappa_from_layers(Tbar, rate)
        k_pub = float(r["published_kappa_seed_W_mK"])
        dev_pub = 100 * (k_run / k_pub - 1)
        dev_map = 100 * (k_map / k_run - 1)
        Tmean = float(np.nansum(count * np.nan_to_num(T)) / count[np.isfinite(T)].sum())
        share = interface_share(Tbar)                  # first version, for comparison
        jshare = junction_share(Tbar)                  # signed estimator (used in the paper)
        blocks = block_layer_profiles(d / f"tmap_{lab}_seed{seed}.dat", to_grid, a.steps_scale)
        assert blocks.shape == (4, NZ) and np.allclose(blocks.mean(axis=0), Tbar, atol=0.05), \
            f"block layer profiles do not average to the layer profile ({lab})"
        jblocks = np.array([junction_share(b) for b in blocks])
        jse = jblocks.std(ddof=1) / np.sqrt(len(jblocks))
        verdicts = []
        for name, ok, warn, text in (
                ("T2", abs(dev_pub) <= 25, abs(dev_pub) > 10,
                 f"kappa_z this run {k_run:.3f} vs published {k_pub:.3f} W/m/K ({dev_pub:+.1f} %)"),
                ("T3", abs(dev_map) <= 10, False,
                 f"kappa_z from one-cell profile {k_map:.3f} vs 20-bin {k_run:.3f} ({dev_map:+.1f} %)"),
                ("T4", abs(Tmean - t20) <= 0.5, False,
                 f"mean temperature map {Tmean:.2f} K vs 20-bin profile {t20:.2f} K")):
            tag = "ok" if ok and not warn else ("WARNING" if ok else "FAIL")
            print(f"  [{tag}] {name}: {text}")
            verdicts.append(ok)
        print(f"  temperature drop hot -> cold: {Tbar.max() - Tbar.min():.1f} K; "
              f"largest cell SE {np.nanmax(se):.2f} K, median cell SE {np.nanmedian(se):.2f} K")
        print(f"  junction share of the drop (window C, signed steps): {100 * jshare:.1f} % "
              f"+/- {100 * jse:.1f} % (SE over the four 100-ps blocks: "
              f"{', '.join(f'{100 * v:.0f}' for v in jblocks)} %); uniform gradient 25 %")
        print(f"      [absolute-step estimator of the first version: {100 * share:.0f} %]")
        sd_cells, noise, excess, rerr = lateral_scatter(count, T, se)
        print(f"  cells of one layer (window C): scatter {sd_cells:.2f} K (SD); statistical noise "
              f"of one cell {noise:.2f} K; ratio {sd_cells / noise:.2f} +/- {rerr:.2f} "
              f"(1 = noise only; lateral differences beyond noise: {excess:.1f} K)")
        if not test and not all(verdicts):
            raise SystemExit(f"SELF-TEST FAILED for {lab}: paste this output")
        bounds = [float(r[k]) for k in ("pAxlo", "pAxhi", "pAylo", "pAyhi",
                                        "pBxlo", "pBxhi", "pBylo", "pByhi")]
        res.append(dict(label=lab, seed=seed, n=n, count=count, T=T, se=se, Tbar=Tbar, bounds=bounds,
                        kappa_pub=k_pub, kappa_run=k_run, kappa_map=k_map, Tmean=Tmean,
                        share=share, jshare=jshare, jse=jse, sd_cells=sd_cells, noise=noise))

    with (out / "tmap_summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "seed", "atoms", "kappa_published_seed", "kappa_this_run", "kappa_one_cell_profile",
                    "mean_T_K", "T_hot_minus_cold_K", "interface_share_pct", "max_cell_SE_K",
                    "junction_share_signed_pct", "junction_share_SE_pct", "median_cell_SE_K",
                    "cell_scatter_within_layer_K", "cell_noise_rms_K"])
        for r in res:
            w.writerow([r["label"], r["seed"], r["n"], f"{r['kappa_pub']:.4f}", f"{r['kappa_run']:.4f}",
                        f"{r['kappa_map']:.4f}", f"{r['Tmean']:.3f}", f"{r['Tbar'].max() - r['Tbar'].min():.3f}",
                        f"{100 * r['share']:.2f}", f"{np.nanmax(r['se']):.3f}",
                        f"{100 * r['jshare']:.2f}", f"{100 * r['jse']:.2f}",
                        f"{np.nanmedian(r['se']):.3f}", f"{r['sd_cells']:.3f}", f"{r['noise']:.3f}"])
    with (out / "tmap_profiles.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "seed", "layer_iz", "z_centre_uc", "T_layer_K"])
        for r in res:
            for iz, (zc, tb) in enumerate(zip(z_layer_uc(), r["Tbar"])):
                w.writerow([r["label"], r["seed"], iz, f"{zc:.3f}", f"{tb:.4f}"])
    with (out / "tmap_cells.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["label", "seed", "ix", "iy", "iz", "atoms", "T_K", "SE_K"])
        for r in res:
            for ix in range(NX):
                for iy in range(NY):
                    for iz in range(NZ):
                        c = r["count"][ix, iy, iz]
                        w.writerow([r["label"], r["seed"], ix, iy, iz, f"{c:.2f}",
                                    "" if c == 0 else f"{r['T'][ix, iy, iz]:.3f}",
                                    "" if c == 0 else f"{r['se'][ix, iy, iz]:.3f}"])
    print(f"wrote tmap_summary.csv, tmap_profiles.csv, tmap_cells.csv in {out}")
    if missing:
        print(f"Figure not drawn yet - runs not finished: {', '.join(missing)}")
    else:
        draw_figure(res, out)
    print("DONE")


if __name__ == "__main__":
    main()
