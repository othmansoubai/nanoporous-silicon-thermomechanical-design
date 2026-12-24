#!/usr/bin/env python3
# =============================================================================
# analyze_stressmaps.py - local axial-stress maps of tall vs wide pore cells
# -----------------------------------------------------------------------------
# For every run listed in stressmap_manifest.csv:
#   * reads the per-atom stress summed in 8 x 8 x 48 one-cell bins, averaged
#     over 50 ps at zero strain (reference) and over 50 ps held at 0.5 %;
#   * converts bin sums to bin stresses:  sigma_xx = sum(s_xx) / V_bin;
#   * forms the strain-induced map  d_sigma_xx = sigma(load) - sigma(ref),
#     which removes the residual stress present at zero applied strain;
#   * averages the 24 pore-A-type layers and the 24 pore-B-type layers
#     separately -> two 8 x 8 maps per cell;
#   * for each layer type, splits the rows (lines along x, the loading
#     direction) into rows cut by the pore and pore-free rows, and reports the
#     mean stress increment of the solid bins of each group;
#   * gives every number an uncertainty. The pore pattern repeats six times
#     along z (period 8 uc), so each map bin and each row mean is the average
#     of six equivalent values, one per period; the standard error is their
#     SD / sqrt(6). (It measures the statistical noise within the run; it does
#     not include the seed-to-seed scatter of the cell as a whole.)
#
# Self-tests (a failure stops the script):
#   T1  atoms counted in the bins = expected atom count of the cell
#   T2  sum of the bin stresses / box volume = the cell's global sigma_xx for
#       the same window (ref and load), to within 0.002 GPa
#   T3  the cell modulus from the hold, d_sigma_global / 0.005, is within 25 %
#       of the published 3-seed mean E_x (warning above 10 %: one seed only)
#
# Usage (MARWAN, analysis_env active, from campaign_nov2026/stress_maps):
#   python analyze_stressmaps.py .  [--out ~/phase3_mech/figures_v2]
# Writes stressmap_summary.csv, stressmap_maps.csv and fig7_stress_maps.pdf/png/tif
#
# Version of 11 Nov 2026 (drawing and uncertainties only; every map value and
# every row mean is unchanged):
#   - standard errors from the six periods along z;
#   - pores drawn in grey as in Fig 8 (white now means zero stress only);
#   - the row means are written under each map, the colour bar covers only the
#     range that occurs, each pair is headed by its cell name and E_x.
# =============================================================================
import argparse
import csv
import statistics
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402

NX, NY, NZ = 8, 8, 48
PERIOD = 8                              # uc: pore-A layers 0-3, pore-B layers 4-7 of each period
N_PERIODS = NZ // PERIOD                # 6 equivalent periods along z
BAR_TO_GPA = 1.0e-4
STRAIN_HOLD = 0.005
PORE = "#9b9a93"                        # pore colour, as in Fig 8
# A bin counts as solid if it holds at least half a unit cell (4 of 8 atoms) on
# average. (v6 used 0.5 atom.) The Paper 3 stress-map cells have pore B reaching
# the cell edge (x = 8 or y = 8): atoms of the x = 0 / y = 0 plane spend part of
# the time just below it and are wrapped into the last bin (~1 atom), which a
# 0.5-atom threshold would count as solid. Solid bins hold 6-8 atoms.
MIN_ATOMS_SOLID = 4.0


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


# ----------------------------------------------------------------- readers
def read_chunks(path):
    """Last block of a 3-D fix ave/chunk file -> arrays on an (8, 8, 48) grid:
    Ncount and the mean per-atom s_xx, s_yy, s_zz (bar*A^3)."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln and not ln.startswith("#")]
    head = lines[-(NX * NY * NZ) - 1].split()
    assert int(head[1]) == NX * NY * NZ, (path, head)
    total = float(head[2])
    rows = np.array([[float(v) for v in ln.split()] for ln in lines[-(NX * NY * NZ):]])
    # reduced bin centres -> integer cell indices
    ix = np.floor(rows[:, 1] * NX).astype(int)
    iy = np.floor(rows[:, 2] * NY).astype(int)
    iz = np.floor(rows[:, 3] * NZ).astype(int)
    grid = {k: np.zeros((NX, NY, NZ)) for k in ("n", "sxx", "syy", "szz")}
    for key, col in (("n", 4), ("sxx", 5), ("syy", 6), ("szz", 7)):
        grid[key][ix, iy, iz] = rows[:, col]
    return grid, total


def read_global(path):
    """fix ave/time output: one line  step exx sxx syy szz vol."""
    vals = [ln.split() for ln in Path(path).read_text().splitlines() if ln and not ln.startswith("#")]
    step, exx, sxx, syy, szz, vol = (float(v) for v in vals[-1])
    return dict(exx=exx, sxx=sxx, vol=vol)


def bin_stress(grid, vol):
    """Bin stress sigma_xx in GPa: mean per-atom s_xx * atoms / bin volume."""
    vbin = vol / (NX * NY * NZ)
    return grid["sxx"] * grid["n"] / vbin * BAR_TO_GPA


def ramp_modulus(path):
    """Published estimator: slope of sigma_xx over 0.05 % <= eps <= 0.5 %."""
    a = np.loadtxt(path, comments="#")
    ok = (a[:, 2] >= 0.0005) & (a[:, 2] <= 0.005)
    return float(np.polyfit(a[ok, 2], a[ok, 5], 1)[0])


# --------------------------------------------------------------- analysis
def analyse(root):
    with (root / "stressmap_manifest.csv").open(newline="") as fh:
        man = list(csv.DictReader(fh))
    results = []
    for r in man:
        lab, seed = r["label"], r["seed"]
        run = root / "runs" / lab / f"seed{seed}"
        need = [run / f"smap_{w}_{lab}_seed{seed}.dat" for w in ("ref", "load")] + \
               [run / f"smap_global_{w}_{lab}_seed{seed}.dat" for w in ("ref", "load")] + \
               [run / "COMPLETED"]
        missing = [p.name for p in need if not p.is_file()]
        if missing:
            raise SystemExit(f"STOP: {lab} seed {seed} incomplete, missing {missing}")
        g_ref, n_ref = read_chunks(need[0])
        g_load, n_load = read_chunks(need[1])
        glob_ref, glob_load = read_global(need[2]), read_global(need[3])

        # T1 - atom count
        n_exp = int(r["expected_remaining_atoms"])
        for n in (n_ref, n_load):
            assert abs(n - n_exp) < 0.5, (lab, n, n_exp)
        # T2 - bins reproduce the global stress of each window
        s_ref = bin_stress(g_ref, glob_ref["vol"])
        s_load = bin_stress(g_load, glob_load["vol"])
        for s, gl, name in ((s_ref, glob_ref, "ref"), (s_load, glob_load, "load")):
            cell = s.sum() / (NX * NY * NZ)          # volume average over all bins
            assert abs(cell - gl["sxx"]) < 0.002, (lab, name, cell, gl["sxx"])
        # T3 - modulus from the hold vs the published mean
        d_glob = glob_load["sxx"] - glob_ref["sxx"]
        d_eps = glob_load["exx"] - glob_ref["exx"]
        e_hold = d_glob / d_eps
        e_pub = float(r["published_E_GPa"])
        dev = 100 * (e_hold / e_pub - 1)
        assert abs(dev) < 25, (lab, e_hold, e_pub)
        flag = "  (WARNING: > 10 %, one seed only)" if abs(dev) > 10 else ""
        e_ramp = ramp_modulus(run / f"stress_strain_{lab}_seed{seed}.dat")

        # strain-induced map, averaged by layer type (A: uc layers 8k..8k+3)
        ds = s_load - s_ref
        n = 0.5 * (g_ref["n"] + g_load["n"])
        layer_A = np.array([(k % PERIOD) < PERIOD // 2 for k in range(NZ)])
        period = np.arange(NZ) // PERIOD             # which of the six periods a layer is in
        b = [float(r[k]) for k in ("pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi")]
        maps, share, share_se, map_se = {}, {}, {}, {}
        for name, sel in (("A", layer_A), ("B", ~layer_A)):
            cnt = n[:, :, sel].mean(axis=2)
            m = ds[:, :, sel].mean(axis=2)
            m[cnt < MIN_ATOMS_SOLID] = np.nan        # (nearly) empty bins = pore of this layer
            # T4 - the masked bins are exactly the unit cells inside this layer's pore
            lo_x, hi_x, lo_y, hi_y = (b[0], b[1], b[2], b[3]) if name == "A" else (b[4], b[5], b[6], b[7])
            geo = np.array([[(ix >= lo_x and ix + 0.75 <= hi_x and iy >= lo_y and iy + 0.75 <= hi_y)
                             for iy in range(NY)] for ix in range(NX)])
            assert np.array_equal(np.isnan(m), geo), (lab, name, "masked bins differ from the pore footprint")
            maps[name] = (m, cnt)
            # the same map from each of the six periods (4 layers each): their mean
            # is the map above, their scatter gives the standard error of each bin
            per = np.array([ds[:, :, sel & (period == p)].mean(axis=2) for p in range(N_PERIODS)])
            per[:, cnt < MIN_ATOMS_SOLID] = np.nan
            ok = cnt >= MIN_ATOMS_SOLID
            assert np.allclose(per.mean(axis=0)[ok], m[ok], atol=1e-9), \
                (lab, name, "period maps do not average to the map")
            se = per.std(axis=0, ddof=1) / np.sqrt(N_PERIODS)
            map_se[name] = se
            # rows that the layer's pore cuts vs pore-free rows (rows run along x)
            y0, y1 = (b[2], b[3]) if name == "A" else (b[6], b[7])
            cut_rows = np.array([(iy + 0.5 > y0) and (iy + 0.5 < y1) for iy in range(NY)])
            share[name] = (np.nanmean(m[:, cut_rows]), np.nanmean(m[:, ~cut_rows]))
            groups = np.array([[np.nanmean(q[:, cut_rows]), np.nanmean(q[:, ~cut_rows])] for q in per])
            assert np.allclose(groups.mean(axis=0), share[name], atol=1e-9), (lab, name, "row means")
            share_se[name] = tuple(groups.std(axis=0, ddof=1) / np.sqrt(N_PERIODS))
        print(f"[ok] {lab:13s} seed {seed}: atoms {n_exp}; bins reproduce global stress; "
              f"E(hold) {e_hold:6.2f} GPa, E(ramp) {e_ramp:6.2f} GPa, published {e_pub:6.2f} "
              f"({dev:+.1f} %){flag}")
        for name in ("A", "B"):
            (cut, free), (cut_se, free_se) = share[name], share_se[name]
            print(f"       layer {name}: mean d_sigma in rows cut by the pore {cut:.3f} +/- {cut_se:.3f} GPa, "
                  f"in pore-free rows {free:.3f} +/- {free_se:.3f} GPa  (SE over the six periods along z)")
        all_se = np.concatenate([v[np.isfinite(v)] for v in map_se.values()])
        print(f"       uncertainty of one map bin (SE over the six periods): median "
              f"{np.median(all_se):.3f} GPa, largest {all_se.max():.3f} GPa")
        results.append(dict(label=lab, seed=seed, bounds=b, maps=maps, e_hold=e_hold,
                            e_ramp=e_ramp, e_pub=e_pub, d_glob=d_glob, share=share,
                            share_se=share_se, map_se=map_se, sres=float(glob_ref["sxx"])))
    return results


# ----------------------------------------------------------------- figure
def build_fig7(results, scale=1.0):
    """Draw Fig 7 at canvas scale 'scale' (text sizes fixed) and return it.

    Reading guide (also in the caption):
      one square = one unit-cell bin (0.543 nm), averaged over the 24 layers of
      one type; red = the bin carries tension, white = no stress change,
      grey = pore. Tension is applied along x, so a ROW of squares is a load
      path. Under each map: mean stress of the rows that the pore cuts and of
      the pore-free rows (solid bins only), +/- SE over the six periods."""
    INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
    plt.rcParams.update({k: v for k, v in {
        "font.family": "sans-serif",
        "font.size": 8, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "pdf.fonttype": 42, "savefig.dpi": 300}.items() if k in plt.rcParams})
    order = [("G_3x5_d3", "DES1_5x3_s3"), ("F_2x6_d2", "F_6x2_d2")]     # pairs P5, P2 (tall, wide)
    by = {r["label"]: r for r in results}
    # Colour scale: symmetric about zero (white = no stress change), limit from the
    # 99th percentile of |d_sigma| so that one bin cannot compress the scale;
    # values beyond it saturate. Only the part of the scale that occurs is shown
    # in the colour bar.
    allv = np.concatenate([m[np.isfinite(m)] for r in results for m, _ in r["maps"].values()])
    vmax = np.ceil(np.percentile(np.abs(allv), 99) * 10) / 10
    lo = max(-vmax, min(0.0, np.floor(allv.min() * 10) / 10))
    print(f"  colour scale: 0 = white, saturates at {vmax:.1f} GPa (99th percentile); "
          f"bins range from {allv.min():.3f} to {allv.max():.3f} GPa, "
          f"{100 * np.mean(allv < 0):.1f} % of the solid bins are negative")
    fig, axs = plt.subplots(2, 4, figsize=(190 / 25.4 * scale, 4.05 * scale),
                            gridspec_kw=dict(wspace=0.12, hspace=0.70))
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad=PORE)     # pore bins in grey, as in Fig 8
    letters = iter("abcdefgh")
    for i, pair in enumerate(order):
        for j, lab in enumerate(pair):
            r = by[lab]
            b = r["bounds"]
            kind = "tall" if j == 0 else "wide"
            for k, layer in enumerate(("A", "B")):
                ax = axs[i, 2 * j + k]
                m, _ = r["maps"][layer]
                im = ax.imshow(m.T, origin="lower", extent=(0, 8, 0, 8), cmap=cmap,
                               vmin=-vmax, vmax=vmax, interpolation="nearest")
                ax.set_xticks([0, 4, 8])
                ax.set_yticks([0, 4, 8])
                ax.tick_params(length=2, colors=MUTED, labelcolor=INK2)
                if k == 1 or j == 1:
                    ax.set_yticklabels([])
                for sp in ax.spines.values():         # frame colour = orientation, as in Fig 5
                    sp.set_color("#2a78d6" if j == 0 else "#eb6834")
                    sp.set_linewidth(1.3)
                ax.set_title(f"({next(letters)}) pore-{layer} layers", loc="left", pad=3, color=INK)
                # the key numbers of the map, under it
                (cut, free), (cut_se, free_se) = r["share"][layer], r["share_se"][layer]
                ax.text(0.0, -0.165, f"cut rows:  {cut:.2f} ± {cut_se:.2f} GPa\n"
                                     f"free rows: {free:.2f} ± {free_se:.2f} GPa",
                        transform=ax.transAxes, fontsize=7, color=INK2, va="top", linespacing=1.25)
                if k == 0:                            # heading of the pair: cell, pore, modulus
                    x0, x1, y0, y1 = b[0], b[1], b[2], b[3]
                    ax.text(0.0, 1.17, f"{lab}  ({kind} pore, {x1 - x0:.0f} × {y1 - y0:.0f} uc):  "
                            f"$E_x$ = {r['e_pub']:.1f} GPa", transform=ax.transAxes,
                            fontsize=7.5, color=INK, va="bottom", fontweight="bold")
                    if i == 0 and j == 0:             # name the grey patch once
                        ax.text(0.5 * (x0 + x1), 0.5 * (y0 + y1), "pore", ha="center", va="center",
                                fontsize=7, color="white", fontweight="bold",
                                rotation=90 if (y1 - y0) > (x1 - x0) else 0)
        axs[i, 0].set_ylabel(f"φ = {'27.60' if i == 0 else '22.77'} %\ny (uc)", linespacing=1.3)
    # one shared x label below the numbers of the bottom row
    axs[1, 1].text(1.06, -0.50, "x (uc);   tension applied along x  ↔", ha="center", va="top",
                   transform=axs[1, 1].transAxes, fontsize=7.5, color=INK)
    cb = fig.colorbar(im, ax=axs, shrink=0.75, pad=0.015, aspect=30)
    cb.ax.set_ylim(lo, vmax)                          # show only the range that occurs
    cb.set_label("Δσ$_{xx}$ (GPa) at ε$_{xx}$ = 0.5 %", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    return fig


def figure(results, out):
    """Fig 7 at its exact print width (190 mm), every text >= 7 pt."""
    font = register_font()
    print(f"  drawing Fig 7  [font: {font}]")
    save_print(build_at_print_width(build_fig7, results), out, "fig7_stress_maps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="campaign_nov2026/stress_maps folder")
    ap.add_argument("--out", help="figure folder (default: the root folder)")
    a = ap.parse_args()
    root = Path(a.root).expanduser().resolve()
    out = Path(a.out).expanduser().resolve() if a.out else root
    out.mkdir(parents=True, exist_ok=True)
    res = analyse(root)
    with (root / "stressmap_summary.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "seed", "residual_sigma_xx_GPa", "d_sigma_xx_GPa", "E_hold_GPa",
                    "E_ramp_GPa", "E_published_mean_GPa", "A_rows_crossed_GPa", "A_rows_intact_GPa",
                    "B_rows_crossed_GPa", "B_rows_intact_GPa", "A_rows_crossed_SE_GPa",
                    "A_rows_intact_SE_GPa", "B_rows_crossed_SE_GPa", "B_rows_intact_SE_GPa"])
        for r in res:
            w.writerow([r["label"], r["seed"], r["sres"], r["d_glob"], r["e_hold"], r["e_ramp"],
                        r["e_pub"], *r["share"]["A"], *r["share"]["B"],
                        *r["share_se"]["A"], *r["share_se"]["B"]])
    with (root / "stressmap_maps.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "seed", "layer", "ix", "iy", "d_sigma_xx_GPa", "mean_atoms_per_bin",
                    "SE_six_periods_GPa"])
        for r in res:
            for layer, (m, cnt) in r["maps"].items():
                for ix in range(NX):
                    for iy in range(NY):
                        w.writerow([r["label"], r["seed"], layer, ix, iy, m[ix, iy], cnt[ix, iy],
                                    r["map_se"][layer][ix, iy]])
    print("  wrote stressmap_summary.csv, stressmap_maps.csv")
    if {r["label"] for r in res} >= {"G_3x5_d3", "DES1_5x3_s3", "F_2x6_d2", "F_6x2_d2"}:
        figure(res, out)
    print("DONE")


if __name__ == "__main__":
    main()
