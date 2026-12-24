#!/usr/bin/env python3
# =============================================================================
# design_freeze_v2.py - model validation and prospective design batch of the
#                       rebuilt Paper 3 (23 porous training cells).
# -----------------------------------------------------------------------------
# Same model and same selection rule as the DES1/DES2 campaign (4 Nov 2026):
# the published four-feature Gaussian process of the repository
# (analysis/reproduce_gp.py: Matern-5/2 + white noise, standardised features),
# and a batch of two candidates chosen by Monte-Carlo expected hypervolume
# improvement (EHVI) with a Kriging-believer update. Only the training set, the
# exclusion rule and the reference point are those of the rebuilt paper.
#
# What it does, in order (nothing is written before every check has passed):
#   A  geometry   - the builder of cells.py reproduces the LAMMPS atom count of
#                   all 23 training cells (manifest + kept cells);
#   B  features   - the four GP features recomputed from the pore bounds equal
#                   those of training_paper3_24cells.csv (written by
#                   analyze_newcells.py merge);
#   C  software   - refitting the model on the original 16 cells reproduces the
#                   4 predictions frozen before Pass 7 (same GP on this Python);
#   D  hypervolume- the vectorised improvement equals the direct computation;
#   V  validation - leave-one-out and leave-one-family-out predictions for the
#                   23 cells (reported for the paper, not used for selection);
#   S  search     - every buildable pair of identical rectangular footprints with
#                   a diagonal shift, inside the training feature range, that is
#                   neither an EPJ/CMS geometry, nor a training cell, nor the
#                   x<->y transpose of either;
#   E  selection  - batch of N_BATCH by EHVI of the measured mean front
#                   (minimise kappa_z, maximise E_x) inside the region of
#                   interest kappa_z < 0.40 kappa_0, E_x > 0.40 E_0;
#   F  freeze     - only with --freeze: geometry manifest, frozen predictions,
#                   metadata and SHA-256 checksums. Refuses to overwrite.
#
# Usage (MARWAN, from ~/phase3_mech/design_nov2026):
#   python design_freeze_v2.py --repo ~/nanoporous-silicon-thermomechanical-design \
#          --newcells ~/phase3_mech/newcells_nov2026                 # preview only
#   python design_freeze_v2.py ... --freeze                          # once, before any MD
# =============================================================================
import argparse
import csv
import hashlib
import json
import math
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# -----------------------------------------------------------------------------
# DESIGN SETTINGS - part of the frozen record (the script's SHA-256 is stored
# with the predictions). Fixed on 15 Nov 2026, before any training value of the
# new cells was known; never change them after the freeze.
# -----------------------------------------------------------------------------
REF_KAPPA_FRACTION = 0.40     # region of interest: kappa_z <= 0.40 kappa_0 (>= 60 % reduction)
REF_E_FRACTION = 0.40         # and E_x >= 0.40 E_0 (same 40 % rule on stiffness)
N_BATCH = 2                   # candidates sent to MD (2 cells x 3 seeds x 2 decks = 12 runs)
N_MC = 20000                  # Monte-Carlo samples per candidate for EHVI
MC_SEED = 20261115            # fixed RNG seed -> identical EHVI on every rerun
DX_RANGE = range(1, 7)        # footprint w_x (uc)
DY_RANGE = range(1, 7)        # footprint w_y (uc)
S_RANGE = range(0, 5)         # diagonal shift d (uc)

# Pinned inputs: the published GP code and the new-cell manifest.
SHA_REPRODUCE_GP = "cb83e0045172eed32880977c31100ead8b222e81352fc7d79719c8702d933ee4"
SHA_NEWCELL_MANIFEST = "1c7f97056b1f529c95c303db13c4c237204918995400236c56aa274134066b58"

FEATS = ["phi_actual", "projected_obstruction", "orientation_chi", "shift_mag_uc"]
HERE = Path(__file__).resolve().parent
KEPT_FAMILY = "kept"


# =============================================================================
# helpers
# =============================================================================
def read_csv(path):
    with Path(path).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def features(C, g, n_remaining):
    """Release features of a cell (wx, wy, d): phi (2 decimals), O_proj, chi, shift."""
    wx, wy, d = (float(v) for v in g)
    ox, oy = max(0.0, wx - d), max(0.0, wy - d)            # overlap of A and B footprints
    return [round(100.0 * (C.N0 - n_remaining) / C.N0, 2),
            (2 * wx * wy - ox * oy) / 64.0,
            (wx - wy) / (wx + wy),
            math.hypot(d, d)]


def key(g):
    return tuple(round(float(v), 3) for v in g)


def transpose(g):
    return (g[1], g[0], g[2])


def pareto_front(points):
    """Non-dominated (kappa, E) pairs (minimise kappa, maximise E), sorted by kappa."""
    pts = np.asarray(points, float)
    keep = [(k, e) for k, e in pts
            if not np.any((pts[:, 0] <= k) & (pts[:, 1] >= e) & ((pts[:, 0] < k) | (pts[:, 1] > e)))]
    return np.array(sorted(keep)).reshape(-1, 2)


def clip_to_roi(front, ref_k, ref_e):
    return front[(front[:, 0] < ref_k) & (front[:, 1] > ref_e)]


def hv_improvement(front, k, e, ref_k, ref_e):
    """Hypervolume gained by adding (k, e) to an ROI-clipped 2-D front (vectorised).
    Copied unchanged from design_search_and_freeze.py (DES1/DES2 campaign)."""
    a = np.minimum(np.asarray(k, float), ref_k)
    b = -np.asarray(e, float)
    f1, f2 = front[:, 0], -front[:, 1]
    xs = np.concatenate([f1, [ref_k]])
    hv = np.zeros_like(a)
    for j in range(len(xs) - 1):
        h = min(f2[: j + 1].min(), -ref_e)
        lo = np.maximum(a, xs[j])
        hv += np.clip(xs[j + 1] - lo, 0, None) * np.clip(h - b, 0, None)
    width0 = np.clip((xs[0] if len(f1) else ref_k) - a, 0, None)
    hv += width0 * np.clip(-ref_e - b, 0, None)
    return hv


def hv_exact(points, ref_k, ref_e):
    f = clip_to_roi(pareto_front(points), ref_k, ref_e)
    if len(f) == 0:
        return 0.0
    k_next = np.append(f[1:, 0], ref_k)
    return float(np.sum((k_next - f[:, 0]) * (f[:, 1] - ref_e)))


def metrics(y, p, s):
    """MAE, RMSE, R^2 and the fraction of cells within 2 predictive SD."""
    y, p, s = map(np.asarray, (y, p, s))
    res = y - p
    return dict(MAE=float(np.mean(np.abs(res))), RMSE=float(np.sqrt(np.mean(res ** 2))),
                R2=float(1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)),
                within_2sd=float(np.mean(np.abs(res) <= 2 * s)))


# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Paper 3 rebuilt: model validation and design batch")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--newcells", required=True, help="~/phase3_mech/newcells_nov2026")
    ap.add_argument("--freeze", action="store_true")
    args = ap.parse_args()
    repo = Path(args.repo).expanduser().resolve()
    newc = Path(args.newcells).expanduser().resolve()
    if (HERE / "frozen_predictions_preMD.csv").exists():
        sys.exit("ALREADY FROZEN: this folder holds a frozen design record; the script does not run "
                 "again here (it would overwrite the frozen preview tables).")

    # ------------------------------------------------------------ pinned inputs
    assert sha256(repo / "analysis/reproduce_gp.py") == SHA_REPRODUCE_GP, "reproduce_gp.py differs from the release"
    assert sha256(newc / "geometry_manifest.csv") == SHA_NEWCELL_MANIFEST, "new-cell manifest changed"
    sys.path.insert(0, str(newc))
    import cells as C                                                  # noqa: E402
    sys.path.insert(0, str(repo / "analysis"))
    from reproduce_gp import model                                     # noqa: E402
    import sklearn                                                     # noqa: E402
    from sklearn.exceptions import ConvergenceWarning                  # noqa: E402
    warnings.simplefilter("ignore", ConvergenceWarning)
    print(f"[ok] pinned inputs: reproduce_gp.py (release), new-cell manifest; sklearn {sklearn.__version__}")

    # ------------------------------------------------------------ training table
    table = read_csv(newc / "training_paper3_24cells.csv")
    assert len(table) == 24, f"expected 24 rows (23 porous + pristine), found {len(table)}"
    pristine = next(r for r in table if r["role"] == "reference")
    porous = [r for r in table if r["role"] != "reference"]
    family = {}
    geom = {}
    for lab, g, fam in C.NEW:
        geom[lab], family[lab] = g, fam
    for lab, g in C.KEPT.items():
        geom[lab], family[lab] = g, KEPT_FAMILY
    labels = [r["label"] for r in porous]
    assert sorted(labels) == sorted(geom), "training cells differ from the 16 new + 7 kept cells"

    # ------------------------------------------------------------ A: geometry
    for r in porous:
        assert C.atom_count(geom[r["label"]]) == int(r["atoms"]), r["label"]
    print("[ok] A  builder reproduces the atom count of all 23 training cells")

    # ------------------------------------------------------------ B: features
    X = np.array([[float(r[f]) for f in FEATS] for r in porous])
    for r, x in zip(porous, X):
        f = features(C, geom[r["label"]], int(r["atoms"]))
        assert abs(f[0] - x[0]) < 1e-9 and np.allclose(f[1:], x[1:], atol=1e-12), (r["label"], f, x)
    print("[ok] B  features recomputed from the pore bounds equal the training table")

    # ------------------------------------------------------------ C: software
    desc = {r["label"]: r for r in read_csv(repo / "data/processed/physical_descriptors_18.csv")}
    meas = {r["label"]: r for r in read_csv(repo / "data/processed/all_18_corrected.csv")}
    p7 = read_csv(repo / "data/jobs/pass7_geometry_manifest.csv")
    p7s = {r["label"]: r for r in read_csv(repo / "data/processed/pass7_summary_all4.csv")}
    t16 = [l for l in meas if meas[l]["role"] == "training" and l != "bulk_si"]
    assert len(t16) == 16
    X16 = np.array([[float(desc[l][f]) for f in FEATS] for l in t16])
    Xp7 = np.array([features(C, KEPT_GEOM(r), int(r["expected_remaining_atoms"])) for r in p7])
    for col_m, col_f in (("kappa_z_mean_W_mK", "GP_kappa"), ("E_x_mean_GPa", "GP_E")):
        pred = model().fit(X16, np.array([float(meas[l][col_m]) for l in t16])).predict(Xp7)
        frozen = np.array([float(p7s[r["label"]][col_f]) for r in p7])
        assert np.allclose(pred, frozen, rtol=1e-6), (col_m, pred, frozen)
    print("[ok] C  refit on the original 16 cells reproduces the 4 predictions frozen before Pass 7")

    # ------------------------------------------------------------ targets
    y = {"kappa": np.array([float(r["kappa_z_mean_W_mK"]) for r in porous]),
         "E": np.array([float(r["E_x_mean_GPa"]) for r in porous])}
    k0, E0 = float(pristine["kappa_z_mean_W_mK"]), float(pristine["E_x_mean_GPa"])
    ref_k, ref_e = REF_KAPPA_FRACTION * k0, REF_E_FRACTION * E0

    # ------------------------------------------------------------ V: validation
    groups = np.array([family[l] for l in labels])
    rows_v, summary_v = [], {}
    for name in ("kappa", "E"):
        for mode in ("LOOCV", "family_holdout"):
            p, s = np.zeros(len(labels)), np.zeros(len(labels))
            for i in range(len(labels)):
                if mode == "LOOCV":
                    tr = np.arange(len(labels)) != i
                else:
                    if i != np.where(groups == groups[i])[0][0]:
                        continue                                       # each family fitted once
                    tr = groups != groups[i]
                te = ~tr
                gp = model().fit(X[tr], y[name][tr])
                mu, sd = gp.predict(X[te], return_std=True)
                p[te], s[te] = mu, sd
            summary_v[(name, mode)] = metrics(y[name], p, s)
            for l, yi, pi, si, gi in zip(labels, y[name], p, s, groups):
                rows_v.append([name, mode, l, gi, yi, pi, si])
    print("\nV  model validation on the 23 porous cells (reported, not used for selection)")
    print(f"   {'target':6s} {'mode':15s} {'MAE':>7s} {'RMSE':>7s} {'R2':>6s} {'within 2 SD':>11s}")
    for (name, mode), m in summary_v.items():
        print(f"   {name:6s} {mode:15s} {m['MAE']:7.3f} {m['RMSE']:7.3f} {m['R2']:6.3f} {100 * m['within_2sd']:10.0f} %")

    # ------------------------------------------------------------ design model
    gps = {n: model().fit(X, v) for n, v in y.items()}

    # ------------------------------------------------------------ S: search
    excluded = set()
    for g in list(C.PUBLISHED.values()) + list(geom.values()):
        excluded |= {key(g), key(transpose(g))}
    lo, hi = X.min(axis=0), X.max(axis=0)
    chi_max = np.abs(X[:, 2]).max()
    cands = []
    for wx in DX_RANGE:
        for wy in DY_RANGE:
            for d in S_RANGE:
                if d + max(wx, wy) > C.NX:                             # pore B inside the cell
                    continue
                g = (wx, wy, d)
                n = C.atom_count(g)
                f = features(C, g, n)
                in_range = (lo[0] <= f[0] <= hi[0] and lo[1] <= f[1] <= hi[1]
                            and abs(f[2]) <= chi_max + 1e-12 and f[3] <= hi[3] + 1e-12)
                cands.append(dict(g=g, N=n, feat=f, in_range=in_range, excluded=key(g) in excluded))
    pool = [c for c in cands if c["in_range"] and not c["excluded"]]
    assert pool, "no candidate left"
    Xc = np.array([c["feat"] for c in pool])
    mk, sk = gps["kappa"].predict(Xc, return_std=True)
    mE, sE = gps["E"].predict(Xc, return_std=True)
    for i, c in enumerate(pool):
        c.update(mk=mk[i], sk=sk[i], mE=mE[i], sE=sE[i])
    print(f"\n[ok] S  {len(cands)} buildable candidates; {len(pool)} inside the training range and "
          f"neither EPJ/CMS, nor training, nor their transposes")

    # ------------------------------------------------------------ D + E: selection
    front = clip_to_roi(pareto_front(np.column_stack([np.append(y["kappa"], k0), np.append(y["E"], E0)])),
                        ref_k, ref_e)
    rng_t = np.random.default_rng(1)
    for _ in range(500):
        k, e = rng_t.uniform(0.3, 1.2 * ref_k), rng_t.uniform(0.9 * ref_e, 1.1 * E0)
        direct = hv_exact(np.vstack([front, [k, e]]), ref_k, ref_e) - hv_exact(front, ref_k, ref_e)
        assert abs(direct - hv_improvement(front, [k], [e], ref_k, ref_e)[0]) < 1e-9, (k, e)
    print(f"[ok] D  hypervolume improvement checked (500 random points); region of interest "
          f"kappa_z < {ref_k:.3f} W/m/K, E_x > {ref_e:.2f} GPa; {len(front)} measured cells on the front")
    z = np.random.default_rng(MC_SEED).standard_normal((N_MC, 2))     # common random numbers
    chosen, taken = [], set()
    for pick in range(N_BATCH):
        for c in pool:
            c[f"EHVI_{pick + 1}"] = hv_improvement(front, c["mk"] + c["sk"] * z[:, 0],
                                                   c["mE"] + c["sE"] * z[:, 1], ref_k, ref_e).mean()
        ranked = sorted((c for c in pool if key(c["g"]) not in taken), key=lambda c: -c[f"EHVI_{pick + 1}"])
        best = ranked[0]
        chosen.append(best)
        taken |= {key(best["g"]), key(transpose(best["g"]))}
        print(f"\nPick {pick + 1} (top 5 by EHVI; the first is selected)")
        print("   wx wy  d   phi%   O_proj   chi    shift | kappa_GP +/- sd | E_GP +/- sd |  EHVI")
        for c in ranked[:5]:
            f = c["feat"]
            print(f"   {c['g'][0]:2d} {c['g'][1]:2d} {c['g'][2]:2d}  {f[0]:5.2f}  {f[1]:6.4f}  {f[2]:+.3f}  "
                  f"{f[3]:5.3f} |  {c['mk']:5.3f} +/- {c['sk']:4.3f} | {c['mE']:5.1f} +/- {c['sE']:3.1f} | "
                  f"{c[f'EHVI_{pick + 1}']:.4f}")
        front = clip_to_roi(pareto_front(np.vstack([front, [best["mk"], best["mE"]]])), ref_k, ref_e)

    # ------------------------------------------------------------ outputs (preview)
    with (HERE / "model_validation.csv").open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["target", "mode", "label", "family", "measured", "predicted", "predictive_sd"])
        w.writerows(rows_v)
    with (HERE / "candidates_all.csv").open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        cols = [f"EHVI_{p + 1}" for p in range(N_BATCH)]
        w.writerow(["wx", "wy", "d", "remaining_atoms", *FEATS, "in_training_range", "excluded",
                    "kappa_GP", "kappa_GP_sd", "E_GP", "E_GP_sd", *cols])
        for c in cands:
            extra = [c["mk"], c["sk"], c["mE"], c["sE"], *[c.get(k, "") for k in cols]] if "mk" in c \
                else [""] * (4 + N_BATCH)
            w.writerow([*c["g"], c["N"], *c["feat"], c["in_range"], c["excluded"], *extra])
    print("\n[ok] wrote model_validation.csv and candidates_all.csv (preview tables)")
    if not args.freeze:
        print("PREVIEW ONLY - nothing frozen. Run again with --freeze before any design MD.")
        return

    # ------------------------------------------------------------ F: freeze
    out_man, out_pred = HERE / "geometry_manifest.csv", HERE / "frozen_predictions_preMD.csv"
    for p in (out_man, out_pred):
        if p.exists():
            sys.exit(f"STOP: {p.name} already exists - refusing to replace a frozen record.")
    for p, c in enumerate(chosen, start=3):                            # DES1/DES2 exist already
        wx, wy, d = c["g"]
        c["label"] = f"DES{p}_{wx}x{wy}_s{d}"
    with out_man.open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(C.HEADER)
        for i, c in enumerate(chosen, start=1):
            w.writerow([c["label"], *[C.num(v) for v in C.bounds(c["g"])], c["N"],
                        repr(C.porosity(c["N"])), f"design_pick{i}"])
    with out_pred.open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["label", "pick", *FEATS, "GP_pred_kappa_z_W_mK", "GP_model_sd_kappa_z_W_mK",
                    "GP_pred_E_x_GPa", "GP_model_sd_E_x_GPa", "EHVI_at_selection"])
        for i, c in enumerate(chosen, start=1):
            w.writerow([c["label"], i, *c["feat"], c["mk"], c["sk"], c["mE"], c["sE"], c[f"EHVI_{i}"]])
    meta = dict(utc_generated=datetime.now(timezone.utc).isoformat(), sklearn=sklearn.__version__,
                numpy=np.__version__, training_labels=labels, features=FEATS,
                kappa_pristine=k0, E_pristine=E0,
                region_of_interest=dict(kappa_max=ref_k, E_min=ref_e, kappa_fraction=REF_KAPPA_FRACTION,
                                        E_fraction=REF_E_FRACTION),
                monte_carlo=dict(samples=N_MC, seed=MC_SEED), validation=
                {f"{n}_{m}": v for (n, m), v in summary_v.items()},
                training_table_sha256=sha256(newc / "training_paper3_24cells.csv"),
                script_sha256=sha256(__file__),
                rule="batch of 2 by Monte-Carlo EHVI of the measured mean front, Kriging believer; "
                     "candidates inside the training range, excluding EPJ/CMS and training geometries "
                     "and their x<->y transposes",
                interpretation="PROSPECTIVE GP-selected design cells, frozen before any MD")
    (HERE / "frozen_predictions_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    (HERE / "geometry_manifest.sha256").write_text(f"{sha256(out_man)}  geometry_manifest.csv\n")
    files = [out_pred, HERE / "frozen_predictions_metadata.json", out_man, HERE / "candidates_all.csv",
             HERE / "model_validation.csv", Path(__file__).resolve()]
    (HERE / "frozen_predictions.sha256").write_text("".join(f"{sha256(p)}  {p.name}\n" for p in files))
    print("\nFROZEN: geometry_manifest.csv, frozen_predictions_preMD.csv, frozen_predictions_metadata.json,")
    print("        geometry_manifest.sha256, frozen_predictions.sha256")
    for c in chosen:
        print(f"  {c['label']}: {c['N']} atoms  kappa_GP = {c['mk']:.3f} +/- {c['sk']:.3f}  "
              f"E_GP = {c['mE']:.2f} +/- {c['sE']:.2f}")


def KEPT_GEOM(r):
    """(wx, wy, d) of a Pass-7 manifest row (diagonal shift)."""
    b = [float(r[k]) for k in ("pAxlo", "pAxhi", "pAylo", "pAyhi", "pBxlo", "pBxhi", "pBylo", "pByhi")]
    return (b[1] - b[0], b[3] - b[2], b[4] - b[0])


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        sys.exit(f"CHECK FAILED: {e}")
