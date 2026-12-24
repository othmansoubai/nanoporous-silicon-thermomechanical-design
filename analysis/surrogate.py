#!/usr/bin/env python3
"""Gaussian-process surrogate of the article: validation (Table 3, S3, S4) and design (Table 2).

    python analysis/surrogate.py              # about 10 s; needs numpy and scikit-learn

1. Computes the four descriptors of Eq. (2) from the pore geometry of the 23 porous cells.
2. Tests the model by leave-one-out, family hold-out and leave-pair-out, with linear models for comparison.
3. Repeats the design step: every buildable cell with a footprint of 1-6 x 1-6 unit cells and a diagonal
   shift of 0-4 unit cells is ranked by its expected hypervolume improvement (EHVI) in the region
   kappa_z < 0.40 kappa_0, E_x > 0.40 E_0; two cells are selected.
4. Compares the selection with the predictions recorded on 3 December 2026 (design/).

Writes output/surrogate_accuracy.csv and output/surrogate_pairs.csv.
"""
import csv
import math
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.simplefilter("ignore", ConvergenceWarning)
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"

# Geometries (w_x, w_y, d) of our earlier publications: not eligible as design cells (Section 2.7)
EARLIER = [(2, 2, 2), (2.5, 2.5, 2), (3, 3, 2), (4.5, 4.5, 2), (2, 2, 0), (2, 2, 4), (4, 4, 0), (4, 4, 2),
           (3, 3, 0), (3, 3, 1), (3, 3, 3), (3, 3, 4), (2, 4, 2), (4, 2, 2), (5, 2, 2), (4, 4, 4)]
FRACTION = 0.40                       # region of interest: 0.40 of the pristine kappa_z and E_x
N_MC, MC_SEED = 20000, 20261115       # Monte Carlo samples of the EHVI, fixed random seed


# ------------------------------------------------------------------- geometry
def lattice():
    """Atoms of the pristine cell (8 x 8 x 48 unit cells), positions in unit cells."""
    basis = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0],
                      [.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]])
    grid = np.stack(np.meshgrid(np.arange(8), np.arange(8), np.arange(48), indexing="ij"), axis=-1).reshape(-1, 1, 3)
    return (grid + basis).reshape(-1, 3)


ATOMS = lattice()


def atom_count(wx, wy, d):
    """Atoms left after cutting pore A (z = 0-4, 8-12, ...) and pore B (z = 4-8, 12-16, ...), bounds included."""
    x, y, z = ATOMS.T
    cut = np.zeros(len(ATOMS), bool)
    for z0 in range(0, 48, 8):
        cut |= (x <= wx) & (y <= wy) & (z >= z0) & (z <= z0 + 4)
        cut |= (x >= d) & (x <= d + wx) & (y >= d) & (y <= d + wy) & (z >= z0 + 4) & (z <= z0 + 8)
    return len(ATOMS) - int(cut.sum())


def descriptors(wx, wy, d):
    """Porosity (%), projected obstruction, orientation, shift."""
    overlap = max(0.0, wx - d) * max(0.0, wy - d)
    return [round(100.0 * (len(ATOMS) - atom_count(wx, wy, d)) / len(ATOMS), 2),
            (2 * wx * wy - overlap) / 64.0, (wx - wy) / (wx + wy), math.hypot(d, d)]


# --------------------------------------------------------------------- models
def gp():
    kernel = ConstantKernel(1.0, (0.01, 100.0)) * Matern(1.0, (0.1, 100.0), nu=2.5) + WhiteKernel(0.01, (1e-4, 1.0))
    return make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=42))


def ols():
    return make_pipeline(StandardScaler(), LinearRegression())


def cross_validate(make_model, X, y, groups, log=False):
    """Predictions (and their SD for a GP) of every cell by models fitted without its group."""
    p, s = np.zeros(len(y)), np.full(len(y), np.nan)
    for g in dict.fromkeys(groups):
        te = np.array([v == g for v in groups])
        m = make_model().fit(X[~te], np.log(y[~te]) if log else y[~te])
        if make_model is gp:
            p[te], s[te] = m.predict(X[te], return_std=True)
        else:
            p[te] = np.exp(m.predict(X[te])) if log else m.predict(X[te])
    return p, s


# --------------------------------------------------------------------- design
def front(points, k_ref, e_ref):
    """Non-dominated points (low kappa_z, high E_x) inside the region of interest, sorted by kappa_z."""
    keep = [(k, e) for k, e in points if k < k_ref and e > e_ref
            and not any(a <= k and b >= e and (a < k or b > e) for a, b in points)]
    return np.array(sorted(keep)).reshape(-1, 2)


def gain(f, k, e, k_ref, e_ref):
    """Hypervolume gained by adding the points (k, e) to the front f."""
    k, e = np.minimum(k, k_ref), np.maximum(e, e_ref)
    edges = np.concatenate([[-np.inf], f[:, 0], [k_ref]])
    level = np.concatenate([[e_ref], np.maximum.accumulate(f[:, 1])]) if len(f) else np.array([e_ref])
    total = np.zeros_like(k)
    for lo, hi, top in zip(edges[:-1], edges[1:], level):
        total += np.clip(hi - np.maximum(k, lo), 0, None) * np.clip(e - top, 0, None)
    return total


def select(X, y, pool, Xc, k_ref, e_ref, pristine):
    """Two design cells by EHVI; the first one enters the front with its predicted mean before the second."""
    normal = np.random.default_rng(MC_SEED).standard_normal((N_MC, 2))
    mk, sk = gp().fit(X, y["kappa_z"]).predict(Xc, return_std=True)
    me, se = gp().fit(X, y["E_x"]).predict(Xc, return_std=True)
    pts = [tuple(v) for v in np.column_stack([y["kappa_z"], y["E_x"]])] + [pristine]
    f, taken, picks = front(pts, k_ref, e_ref), set(), []
    for _ in range(2):
        ehvi = np.array([gain(f, mk[i] + sk[i] * normal[:, 0], me[i] + se[i] * normal[:, 1], k_ref, e_ref).mean()
                         for i in range(len(pool))])
        best = next(i for i in np.argsort(-ehvi, kind="stable") if pool[i] not in taken)
        picks.append(dict(cell=pool[best], kappa=(mk[best], sk[best]), E=(me[best], se[best]), ehvi=ehvi[best]))
        wx, wy, d = pool[best]
        taken |= {(wx, wy, d), (wy, wx, d)}
        f = front([tuple(v) for v in f] + [(mk[best], me[best])], k_ref, e_ref)
    return picks


def table(path):
    with open(path, newline="", encoding="utf8") as fh:
        return list(csv.DictReader(fh))


def write(name, header, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote output/{name}")


def main():
    cells = table(ROOT / "data/cells.csv")
    pristine = next(r for r in cells if r["label"] == "bulk_si")
    porous = [r for r in cells if r["label"] != "bulk_si"]
    names = [r["label"] for r in porous]
    geom = [(float(r["pAxhi"]), float(r["pAyhi"]), float(r["pBxlo"])) for r in porous]      # w_x, w_y, d

    # ---- descriptors from the geometry
    X = np.array([descriptors(*g) for g in geom])
    listed = np.array([[float(r[k]) for k in ("phi_actual", "projected_obstruction", "orientation_chi", "shift_mag_uc")]
                       for r in porous])
    assert all(atom_count(*g) == int(r["atoms"]) for g, r in zip(geom, porous)) and np.allclose(X, listed, atol=1e-9)
    print("[ok] atom counts and descriptors of the 23 porous cells recomputed from their geometry")

    y = {"kappa_z": np.array([float(r["kappa_z_mean_W_mK"]) for r in porous]),
         "E_x": np.array([float(r["E_x_mean_GPa"]) for r in porous])}
    family = [n[0] if n[1] == "_" else "K" for n in names]                                # E, F, G, H; K: INV1, ORI, DES
    pairs = [(i, j) for i, a in enumerate(geom) for j, b in enumerate(geom) if a[0] < a[1] and b == (a[1], a[0], a[2])]
    pair_id = list(range(len(names)))
    for tall, wide in pairs:
        pair_id[wide] = pair_id[tall]
    tests = {"leave-one-out": list(range(len(names))), "family hold-out": family, "leave-pair-out": pair_id}

    # ---- accuracy (Tables 3 and S3)
    phi, op, chi, shift = X.T
    free = 1 - np.array([g[1] for g in geom]) / 8                                         # rows that no pore crosses
    symmetric = np.column_stack([phi, op, np.abs(chi), shift])
    models = [("kappa_z", "GP, Eq. (2)", gp, X, False), ("kappa_z", "GP, |chi| for chi", gp, symmetric, False),
              ("kappa_z", "Linear: phi", ols, X[:, :1], False), ("kappa_z", "Linear: phi, O_proj", ols, X[:, :2], False),
              ("kappa_z", "Linear, ln kappa_z: phi", ols, X[:, :1], True),
              ("kappa_z", "Linear, ln kappa_z: phi, O_proj", ols, X[:, :2], True),
              ("kappa_z", "Linear, ln kappa_z: phi, O_proj, d", ols, X[:, [0, 1, 3]], True),
              ("E_x", "GP, Eq. (2)", gp, X, False), ("E_x", "GP, Eq. (2) and 1 - w_y/8", gp, np.column_stack([X, free]), False),
              ("E_x", "Linear: phi", ols, X[:, :1], False), ("E_x", "Linear: phi, 1 - w_y/8", ols, np.column_stack([phi, free]), False)]
    rows = []
    print(f"\n{'':8s}{'model':36s}{'test':17s}{'MAE':>7s}{'R2':>7s}  within 1 and 2 SD")
    for prop, text, make_model, Xm, log in models:
        for test, groups in tests.items():
            p, s = cross_validate(make_model, Xm, y[prop], groups, log)
            r = y[prop] - p
            mae, r2 = np.mean(np.abs(r)), 1 - np.sum(r ** 2) / np.sum((y[prop] - y[prop].mean()) ** 2)
            n1, n2 = (int(np.sum(np.abs(r) <= c * s)) if make_model is gp else "" for c in (1, 2))
            rows.append([prop, text, test, mae, r2, n1, n2])
            print(f"{prop:8s}{text:36s}{test:17s}{mae:7.3f}{r2:7.3f}  {n1} {n2}")
    write("surrogate_accuracy.csv", ["property", "model", "test", "MAE", "R2", "within_1SD", "within_2SD"], rows)

    # ---- both members of each pair (Table S4)
    p, s = gp().fit(X, y["kappa_z"]).predict(X, return_std=True)
    k = y["kappa_z"]
    write("surrogate_pairs.csv", ["tall", "wide", "MD_wide_vs_tall_pct", "GP_tall", "GP_tall_SD", "GP_wide", "GP_wide_SD", "GP_wide_vs_tall_pct"],
          [[names[t], names[w], 100 * (k[w] / k[t] - 1), p[t], s[t], p[w], s[w], 100 * (p[w] / p[t] - 1)] for t, w in pairs])

    # ---- design (Table 2)
    k_ref, e_ref = FRACTION * float(pristine["kappa_z_mean_W_mK"]), FRACTION * float(pristine["E_x_mean_GPa"])
    known = {g for a, b, d in EARLIER + geom for g in ((a, b, d), (b, a, d))}
    pool, Xc = [], []
    for wx in range(1, 7):
        for wy in range(1, 7):
            for d in range(5):
                if d + max(wx, wy) <= 8 and (wx, wy, d) not in known:
                    f = descriptors(wx, wy, d)
                    if (phi.min() <= f[0] <= phi.max() and op.min() <= f[1] <= op.max()
                            and abs(f[2]) <= np.abs(chi).max() + 1e-12 and shift.min() <= f[3] <= shift.max() + 1e-12):
                        pool.append((wx, wy, d))
                        Xc.append(f)
    picks = select(X, y, pool, np.array(Xc), k_ref, e_ref,
                   (float(pristine["kappa_z_mean_W_mK"]), float(pristine["E_x_mean_GPa"])))
    print(f"\n{len(pool)} eligible cells; region of interest kappa_z < {k_ref:.3f} W/m/K, E_x > {e_ref:.2f} GPa")
    same = True
    for pick, rec in zip(picks, table(ROOT / "design/frozen_predictions_preMD.csv")):
        wx, wy, d = pick["cell"]
        print(f"  {rec['label'][:4]}: {wx} x {wy}, d = {d}   kappa_z {pick['kappa'][0]:.3f} +/- {pick['kappa'][1]:.3f} W/m/K   "
              f"E_x {pick['E'][0]:.2f} +/- {pick['E'][1]:.2f} GPa   EHVI {pick['ehvi']:.3f}")
        same &= rec["label"][5:] == f"{wx}x{wy}_s{d}"
        for v, c in ((pick["kappa"][0], "GP_pred_kappa_z_W_mK"), (pick["kappa"][1], "GP_model_sd_kappa_z_W_mK"),
                     (pick["E"][0], "GP_pred_E_x_GPa"), (pick["E"][1], "GP_model_sd_E_x_GPa"), (pick["ehvi"], "EHVI_at_selection")):
            same &= abs(v / float(rec[c]) - 1) < 1e-5
    print("[ok] same cells and same predictions as recorded on 3 December 2026" if same
          else "[FAIL] the selection differs from the recorded one")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
