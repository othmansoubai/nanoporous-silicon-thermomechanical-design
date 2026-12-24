#!/usr/bin/env python3
# =============================================================================
# p3_posthoc_surrogate.py - post-hoc checks of the Paper 3 surrogate
# -----------------------------------------------------------------------------
# POST HOC. Nothing here changes the frozen design record of 3 Dec 2026: the
# script only READS the frozen folder, verifies its checksums, and writes its
# own outputs to a separate folder (--out). No MD is run.
#
# Questions answered:
#   B  baselines  - does the GP beat simple regressions under the same
#                   leave-one-out (LOOCV) and family hold-out tests?
#   P  pairs      - the kappa model sees the SIGN of chi, so it can predict
#                   different kappa_z for the two members of an x<->y pair,
#                   which symmetry forbids. How large are these differences?
#   M  |chi|      - validation of a kappa model that uses |chi| (symmetric by
#                   construction), with the counts within 1 and 2 sigma.
#   R  re-ranking - with that symmetric kappa model, would EHVI still have
#                   selected DES3 and DES4?
#
# Checks before any analysis (the script stops if one fails):
#   P0  pinned files: frozen design script and frozen predictions (SHA-256),
#       training table (md5), published GP code and new-cell manifest (SHA-256)
#   R1  the frozen selection is reproduced: same two picks, same GP means and
#       SDs and same EHVI as frozen_predictions_preMD.csv
#   R2  the frozen validation is reproduced: every LOOCV and family hold-out
#       prediction and SD of model_validation.csv
#   L   the load-path fraction of the table equals 1 - w_y/8 of every cell
# Self-tests on synthetic data:
#   T1  a GP on |chi| predicts identical values for chi and -chi
#   T2  ordinary least squares recovers an exactly linear target (LOOCV MAE ~ 0)
#   T3  the hypervolume improvement of the frozen script equals the direct
#       difference of hypervolumes (200 random points)
#   T4  the pair finder returns exactly the planted x<->y pairs
#
# Usage (MARWAN login node, analysis environment):
#   python p3_posthoc_surrogate.py --design ~/phase3_mech/design_nov2026 \
#       --repo ~/nanoporous-silicon-thermomechanical-design \
#       --newcells ~/phase3_mech/newcells_nov2026 \
#       --out ~/phase3_mech/posthoc_dec2026/surrogate
# Writes: summary.txt, baselines.csv, pairs.csv, reranking.csv in --out.
# =============================================================================
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- pinned files
SHA_FROZEN_SCRIPT = "065106197fb3eb546f7affc91671a13a779a5e661ba862cdedbe07977d5bd585"
SHA_FROZEN_PRED = "646f30ea1de60479fd18655dee2f601f145904f3cc1a3e4dc7935af92cd747c1"
SHA_FROZEN_VALID = "65d5a13f8c3a9c3fa46e7b22afcb4b6434cdcefb4bfc2a4dd2d0c8b5dd325a46"
SHA_REPRODUCE_GP = "cb83e0045172eed32880977c31100ead8b222e81352fc7d79719c8702d933ee4"
SHA_NEWCELL_MANIFEST = "1c7f97056b1f529c95c303db13c4c237204918995400236c56aa274134066b58"
MD5_TABLE = "59b31d9c01a58982511e1b138ae0c3f0"

# Tolerances for R1/R2. On the Python environment of the freeze the agreement
# is exact; a different scikit-learn version can change the last digits only.
REL_TOL = 1e-5
FEATS = ["phi_actual", "projected_obstruction", "orientation_chi", "shift_mag_uc"]


# ============================================================================ helpers
def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def read_csv(p):
    with Path(p).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def fail(msg):
    sys.exit(f"CHECK FAILED: {msg}")


def metrics(y, p, s=None):
    """MAE, RMSE, R2 and (if SDs are given) the counts within 1 and 2 SD."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    r = y - p
    out = dict(n=len(y), MAE=float(np.mean(np.abs(r))), RMSE=float(np.sqrt(np.mean(r ** 2))),
               R2=float(1 - np.sum(r ** 2) / np.sum((y - y.mean()) ** 2)))
    if s is not None:
        s = np.asarray(s, float)
        out.update(within_1sd=int(np.sum(np.abs(r) <= s)), within_2sd=int(np.sum(np.abs(r) <= 2 * s)))
    return out


def cross_validate(make_model, X, y, groups, mode, log_target=False, want_sd=False):
    """Cross-validated predictions (and SDs for GP models). mode "LOOCV": one
    cell per fold; any other mode: one fold per distinct value of `groups`
    (families, or x<->y pairs held out together).
    Each fold refits a fresh model; for a log target the prediction is exp(.)."""
    n = len(y)
    p, s = np.zeros(n), np.zeros(n)
    if mode == "LOOCV":
        groups = np.arange(n)
    folds = [groups != g for g in dict.fromkeys(groups.tolist())]
    for tr in folds:
        te = ~tr
        m = make_model()
        m.fit(X[tr], np.log(y[tr]) if log_target else y[tr])
        if want_sd:
            mu, sd = m.predict(X[te], return_std=True)
            p[te], s[te] = mu, sd
        else:
            mu = m.predict(X[te])
            p[te] = np.exp(mu) if log_target else mu
    return p, (s if want_sd else None)


def find_pairs(labels, atoms, chi):
    """x<->y pairs: same atom count, chi of equal magnitude and opposite sign."""
    pairs = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if atoms[i] == atoms[j] and chi[i] != 0 and abs(chi[i] + chi[j]) < 1e-12:
                pairs.append((i, j) if chi[i] < 0 else (j, i))          # (tall, wide)
    return pairs


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================ self-tests
def self_tests(F, gp_model, ols_model):
    rng = np.random.default_rng(7)
    # T1: GP on |chi| is symmetric under chi -> -chi
    Xs = np.column_stack([rng.uniform(5, 45, 20), rng.uniform(0, 0.7, 20),
                          rng.uniform(-0.6, 0.6, 20), rng.uniform(0, 5.7, 20)])
    ys = 6 - 0.1 * Xs[:, 0] - 3 * Xs[:, 1] + 0.3 * np.abs(Xs[:, 2])
    Xa = Xs.copy()
    Xa[:, 2] = np.abs(Xa[:, 2])
    m = gp_model().fit(Xa, ys)
    q = Xs[:5].copy()
    q_plus, q_minus = q.copy(), q.copy()
    q_plus[:, 2], q_minus[:, 2] = np.abs(q[:, 2]), np.abs(-q[:, 2])
    if not np.allclose(m.predict(q_plus), m.predict(q_minus), rtol=0, atol=1e-12):
        fail("T1 |chi| model not symmetric")
    print("[ok] T1 a GP on |chi| gives identical predictions for chi and -chi")
    # T2: OLS recovers an exactly linear target
    yl = 2.0 + 0.5 * Xs[:, 0] - 1.5 * Xs[:, 1]
    p, _ = cross_validate(ols_model, Xs[:, :2], yl, None, "LOOCV")
    if np.max(np.abs(p - yl)) > 1e-8:
        fail("T2 OLS does not recover a linear target")
    print("[ok] T2 least squares recovers an exactly linear target (LOOCV error < 1e-8)")
    # T3: hypervolume improvement (frozen code) = direct difference
    front = F.clip_to_roi(F.pareto_front(np.array([[1.0, 50.0], [2.0, 65.0], [3.5, 72.0]])), 4.3, 39.0)
    for _ in range(200):
        k, e = rng.uniform(0.3, 5.0), rng.uniform(35.0, 95.0)
        direct = F.hv_exact(np.vstack([front, [k, e]]), 4.3, 39.0) - F.hv_exact(front, 4.3, 39.0)
        if abs(direct - F.hv_improvement(front, [k], [e], 4.3, 39.0)[0]) > 1e-9:
            fail("T3 hypervolume improvement")
    print("[ok] T3 hypervolume improvement equals the direct difference (200 random points)")
    # T4: pair finder
    lab = ["a", "b", "c", "d", "e", "f"]
    atoms = [100, 100, 100, 90, 90, 80]
    chi = [-0.2, 0.2, 0.0, 0.5, -0.5, 0.3]
    got = sorted((lab[i], lab[j]) for i, j in find_pairs(lab, atoms, chi))
    if got != [("a", "b"), ("e", "d")]:
        fail(f"T4 pair finder: {got}")
    print("[ok] T4 the pair finder returns exactly the planted pairs")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description="Paper 3: post-hoc surrogate checks")
    ap.add_argument("--design", required=True, help="frozen folder ~/phase3_mech/design_nov2026")
    ap.add_argument("--repo", required=True, help="~/nanoporous-silicon-thermomechanical-design")
    ap.add_argument("--newcells", required=True, help="~/phase3_mech/newcells_nov2026")
    ap.add_argument("--out", required=True, help="new output folder (never the frozen folder)")
    a = ap.parse_args()
    design = Path(a.design).expanduser().resolve()
    repo = Path(a.repo).expanduser().resolve()
    newc = Path(a.newcells).expanduser().resolve()
    out = Path(a.out).expanduser().resolve()
    if out == design or design in out.parents:
        fail("--out must not be inside the frozen design folder")

    # ------------------------------------------------------------ P0 pinned files
    pins = [(design / "design_freeze_v2.py", SHA_FROZEN_SCRIPT, sha256),
            (design / "frozen_predictions_preMD.csv", SHA_FROZEN_PRED, sha256),
            (design / "model_validation.csv", SHA_FROZEN_VALID, sha256),
            (repo / "analysis/reproduce_gp.py", SHA_REPRODUCE_GP, sha256),
            (newc / "geometry_manifest.csv", SHA_NEWCELL_MANIFEST, sha256),
            (newc / "training_paper3_24cells.csv", MD5_TABLE, md5)]
    for path, want, h in pins:
        if not path.is_file():
            fail(f"P0 missing file {path}")
        if h(path) != want:
            fail(f"P0 {path.name} differs from the pinned file")
    print("[ok] P0 frozen design script, frozen predictions and validation, published GP code,")
    print("        new-cell manifest and training table are the pinned files")

    # ------------------------------------------------------------ imports
    F = load_module(design / "design_freeze_v2.py", "design_freeze_v2_frozen")   # helpers only
    sys.path.insert(0, str(newc))
    import cells as C                                                          # noqa: E402
    sys.path.insert(0, str(repo / "analysis"))
    from reproduce_gp import model as gp_model                                 # noqa: E402
    import sklearn                                                             # noqa: E402
    from sklearn.exceptions import ConvergenceWarning                          # noqa: E402
    from sklearn.linear_model import LinearRegression                          # noqa: E402
    from sklearn.pipeline import make_pipeline                                 # noqa: E402
    from sklearn.preprocessing import StandardScaler                           # noqa: E402
    warnings.simplefilter("ignore", ConvergenceWarning)
    ols_model = lambda: make_pipeline(StandardScaler(), LinearRegression())    # noqa: E731
    print(f"     scikit-learn {sklearn.__version__}, numpy {np.__version__}")

    self_tests(F, gp_model, ols_model)

    # ------------------------------------------------------------ data (as the frozen script)
    table = read_csv(newc / "training_paper3_24cells.csv")
    pristine = next(r for r in table if r["role"] == "reference")
    porous = [r for r in table if r["role"] != "reference"]
    geom, family = {}, {}
    for lab, g, fam in C.NEW:
        geom[lab], family[lab] = g, fam
    for lab, g in C.KEPT.items():
        geom[lab], family[lab] = g, F.KEPT_FAMILY
    labels = [r["label"] for r in porous]
    X = np.array([[float(r[f]) for f in FEATS] for r in porous])
    y = {"kappa": np.array([float(r["kappa_z_mean_W_mK"]) for r in porous]),
         "E": np.array([float(r["E_x_mean_GPa"]) for r in porous])}
    atoms = [int(r["atoms"]) for r in porous]
    lpf = np.array([float(r["load_path_fraction"]) for r in porous])
    groups = np.array([family[l] for l in labels])
    k0, E0 = float(pristine["kappa_z_mean_W_mK"]), float(pristine["E_x_mean_GPa"])
    ref_k, ref_e = F.REF_KAPPA_FRACTION * k0, F.REF_E_FRACTION * E0

    # L: load-path fraction = 1 - w_y/8 (w_y = footprint height of the cell)
    for l, v in zip(labels, lpf):
        if abs(v - (1 - geom[l][1] / C.NY)) > 1e-12:
            fail(f"L load-path fraction of {l}: {v} vs 1 - w_y/8 = {1 - geom[l][1] / C.NY}")
    print("[ok] L  load-path fraction of the table = 1 - w_y/8 for all 23 cells")

    # ------------------------------------------------------------ R2 frozen validation
    fv = read_csv(design / "model_validation.csv")
    worst = 0.0
    for name in ("kappa", "E"):
        for mode in ("LOOCV", "family_holdout"):
            p, s = cross_validate(gp_model, X, y[name], groups, mode, want_sd=True)
            ref = {r["label"]: r for r in fv if r["target"] == name and r["mode"] == mode}
            for l, pi, si in zip(labels, p, s):
                worst = max(worst, abs(pi / float(ref[l]["predicted"]) - 1),
                            abs(si / float(ref[l]["predictive_sd"]) - 1))
    if worst > REL_TOL:
        fail(f"R2 frozen validation not reproduced (max rel. diff {worst:.1e})")
    print(f"[ok] R2 all 92 frozen validation predictions and SDs reproduced (max rel. diff {worst:.1e})")

    # ------------------------------------------------------------ candidate pool (frozen rule)
    excluded = set()
    for g in list(C.PUBLISHED.values()) + list(geom.values()):
        excluded |= {F.key(g), F.key(F.transpose(g))}
    lo, hi = X.min(axis=0), X.max(axis=0)
    chi_max = np.abs(X[:, 2]).max()
    pool = []
    for wx in F.DX_RANGE:
        for wy in F.DY_RANGE:
            for d in F.S_RANGE:
                if d + max(wx, wy) > C.NX:
                    continue
                g = (wx, wy, d)
                n = C.atom_count(g)
                f = F.features(C, g, n)
                in_range = (lo[0] <= f[0] <= hi[0] and lo[1] <= f[1] <= hi[1]
                            and abs(f[2]) <= chi_max + 1e-12 and f[3] <= hi[3] + 1e-12)
                if in_range and F.key(g) not in excluded:
                    pool.append(dict(g=g, N=n, feat=np.array(f)))
    Xc = np.array([c["feat"] for c in pool])
    front0 = F.clip_to_roi(F.pareto_front(np.column_stack([np.append(y["kappa"], k0),
                                                           np.append(y["E"], E0)])), ref_k, ref_e)
    zmc = np.random.default_rng(F.MC_SEED).standard_normal((F.N_MC, 2))    # common random numbers

    def select(feat_kappa, first_pick=None):
        """EHVI batch of the frozen rule. feat_kappa maps a feature matrix to the
        kappa-model inputs (identity = frozen model; |chi| = symmetric model).
        first_pick: force the first pick (to rank the second pick after DES3)."""
        gk = gp_model().fit(feat_kappa(X), y["kappa"])
        gE = gp_model().fit(X, y["E"])
        mk, sk = gk.predict(feat_kappa(Xc), return_std=True)
        mE, sE = gE.predict(Xc, return_std=True)
        front, taken, picks = front0.copy(), set(), []
        for pick in range(F.N_BATCH):
            ehvi = np.array([F.hv_improvement(front, mk[i] + sk[i] * zmc[:, 0],
                                              mE[i] + sE[i] * zmc[:, 1], ref_k, ref_e).mean()
                             for i in range(len(pool))])
            order = [i for i in np.argsort(-ehvi, kind="stable") if F.key(pool[i]["g"]) not in taken]
            best = order[0]
            if pick == 0 and first_pick is not None:
                best = next(i for i in range(len(pool)) if pool[i]["g"] == first_pick)
            picks.append(dict(pick=pick + 1, best=best, order=order, ehvi=ehvi,
                              mk=mk, sk=sk, mE=mE, sE=sE))
            taken |= {F.key(pool[best]["g"]), F.key(F.transpose(pool[best]["g"]))}
            front = F.clip_to_roi(F.pareto_front(np.vstack([front, [mk[best], mE[best]]])), ref_k, ref_e)
        return picks

    ident = lambda Z: Z                                                         # noqa: E731
    def abs_chi(Z):
        Z = np.array(Z, float).copy()
        Z[:, 2] = np.abs(Z[:, 2])
        return Z

    # ------------------------------------------------------------ R1 frozen selection
    frozen = read_csv(design / "frozen_predictions_preMD.csv")
    picks = select(ident)
    worst = 0.0
    for pk, fr in zip(picks, frozen):
        i = pk["best"]
        lab = f"DES{pk['pick'] + 2}_{pool[i]['g'][0]}x{pool[i]['g'][1]}_s{pool[i]['g'][2]}"
        if lab != fr["label"]:
            fail(f"R1 pick {pk['pick']}: {lab} instead of {fr['label']}")
        for mine, col in ((pk["mk"][i], "GP_pred_kappa_z_W_mK"), (pk["sk"][i], "GP_model_sd_kappa_z_W_mK"),
                          (pk["mE"][i], "GP_pred_E_x_GPa"), (pk["sE"][i], "GP_model_sd_E_x_GPa"),
                          (pk["ehvi"][i], "EHVI_at_selection")):
            worst = max(worst, abs(mine / float(fr[col]) - 1))
    if worst > REL_TOL:
        fail(f"R1 frozen predictions/EHVI not reproduced (max rel. diff {worst:.1e})")
    print(f"[ok] R1 frozen selection reproduced: {frozen[0]['label']}, {frozen[1]['label']} "
          f"(max rel. diff {worst:.1e}); {len(pool)} eligible candidates")

    # ============================================================ analyses
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say("\n" + "=" * 78)
    say("POST HOC - surrogate checks (the frozen record is unchanged)")
    say("=" * 78)

    # ---------------------------------------------------- B baselines + M |chi|
    phi, Op, chi, dsh = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    pairs = find_pairs(labels, atoms, chi)
    if len(pairs) != 8:
        fail(f"P expected 8 x<->y pairs, found {len(pairs)}")
    pair_groups = np.arange(len(labels))            # leave-pair-out: both members held out together
    for t, w in pairs:
        pair_groups[w] = pair_groups[t]
    cv_groups = {"LOOCV": None, "family_holdout": groups, "leave_pair_out": pair_groups}
    models = [
        ("kappa", "GP, Eq.(2) descriptors (paper)", X, False, gp_model, True),
        ("kappa", "GP with |chi| (symmetric)", abs_chi(X), False, gp_model, True),
        ("kappa", "OLS on phi", phi[:, None], False, ols_model, False),
        ("kappa", "OLS on phi, O_proj", np.column_stack([phi, Op]), False, ols_model, False),
        ("kappa", "OLS of ln kappa on phi", phi[:, None], True, ols_model, False),
        ("kappa", "OLS of ln kappa on phi, O_proj", np.column_stack([phi, Op]), True, ols_model, False),
        ("kappa", "OLS of ln kappa on phi, O_proj, d", np.column_stack([phi, Op, dsh]), True, ols_model, False),
        ("E", "GP, Eq.(2) descriptors (paper)", X, False, gp_model, True),
        ("E", "OLS on phi", phi[:, None], False, ols_model, False),
        ("E", "OLS on phi, 1 - w_y/8 (post hoc)", np.column_stack([phi, lpf]), False, ols_model, False),
        ("E", "GP + 1 - w_y/8 (post hoc)", np.column_stack([X, lpf]), False, gp_model, True),
    ]
    say("\nB/M  cross-validated accuracy, n = 23 (kappa in W/m/K, E in GPa)")
    say(f"   {'target':6s} {'model':36s} {'mode':15s} {'MAE':>7s} {'RMSE':>7s} {'R2':>6s} {'<=1sd':>6s} {'<=2sd':>6s}")
    rows_b = []
    for name, desc, Xm, logt, mk_, sd in models:
        for mode in ("LOOCV", "family_holdout", "leave_pair_out"):
            p, s = cross_validate(mk_, Xm, y[name], cv_groups[mode], mode, log_target=logt, want_sd=sd)
            m = metrics(y[name], p, s)
            w1 = f"{m['within_1sd']:6d}" if sd else f"{'-':>6s}"
            w2 = f"{m['within_2sd']:6d}" if sd else f"{'-':>6s}"
            say(f"   {name:6s} {desc:36s} {mode:15s} {m['MAE']:7.3f} {m['RMSE']:7.3f} {m['R2']:6.3f} {w1} {w2}")
            rows_b.append([name, desc, mode, m["MAE"], m["RMSE"], m["R2"],
                           m.get("within_1sd", ""), m.get("within_2sd", "")])
    say("   Notes: leave_pair_out withholds both members of an x<->y pair together; it is the fair")
    say("   test of the |chi| model, whose inputs are identical for the two members (in LOOCV and")
    say("   family hold-out the symmetric twin of a withheld cell can stay in the training set).")
    say("   1 - w_y/8 was identified after the data were seen; no CV accounts for that choice.")
    say("   The ln-kappa models are back-transformed with exp().")

    # ---------------------------------------------------- P pairs
    gk_s = gp_model().fit(X, y["kappa"])
    gk_a = gp_model().fit(abs_chi(X), y["kappa"])
    ps, ss = gk_s.predict(X, return_std=True)
    pa, sa = gk_a.predict(abs_chi(X), return_std=True)
    say("\nP    kappa predicted for both members of each x<->y pair (models fitted on all 23 cells)")
    say(f"   {'tall':16s} {'wide':16s} {'MD wide/tall':>13s} | {'GP sign(chi): wide/tall':>24s} {'sd':>6s} | "
        f"{'GP |chi|':>8s}")
    rows_p, worst_s = [], 0.0
    for t, w in sorted(pairs, key=lambda ij: X[ij[0], 0]):
        md_r = y["kappa"][w] / y["kappa"][t] - 1
        gs_r = ps[w] / ps[t] - 1
        ga_r = pa[w] / pa[t] - 1
        worst_s = max(worst_s, abs(gs_r))
        say(f"   {labels[t]:16s} {labels[w]:16s} {100 * md_r:+12.1f} % | {ps[t]:6.3f} -> {ps[w]:6.3f} "
            f"({100 * gs_r:+5.1f} %) {ss[w]:6.3f} | {100 * ga_r:+7.1f} %")
        rows_p.append([labels[t], labels[w], y["kappa"][t], y["kappa"][w], ps[t], ps[w], ss[t], ss[w],
                       pa[t], pa[w]])
    say(f"   largest |wide/tall - 1| of the sign(chi) model: {100 * worst_s:.1f} % "
        "(symmetry requires 0; the |chi| model gives 0 by construction)")

    # ---------------------------------------------------- R re-ranking with |chi|
    say("\nR    EHVI selection repeated with the symmetric kappa model (E model unchanged)")
    rows_r = []
    variants = [("frozen model (sign chi)", picks), ("kappa model with |chi|", select(abs_chi))]
    if pool[variants[1][1][0]["best"]]["g"] != (5, 4, 3):                 # rank DES4 after DES3 as well
        variants.append(("|chi|, second pick after DES3", select(abs_chi, first_pick=(5, 4, 3))))
    for tag, pk_list in variants:
        say(f"   {tag}:")
        for pk in pk_list:
            say(f"     pick {pk['pick']}: rank  wx wy  d   phi%    kappa_GP +/- sd    E_GP +/- sd    EHVI")
            for r_, i in enumerate(pk["order"][:5], start=1):
                c = pool[i]
                flag = " <- selected" if i == pk["best"] else ""
                say(f"              {r_:4d}  {c['g'][0]:2d} {c['g'][1]:2d} {c['g'][2]:2d}  {c['feat'][0]:5.2f}  "
                    f"{pk['mk'][i]:6.3f} +/- {pk['sk'][i]:5.3f}  {pk['mE'][i]:5.1f} +/- {pk['sE'][i]:3.1f}  "
                    f"{pk['ehvi'][i]:.4f}{flag}")
            for g, name in (((5, 4, 3), "DES3"), ((3, 2, 3), "DES4")):
                i = next(j for j in range(len(pool)) if pool[j]["g"] == g)
                rank = pk["order"].index(i) + 1 if i in pk["order"] else None
                rtxt = f"rank {rank}" if rank else "already picked"
                say(f"              {name} ({g[0]}x{g[1]}, d = {g[2]}): {rtxt}, EHVI {pk['ehvi'][i]:.4f}")
                rows_r.append([tag, pk["pick"], name, rank, pk["ehvi"][i], pk["mk"][i], pk["sk"][i]])

    # ---------------------------------------------------- outputs
    def write(name, header, rows):
        with (out / name).open("w", newline="", encoding="utf8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
    write("baselines.csv", ["target", "model", "mode", "MAE", "RMSE", "R2", "within_1sd", "within_2sd"], rows_b)
    write("pairs.csv", ["tall", "wide", "MD_kappa_tall", "MD_kappa_wide", "GPsign_tall", "GPsign_wide",
                        "GPsign_sd_tall", "GPsign_sd_wide", "GPabs_tall", "GPabs_wide"], rows_p)
    write("reranking.csv", ["model", "pick", "cell", "rank", "EHVI", "kappa_GP", "kappa_GP_sd"], rows_r)
    meta = dict(sklearn=sklearn.__version__, numpy=np.__version__,
                inputs={p.name: h(p) for p, _, h in pins},
                note="POST HOC: frozen design record of 3 Dec 2026 read only, not changed")
    (out / "summary.txt").write_text("\n".join(lines) + "\n\n" + json.dumps(meta, indent=2) + "\n",
                                     encoding="utf8")
    print(f"\nwrote summary.txt, baselines.csv, pairs.csv, reranking.csv in {out}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
