#!/usr/bin/env python3
# =============================================================================
# elastic_0K_tersoff.py - C11, C12 and E_[100] of pristine Si at 0 K with the
#   Tersoff T3 potential (SiCGe.tersoff, element Si(C); second-potential check,
#   review item A3). Adapted from elastic_0K.py: only the pinned file, the
#   expected lattice constant and check E5 differ. Reads log.elastic_0K.
# -----------------------------------------------------------------------------
# Results:
#   C11 = -dPxx/deps and C12 = -dPyy/deps from the uniaxial STRAIN runs;
#   E_[100] two ways: from the constants, (C11-C12)(C11+2 C12)/(C11+C12), and
#   directly from the uniaxial STRESS runs (y, z relaxed to zero stress), with
#   nu = -eps_yy/eps_xx; compared with nu = C12/(C11+C12).
# Checks (the script stops if one fails):
#   E0  SiCGe.tersoff is the frozen file of the Tersoff runs (SHA-256)
#   E1  the log is complete and holds 512 atoms, four strains of each kind
#   E2  zero-pressure lattice within 1e-3 A of 5.432 A (Tersoff T3), residual pressure < 0.01 bar
#   E3  linear response: slopes from +-0.0005 and +-0.001 agree within 0.5 %
#   E4  the two routes to E_[100] (and to nu) agree within 0.5 %
#   E5  C11 and C12 within 0.5 GPa of Tersoff's published T3 values, 142.5 and
#       75.4 GPa (J. Tersoff, Phys. Rev. B 38 (1988) 9902): the file is T3
# Self-tests: T1 the fit returns exact slopes for synthetic linear data;
#             T2 the parser reads a synthetic log.
# Usage: python elastic_0K_tersoff.py [log.elastic_0K] [SiCGe.tersoff]
# =============================================================================
import hashlib
import sys
from pathlib import Path

import numpy as np

SHA_POT = "c2c065fa75d7946f16e0f867de2d77da77e2b5515a9919ce9950bc23e107cd80"   # SiCGe.tersoff (LAMMPS)
BAR_TO_GPA = 1e-4
A_T3 = 5.432                         # T3 zero-pressure lattice constant (A)
C11_T3, C12_T3 = 142.5, 75.4         # Tersoff's published T3 constants (GPa)
SW_0K = (151.4, 76.4, 100.2)         # SW at 0 K, same deck (p3_posthoc, 14 Dec 2026)


def fail(msg):
    sys.exit(f"CHECK FAILED: {msg}")


def parse(text):
    """Collect the '>>>' result lines written by in.elastic_0K."""
    out = {"strain": [], "ustress": []}
    for line in text.splitlines():
        if not line.startswith(">>> "):
            continue                                   # skips the echoed 'print' commands
        f = line.split()
        if f[1] == "ATOMS":
            out["atoms"] = int(f[2])
        elif f[1] == "A0":
            out["a0"] = [float(v) for v in f[2:5]]
        elif f[1] == "P0":
            out["p0"] = [float(v) for v in f[2:5]]
        elif f[1] == "STRAIN":
            out["strain"].append([float(v) for v in f[2:6]])     # eps, pxx, pyy, pzz
        elif f[1] == "USTRESS":
            out["ustress"].append([float(v) for v in f[2:7]])    # eps, pxx, pyy, pzz, eps_yy
        elif f[1] == "DONE_ELASTIC_0K":
            out["done"] = True
    return out


def slope(x, y):
    """Least-squares slope through the given points (with intercept)."""
    return float(np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)[0])


def self_tests():
    x = [-0.001, -0.0005, 0.0005, 0.001]
    if abs(slope(x, [3.0 - 2.5e6 * e for e in x]) + 2.5e6) > 1e-3:
        fail("T1 slope")
    print("[ok] T1 the fit returns the exact slope of synthetic linear data")
    txt = ("print \">>> A0 $(lx)\"\n>>> ATOMS 512\n>>> A0 5.431 5.431 5.431\n>>> P0 0 0 0\n"
           ">>> STRAIN -0.001 10 5 5\n>>> USTRESS 0.001 -9 0 0 -0.0003\n>>> DONE_ELASTIC_0K\n")
    r = parse(txt)
    if not (r["atoms"] == 512 and r["strain"] == [[-0.001, 10, 5, 5]] and r.get("done")
            and r["ustress"] == [[0.001, -9, 0, 0, -0.0003]]):
        fail("T2 parser")
    print("[ok] T2 the parser reads a synthetic log (echoed commands ignored)")


def main():
    log = Path(sys.argv[1] if len(sys.argv) > 1 else "log.elastic_0K")
    sw = Path(sys.argv[2] if len(sys.argv) > 2 else "SiCGe.tersoff")
    self_tests()
    if hashlib.sha256(sw.read_bytes()).hexdigest() != SHA_POT:
        fail(f"E0 {sw} is not the frozen SiCGe.tersoff")
    print("[ok] E0 SiCGe.tersoff is the frozen file of the Tersoff runs")
    r = parse(log.read_text())
    if not (r.get("done") and r.get("atoms") == 512 and len(r["strain"]) == 4 and len(r["ustress"]) == 4):
        fail("E1 incomplete log")
    print("[ok] E1 log complete: 512 atoms, 4 uniaxial-strain and 4 uniaxial-stress states")
    a0, p0 = r["a0"], r["p0"]
    if max(abs(v - A_T3) for v in a0) > 1e-3 or max(abs(v) for v in p0) > 0.01:
        fail(f"E2 lattice {a0} / pressure {p0}")
    print(f"[ok] E2 zero-pressure lattice a0 = {a0[0]:.5f} A (T3: {A_T3} A; cells built at 5.431 A)")

    S = np.array(r["strain"])
    eps, pxx, pyy = S[:, 0], S[:, 1], S[:, 2]
    c11 = -slope(eps, pxx) * BAR_TO_GPA
    c12 = -slope(eps, pyy) * BAR_TO_GPA
    small, large = np.abs(eps) < 0.00075, np.abs(eps) > 0.00075
    c11_s, c11_l = -slope(eps[small], pxx[small]) * BAR_TO_GPA, -slope(eps[large], pxx[large]) * BAR_TO_GPA
    U = np.array(r["ustress"])
    e_dir = -slope(U[:, 0], U[:, 1]) * BAR_TO_GPA                  # sigma_xx = -Pxx
    nu_dir = -slope(U[:, 0], U[:, 4])                              # nu = -eps_yy/eps_xx
    e_s = -slope(U[np.abs(U[:, 0]) < 0.00075, 0], U[np.abs(U[:, 0]) < 0.00075, 1]) * BAR_TO_GPA
    e_l = -slope(U[np.abs(U[:, 0]) > 0.00075, 0], U[np.abs(U[:, 0]) > 0.00075, 1]) * BAR_TO_GPA
    if abs(c11_s / c11_l - 1) > 0.005 or abs(e_s / e_l - 1) > 0.005:
        fail("E3 response not linear over the strain range")
    print(f"[ok] E3 linear response: C11 {c11_s:.2f} vs {c11_l:.2f} GPa, E {e_s:.2f} vs {e_l:.2f} GPa")
    e_cij = (c11 - c12) * (c11 + 2 * c12) / (c11 + c12)
    nu_cij = c12 / (c11 + c12)
    if abs(e_cij / e_dir - 1) > 0.005 or abs(nu_cij / nu_dir - 1) > 0.005:
        fail(f"E4 E {e_cij:.2f} vs {e_dir:.2f}, nu {nu_cij:.4f} vs {nu_dir:.4f}")
    print("[ok] E4 the two routes to E_[100] and nu agree")
    if abs(c11 - C11_T3) > 0.5 or abs(c12 - C12_T3) > 0.5:
        fail(f"E5 C11 {c11:.2f}, C12 {c12:.2f} GPa differ from Tersoff's T3 values {C11_T3}, {C12_T3}")
    print(f"[ok] E5 C11, C12 = Tersoff's published T3 values ({C11_T3}, {C12_T3} GPa) within 0.5 GPa")

    print("\nRESULT (0 K, Tersoff T3)")
    print(f"  C11 = {c11:.1f} GPa   C12 = {c12:.1f} GPa")
    print(f"  E_[100] = {e_cij:.1f} GPa from C11, C12;  {e_dir:.1f} GPa from the uniaxial-stress runs")
    print(f"  nu_[100] = {nu_cij:.3f} from C11, C12;  {nu_dir:.3f} from the uniaxial-stress runs")
    print(f"  SW at 0 K (same deck): C11 {SW_0K[0]}, C12 {SW_0K[1]}, E_[100] {SW_0K[2]} GPa; "
          f"Tersoff/SW E_[100] = {e_dir / SW_0K[2]:.3f}")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
