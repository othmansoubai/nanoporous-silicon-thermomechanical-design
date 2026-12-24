#!/usr/bin/env python3
"""Elastic constants of the perfect crystal at 0 K (Table S5), from the log of in.elastic_0K or in.elastic_0K_tersoff.

    lmp -in in.elastic_0K                                # writes log.elastic_0K
    python analysis/elastic_constants.py log.elastic_0K

C11 and C12 are the slopes of the pressures against a small uniaxial strain; E_[100] and nu come from the
constants and, independently, from the runs under uniaxial stress. The two routes must agree within 0.5 %.
"""
import sys

import numpy as np


def main(path):
    a0, strain, stress = None, [], []
    with open(path, encoding="utf8", errors="replace") as f:
        for line in f:
            w = line.split()
            if w[:2] == [">>>", "A0"]:
                a0 = float(w[2])
            elif w[:2] == [">>>", "STRAIN"]:
                strain.append([float(v) for v in w[2:6]])            # strain, Pxx, Pyy, Pzz (bar)
            elif w[:2] == [">>>", "USTRESS"]:
                stress.append([float(v) for v in w[2:7]])            # strain, Pxx, Pyy, Pzz, lateral strain
    s, u = np.array(strain), np.array(stress)
    assert len(s) == 4 and len(u) == 4, "incomplete log"
    c11, c12 = (-np.polyfit(s[:, 0], s[:, k], 1)[0] * 1e-4 for k in (1, 2))                # GPa
    e, nu = (c11 - c12) * (c11 + 2 * c12) / (c11 + c12), c12 / (c11 + c12)
    e2, nu2 = -np.polyfit(u[:, 0], u[:, 1], 1)[0] * 1e-4, -np.polyfit(u[:, 0], u[:, 4], 1)[0]
    assert abs(e / e2 - 1) < 0.005 and abs(nu / nu2 - 1) < 0.005, "the two routes disagree"
    print(f"a0 = {a0:.3f} A   C11 = {c11:.1f} GPa   C12 = {c12:.1f} GPa   E_[100] = {e:.1f} GPa   nu = {nu:.3f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "log.elastic_0K")
