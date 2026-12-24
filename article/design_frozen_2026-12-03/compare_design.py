#!/usr/bin/env python3
# =============================================================================
# compare_design.py - the prospective test of the design batch (after its MD).
# -----------------------------------------------------------------------------
# 1. checks that the frozen record is intact (frozen_predictions.sha256,
#    geometry_manifest.sha256) and that the training table is the one the
#    freeze used (its SHA-256 is in frozen_predictions_metadata.json);
# 2. reduces the design runs with the Paper 3 estimators (imported unchanged
#    from analyze_newcells.py: window-C kappa_z, 0.05-0.5 % E_x);
# 3. compares each cell with its frozen GP prediction:
#       z = (MD mean - GP mean) / sqrt(GP sd^2 + SE_MD^2),  SE_MD = sd / sqrt(3);
#    |z| <= 2 is reported as "within the predictive interval";
# 4. places the measured design cells on the measured front: is each cell
#    non-dominated among the 23 training cells + pristine, and how much
#    hypervolume (same region of interest as the freeze) do they add?
# Writes design_results.csv. Usage, from ~/phase3_mech/design_nov2026:
#   python compare_design.py --newcells ~/phase3_mech/newcells_nov2026
# =============================================================================
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_newcells as A                                           # noqa: E402  (same estimators)
from design_freeze_v2 import hv_exact, pareto_front, sha256           # noqa: E402  (same front / HV code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--newcells", required=True)
    args = ap.parse_args()
    newc = Path(args.newcells).expanduser().resolve()
    for f in ("frozen_predictions.sha256", "geometry_manifest.sha256"):
        subprocess.run(["sha256sum", "-c", "--quiet", f], cwd=HERE, check=True)
    meta = json.loads((HERE / "frozen_predictions_metadata.json").read_text())
    table_path = newc / "training_paper3_24cells.csv"
    assert sha256(table_path) == meta["training_table_sha256"], "training table differs from the one frozen"
    print("[ok] frozen record intact; training table = the one used by the freeze")

    pred = {r["label"]: r for r in A.read_csv(HERE / "frozen_predictions_preMD.csv")}
    labels = [r["label"] for r in A.read_csv(HERE / "geometry_manifest.csv")]
    assert sorted(labels) == sorted(pred)
    print("\nDesign runs:")
    rows = A.reduce_folder(HERE, labels)                                # stops if a run is missing
    k, E = A.summarise(rows, labels, "kappa"), A.summarise(rows, labels, "E")

    table = A.read_csv(table_path)
    meas = [(float(r["kappa_z_mean_W_mK"]), float(r["E_x_mean_GPa"])) for r in table]
    ref_k = meta["region_of_interest"]["kappa_max"]
    ref_e = meta["region_of_interest"]["E_min"]
    hv0 = hv_exact(meas, ref_k, ref_e)
    hv1 = hv_exact(meas + [(k[l][0], E[l][0]) for l in labels], ref_k, ref_e)

    out = []
    print(f"\n{'cell':16s} {'quantity':8s} {'GP (frozen)':>16s} {'MD (3 seeds)':>16s} {'z':>6s}  verdict")
    for l in labels:
        p = pred[l]
        for q, md, gm, gs in (("kappa_z", k[l], float(p["GP_pred_kappa_z_W_mK"]), float(p["GP_model_sd_kappa_z_W_mK"])),
                              ("E_x", E[l], float(p["GP_pred_E_x_GPa"]), float(p["GP_model_sd_E_x_GPa"]))):
            se = md[1] / math.sqrt(3)
            z = (md[0] - gm) / math.sqrt(gs ** 2 + se ** 2)
            verdict = "within the predictive interval" if abs(z) <= 2 else "OUTSIDE the predictive interval"
            print(f"{l:16s} {q:8s} {gm:8.3f} +/- {gs:5.3f} {md[0]:8.3f} +/- {md[1]:5.3f} {z:+6.2f}  {verdict}")
            out.append([l, q, gm, gs, md[0], md[1], se, z, verdict])
        dominated = any(km <= k[l][0] and em >= E[l][0] and (km < k[l][0] or em > E[l][0]) for km, em in meas)
        print(f"{'':16s} {'front':8s} {'non-dominated' if not dominated else 'dominated'} among the 23 training cells + pristine")
        out.append([l, "front", "", "", "", "", "", "", "non-dominated" if not dominated else "dominated"])
    print(f"\nHypervolume in the region of interest (kappa_z < {ref_k:.3f}, E_x > {ref_e:.2f}):")
    print(f"   23 training cells + pristine: {hv0:.4f}   with the design cells: {hv1:.4f}   "
          f"gain: {hv1 - hv0:.4f} ({100 * (hv1 - hv0) / hv0:.1f} %)")
    print("   EHVI expected at selection: " + ", ".join(f"{l} {float(pred[l]['EHVI_at_selection']):.4f}" for l in labels))
    with (HERE / "design_results.csv").open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["label", "quantity", "GP_mean", "GP_sd", "MD_mean", "MD_sample_sd", "MD_SE", "z", "verdict"])
        w.writerows(out)
        w.writerow(["ALL", "hypervolume", hv0, "", hv1, "", "", "", f"gain {hv1 - hv0:.6f}"])
    print("\nwrote design_results.csv")
    print("DONE: prospective comparison complete")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        sys.exit(f"CHECK FAILED: {e}")
