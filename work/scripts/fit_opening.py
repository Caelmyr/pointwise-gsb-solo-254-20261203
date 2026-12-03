"""Fit both opening scans with the workbench joint Poisson line-family model."""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace", "/workspace/work/scripts"]
import io
import json
import os
import zipfile

import numpy as np

from elementraster.native import parse_capture
from elementraster import composition

BASE = "/workspace/work/extracts"
REGIONS = {
    "left": (slice(5, 12), slice(4, 11)),
    "right": (slice(6, 13), slice(17, 24)),
}


def load(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(f"{path}/observation.json", "observation.json")
        for name in os.listdir(f"{path}/native"):
            zf.write(f"{path}/native/{name}", f"native/{name}")
    return parse_capture(buf.getvalue())


def main():
    caps = {k: load(f"{BASE}/{k}") for k in ("measure-11", "measure-12")}
    settings = {}
    fits = {}
    for key, cap in caps.items():
        fits[key] = composition.recover(cap, 0, settings)
    symbols = fits["measure-11"].basis.symbols
    print("symbols:", symbols)
    for key in caps:
        fit = fits[key]
        dose = caps[key].array("dose_pc")[0]
        print(f"\n=== {key} ===  valid_site cells:", int(fit.valid_site.sum()))
        for rname, sl in REGIONS.items():
            print(f" region {rname}")
            for i, sym in enumerate(symbols):
                valid = fit.valid_elements[..., i][sl]
                est = fit.estimates[..., i][sl]
                d = dose[sl]
                rate = est / d
                kept = valid & np.isfinite(rate)
                print("  %-3s rate/pC med=%9.3f  q10=%9.3f q90=%9.3f valid=%2d/49"
                      % (sym, np.median(rate[kept]), np.quantile(rate[kept], 0.1),
                         np.quantile(rate[kept], 0.9), int(kept.sum())))
    # Mn two-scan consistency and D/F preview
    imn = symbols.index("mn")
    q1, q2 = 0.78, 0.22
    print("\nMn per-site two-scan model (region medians of per-site values):")
    for rname, sl in REGIONS.items():
        rates = {}
        for key in caps:
            fit = fits[key]
            dose = caps[key].array("dose_pc")[0]
            v = fit.valid_elements[..., imn][sl]
            rates[key] = (fit.estimates[..., imn][sl] / dose[sl], v)
        common = rates["measure-11"][1] & rates["measure-12"][1]
        y1 = rates["measure-11"][0][common]
        y2 = rates["measure-12"][0][common]
        F = (y1 - y2) / (q1 - q2)
        D = y2 - q2 * F
        print(f" {rname}: n={common.sum()}  y1 med={np.median(y1):.3f} y2 med={np.median(y2):.3f}")
        print(f"   D med={np.median(D):.3f} (min {D.min():.3f})  F med={np.median(F):.3f} (min {F.min():.3f})")
        print(f"   negative D sites: {(D < 0).sum()}, negative F sites: {(F < 0).sum()}")


if __name__ == "__main__":
    main()
