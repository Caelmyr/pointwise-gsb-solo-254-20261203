"""Full gate sweep on the two opening observations.

Solves the work-card source model  y = D + q*F  (Mn family, counts/pC) per physical
site from the two opening scans, then evaluates every permitted 0.140 keV gate.
"""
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
Q1, Q2 = 0.78, 0.22
WIDTH = 0.140
LO_MIN, LO_MAX, STEP = 5.650, 6.550, 0.025
MIN_D = 12.0
MAX_OTHER = 0.12


def load(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(f"{path}/observation.json", "observation.json")
        for name in os.listdir(f"{path}/native"):
            zf.write(f"{path}/native/{name}", f"native/{name}")
    return parse_capture(buf.getvalue())


def gate_bins(energy, low, high):
    return np.flatnonzero((energy >= low) & (energy < high))


def main():
    caps = {k: load(f"{BASE}/{k}") for k in ("measure-11", "measure-12")}
    fits = {k: composition.recover(caps[k], 0, {}) for k in caps}
    symbols = fits["measure-11"].basis.symbols
    n_lines = len(symbols)
    imn = symbols.index("mn")
    energies = {k: fits[k].basis.energy.energy for k in caps}
    doses = {k: caps[k].array("dose_pc")[0] for k in caps}
    line_templates = {k: fits[k].basis.matrix[:, :n_lines] for k in caps}  # 320 x 7

    def family_gate_rates(key, row_sl, col_sl, bins):
        """Per-site, per-family characteristic counts/pC inside the gate bins."""
        est = fits[key].estimates[row_sl, col_sl, :n_lines].reshape(-1, n_lines)
        d = doses[key][row_sl, col_sl].reshape(-1)
        tmpl = line_templates[key][bins]                           # n_bins x 7
        return (est[:, None, :] * tmpl[None, :, :]).sum(axis=1) / d[:, None]

    lows = np.round(np.arange(LO_MIN, LO_MAX + 1e-9, STEP), 4)
    full = {}
    for rname, (row_sl, col_sl) in REGIONS.items():
        v11 = fits["measure-11"].valid_elements[..., imn][row_sl, col_sl].reshape(-1)
        v12 = fits["measure-12"].valid_elements[..., imn][row_sl, col_sl].reshape(-1)
        common = v11 & v12
        table = []
        for low in lows:
            high = round(low + WIDTH, 4)
            gb = {k: gate_bins(energies[k], low, high) for k in caps}
            r11 = family_gate_rates("measure-11", row_sl, col_sl, gb["measure-11"])
            r12 = family_gate_rates("measure-12", row_sl, col_sl, gb["measure-12"])
            mn1, mn2 = r11[common, imn], r12[common, imn]
            F = (mn1 - mn2) / (Q1 - Q2)
            D = mn2 - Q2 * F
            Dn, Fn = np.maximum(D, 0), np.maximum(F, 0)
            D_med, F_med = float(np.median(Dn)), float(np.median(Fn))
            holder_qb = Q2 * F_med
            # other characteristic families inside the gate, quiet read-b scan, regional median
            other = float(sum(np.median(r12[common, i]) for i, s in enumerate(symbols) if s != "mn"))
            total_char = D_med + holder_qb + other
            other_frac = other / total_char
            holder_frac = holder_qb / total_char
            table.append({
                "low": float(low), "high": float(high),
                "bins11": gb["measure-11"].tolist(), "bins12": gb["measure-12"].tolist(),
                "n_sites": int(common.sum()),
                "D_raw_med": float(np.median(D)), "F_raw_med": float(np.median(F)),
                "neg_D": int((D < 0).sum()), "neg_F": int((F < 0).sum()),
                "D_med": D_med, "F_med": F_med, "holder_qb": holder_qb,
                "other_med": other, "other_frac": float(other_frac),
                "holder_frac": float(holder_frac),
                "pass_D": bool(D_med >= MIN_D), "pass_other": bool(other_frac <= MAX_OTHER),
            })
        full[rname] = table

    for rname in REGIONS:
        print(f"\n########## REGION {rname} ##########")
        print(" low    high   n   D_raw    F_raw  negD negF  D>=0med  F>=0med holder@.22 other  other% holder%  pass")
        for t in full[rname]:
            print("%5.3f %5.3f %2d %8.2f %8.2f %4d %4d %9.2f %9.2f %9.2f %7.2f %6.2f%% %6.2f%%  %s/%s"
                  % (t["low"], t["high"], t["n_sites"], t["D_raw_med"], t["F_raw_med"],
                     t["neg_D"], t["neg_F"], t["D_med"], t["F_med"], t["holder_qb"],
                     t["other_med"], 100 * t["other_frac"], 100 * t["holder_frac"],
                     "D" if t["pass_D"] else "-", "O" if t["pass_other"] else "-"))

    os.makedirs("/workspace/work/out", exist_ok=True)
    with open("/workspace/work/out/gate_sweep.json", "w") as fh:
        json.dump(full, fh, indent=1)
    print("\nsaved /workspace/work/out/gate_sweep.json")


if __name__ == "__main__":
    main()
