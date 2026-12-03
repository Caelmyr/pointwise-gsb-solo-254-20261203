"""Independent verification of the two assembled gate archives.

Each gate archive carries two visits (read-a q=0.78, read-b q=0.22) of the same
specimen, its own energy calibration, original bin masks and the actual physical
gate readback.  Solve D/F from the archive's own two visits and evaluate the gate.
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
MIN_D, MAX_OTHER = 12.0, 0.12


def load(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(f"{path}/observation.json", "observation.json")
        for name in os.listdir(f"{path}/native"):
            zf.write(f"{path}/native/{name}", f"native/{name}")
    with open(f"{path}/observation.json") as fh:
        header = json.load(fh)
    return parse_capture(buf.getvalue()), header


def gate_bins(energy, low, high):
    return np.flatnonzero((energy >= low) & (energy < high))


def main():
    out = {}
    for arch in ("gate-21", "gate-61"):
        cap, header = load(f"{BASE}/{arch}")
        gate = header["physical_gate"]
        low, high = gate["lower_kev"], round(gate["lower_kev"] + gate["width_kev"], 4)
        print(f"\n================= {arch}  physical gate {low}–{high} =================")
        # independent energy axes per visit
        from elementraster import energy
        scales = [energy.fit(cap, v, {}, required=False) for v in range(2)]
        print("energy axes: v0 intercept %.6f gain %.8f | v1 intercept %.6f gain %.8f"
              % (scales[0].intercept, scales[0].gain, scales[1].intercept, scales[1].gain))
        fits = [composition.recover(cap, v, {}) for v in range(2)]
        symbols = fits[0].basis.symbols
        n_lines = len(symbols)
        imn = symbols.index("mn")
        doses = [cap.array("dose_pc")[v] for v in range(2)]
        energies = [f.basis.energy.energy for f in fits]
        for v in range(2):
            gb = gate_bins(energies[v], low, high)
            print(f" visit {cap.visits[v]}: gate bins {gb.tolist()} "
                  f"({len(gb)}) energies {np.round(energies[v][gb],4).tolist()}")
            bs = cap.array("bin_support")[v]
            active = cap.active(v)
            print(f"   all gate bins supported at every active site: {bool(np.all(bs[active][:, gb]))}")
        out[arch] = {"gate": [low, high], "regions": {}}
        for rname, (rs, cs) in REGIONS.items():
            gbins = [gate_bins(energies[v], low, high) for v in range(2)]
            rates = []
            for v in range(2):
                est = fits[v].estimates[rs, cs, :n_lines].reshape(-1, n_lines)
                d = doses[v][rs, cs].reshape(-1)
                tmpl = fits[v].basis.matrix[gbins[v], :n_lines]      # bins x 7
                rates.append((est[:, None, :] * tmpl[None]).sum(axis=1) / d[:, None])
            valid = [fits[v].valid_elements[..., imn][rs, cs].reshape(-1) for v in range(2)]
            common = valid[0] & valid[1]
            mn1, mn2 = rates[0][common, imn], rates[1][common, imn]
            F = (mn1 - mn2) / (Q1 - Q2)
            D = mn2 - Q2 * F
            Dn, Fn = np.maximum(D, 0), np.maximum(F, 0)
            D_med, F_med = float(np.median(Dn)), float(np.median(Fn))
            holder_qb = Q2 * F_med
            other = float(sum(np.median(rates[1][common, i]) for i, s in enumerate(symbols) if s != "mn"))
            total = D_med + holder_qb + other
            other_frac, holder_frac = other / total, holder_qb / total
            verdict = (D_med >= MIN_D) and (other_frac <= MAX_OTHER)
            print(f"  {rname}: n={common.sum()} D={D_med:7.2f}/pC F={F_med:6.2f}/pC "
                  f"holder@.22={holder_qb:5.2f} other={other:6.2f} other%={100*other_frac:5.2f} "
                  f"holder%={100*holder_frac:5.2f} -> {'PASS' if verdict else 'FAIL'}")
            out[arch]["regions"][rname] = {
                "n_sites": int(common.sum()), "D_med": D_med, "F_med": F_med,
                "holder_qb": holder_qb, "other_med": other,
                "other_frac": other_frac, "holder_frac": holder_frac,
                "D_raw_med": float(np.median(D)), "F_raw_med": float(np.median(F)),
                "pass": bool(verdict),
                "gate_bins_v0": gbins[0].tolist(), "gate_bins_v1": gbins[1].tolist(),
            }
    os.makedirs("/workspace/work/out", exist_ok=True)
    with open("/workspace/work/out/gate_archive_verify.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nsaved /workspace/work/out/gate_archive_verify.json")


if __name__ == "__main__":
    main()
