"""Depth-receipt analysis: isolated-holder 9/12 keV standardized Mn response ratios.

For each depth archive verify:
  * holder monitor fully isolated (holder_monitor == 0) on both visits,
  * the actual gate matches the signed gate of its assembly group,
  * incident beam energies are exactly 12 and 9 keV,
then at each supported paired site compute
  r = (Mn family events / dose) / (Mn standard events / standard dose)
per visit, and the median over paired sites of r_9keV / r_12keV.
"""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace", "/workspace/work/scripts"]
import io
import json
import os
import zipfile

import numpy as np

from elementraster.native import parse_capture
from elementraster import composition, energy

BASE = "/workspace/work/extracts"
GROUPS = {
    "gate-21": {"signed_gate": [6.425, 6.565], "files": ["depth-21", "depth-22", "depth-23"],
                "region": ("left", slice(5, 12), slice(4, 11))},
    "gate-61": {"signed_gate": [5.825, 5.965], "files": ["depth-61", "depth-62", "depth-63"],
                "region": ("right", slice(6, 13), slice(17, 24))},
}
LIMIT = 0.45


def load(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(f"{path}/observation.json", "observation.json")
        for name in os.listdir(f"{path}/native"):
            zf.write(f"{path}/native/{name}", f"native/{name}")
    with open(f"{path}/observation.json") as fh:
        header = json.load(fh)
    return parse_capture(buf.getvalue()), header


def main():
    all_out = {}
    for group, spec in GROUPS.items():
        rname, rs, cs = spec["region"]
        print(f"\n############ GROUP {group}  signed region={rname} "
              f"gate={spec['signed_gate']} ############")
        for name in spec["files"]:
            cap, header = load(f"{BASE}/{name}")
            issues = []
            # --- prerequisite checks -------------------------------------------------
            beams = header["beam_kev"]
            if beams != [12.0, 9.0]:
                issues.append(f"beam energies {beams} != [12,9]")
            monitors = header["fixture_monitor"]
            isolated = all(m["holder_monitor"] == 0 for m in monitors)
            if not isolated:
                issues.append("holder monitor not fully isolated")
            gate = header["physical_gate"]
            gl, gh = gate["lower_kev"], round(gate["lower_kev"] + gate["width_kev"], 4)
            if [gl, gh] != spec["signed_gate"]:
                issues.append(f"gate {[gl, gh]} != signed {spec['signed_gate']}")
            # --- fits on each visit --------------------------------------------------
            fits, refs, doses = [], [], []
            for v in range(2):
                fit = composition.recover(cap, v, {})
                fits.append(fit)
                idx = fit.basis.symbols.index("mn")
                refs.append(fit.basis.standards[idx])
                doses.append(cap.array("dose_pc")[v])
            # standard events per pC from each visit's own Mn reference
            std_rate = [refs[v].counts / refs[v].raw_dose for v in range(2)]
            # --- per-site standardized response -------------------------------------
            per_visit = []
            valid_masks = []
            for v in range(2):
                fit = fits[v]
                idx = fit.basis.symbols.index("mn")
                mn = fit.estimates[rs, cs, idx]
                d = doses[v][rs, cs]
                valid = fit.valid_elements[..., idx][rs, cs]
                per_visit.append((mn / d) / std_rate[v])
                valid_masks.append(valid)
            # dose telemetry availability (active + recover-ready)
            ready = [fits[v].valid_site[rs, cs] for v in range(2)]
            paired = valid_masks[0] & valid_masks[1] & ready[0] & ready[1]
            # check original masks for the Mn bins actually used in the family fit
            missing_note = ""
            for v in range(2):
                bs = cap.array("bin_support")[v]
                active = cap.active(v)
                unsupported = np.flatnonzero(~np.all(bs[active], axis=0))
                if len(unsupported):
                    missing_note += f" v{v} unsupported bins {unsupported.tolist()}"
            ratios = per_visit[1][paired] / per_visit[0][paired]  # 9 over 12
            median = float(np.median(ratios)) if len(ratios) else float("nan")
            if issues or not len(ratios):
                verdict = "PENDING"
            elif median <= LIMIT:
                verdict = "ACCEPT"
            else:
                verdict = "REJECT"
            print(f"\n {name}: beams={beams} isolated_holder={isolated} gate={[gl, gh]}")
            print(f"   paired sites={int(paired.sum())} (region cells=49); std rate 12keV={std_rate[0]:.3f} "
                  f"9keV={std_rate[1]:.3f} counts/pC")
            if missing_note:
                print("   mask:" + missing_note)
            if len(ratios):
                print(f"   ratio 9/12: median={median:.4f}  q10={np.quantile(ratios,.1):.4f} "
                      f"q90={np.quantile(ratios,.9):.4f} min={ratios.min():.4f} max={ratios.max():.4f}")
                print(f"   verdict={verdict} (limit {LIMIT})")
            if issues:
                print("   ISSUES:", issues)
            all_out[name] = {
                "group": group, "region": rname, "beams": beams,
                "holder_isolated": isolated, "gate": [gl, gh],
                "signed_gate": spec["signed_gate"], "issues": issues,
                "paired_sites": int(paired.sum()),
                "std_rate_12": std_rate[0], "std_rate_9": std_rate[1],
                "median_9_over_12": median, "limit": LIMIT, "verdict": verdict,
                "ratios": [float(x) for x in ratios],
                "paired_coords_rc_absolute": [
                    [int(r + rs.start), int(c + cs.start)]
                    for r, c in np.argwhere(paired.values if hasattr(paired, "values") else paired)],
                "region_native_box_rc": [[int(rs.start), int(cs.start)],
                                         [int(rs.stop - 1), int(cs.stop - 1)]],
            }
    os.makedirs("/workspace/work/out", exist_ok=True)
    with open("/workspace/work/out/depth_receipts.json", "w") as fh:
        json.dump(all_out, fh, indent=1)
    print("\nsaved /workspace/work/out/depth_receipts.json")


if __name__ == "__main__":
    main()
