"""Robustness cross-checks.

1. Pooled regional nonnegative joint D/F fit versus per-site analytic medians.
2. Depth receipts recomputed from gate-only Mn counts instead of the full family.
3. Fit-validity and missing-evidence detail for the depth archives.
"""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace", "/workspace/work/scripts"]
import io
import json
import os
import zipfile

import numpy as np
from scipy.optimize import nnls

from elementraster.native import parse_capture
from elementraster import composition

BASE = "/workspace/work/extracts"
REGIONS = {
    "left": (slice(5, 12), slice(4, 11)),
    "right": (slice(6, 13), slice(17, 24)),
}
Q1, Q2 = 0.78, 0.22


def load(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(f"{path}/observation.json", "observation.json")
        for name in os.listdir(f"{path}/native"):
            zf.write(f"{path}/native/{name}", f"native/{name}")
    with open(f"{path}/observation.json") as fh:
        header = json.load(fh)
    return parse_capture(buf.getvalue()), header


def mn_gate_rate(cap, fit, visit, rs, cs, bins):
    """Per-site Mn characteristic counts/pC over the given bins for one fit."""
    idx = fit.basis.symbols.index("mn")
    n_lines = len(fit.basis.symbols)
    est = fit.estimates[rs, cs, :n_lines].reshape(-1, n_lines)
    d = cap.array("dose_pc")[visit][rs, cs].reshape(-1)
    tmpl = fit.basis.matrix[bins, :n_lines]
    rates = (est[:, None, :] * tmpl[None]).sum(axis=1) / d[:, None]
    valid = fit.valid_elements[..., idx][rs, cs].reshape(-1)
    return rates[:, idx], valid


def pooled_nnls(rate_a, q_a, rate_b, q_b, mask):
    Y = np.concatenate([rate_a[mask], rate_b[mask]])
    A = np.concatenate([np.column_stack([np.ones(mask.sum()), np.full(mask.sum(), q_a)]),
                        np.column_stack([np.ones(mask.sum()), np.full(mask.sum(), q_b)])])
    (D, F), _ = nnls(A, Y)
    return float(D), float(F)


def main():
    # ---------- 1. pooled nonnegative D/F, full Mn family, opening scans ----------
    print("=== Pooled regional nonnegative joint D/F (opening scans, full Mn family) ===")
    caps, fits, headers = {}, {}, {}
    for k in ("measure-11", "measure-12"):
        caps[k], headers[k] = load(f"{BASE}/{k}")
        fits[k] = composition.recover(caps[k], 0, {})
    pooled, gate_pool = {}, {}
    for rname, (rs, cs) in REGIONS.items():
        allbins = np.arange(caps["measure-11"].channels)
        y1, v1 = mn_gate_rate(caps["measure-11"], fits["measure-11"], 0, rs, cs, allbins)
        y2, v2 = mn_gate_rate(caps["measure-12"], fits["measure-12"], 0, rs, cs, allbins)
        m = v1 & v2
        pooled[rname] = pooled_nnls(y1, Q1, y2, Q2, m)
        print(f" {rname}: pooled NNLS D={pooled[rname][0]:8.3f}/pC  F={pooled[rname][1]:7.3f}/pC (n={m.sum()}/scan)")

    # ---------- pooled NNLS inside each assembled physical gate -------------------
    print("\n=== Pooled NNLS D/F inside each assembled physical gate (gate archive) ===")
    arch_spec = {"gate-21": ("left", 6.425, 6.565), "gate-61": ("right", 5.825, 5.965)}
    for arch, (rname, low, high) in arch_spec.items():
        cap, header = load(f"{BASE}/{arch}")
        rs, cs = REGIONS[rname]
        per_visit = []
        for v in range(2):
            fit = composition.recover(cap, v, {})
            e = fit.basis.energy.energy
            gb = np.flatnonzero((e >= low) & (e < high))
            q = header["fixture_monitor"][v]["holder_monitor"] / header["fixture_monitor"][v]["incident_monitor"]
            r, ok = mn_gate_rate(cap, fit, v, rs, cs, gb)
            per_visit.append((r, ok, q))
        m = per_visit[0][1] & per_visit[1][1]
        gate_pool[arch] = pooled_nnls(per_visit[0][0], per_visit[0][2],
                                      per_visit[1][0], per_visit[1][2], m)
        print(f" {arch} {rname} gate {low}-{high}: pooled NNLS D={gate_pool[arch][0]:7.3f}/pC "
              f"F={gate_pool[arch][1]:6.3f}/pC")

    # ---------- 2. depth ratios with gate-only Mn counts --------------------------
    print("\n=== Depth 9/12 ratios using gate-only Mn counts ===")
    groups = {"gate-21": (["depth-21", "depth-22", "depth-23"], "left", 6.425, 6.565),
              "gate-61": (["depth-61", "depth-62", "depth-63"], "right", 5.825, 5.965)}
    gate_only = {}
    for group, (files, rname, low, high) in groups.items():
        rs, cs = REGIONS[rname]
        for name in files:
            cap, header = load(f"{BASE}/{name}")
            per, ok_all, std_rate = [], [], []
            for v in range(2):
                fit = composition.recover(cap, v, {})
                e = fit.basis.energy.energy
                gb = np.flatnonzero((e >= low) & (e < high))
                r, ok = mn_gate_rate(cap, fit, v, rs, cs, gb)
                std = fit.basis.standards[fit.basis.symbols.index("mn")]
                sr = std.counts / std.raw_dose
                std_rate.append(sr)
                per.append(r / sr)
                ok_all.append(ok & fit.valid_site[rs, cs].reshape(-1))
            paired = ok_all[0] & ok_all[1]
            ratio = float(np.median(per[1][paired] / per[0][paired])) if paired.sum() else float("nan")
            gate_only[name] = {"median_9_over_12_gate_only": ratio, "paired_sites": int(paired.sum())}
            print(f" {name}: gate-only median 9/12={ratio:.4f}  paired={paired.sum()}")

    # ---------- 3. depth-23/63 missing evidence detail ----------------------------
    print("\n=== Missing-evidence detail for depth-23 / depth-63 ===")
    missing = {}
    for name in ("depth-23", "depth-63"):
        cap, header = load(f"{BASE}/{name}")
        rname = "left" if name.endswith("23") else "right"
        rs, cs = REGIONS[rname]
        missing[name] = {"region": rname, "visits": []}
        for v in range(2):
            bs = cap.array("bin_support")[v]
            active = cap.active(v)
            n_supported = int(np.all(bs[active], axis=0).sum())
            fit = composition.recover(cap, v, {})
            imn = fit.basis.symbols.index("mn")
            n_valid = int(fit.valid_elements[..., imn][rs, cs].sum())
            missing[name]["visits"].append({
                "visit": cap.visits[v], "beam_kev": header["beam_kev"][v],
                "fully_supported_bins": n_supported,
                "mn_valid_region_cells": n_valid,
                "composition_ready_total": int(fit.valid_site.sum())})
            print(f" {name} {cap.visits[v]} beam {header['beam_kev'][v]}: fully-supported bins="
                  f"{n_supported}/320, Mn-valid region cells={n_valid}/49, ready total={int(fit.valid_site.sum())}")

    with open("/workspace/work/out/crosschecks.json", "w") as fh:
        json.dump({"pooled_full_family": pooled, "pooled_gate": gate_pool,
                   "depth_gate_only": gate_only, "missing_detail": missing}, fh, indent=1)
    print("\nsaved /workspace/work/out/crosschecks.json")


if __name__ == "__main__":
    main()
