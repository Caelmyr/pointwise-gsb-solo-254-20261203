"""Explore assembled gate archives and depth receipts."""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace", "/workspace/work/scripts"]
import io
import json
import os
import zipfile

import numpy as np

from elementraster.native import parse_capture

BASE = "/workspace/work/extracts"
NAMES = ["gate-21", "gate-61", "depth-21", "depth-22", "depth-23", "depth-61", "depth-62", "depth-63"]


def load(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(f"{path}/observation.json", "observation.json")
        for name in os.listdir(f"{path}/native"):
            zf.write(f"{path}/native/{name}", f"native/{name}")
    with open(f"{path}/observation.json") as fh:
        header = json.load(fh)
    return parse_capture(buf.getvalue()), header


for name in NAMES:
    cap, header = load(f"{BASE}/{name}")
    print(f"=== {name} === shape={cap.shape} visits={cap.visits} beams={header['beam_kev']}")
    print("  gate:", header.get("physical_gate"))
    print("  monitors:", [(m["visit"], m["holder_monitor"], m["incident_monitor"]) for m in header["fixture_monitor"]])
    for v in range(cap.count):
        active = cap.active(v)
        bs = cap.array("bin_support")[v]
        alltrue = np.all(bs[active], axis=0)
        false_bins = np.flatnonzero(~alltrue)
        print(f"  visit {v} {cap.visits[v]}: active={int(active.sum())} bins unsupported-anywhere={false_bins.tolist()[:20]}")
    rd = cap.array("reference_dose_pc")
    print("  reference_dose_pc:", rd.tolist())
    rf = cap.array("reference_fraction")
    print("  reference_fraction:", rf.tolist())
    dose = cap.array("dose_pc")
    print("  dose median per visit:", [float(np.median(dose[v][cap.active(v)])) for v in range(cap.count)])
