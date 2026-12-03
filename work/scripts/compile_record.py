"""Compile the complete issuance decision record (energy axes, calibration, gates, D/F, receipts)."""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace", "/workspace/work/scripts"]
import io
import hashlib
import json
import os
import zipfile

import numpy as np

from elementraster.native import parse_capture
from elementraster import composition, energy

BASE = "/workspace/work/extracts"
SRC = "/workspace/data/alloy-origin-inputs"
REGIONS = {
    "left": {"rows": [5, 12], "cols": [4, 11], "slice": (slice(5, 12), slice(4, 11))},
    "right": {"rows": [6, 13], "cols": [17, 24], "slice": (slice(6, 13), slice(17, 24))},
}


def load(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(f"{path}/observation.json", "observation.json")
        for name in os.listdir(f"{path}/native"):
            zf.write(f"{path}/native/{name}", f"native/{name}")
    raw = open(f"{SRC}/{os.path.basename(path)}.zip", "rb").read() if os.path.exists(
        f"{SRC}/{os.path.basename(path)}.zip") else buf.getvalue()
    return parse_capture(buf.getvalue()), raw


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    record = {"work_card": json.load(open(f"{SRC}/work-card.json")), "archives": {}}

    # ---- every archive: provenance hash, energy calibration, monitors, gate ----
    names = ["measure-11", "measure-12", "gate-21", "gate-61",
             "depth-21", "depth-22", "depth-23", "depth-61", "depth-62", "depth-63"]
    for name in names:
        cap, raw = load(f"{BASE}/{name}")
        header = json.load(open(f"{BASE}/{name}/observation.json"))
        entry = {"source_zip": f"{name}.zip", "source_sha256": sha(f"{SRC}/{name}.zip"),
                 "capture_id": "cap-" + cap.input_hash[:28],
                 "visits": [], "physical_gate": header.get("physical_gate"),
                 "fixture_monitor": header["fixture_monitor"], "beam_kev": header["beam_kev"]}
        for v in range(cap.count):
            sc = energy.fit(cap, v, {}, required=False)
            err, ok = sc.witness(0.018)
            entry["visits"].append({
                "visit": cap.visits[v], "beam_kev": cap.beam_kev(v),
                "intercept_kev": sc.intercept, "gain_kev_per_bin": sc.gain,
                "fwhm_at_5p9_kev": float(2.35482 * sc.sigma(5.8988)),
                "fit_rms_kev": sc.fit_rms_kev,
                "held_witness_error_kev": float(err), "held_witness_pass": bool(ok),
                "energy_first_bin_kev": float(sc.energy[0]),
                "energy_last_bin_kev": float(sc.energy[-1])})
        record["archives"][name] = entry

    # ---- physical gate -> original bins per scan (opening scans + archives) -----
    gate_maps = {}
    for name in ("measure-11", "measure-12", "gate-21", "gate-61",
                 "depth-21", "depth-61"):
        cap, _ = load(f"{BASE}/{name}")
        header = json.load(open(f"{BASE}/{name}/observation.json"))
        g = header.get("physical_gate")
        gate_maps[name] = []
        for v in range(cap.count):
            sc = energy.fit(cap, v, {}, required=False)
            if g:
                low, high = g["lower_kev"], g["lower_kev"] + g["width_kev"]
                bins = np.flatnonzero((sc.energy >= low) & (sc.energy < high)).tolist()
                centers = [float(sc.energy[b]) for b in bins]
            else:
                low = high = bins = centers = None
            gate_maps[name].append({"visit": cap.visits[v], "gate_kev": [low, high],
                                    "original_bins": bins, "bin_centres_kev": centers})
    record["gate_bin_mapping"] = gate_maps

    with open("/workspace/work/out/issuance_base.json", "w") as fh:
        json.dump(record, fh, indent=1)
    print("saved /workspace/work/out/issuance_base.json")
    # brief print
    for name, e in record["archives"].items():
        v0 = e["visits"][0]
        print(f"{name:10s} sha={e['source_sha256'][:12]} gate={e['physical_gate']} "
              f"int={v0['intercept_kev']:.6f} gain={v0['gain_kev_per_bin']:.8f} fwhm={v0['fwhm_at_5p9_kev']:.4f} "
              f"witness={v0['held_witness_pass']}")


if __name__ == "__main__":
    main()
