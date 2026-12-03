"""Emit per-site paired 9/12 ratio CSV tables for the depth receipts."""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace/work/scripts"]
import csv
import json
import os

OUT = "/workspace/work/out"
depth = json.load(open(f"{OUT}/depth_receipts.json"))
os.makedirs(f"{OUT}/per_site_tables", exist_ok=True)
for name, rec in depth.items():
    path = f"{OUT}/per_site_tables/{name}-paired-ratios.csv"
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["native_row", "native_col", "std_Mn_response_9_over_12", "verdict", "median", "limit_0.45"])
        if rec["paired_sites"]:
            for (r, c), ratio in zip(rec["paired_coords_rc_absolute"], rec["ratios"]):
                w.writerow([r, c, round(ratio, 6), rec["verdict"],
                            round(rec["median_9_over_12"], 6), rec["limit"]])
        else:
            w.writerow(["NO_PAIRED_SITES", "9keV visit has no original bin support", "",
                        rec["verdict"], "", rec["limit"]])
    print("wrote", path)
