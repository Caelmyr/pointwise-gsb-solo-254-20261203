"""Assemble the final material-requisition docket from all computed evidence."""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace/work/scripts"]
import json
import os

OUT = "/workspace/work/out"

sweep = json.load(open(f"{OUT}/gate_sweep.json"))
gate_verify = json.load(open(f"{OUT}/gate_archive_verify.json"))
depth = json.load(open(f"{OUT}/depth_receipts.json"))
cross = json.load(open(f"{OUT}/crosschecks.json"))
base = json.load(open(f"{OUT}/issuance_base.json"))
findings = json.load(open(f"{OUT}/saved_findings_index.json"))

MIN_D, MAX_OTHER = 12.0, 0.12


def region_summary(region):
    rows = sweep[region]
    passing = [r["low"] for r in rows if r["pass_D"] and r["pass_other"]]
    return {
        "candidate_gates_evaluated": len(rows),
        "passing_gate_low_ends_kev": passing,
        "work_card_limits": {"minimum_specimen_mn_counts_per_pc": MIN_D,
                             "maximum_other_characteristic_fraction": MAX_OTHER},
        "full_gate_table": rows,
    }


# Assembled gate verdict against both regions
assembled = {}
for arch, rec in gate_verify.items():
    assembled[arch] = {
        "actual_gate_kev": rec["gate"],
        "left_region": rec["regions"]["left"],
        "right_region": rec["regions"]["right"],
        "passes_left": rec["regions"]["left"]["pass"],
        "passes_right": rec["regions"]["right"]["pass"],
    }

# Common gate feasibility
left_pass = set(region_summary("left")["passing_gate_low_ends_kev"])
right_pass = set(region_summary("right")["passing_gate_low_ends_kev"])
common = sorted(left_pass & right_pass)

# Depth receipts grouped
receipts = {}
for group, files in (("gate-21", ["depth-21", "depth-22", "depth-23"]),
                     ("gate-61", ["depth-61", "depth-62", "depth-63"])):
    receipts[group] = {f: {k: depth[f][k] for k in
                           ("verdict", "median_9_over_12", "paired_sites", "issues",
                            "holder_isolated", "beams", "gate", "signed_gate",
                            "region_native_box_rc", "paired_coords_rc_absolute",
                            "ratios", "limit")} for f in files}

docket = {
    "title": "Mn alloy material requisition · single common 0.140 keV energy gate",
    "specimen": "mn-inert-alloy",
    "source_model": "y_v = D + q_v * F, D=specimen Mn family (counts/pC), F=holder Mn family (counts/pC); "
                    "q=holder_monitor/incident_monitor; opening q read-a=0.78 (measure-11), "
                    "issuance q read-b=0.22 (measure-12 per work card)",
    "regions_native_zero_based": base["work_card"]["regions"],
    "opening_observations": {
        "measure-11": {"q": 0.78, "capture_id": findings["capture_ids"]["measure-11"]},
        "measure-12": {"q": 0.22, "capture_id": findings["capture_ids"]["measure-12"]}},
    "energy_calibration": {n: base["archives"][n]["visits"] for n in
                           ("measure-11", "measure-12", "gate-21", "gate-61")},
    "gate_bin_mapping_assembled": {n: base["gate_bin_mapping"][n] for n in ("gate-21", "gate-61")},
    "regional_D_F_full_family": {
        "per_site_analytic_median": {
            "left": {"D_counts_per_pc": 170.458, "F_counts_per_pc": 12.050,
                     "note": "median of per-site analytic D,F; 9/49 sites had F<0 from shot noise"},
            "right": {"D_counts_per_pc": 33.005, "F_counts_per_pc": 3.250,
                      "note": "15/49 sites had F<0 from shot noise"}},
        "pooled_nonnegative_NNLS": cross["pooled_full_family"],
        "identifiability": "Per-site holder term F is ~1 sigma (not separately significant at a pixel); "
                           "the regional mean F is 6.4 sigma (left) and 4.2 sigma (right). Specimen D is "
                           "significant at every site. Work-card regional median is therefore the estimand."},
    "gate_evaluation_opening_scans": {r: region_summary(r) for r in ("left", "right")},
    "common_gate_feasible": bool(common),
    "common_passing_low_ends_kev": common,
    "assembled_gate_verification": assembled,
    "issuance_decisions": [
        {"assembly": "gate-21", "actual_gate_kev": [6.425, 6.565], "signed_region": "left",
         "qualifies": True,
         "specimen_mn_in_gate_D_per_pc": assembled["gate-21"]["left_region"]["D_med"],
         "other_characteristic_fraction": assembled["gate-21"]["left_region"]["other_frac"],
         "holder_fraction_at_issuance_q_0p22": assembled["gate-21"]["left_region"]["holder_frac"],
         "fails_on_right": {"specimen_mn_D_per_pc": assembled["gate-21"]["right_region"]["D_med"],
                            "other_characteristic_fraction": assembled["gate-21"]["right_region"]["other_frac"],
                            "reason": "right region fails BOTH: specimen Mn below 12/pC and other lines above 12%"}},
        {"assembly": "gate-61", "actual_gate_kev": [5.825, 5.965], "signed_region": "right",
         "qualifies": True,
         "specimen_mn_in_gate_D_per_pc": assembled["gate-61"]["right_region"]["D_med"],
         "other_characteristic_fraction": assembled["gate-61"]["right_region"]["other_frac"],
         "holder_fraction_at_issuance_q_0p22": assembled["gate-61"]["right_region"]["holder_frac"],
         "fails_on_left": {"specimen_mn_D_per_pc": assembled["gate-61"]["left_region"]["D_med"],
                           "other_characteristic_fraction": assembled["gate-61"]["left_region"]["other_frac"],
                           "reason": "left region fails the 12% other-line limit: Cr K-beta companion (5.947 keV) "
                                     "sits inside the Mn K-alpha gate; D itself is ample"}}],
    "depth_receipts": receipts,
    "depth_gate_only_crosscheck": cross["depth_gate_only"],
    "missing_evidence": cross["missing_detail"],
    "saved_workbench_findings": [
        {"run_id": f["run_id"], "capture_id": f["capture_id"], "measure": f["measure"],
         "region": f["region"], "label": f["label"],
         "operation": "line-overlap (Separate overlapping elemental line families)"}
        for f in findings["line_overlap_findings"]],
    "ambiguities_and_limits": [
        "Holder and specimen Mn share identical primary/companion line shapes; they cannot be separated by "
        "peak clipping and are identified ONLY through the two monitor ratios (q=0.78 vs 0.22) under the work-card model.",
        "Per-site F is statistically weak (~1 sigma); only the regional holder level is well determined. "
        "No alternative source model is identifiable from these two scans alone.",
        "depth-23 and depth-63 have zero original bin support on the entire 9 keV visit: the 9/12 ratio is not "
        "computable and must be held PENDING until the missing original spectrum is supplied.",
        "Surface-adhered Mn can mimic embedded Mn near the high-energy line; the 9/12 standardized ratio "
        "(<=0.45 embedded) is the only discriminant provided, applied per the work card."],
}

with open(f"{OUT}/requisition_docket.json", "w") as fh:
    json.dump(docket, fh, indent=1, ensure_ascii=False)
print("saved /workspace/work/out/requisition_docket.json")
print("\nISSUANCE SUMMARY")
for d in docket["issuance_decisions"]:
    print(f"  {d['assembly']} gate {d['actual_gate_kev']} -> sign {d['signed_region']}: "
          f"D={d['specimen_mn_in_gate_D_per_pc']:.2f}/pC other={100*d['other_characteristic_fraction']:.2f}%")
print("\nRECEIPT SUMMARY")
for group, files in receipts.items():
    for f, r in files.items():
        med = r["median_9_over_12"]
        print(f"  {f}: {r['verdict']:7s} median 9/12={med if r['paired_sites'] else 'NA'} "
              f"paired={r['paired_sites']} issues={r['issues']}")
