"""Drive the ElementRaster workbench via its own HTTP API.

Uploads every original archive, runs 'line-overlap' (Separate overlapping
elemental line families) for both regions of both opening scans, and saves
the findings through the workbench's own Save-finding transaction.
"""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace/work/scripts"]
import json
import os
import urllib.request

BASE_URL = "http://127.0.0.1:20657"
SRC = "/workspace/data/alloy-origin-inputs"
FILES = ["measure-11.zip", "measure-12.zip", "gate-21.zip", "gate-61.zip",
         "depth-21.zip", "depth-22.zip", "depth-23.zip",
         "depth-61.zip", "depth-62.zip", "depth-63.zip"]
REGIONS = {"left": [4, 5, 11, 12], "right": [17, 6, 24, 13]}  # [left,top,right,bottom]


def post_json(path, payload):
    req = urllib.request.Request(
        BASE_URL + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def upload(path):
    boundary = "----elementraster-boundary"
    with open(path, "rb") as fh:
        content = fh.read()
    name = os.path.basename(path)
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"{name}\"\r\nContent-Type: application/zip\r\n\r\n").encode()
    body += content + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        BASE_URL + "/api/captures", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def main():
    ids = {}
    for name in FILES:
        meta = upload(os.path.join(SRC, name))
        ids[name.replace(".zip", "")] = meta["capture"]["id"]
        print("uploaded", name, "->", meta["capture"]["id"], "added" if meta["added"] else "existing")

    saved = []
    for measure in ("measure-11", "measure-12"):
        for rname, roi in REGIONS.items():
            options = {"visit": 0, "roi": roi, "element": "mn",
                       "competing_element": "cr"}
            data = post_json("/api/measure", {
                "capture_id": ids[measure], "operation": "line-overlap", "options": options})
            run_id = data["id"]
            label = f"Mn/Cr line-family separation · {measure} · {rname} region"
            saved_data = post_json(f"/api/results/{run_id}/save", {"label": label,
                                   "notes": "Work-card opening observation; joint nonnegative Poisson "
                                            "Mn vs Cr family fit with full calibrated families, escape, "
                                            "continuum and pile-up terms."})
            print("saved", run_id, label, "stage=", saved_data["status"])
            saved.append({"measure": measure, "region": rname, "run_id": run_id,
                          "capture_id": ids[measure], "label": label,
                          "facts": data["result"]["summary"]})
    os.makedirs("/workspace/work/out", exist_ok=True)
    with open("/workspace/work/out/saved_findings_index.json", "w") as fh:
        json.dump({"capture_ids": ids, "line_overlap_findings": saved}, fh, indent=1)
    print("\nsaved /workspace/work/out/saved_findings_index.json")


if __name__ == "__main__":
    main()
