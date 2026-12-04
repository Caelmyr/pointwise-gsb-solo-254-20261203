"""Persistent adoption-order archive for readout-strip work.

Orders are immutable JSON documents kept next to the SQLite library. Each order
stores the exact outer-package bytes hashes it was built from, the adopted
uniform layout, the calibration signature decision and every independently
adjudicated return, so reopening the measurement page restores the full chain.
"""

from datetime import datetime, timezone
from pathlib import Path
import json

from .native import InputError, compact_json, digest, string_value

ORDERS_DIR = "readout-orders"
MAX_ORDERS = 40
ORDER_KEY = "readout-order"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class OrderArchive:
    def __init__(self, library_root):
        self.folder = Path(library_root) / ORDERS_DIR
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, identity):
        if not isinstance(identity, str) or not identity.startswith("ord-") or "/" in identity or ".." in identity:
            raise InputError("Choose a valid readout adoption order.")
        return self.folder / f"{identity}.json"

    def list_orders(self):
        rows = []
        for path in sorted(self.folder.glob("ord-*.json")):
            document = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"id": document["id"], "label": document.get("label"),
                         "created_at": document["created_at"], "status": document["status"],
                         "adopted": document["adopted_configuration"],
                         "return_count": len(document.get("returns", []))})
        return sorted(rows, key=lambda row: row["created_at"], reverse=True)

    def create(self, first_order, label):
        label = string_value(label, "Adoption order name", 95)
        existing = len(list(self.folder.glob("ord-*.json")))
        if existing >= MAX_ORDERS:
            raise InputError("The local readout order archive reached its limit.")
        identity = "ord-" + digest(compact_json(first_order) + label.encode("utf-8"))[:24]
        path = self._path(identity)
        if path.exists():
            raise InputError("An identical adoption order with this name already exists.")
        document = {"id": identity, "label": label, "created_at": _now(),
                    "schema": "elementraster-readout-order/1", "status": "open",
                    "adopted_configuration": first_order["adopted_configuration"],
                    "signature_status": first_order["signature_status"],
                    "calibration_reviews": first_order["calibration_reviews"],
                    "calibration_evidence": first_order["calibration_evidence"],
                    "legal_configurations": first_order["legal_configurations"],
                    "returns": []}
        self._write(path, document)
        return document

    def add_return(self, identity, verdict, package_label):
        path = self._path(identity)
        if not path.exists():
            raise InputError("The adoption order to extend is no longer archived.")
        document = json.loads(path.read_text(encoding="utf-8"))
        record = {"package_label": package_label,
                  "window_id": verdict["window_id"], "mode": verdict["mode"],
                  "target_address": verdict["target_address"],
                  "verdict": verdict["target_verdict"]["status"],
                  "rationale": verdict["target_verdict"]["rationale"],
                  "evidence_sha256": {
                      "raw_zip": verdict["evidence"]["raw_zip_sha256"],
                      "photo": verdict["evidence"]["photo_sha256"],
                      "support_mask": verdict["evidence"]["mask_sha256"]},
                  "review": verdict}
        document["returns"].append(record)
        document["updated_at"] = _now()
        self._write(path, document)
        return document

    def get(self, identity):
        path = self._path(identity)
        if not path.exists():
            raise InputError("That readout adoption order is not archived here.")
        return json.loads(path.read_text(encoding="utf-8"))

    def _write(self, path, document):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
