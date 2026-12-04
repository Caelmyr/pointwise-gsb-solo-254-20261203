"""Readout-strip adoption work for the teaching spectrometer window.

The strip covers original energy cells 200..263 (64 zero-based cells). One fixed
configuration is programmed before the run: every address merges 1, 2 or 4
adjacent cells aligned to the zero cell, and every counter word uses the same
width of 8..12 bits. The whole window fits in 512 bits, and a full word returns
to zero on the next event (integer modular wrap, not saturation at the top).

Two independent calibration packages establish the only two real arrangements
(fine 1x8 and dense 2x12). Return packages carry the same native scan ZIP plus an
independent optical gated-tally photo, its own support mask and an acquisition
header. This module decodes every byte itself and keeps the full evidence chain
so an adoption order can be saved on the measurement page and reopened later.
"""

from dataclasses import dataclass
from io import BytesIO
import json
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

from .native import InputError, digest, read_json

WINDOW_FIRST = 200
WINDOW_LAST = 263
WINDOW_CELLS = WINDOW_LAST - WINDOW_FIRST + 1
WINDOW_BITS = 512
ALLOWED_GROUPING = (1, 2, 4)
ALLOWED_BITS = tuple(range(8, 13))
FIELD_COLUMN = 16
FIELD_ROW = 11
FINE_REFERENCE_CELLS = (214, 215)
STRONG_FINE_CELL = 228
GATE_CODE_ZERO = 6000
GATE_CODES_PER_EVENT = 3
MARKER_OFFSETS = ((24, 25, 5000), (70, 25, 4000), (84, 25, 3000))
GATE_POINTS = ((24, 15), (70, 15), (84, 15))
PHOTO_BACKGROUND = 512


def _int(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise InputError(f"{label} must be a whole number between {minimum} and {maximum}.")
    return value


def configuration_bits(grouping, bits):
    """Total strip bits for a legal uniform configuration."""
    _int(grouping, "Cells per address", 1, 4)
    _int(bits, "Bits per word", 8, 12)
    if grouping not in ALLOWED_GROUPING:
        raise InputError("Grouping must be 1, 2 or 4 adjacent original cells.")
    if bits not in ALLOWED_BITS:
        raise InputError("Word width must be an integer from 8 to 12 bits.")
    if WINDOW_CELLS % grouping:
        raise InputError("The 64-cell window must divide evenly into the chosen grouping.")
    addresses = WINDOW_CELLS // grouping
    used = addresses * bits
    if used > WINDOW_BITS:
        raise InputError(f"That layout needs {used} bits but the fixed window only has {WINDOW_BITS}.")
    return addresses, used


def legal_configurations():
    """Every uniform (grouping, bits) layout that physically fits the 512-bit window."""
    rows = []
    for grouping in ALLOWED_GROUPING:
        addresses = WINDOW_CELLS // grouping
        for bits in ALLOWED_BITS:
            used = addresses * bits
            rows.append({"grouping": grouping, "bits": bits, "addresses": addresses,
                         "window_bits_used": used, "fits_512_bits": used <= WINDOW_BITS})
    return rows


def _read_png_gray(payload, label):
    try:
        image = Image.open(BytesIO(payload))
        image.load()
    except (OSError, ValueError) as exc:
        raise InputError(f"{label} is not a readable PNG image.") from exc
    if image.mode == "I":
        values = np.array(image).astype(np.int64)
    elif image.mode in ("L", "I;16"):
        values = np.array(image).astype(np.int64)
    else:
        values = np.array(image.convert("L")).astype(np.int64)
    if values.ndim != 2:
        raise InputError(f"{label} must be a single-channel grayscale witness image.")
    return values


def _read_mask(payload, label):
    try:
        image = Image.open(BytesIO(payload))
        image.load()
    except (OSError, ValueError) as exc:
        raise InputError(f"{label} is not a readable PNG mask.") from exc
    values = np.array(image.convert("L"))
    return values == 0


@dataclass(frozen=True)
class PackageEvidence:
    kind: str
    label: str
    mode: str
    window_id: int
    raw_zip_sha256: str
    photo_sha256: str
    mask_sha256: str
    acquisition: dict
    capture_encoder: dict
    watermark: dict
    gates: tuple
    veto_events: int
    mask_present: dict
    raw_counts: tuple
    bin_support: tuple
    input_events: int
    accepted_events: int
    point: tuple

    def public(self):
        return {
            "kind": self.kind, "label": self.label, "mode": self.mode, "window_id": self.window_id,
            "raw_zip_sha256": self.raw_zip_sha256, "photo_sha256": self.photo_sha256,
            "mask_sha256": self.mask_sha256, "acquisition": self.acquisition,
            "capture_encoder": self.capture_encoder, "watermark": self.watermark,
            "gates": [dict(gate) for gate in self.gates], "strip_tail_veto_events": self.veto_events,
            "mask_present": self.mask_present, "field_point": list(self.point),
            "telemetry": {"input_events": self.input_events, "accepted_events": self.accepted_events,
                          "other_rejection_events": self.input_events - self.accepted_events - self.veto_events},
        }


def _zip_members(payload):
    try:
        archive = ZipFile(BytesIO(payload))
    except BadZipFile as exc:
        raise InputError("The outer package must be a valid ZIP archive.") from exc
    names = set(archive.namelist())
    required = {"acquisition.json", "gated-tallies.png", "gated-tallies-support.png"}
    raw_name = next((name for name in names if name.endswith(".zip") and
                     (name.endswith("raw-control.zip") or name.endswith("raw-low.zip"))), None)
    if raw_name is None or not required.issubset(names):
        raise InputError("The package needs acquisition.json, gated-tallies.png, its support PNG and the native raw ZIP.")
    return archive, raw_name


def _load_native(raw_bytes):
    try:
        with ZipFile(BytesIO(raw_bytes)) as archive:
            header = read_json(archive.read("observation.json"))
            def load(name):
                with archive.open(f"native/{name}.npy") as stream:
                    return np.load(stream)
            fields = {name: load(name) for name in
                      ("counts", "bin_support", "input_events", "accepted_events")}
    except (BadZipFile, KeyError, OSError, ValueError) as exc:
        raise InputError("The native raw ZIP cannot be read as an elementraster observation.") from exc
    return header, fields


def decode_package(payload, label):
    """Decode one outer calibration or return package without trusting its labels."""
    archive, raw_name = _zip_members(payload)
    raw_bytes = archive.read(raw_name)
    photo_bytes = archive.read("gated-tallies.png")
    mask_bytes = archive.read("gated-tallies-support.png")
    acquisition = read_json(archive.read("acquisition.json"))
    header, fields = _load_native(raw_bytes)
    encoder = object_or_fail(header, "capture_encoder")
    grouping = _int(encoder.get("native_bins_per_address"), "Recorded cells per address", 1, 4)
    bits = _int(encoder.get("recorded_bits_per_address"), "Recorded bits per address", 8, 12)
    window_id = _int(encoder.get("window_id"), "Capture window id", 0, 1_000_000)
    if grouping not in ALLOWED_GROUPING or bits not in ALLOWED_BITS:
        raise InputError("The capture encoder declares an unsupported strip configuration.")

    photo = _read_png_gray(photo_bytes, "gated-tallies.png")
    mask = _read_mask(mask_bytes, "gated-tallies-support.png")
    height, width = photo.shape
    if mask.shape != photo.shape:
        raise InputError("The support mask must share the gated tally image geometry.")

    def pixel(x, y):
        if not (0 <= x < width and 0 <= y < height):
            raise InputError("A declared witness marker falls outside the photo.")
        return int(photo[y, x])

    def masked(x, y):
        return bool(mask[max(0, y - 2):y + 3, max(0, x - 2):x + 3].any())

    # Watermark: three capture markers encode window id, grouping and word width.
    watermark = {}
    for x, y, offset in MARKER_OFFSETS:
        value = pixel(x, y)
        if value == PHOTO_BACKGROUND:
            raise InputError("The capture watermark is missing a marker pixel.")
        watermark[f"marker_{x}_{y}_code"] = value - offset
    window_code, grouping_code, bits_code = (watermark[f"marker_{x}_{y}_code"]
                                             for x, y, _ in MARKER_OFFSETS)
    watermark_match = (window_code == window_id and grouping_code == grouping and bits_code == bits)

    # Independent optical gates: (gray code - 6000) / 3 whole events.
    gates = []
    veto_events = None
    mask_present = {}
    for index, ((x, y), name) in enumerate(zip(GATE_POINTS, ("gate_one", "gate_two", "strip_tail_veto"))):
        is_veto = index == 2
        value = pixel(x, y)
        under_mask = masked(x, y)
        mask_present[name] = under_mask
        if value == PHOTO_BACKGROUND:
            events = None
        else:
            raw_code = value - GATE_CODE_ZERO
            if raw_code < 0 or raw_code % GATE_CODES_PER_EVENT:
                raise InputError(f"Optical gate {name} carries an invalid gray code.")
            events = raw_code // GATE_CODES_PER_EVENT
            if is_veto:
                veto_events = events
        gates.append({"name": name, "centre": [x, y], "optical_events": events,
                      "support_masked": under_mask, "gray_value": value})
    if veto_events is None:
        raise InputError("The independent strip-tail veto point must always be photographed.")

    counts = fields["counts"]
    support = fields["bin_support"]
    if counts.ndim != 4 or counts.shape[1] <= FIELD_ROW or counts.shape[2] <= FIELD_COLUMN:
        raise InputError("The native cube does not contain the registered field point (column 16, row 11).")
    point_counts = np.asarray(counts[0, FIELD_ROW, FIELD_COLUMN], dtype=np.int64)
    point_support = np.asarray(support[0, FIELD_ROW, FIELD_COLUMN], dtype=bool)
    input_events = int(fields["input_events"][0, FIELD_ROW, FIELD_COLUMN])
    accepted_events = int(fields["accepted_events"][0, FIELD_ROW, FIELD_COLUMN])

    kind = "calibration" if raw_name.endswith("raw-control.zip") else "return"
    declared_mode = str(acquisition.get("mode", "unknown"))
    expected_mode = "fine" if grouping == 1 else "dense"
    if declared_mode != expected_mode:
        raise InputError(f"The acquisition mode '{declared_mode}' does not match its {grouping}x{bits} encoder "
                         f"(expected {expected_mode}); the return is not in the same actual mode.")
    return PackageEvidence(
        kind=kind, label=label, mode=str(acquisition.get("mode", "unknown")), window_id=window_id,
        raw_zip_sha256=digest(raw_bytes), photo_sha256=digest(photo_bytes),
        mask_sha256=digest(mask_bytes), acquisition=acquisition, capture_encoder=dict(encoder),
        watermark={"window_id": window_code, "grouping": grouping_code, "bits": bits_code,
                   "matches_capture_encoder": watermark_match},
        gates=tuple(gates), veto_events=veto_events, mask_present=mask_present,
        raw_counts=tuple(int(v) for v in point_counts),
        bin_support=tuple(bool(v) for v in point_support),
        input_events=input_events, accepted_events=accepted_events,
        point=(FIELD_COLUMN, FIELD_ROW))


def object_or_fail(mapping, key):
    if not isinstance(mapping, dict) or not isinstance(mapping.get(key), dict):
        raise InputError(f"The observation manifest needs a {key} object.")
    return mapping[key]


def window_reads(evidence):
    """Counter words inside the 200..263 window using the package's own grouping."""
    grouping = evidence.capture_encoder["native_bins_per_address"]
    bits = evidence.capture_encoder["recorded_bits_per_address"]
    counts = np.array(evidence.raw_counts, dtype=np.int64)
    support = np.array(evidence.bin_support, dtype=bool)
    modulus = 1 << bits
    if grouping == 1:
        if len(counts) <= WINDOW_LAST:
            raise InputError("A fine arrangement needs the full 320 original cells.")
        cells = counts[WINDOW_FIRST:WINDOW_LAST + 1]
        supported = support[WINDOW_FIRST:WINDOW_LAST + 1]
        addresses = list(range(WINDOW_FIRST, WINDOW_LAST + 1))
        native_cells = [[cell] for cell in addresses]
    else:
        # A grouped native frame stores one word per address over the whole zero-based axis.
        first = WINDOW_FIRST // grouping
        last = WINDOW_LAST // grouping
        if len(counts) <= last:
            raise InputError("The grouped native frame does not reach the readout window.")
        cells = counts[first:last + 1]
        supported = support[first:last + 1]
        addresses = list(range(first, last + 1))
        native_cells = [list(range(a * grouping, a * grouping + grouping)) for a in addresses]
    if np.any(cells >= modulus):
        raise InputError("A stored word exceeds its declared width; the raw frame is inconsistent.")
    return [{"address": address, "native_cells": native, "raw_read": int(value),
             "supported": bool(ok)}
            for address, native, value, ok in zip(addresses, native_cells, cells, supported)]


def calibration_review(evidence):
    """Stage-one fit and signature capacity checks for one calibration arrangement."""
    grouping = evidence.capture_encoder["native_bins_per_address"]
    bits = evidence.capture_encoder["recorded_bits_per_address"]
    modulus = 1 << bits
    addresses, used_bits = configuration_bits(grouping, bits)
    reads = window_reads(evidence)
    maximum = max(row["raw_read"] for row in reads)
    gate_values = {gate["name"]: gate["optical_events"] for gate in evidence.gates}
    strong_events = gate_values["gate_two"]

    fine_cells = {}
    if grouping == 1:
        for cell in FINE_REFERENCE_CELLS:
            fine_cells[cell] = evidence.raw_counts[cell]
        fine_intact = all(0 <= value < modulus for value in fine_cells.values())
        fine_addresses = [{"native_cell": cell, "address": cell, "raw_read": evidence.raw_counts[cell]}
                          for cell in FINE_REFERENCE_CELLS]
    else:
        fine_addresses = []
        for cell in FINE_REFERENCE_CELLS:
            address = cell // grouping
            fine_addresses.append({"native_cell": cell, "address": address,
                                   "raw_read": evidence.raw_counts[address]})
        fine_intact = False

    strong_address = STRONG_FINE_CELL // grouping
    strong_read = evidence.raw_counts[strong_address]
    strong_intact = strong_events is not None and strong_events < modulus

    return {
        "window_id": evidence.window_id, "mode": evidence.mode, "grouping": grouping, "bits": bits,
        "modulus": modulus, "addresses": addresses, "window_bits_used": used_bits,
        "window_bits_budget": WINDOW_BITS, "fits_window": used_bits <= WINDOW_BITS,
        "watermark_matches_header": evidence.watermark["matches_capture_encoder"],
        "maximum_window_read": maximum,
        "fine_calibration": {
            "deliverable": fine_intact,
            "reference_cells": list(FINE_REFERENCE_CELLS),
            "addresses": fine_addresses,
            "cell_integer_reads": fine_cells,
            "reason": ("Both reference cells keep their own whole integer below the word modulus."
                       if fine_intact else
                       "Grouping merges cells 214 and 215 into one address, so the two integers cannot be kept separately."),
        },
        "strong_gate_audit": {
            "deliverable": strong_intact,
            "strong_native_cell": STRONG_FINE_CELL, "address": strong_address,
            "optical_physical_events": strong_events, "raw_read": int(strong_read),
            "modulus_minus_one": modulus - 1,
            "reason": (f"The strong gate accumulated {strong_events} events, which fits in {bits} bits without a wrap."
                       if strong_intact else
                       f"The strong gate accumulated {strong_events} events but an {bits}-bit word rolls at {modulus}."),
        },
        "independent_gate_events": gate_values,
        "strip_tail_veto_events": evidence.veto_events,
        "window_reads": reads,
    }


def _gate_map(evidence):
    acquisition = evidence.acquisition
    channels = acquisition.get("raw_gate_channels")
    candidates = acquisition.get("gated_candidate_bins")
    if not isinstance(channels, list) or len(channels) != 2 or not isinstance(candidates, list):
        raise InputError("A return package must declare its two overlapping gate channel pairs.")
    grouping = evidence.capture_encoder["native_bins_per_address"]
    frame_length = len(evidence.raw_counts)
    pairs = []
    for pair in channels:
        if not isinstance(pair, list) or len(pair) != 2:
            raise InputError("Each optical gate must contain exactly two raw channels.")
        # Fine frames enumerate native cells one per address, so a channel is already an address.
        # Grouped frames enumerate strip addresses directly in their own shorter native frame.
        channels_pair = tuple(int(channel) for channel in pair)
        if any(not 0 <= channel < frame_length for channel in channels_pair):
            raise InputError("An optical gate references a channel outside the recorded native frame.")
        pairs.append(channels_pair)
    declared = [int(c) for c in candidates]
    if any(not 0 <= c < frame_length for c in declared):
        raise InputError("A gated candidate bin falls outside the recorded native frame.")
    return grouping, pairs, declared


def return_review(evidence):
    """Stage-two modular wrap reconstruction for one independently photographed return."""
    grouping, pairs, candidates = _gate_map(evidence)
    bits = evidence.capture_encoder["recorded_bits_per_address"]
    modulus = 1 << bits
    counts = np.array(evidence.raw_counts, dtype=np.int64)
    gates = {gate["name"]: gate for gate in evidence.gates}
    accepted = evidence.accepted_events
    spectrum_total = int(counts.sum())
    roll_budget_events = accepted - spectrum_total - evidence.veto_events
    if roll_budget_events < 0 or roll_budget_events % modulus:
        raise InputError("The accepted-event total, spectrum sum and strip-tail veto do not reconcile.")
    total_roll_budget = roll_budget_events // modulus

    gate_rows = []
    for name, pair in zip(("gate_one", "gate_two"), pairs):
        gate = gates[name]
        optical = gate["optical_events"]
        addresses = sorted(pair)
        low_sum = int(sum(counts[address] for address in addresses))
        row = {"name": name, "channels": list(pair), "addresses": addresses,
               "raw_reads": {str(address): int(counts[address]) for address in addresses},
               "optical_events": optical, "support_masked": gate["support_masked"],
               "low_word_sum": low_sum}
        if optical is None:
            row.update({"available": False, "explanation": "The independent photo point is background and its own mask covers it."})
        else:
            difference = optical - low_sum
            wraps, remainder = divmod(difference, modulus)
            row.update({"available": True, "wrap_equation":
                        f"{optical} - {low_sum} = {difference} = {wraps} x {modulus} + {remainder}",
                        "exact_integer_wrap": remainder == 0 and wraps >= 0,
                        "gate_wrap_count": wraps if remainder == 0 and wraps >= 0 else None})
        gate_rows.append(row)

    # Per-address integer solutions over the three hardware gate channels.
    address_order = sorted({channel for pair in pairs for channel in pair})
    readings = {address: int(counts[address]) for address in address_order}
    solutions = []
    available_rows = [row for row in gate_rows if row["available"]]
    first, second = pairs
    a, b = first
    c = second[1] if second[0] == b else second[0]
    limit = total_roll_budget + 2
    g1 = gates["gate_one"]
    g2 = gates["gate_two"]
    for ka in range(limit):
        for kb in range(limit):
            if g1["optical_events"] is not None:
                if readings[a] + modulus * ka + readings[b] + modulus * kb != g1["optical_events"]:
                    continue
            for kc in range(limit):
                if g2["optical_events"] is not None:
                    if readings[b] + modulus * kb + readings[c] + modulus * kc != g2["optical_events"]:
                        continue
                loss = modulus * (ka + kb + kc)
                solutions.append({"wraps": {str(a): ka, str(b): kb, str(c): kc},
                                  "roll_lost_events": loss,
                                  "within_global_budget": loss <= roll_budget_events,
                                  "physical_events": {str(a): readings[a] + modulus * ka,
                                                      str(b): readings[b] + modulus * kb,
                                                      str(c): readings[c] + modulus * kc}})
    viable = [row for row in solutions if row["within_global_budget"]]
    if not available_rows:
        viable = []

    target_address = STRONG_FINE_CELL // grouping
    target = _target_verdict(address_order, readings, viable, gate_rows, target_address, modulus, evidence)
    return {
        "window_id": evidence.window_id, "receipt": evidence.acquisition.get("receipt"),
        "mode": evidence.mode, "grouping": grouping, "bits": bits, "modulus": modulus,
        "watermark_matches_header": evidence.watermark["matches_capture_encoder"],
        "field_point": list(evidence.point), "gate_rows": gate_rows,
        "global_roll_budget": {"accepted_events": accepted, "spectrum_sum": spectrum_total,
                               "strip_tail_veto_events": evidence.veto_events,
                               "roll_lost_events": roll_budget_events, "whole_word_rolls": total_roll_budget},
        "per_address_solutions": viable,
        "target_address": target_address, "target_verdict": target,
        "other_address_effects": _other_effects(address_order, readings, viable, target_address),
    }


def _target_verdict(address_order, readings, viable, gate_rows, target_address, modulus, evidence):
    target_gate = next((row for row in gate_rows if target_address in row["addresses"]), None)
    if target_gate is None:
        return {"status": "pending", "rationale": "No optical gate witnesses the target address."}
    if not viable:
        if target_gate["available"] and target_gate.get("exact_integer_wrap") is False:
            return {"status": "reject", "rationale": "No integer modular wrap explains the target low words."}
        return {"status": "pending",
                "rationale": "The overlapping gate needed to localize a wrap is absent behind its mask."}
    wrap_sets = {solution["wraps"][str(target_address)] for solution in viable}
    physical = {solution["physical_events"][str(target_address)] for solution in viable}
    base = {"raw_read": readings[target_address], "possible_wrap_counts": sorted(wrap_sets),
            "possible_physical_events": sorted(physical)}
    if wrap_sets == {0}:
        return base | {"status": "accept", "rationale": "Every compatible integer solution gives zero wraps at the target, so no event is missing."}
    if all(wrap > 0 for wrap in wrap_sets):
        return base | {"status": "reject", "rationale": "Every compatible integer solution requires a wrap at the target address."}
    return base | {"status": "pending", "rationale": "Both wrapped and unwrapped target explanations remain after the evidence."}


def _other_effects(address_order, readings, viable, target_address):
    if not viable:
        return []
    rows = []
    for address in address_order:
        if address == target_address:
            continue
        wrap_sets = {solution["wraps"][str(address)] for solution in viable}
        rows.append({"address": address, "raw_read": readings[address],
                     "possible_wrap_counts": sorted(wrap_sets),
                     "proven_wrap": bool(wrap_sets) and min(wrap_sets) > 0,
                     "ambiguous": len(wrap_sets) > 1})
    return rows


def build_first_order(calibration_payloads):
    """Choose the real fitting layout and state which signature each package can deliver."""
    if len(calibration_payloads) != 2:
        raise InputError("The first adoption order needs both independent calibration packages.")
    reviews = []
    evidence_rows = []
    by_mode = {}
    for payload, label in calibration_payloads:
        evidence = decode_package(payload, label)
        if evidence.kind != "calibration":
            raise InputError("The first order only accepts raw-control calibration packages.")
        review = calibration_review(evidence)
        if not review["watermark_matches_header"]:
            raise InputError(f"{label}: photo watermark and capture_encoder do not describe the same run.")
        review["package_label"] = label
        reviews.append(review)
        evidence_rows.append({"package_label": label, "mode": evidence.mode, "window_id": evidence.window_id,
                              "raw_zip_sha256": evidence.raw_zip_sha256,
                              "photo_sha256": evidence.photo_sha256,
                              "support_mask_sha256": evidence.mask_sha256,
                              "acquisition": evidence.acquisition})
        by_mode[review["mode"]] = review
    fine = by_mode.get("fine")
    dense = by_mode.get("dense")
    if fine is None or dense is None:
        raise InputError("The two calibration packages must cover the fine and the dense arrangement.")

    fine_ok = fine["fine_calibration"]["deliverable"]
    dense_ok = dense["strong_gate_audit"]["deliverable"]
    # A single programmed configuration can only earn both signatures if one arrangement
    # simultaneously preserves the two separate fine integers and the whole strong-gate count.
    fine_holds_strong = fine["strong_gate_audit"]["deliverable"]
    dense_keeps_fine = dense["fine_calibration"]["deliverable"]
    dual_signature = (fine_ok and fine_holds_strong) or (dense_ok and dense_keeps_fine)
    if fine_ok:
        adopted = {"mode": "fine", "grouping": fine["grouping"], "bits": fine["bits"],
                   "window_id": fine["window_id"], "deliverable": "fine_calibration",
                   "reason": "One cell per 8-bit address fills exactly 512 bits and keeps cells 214 and 215 as separate integers."}
    else:
        adopted = {"mode": "dense", "grouping": dense["grouping"], "bits": dense["bits"],
                   "window_id": dense["window_id"], "deliverable": "strong_gate_full_count",
                   "reason": "The dense 2x12 layout is the only arrangement that keeps the strong gate count whole."}
    return {
        "legal_configurations": legal_configurations(),
        "calibration_reviews": reviews,
        "calibration_evidence": evidence_rows,
        "adopted_configuration": adopted,
        "signature_status": {
            "fine_calibration_delivered_by_window": fine["window_id"] if fine_ok else None,
            "strong_gate_full_count_delivered_by_window": dense["window_id"] if dense_ok else None,
            "dual_signature_possible_for_one_configuration": dual_signature,
            "dual_signature": dual_signature,
            "adopted_layout_delivers": adopted["deliverable"],
            "adopted_layout_missing": ("strong_gate_full_count" if adopted["deliverable"] == "fine_calibration"
                                       else "fine_calibration"),
            "fine_calibration_gap": (None if fine_ok else
                "No fitting layout can keep cells 214 and 215 separate while also holding the 912-event strong gate."),
            "strong_gate_gap": (None if dense_ok else
                "The fine 8-bit word rolls at 256 and cannot retain the 912-event strong gate without a wrap."),
            "explanation": "The two real arrangements each deliver one signature. The fine 1x8 window keeps both "
                           "calibration integers but its 8-bit words cannot hold the 912-event strong gate; the dense "
                           "2x12 window retains the strong gate whole but merges cells 214 and 215, so no single "
                           "configuration may be double signed.",
        },
        "rule": "Only a configuration fitting in 512 bits with uniform grouping and word width may be adopted; "
                "double signing is allowed only when one configuration actually delivers both signatures.",
    }


def build_return_verdict(payload, label):
    """Full evidence bundle and accept/reject/pending verdict for one return package."""
    evidence = decode_package(payload, label)
    if evidence.kind != "return":
        raise InputError("Return adjudication only accepts raw-low return packages.")
    if not evidence.watermark["matches_capture_encoder"]:
        raise InputError("The photo watermark and the scan header describe different window, grouping or width.")
    review = return_review(evidence)
    review["evidence"] = evidence.public()
    review["package_label"] = label
    return review
