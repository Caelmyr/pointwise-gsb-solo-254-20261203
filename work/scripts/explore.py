"""Phase-0 exploration of the two opening observations."""
import sys

sys.path[:0] = ["/opt/pointwise-env/site-packages", "/workspace", "/workspace/work/scripts"]
import json

import numpy as np

from elementraster.native import parse_capture  # noqa: E402
from elementraster import energy  # noqa: E402

BASE = "/workspace/work/extracts"
ZIPS = {
    "measure-11": f"{BASE}/measure-11",
    "measure-12": f"{BASE}/measure-12",
}

REGIONS = {
    "left": (slice(5, 12), slice(4, 11)),
    "right": (slice(6, 13), slice(17, 24)),
}


def load(path):
    with open(f"{path}/observation.json", "rb") as fh:
        header = json.load(fh)
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.write(f"{path}/observation.json", "observation.json")
        import os
        for name in os.listdir(f"{path}/native"):
            zf.write(f"{path}/native/{name}", f"native/{name}")
    return parse_capture(buf.getvalue()), header


def main():
    captures = {}
    for key, path in ZIPS.items():
        cap, header = load(path)
        captures[key] = cap
        print(f"=== {key} ===")
        print("shape", cap.shape, "channels", cap.channels, "visits", cap.visits,
              "beam", header["beam_kev"], "monitor", header["fixture_monitor"])
        dose = cap.array("dose_pc")[0]
        support = cap.active(0)
        print("active sites", int(support.sum()), "dose median",
              float(np.median(dose[support])), "dose range",
              float(dose[support].min()), float(dose[support].max()))
        bs = cap.array("bin_support")[0]
        print("bin support all-true bins:", int(np.all(bs[support], axis=0).sum()),
              "of", bs.shape[-1])
        for rname, sl in REGIONS.items():
            region_support = support[sl]
            print(f"  region {rname}: cells {region_support.size}, active {int(region_support.sum())}")
        # energy calibration
        settings = {}
        scale = energy.fit(cap, 0, settings, required=False)
        print("calibration intercept %.6f gain %.8f rms %.6f witness err %s"
              % (scale.intercept, scale.gain, scale.fit_rms_kev, scale.witness(0.018)))
        print("energy[0..3]", scale.energy[:4], "energy[-3:]", scale.energy[-3:])
        print("sigma @5.9 keV", scale.sigma(5.8988), "FWHM", 2.35482 * scale.sigma(5.8988))
    print()
    print("nominal vs measured energy near 5.9:")
    for key, cap in captures.items():
        scale = energy.fit(cap, 0, {}, required=False)
        for target in (5.4148, 5.8988, 6.4040, 6.4904):
            ch = np.argmin(np.abs(scale.energy - target))
            print(key, "target", target, "nearest bin", ch, "energy", round(float(scale.energy[ch]), 5))


if __name__ == "__main__":
    main()
