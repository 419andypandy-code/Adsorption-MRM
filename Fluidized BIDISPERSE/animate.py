"""Export a self-contained transient viewer from a column model or saved NPZ."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import numpy as np


def export_animation(output, times, fields, z_faces, r_faces):
    """Package the saved states and grid for offline playback."""
    if len(times) == 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Animation requires increasing saved simulation times.")
    expected_shape = (len(times), len(z_faces) - 1, len(r_faces) - 1, 12)
    if fields.shape != expected_shape:
        raise ValueError(f"Expected column field shape {expected_shape}, got {fields.shape}.")

    data = {
        "times": times.tolist(),
        "z": z_faces.tolist(),
        "r": r_faces.tolist(),
        "shape": fields.shape,
        "minimum": fields.min(axis=(0, 1, 2)).tolist(),
        "maximum": fields.max(axis=(0, 1, 2)).tolist(),
        "states": base64.b64encode(gzip.compress(fields.astype("<f4").tobytes())).decode("ascii"),
    }
    template = Path(__file__).with_name("column_animation.html").read_text(encoding="utf-8")
    Path(output).write_text(template.replace("__COLUMN_DATA__", json.dumps(data)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).parent / "results" / "column_fields.npz"
    parser.add_argument("archive", nargs="?", type=Path, default=default)
    args = parser.parse_args()
    with np.load(args.archive, allow_pickle=False) as data:
        # Original NPZ files store centers on a uniform grid starting at zero.
        z_faces = np.linspace(0, data["z_m"][0] + data["z_m"][-1], len(data["z_m"]) + 1)
        r_faces = np.linspace(0, data["r_m"][0] + data["r_m"][-1], len(data["r_m"]) + 1)
        export_animation(args.archive.with_name("column_transient.html"),
                         data["time_s"], data["c"], z_faces, r_faces)


if __name__ == "__main__":
    main()
