#!/usr/bin/env python3
"""Verify the packaged phantom bytes and numerical array contract."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ct_reference import ROOT, validate_dataset


def main() -> None:
    manifest = json.loads((ROOT / "data/generated/manifest.json").read_text())
    entries = manifest["datasets"]
    precision_manifest=ROOT/"data/generated/precision_manifest.json"
    if precision_manifest.exists():
        entries += json.loads(precision_manifest.read_text())["datasets"]
    if not entries:
        raise ValueError("Dataset manifest is empty")
    records = []
    for entry in entries:
        path = (ROOT / entry["path"]).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError("Dataset path leaves the project directory")
        payload = path.read_bytes()
        if len(payload) != entry["size_bytes"]:
            raise ValueError(f"Size mismatch: {path.name}")
        if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path.name}")
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
        audit = validate_dataset(data)
        if audit["shape"] != entry["shape"] or audit["sinogram_shape"] != entry["sinogram_shape"]:
            raise ValueError(f"Manifest dimensions disagree: {path.name}")
        for name in ("image", "sinogram", "angles", "detectors", "ellipses",
                     "pixel_spacing", "detector_spacing"):
            expected_dtype=np.dtype(entry.get("stored_dtype","float64"))
            if data[name].dtype != expected_dtype:
                raise ValueError(f"Expected {expected_dtype} for {path.name}:{name}")
        if str(data["data_kind"]) != "synthetic_analytic_line_integrals":
            raise ValueError(f"Unexpected source type: {path.name}")
        records.append({"file": str(path.relative_to(ROOT)),
                        "sha256_verified": True, **audit})
    print(json.dumps({"passed": True, "count": len(records), "datasets": records}, indent=2))


if __name__ == "__main__":
    main()
