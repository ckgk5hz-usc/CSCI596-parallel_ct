#!/usr/bin/env python3
"""Private, limited DICOM audit without printing patient identifiers.

Supports Part 10 Explicit VR Little Endian datasets and encapsulated lossless
JPEG Process 14 SV1 via FFmpeg. This is an inspection utility, not a general
DICOM reader. The public project does not depend on these private files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from zipfile import ZipFile
import numpy as np

LONG_VR = {b"OB", b"OD", b"OF", b"OL", b"OV", b"OW", b"SQ", b"UC", b"UR", b"UT", b"UN"}
PIXEL = (0x7fe0, 0x0010)
ITEM = (0xfffe, 0xe000)
ITEM_END = (0xfffe, 0xe00d)
SEQ_END = (0xfffe, 0xe0dd)
UNDEFINED = 0xffffffff


def element(raw: bytes, position: int):
    group, number = struct.unpack_from("<HH", raw, position)
    if group == 0xfffe:
        return (group, number), None, struct.unpack_from("<I", raw, position+4)[0], position+8
    vr = raw[position+4:position+6]
    if vr in LONG_VR:
        return (group, number), vr, struct.unpack_from("<I",raw,position+8)[0], position+12
    if len(vr) != 2 or not all(65 <= c <= 90 for c in vr):
        raise ValueError("Only explicit VR little endian is supported")
    return (group, number), vr, struct.unpack_from("<H",raw,position+6)[0], position+8


def skip_undefined(raw: bytes, position: int, end_tag):
    while position+8 <= len(raw):
        tag, vr, length, start = element(raw, position)
        if tag == end_tag:
            return start+length
        if length == UNDEFINED:
            position = skip_undefined(raw, start, ITEM_END if tag == ITEM else SEQ_END)
        else:
            position = start+length
    raise ValueError("Unterminated DICOM sequence")


def parse_safe(raw: bytes):
    if raw[128:132] != b"DICM":
        raise ValueError("Expected DICOM Part 10 preamble")
    # Retain only transfer syntax and pixel representation fields. Never retain
    # patient names, IDs, dates, private tags, or source filenames in the audit.
    fields, position, payload = {}, 132, None
    allowed = {(2,16), (0x28,0x10), (0x28,0x11), (0x28,0x100),
               (0x28,0x101), (0x28,0x103), (0x28,0x1052), (0x28,0x1053)}
    while position+8 <= len(raw):
        tag, vr, length, start = element(raw, position)
        if tag == PIXEL:
            if length != UNDEFINED:
                raise ValueError("This decoder path expects encapsulated JPEG")
            parts, first = [], True
            position = start
            while position+8 <= len(raw):
                tag, _, length, start = element(raw, position)
                if tag == SEQ_END:
                    break
                if tag != ITEM or length == UNDEFINED or start+length > len(raw):
                    raise ValueError("Invalid encapsulated image fragment")
                if not first:
                    parts.append(raw[start:start+length])
                first = False
                position = start+length
            payload = b"".join(parts)
            break
        if tag in allowed:
            value = raw[start:start+length]
            fields[tag] = (struct.unpack("<H",value)[0] if vr == b"US"
                           else value.rstrip(b"\x00 ").decode("ascii"))
        position = (skip_undefined(raw, start, SEQ_END) if length == UNDEFINED else start+length)
        if start+length > len(raw) and length != UNDEFINED:
            raise ValueError("DICOM element exceeds file bounds")
    if payload is None:
        raise ValueError("No image pixel data found")
    return fields, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg is required for this limited audit path")
    records = []
    with ZipFile(args.archive) as archive, tempfile.TemporaryDirectory() as folder:
        entries = [i for i in archive.infolist() if i.filename.lower().endswith(".dcm")
                   and not i.filename.startswith("__MACOSX/")]
        for index, entry in enumerate(entries):
            fields, payload = parse_safe(archive.read(entry))
            syntax = fields.get((2,16))
            if syntax != "1.2.840.10008.1.2.4.70":
                raise ValueError("Unsupported transfer syntax in limited audit")
            rows, columns = fields[(0x28,0x10)], fields[(0x28,0x11)]
            path = Path(folder)/"frame.jpg"
            path.write_bytes(payload)
            process = subprocess.run(["ffmpeg","-v","error","-i",str(path),
                "-frames:v","1","-f","rawvideo","-pix_fmt","gray16le","pipe:1"],
                capture_output=True, timeout=20)
            if process.returncode != 0 or len(process.stdout) != rows*columns*2:
                raise ValueError("Lossless JPEG decoder failed or dimensions differ")
            pixels = np.frombuffer(process.stdout, dtype="<u2").reshape(rows, columns)
            records.append({"index":index, "rows":rows, "columns":columns,
                            "bits_allocated":fields.get((0x28,0x100)),
                            "bits_stored":fields.get((0x28,0x101)),
                            "pixel_representation":fields.get((0x28,0x103)),
                            "transfer_syntax_uid":syntax,
                            "decoded":True, "nonconstant_pixels":bool(np.ptp(pixels)>0),
                            "decoded_pixel_min":int(pixels.min()), "decoded_pixel_max":int(pixels.max())})
    result = {"source_description":"User-provided prior imaging-class DICOM archive",
              "archive_sha256":hashlib.sha256(args.archive.read_bytes()).hexdigest(),
              "archive_size_bytes":args.archive.stat().st_size,
              "dicom_count":len(records), "all_decoded":bool(records) and all(r["decoded"] for r in records),
              "dimensions":dict(Counter(f"{r['rows']}x{r['columns']}" for r in records)),
              "pixel_validation_scope":"Successful lossless JPEG decoding, size checks, and pixel variation only. No HU calibration, de-identification, provenance, or reuse-rights validation.",
              "projection_data":False, "public_redistribution_cleared":False,
              "raw_images_in_public_package":False, "records":records}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ["dicom_count","all_decoded","dimensions","projection_data"]},indent=2))


if __name__ == "__main__":
    main()
