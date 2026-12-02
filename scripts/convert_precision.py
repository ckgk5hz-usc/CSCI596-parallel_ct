#!/usr/bin/env python3
"""Store an existing phantom dataset in FP32 or FP64 without rescaling it."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT,validate_dataset


def convert(source,target,precision="fp32"):
    if precision not in ("fp32","fp64") or target.suffix != ".npz":
        raise ValueError("Choose fp32/fp64 and an output filename ending in .npz")
    dtype=np.dtype("float32" if precision=="fp32" else "float64")
    with np.load(source,allow_pickle=False) as f:
        original={k:f[k] for k in f.files}
    validate_dataset(original)
    converted={k:v.astype(dtype) if v.dtype.kind=='f' else v for k,v in original.items()}
    validate_dataset(converted)
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,**converted)
    with np.load(target,allow_pickle=False) as f:
        restored={k:f[k] for k in f.files}
    audit=validate_dataset(restored)
    return {"path":str(target.relative_to(ROOT)) if target.is_relative_to(ROOT) else str(target),
        "size_bytes":target.stat().st_size,"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
        "stored_dtype":str(dtype),"source":source.name,
        "sinogram_max_quantization_error":float(np.max(np.abs(original['sinogram'].astype(np.float64)-restored['sinogram'].astype(np.float64)))),**audit}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--precision",choices=["fp32","fp64"],default="fp32")
    p.add_argument("--bundled",action="store_true",help="Create FP32 copies of all three supplied FP64 inputs")
    args=p.parse_args()
    if args.bundled:
        manifest=json.loads((ROOT/"data/generated/manifest.json").read_text())
        records=[]
        for item in manifest["datasets"]:
            source=ROOT/item["path"]
            records.append(convert(source,source.with_stem(source.stem+"_fp32"),"fp32"))
        (ROOT/"data/generated/precision_manifest.json").write_text(json.dumps({"datasets":records},indent=2)+"\n")
        print(json.dumps(records,indent=2))
    else:
        if not args.input or not args.output:p.error("Supply --input and --output, or --bundled")
        print(json.dumps(convert(args.input.resolve(),args.output.resolve(),args.precision),indent=2))


if __name__=="__main__":main()
