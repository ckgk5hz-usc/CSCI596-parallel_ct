#!/usr/bin/env python3
"""Reconstruct a generated or supplied 2D parallel-beam dataset."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import make_dataset,quality
from ct_pipeline import MODES,reconstruct,numerical_error


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,help="NPZ using the documented dataset schema")
    p.add_argument("--size",type=int,default=256)
    p.add_argument("--views",type=int,default=360)
    p.add_argument("--mode",choices=MODES,default="fp32")
    p.add_argument("--backend",choices=["cpu","mpi","cuda"],default="cpu")
    p.add_argument("--ranks",type=int,default=2)
    p.add_argument("--threads",type=int,default=4,help="0 selects the serial CPU loop")
    p.add_argument("--tile",type=int,default=16)
    p.add_argument("--tolerance",type=float,default=1e-6)
    p.add_argument("--output",type=Path,default=Path("output/reconstruction.npz"))
    p.add_argument("--compare",action="store_true",help="Also compute a serial FP64 reference")
    args=p.parse_args()
    if args.output.suffix != ".npz":
        p.error("--output must end in .npz")
    if args.input:
        with np.load(args.input,allow_pickle=False) as f:
            data={k:f[k] for k in f.files}
    else:
        data=make_dataset(args.size,args.views)
    if args.backend=="cpu":
        image,metrics,mask=reconstruct(data,args.mode,args.threads,args.tile,args.tolerance)
    elif args.backend=="cuda":
        from ct_cuda import reconstruct_cuda
        image,metrics,mask=reconstruct_cuda(data,args.mode,args.tile,args.tolerance)
    else:
        if args.mode not in ("fp32","fp64"):p.error("The MPI backend supports fp32 and fp64")
        from ct_mpi import reconstruct_mpi
        image,metrics=reconstruct_mpi(data,args.mode,args.ranks)
        mask=None
    metrics["backend"]=args.backend
    metrics["phantom_quality"]=quality(data["image"],image)
    if args.compare:
        reference,_,_=reconstruct(data,"fp64",0)
        metrics["numerical_vs_fp64"]=numerical_error(reference,image)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    arrays={"image":image,"ground_truth":data["image"],"metrics_json":np.asarray(json.dumps(metrics))}
    if mask is not None: arrays["selected_tiles"]=mask
    np.savez_compressed(args.output,**arrays)
    args.output.with_suffix(".json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(json.dumps({"output":str(args.output),**metrics},indent=2))


if __name__=="__main__":
    main()
