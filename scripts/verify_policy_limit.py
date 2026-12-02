#!/usr/bin/env python3
"""A manufactured operator input showing why sentinel sampling is not a bound."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT
from ct_pipeline import Engine


def counterexample():
    engine=Engine();n=35;dx=2/n
    theta=np.array([0.0,np.pi/2])
    high=np.zeros((2,51),dtype=np.float64)
    high[0,11]=100.00001
    low=high.astype(np.float32)
    a,_=engine.backproject(high,theta,n,dx,dx,0)
    b,_=engine.backproject(low,theta,n,dx,dx,0)
    samples,_=engine.probe(high,low,theta,n,dx,dx,tile=16)
    error=np.abs(a-b)
    return {"input_kind":"manufactured filtered-projection operator input, not a patient scan or physical-data validation",
        "image_size":n,"views":2,"detectors":51,"tile":16,"tolerance":1e-6,
        "nonzero_filtered_entry":{"angle":0,"detector":11,"value":100.00001},
        "max_probe_error":float(samples.max()),"max_full_image_error":float(error.max()),
        "violating_pixels":int(np.sum(error>1e-6)),"all_probes_miss_error":bool(samples.max()==0 and error.max()>1e-6)}


if __name__=="__main__":
    result=counterexample()
    assert result["all_probes_miss_error"]
    output=ROOT/"results/final/policy_counterexample.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
