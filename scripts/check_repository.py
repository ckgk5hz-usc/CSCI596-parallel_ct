#!/usr/bin/env python3
"""Check result provenance, arithmetic summaries, source syntax and local links."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT


def read_csv(name):
    with (ROOT/"results/final"/name).open() as f:return list(csv.DictReader(f))


def check_summaries(raw,summary,keys,metrics):
    """Recompute each aggregate and require every raw row to belong to one group."""
    groups={}
    for row in raw:
        key=tuple(row[k] for k in keys)
        groups.setdefault(key,[]).append(row)
    assert len({tuple(r[k] for k in keys) for r in summary})==len(summary)
    assert set(groups)=={tuple(r[k] for k in keys) for r in summary}
    for row in summary:
        runs=groups[tuple(row[k] for k in keys)]
        assert len(runs)==int(row['repeats'])
        assert sorted(int(r['repeat']) for r in runs)==list(range(len(runs)))
        for field,(source,statistic) in metrics.items():
            values=np.asarray([float(r[source]) for r in runs])
            assert np.isfinite(values).all() and np.all(values>=0),(field,row)
            expected=statistic(values)*1000
            np.testing.assert_allclose(expected,float(row[field]),rtol=1e-12,atol=1e-12)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--numerical",action="store_true",help="Recheck all recorded CPU sizes/modes/thread counts")
    args=p.parse_args()
    env=json.loads((ROOT/"results/final/environment.json").read_text())
    raw=read_csv("cpu_raw.csv");summary=read_csv("cpu_summary.csv")
    assert len(raw)==env["cpu_runs"]
    check_summaries(raw,summary,['size','mode','threads'],{
        'median_ms':('total_seconds',np.median),
        'q25_ms':('total_seconds',lambda a:np.quantile(a,.25)),
        'q75_ms':('total_seconds',lambda a:np.quantile(a,.75)),
        'bp_median_ms':('compute_seconds',np.median),
        'filter_median_ms':('filter_seconds',np.median)})
    for row in summary:
        subset=[r for r in raw if (r['size'],r['mode'],r['threads'])==(row['size'],row['mode'],row['threads'])]
        assert len(subset)==int(row['repeats'])
        np.testing.assert_allclose(np.median([float(r['total_seconds']) for r in subset])*1000,float(row['median_ms']),rtol=1e-12,atol=0)
        assert all(int(r['actual_threads'])==int(row['actual_threads']) for r in subset)
        assert row['output_dtype']==('float64' if row['mode'] in ('fp64','mixed') else 'float32')
        assert row['filter_dtype']==('float64' if row['mode']=='fp64' else 'float32')
        same=next(r for r in summary if r['size']==row['size'] and r['mode']==row['mode'] and r['threads']=='0')
        high=next(r for r in summary if r['size']==row['size'] and r['mode']=='fp64' and r['threads']=='0')
        np.testing.assert_allclose(float(same['median_ms'])/float(row['median_ms']),float(row['thread_speedup']),rtol=1e-12)
        np.testing.assert_allclose(float(high['median_ms'])/float(row['median_ms']),float(row['speedup_vs_serial_fp64']),rtol=1e-12)
    for size in env['settings']['sizes']:
        h=next(r for r in summary if int(r['size'])==size and r['mode']=='fp64' and r['threads']=='0')
        l=next(r for r in summary if int(r['size'])==size and r['mode']=='fp32' and r['threads']=='0')
        assert int(h['principal_buffer_bytes'])==2*int(l['principal_buffer_bytes'])
    adaptive=read_csv('adaptive_raw.csv');assert len(adaptive)==env['adaptive_runs']
    check_summaries(adaptive,read_csv('adaptive_summary.csv'),['case','size','mode','tolerance'],{
        'median_ms':('total_seconds',np.median),
        'q25_ms':('total_seconds',lambda a:np.quantile(a,.25)),
        'q75_ms':('total_seconds',lambda a:np.quantile(a,.75))})
    baselines=read_csv('policy_baseline_raw.csv')
    baseline_summary=read_csv('policy_baseline_summary.csv')
    assert len(baselines)==env['policy_baseline_runs']
    check_summaries(baselines,baseline_summary,['case','size','mode'],{
        'median_ms':('total_seconds',np.median),
        'q25_ms':('total_seconds',lambda a:np.quantile(a,.25)),
        'q75_ms':('total_seconds',lambda a:np.quantile(a,.75))})
    for case in {r['case'] for r in adaptive}:
        for repeat in range(env['settings']['repeats']):
            runs=[r for r in adaptive+baselines if r['case']==case and int(r['repeat'])==repeat]
            assert sorted(int(r['order_index']) for r in runs)==list(range(8))
            assert len({r['actual_threads'] for r in runs})==1
    for row in read_csv('adaptive_summary.csv'):
        subset=[r for r in adaptive if (r['case'],r['mode'],r['tolerance'])==(row['case'],row['mode'],row['tolerance'])]
        assert len(subset)==int(row['repeats'])
        np.testing.assert_allclose(np.median([float(r['total_seconds']) for r in subset])*1000,float(row['median_ms']),rtol=1e-12)
        assert max(int(r['violating_pixels']) for r in subset)==int(row['violating_pixels_worst_run'])
        assert sum(r['selected_mode']=='fp64_fallback' for r in subset)==int(row['fp64_fallback_runs'])
        np.testing.assert_allclose(max(float(r['max_abs']) for r in subset),float(row['max_abs_worst_run']),rtol=1e-12)
        np.testing.assert_allclose(np.median([float(r['refined_fraction']) for r in subset]),float(row['refined_fraction_median']),rtol=1e-12)
        for mode in ['fp64','fp32']:
            baseline=next(r for r in baseline_summary if r['case']==row['case'] and r['size']==row['size'] and r['mode']==mode)
            np.testing.assert_allclose(float(baseline['median_ms'])/float(row['median_ms']),float(row['speedup_vs_uniform_'+mode]),rtol=1e-12)
    for name,digest in env.get('source_sha256',{}).items():
        assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==digest,f'Measured source changed: {name}'
    for name,digest in env.get('repository_source_sha256',{}).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,f'Measured source changed: {name}'
    mpi=json.loads((ROOT/'results/final/mpi_status.json').read_text())
    mpi_count=0
    if mpi['status']=='measured':
        mpi_raw=read_csv('mpi_raw.csv');mpi_count=len(mpi_raw)
        assert mpi_count==mpi['runs'] and mpi['validated']
        check_summaries(mpi_raw,read_csv('mpi_summary.csv'),['size','precision','ranks'],{
            'native_median_ms':('native_seconds',np.median),
            'compute_median_ms':('compute_seconds',np.median),
            'distribution_median_ms':('distribution_seconds',np.median),
            'gather_median_ms':('gather_seconds',np.median),
            'helper_median_ms':('helper_seconds',np.median)})
        assert all(r['exactly_matches_serial']=='True' for r in mpi_raw)
        assert all(float(r['helper_seconds'])>=float(r['launch_seconds'])>=float(r['native_seconds']) for r in mpi_raw)
        for name,digest in mpi.get('source_sha256',{}).items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,f'Measured MPI source changed: {name}'
    else:
        assert mpi['status']=='not_run'
        assert not (ROOT/'results/final/mpi_raw.csv').exists()
        assert not (ROOT/'results/final/mpi_summary.csv').exists()
    tests=json.loads((ROOT/'results/final/test_status.json').read_text())
    assert tests['success'] and tests['passed']+tests['skipped']==tests['run']
    cuda=json.loads((ROOT/'results/final/cuda_status.json').read_text())
    assert cuda['status'] in ('not_run','measured')
    if cuda['status']=='not_run':assert not cuda['hardware_validated'] and not cuda['kernel_compiled']
    gpu_calls=0;colab_test_counts=None
    if cuda['status']=='measured':
        from import_colab_run import validate_cuda,cuda_tables,parse_capture
        validate_cuda(cuda)
        expected_raw,expected_summary=cuda_tables(cuda)
        actual_raw=read_csv('cuda_raw.csv');actual_summary=read_csv('cuda_summary.csv')
        gpu_calls=len(expected_raw)
        assert len(actual_raw)==len(expected_raw) and len(actual_summary)==len(expected_summary)
        for expected_rows,actual_rows in [(expected_raw,actual_raw),(expected_summary,actual_summary)]:
            for expected,actual in zip(expected_rows,actual_rows,strict=True):
                assert set(expected)==set(actual)
                for key,value in expected.items():
                    if value is None:assert actual[key]==''
                    elif isinstance(value,bool):assert actual[key]==str(value)
                    elif isinstance(value,(int,float)):
                        np.testing.assert_allclose(float(actual[key]),value,rtol=1e-12,atol=1e-14)
                    else:assert actual[key]==str(value)
        if cuda.get('provenance',{}).get('origin')=='user_provided_colab_console':
            provenance=cuda['provenance'];capture=ROOT/'results/final'/provenance['capture']
            payload=capture.read_bytes()
            assert hashlib.sha256(payload).hexdigest()==provenance['capture_sha256']
            original,recorded_tests,_=parse_capture(payload.decode('utf-8'))
            assert original['results']==cuda['results'] and original['source_sha256']==cuda['source_sha256']
            imported=json.loads((ROOT/'results/final/colab/test_status.json').read_text())
            for key in ['run','passed','skipped','failed','errors','success','tests']:
                assert imported[key]==recorded_tests[key]
            colab_test_counts={key:imported[key] for key in ['passed','skipped']}
    for name,digest in cuda.get('source_sha256',{}).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,f'CUDA source changed: {name}'
    counter=json.loads((ROOT/'results/final/policy_counterexample.json').read_text())
    assert counter['all_probes_miss_error'] and counter['violating_pixels']>0
    for parent in ['src','scripts','tests']:
        for path in (ROOT/parent).glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    required=['README.md','LICENSE','CITATION.cff','.github/workflows/ci.yml','docs/METHODOLOGY.md','docs/RESULTS.md','docs/RELATED_WORK.md','docs/REPRODUCIBILITY.md','docs/RESEARCH_PROPOSAL.md','docs/CRITICAL_REVIEW.md']
    for name in required:assert (ROOT/name).is_file(),name
    for path in [ROOT/'README.md',*(ROOT/'docs').glob('*.md')]:
        for link in re.findall(r'!?\[[^\]]*\]\(([^\)\n]+)\)',path.read_text()):
            if link.startswith(('http:','https:','#','mailto:')):continue
            destination=path.parent/link.split('#')[0]
            assert destination.exists(),f'Broken link in {path.name}: {link}'
    for path in (ROOT/'docs/figures').glob('*.svg'):assert ET.parse(path).getroot().tag.endswith('svg')
    for path in (ROOT/'docs/figures').glob('*.png'):
        with Image.open(path) as im:im.verify()
    if args.numerical:
        from ct_pipeline import reconstruct,numerical_error
        from run_experiments import phantom
        for size in env['settings']['sizes']:
            data=phantom('head',size)
            reference,_,_=reconstruct(data,'fp64',0)
            for mode in ['fp64','fp32','kahan32','mixed']:
                serial,_,_=reconstruct(data,mode,0)
                row=next(r for r in summary if int(r['size'])==size and r['mode']==mode and r['threads']=='0')
                np.testing.assert_allclose(numerical_error(reference,serial)['max_abs'],float(row['max_abs']),rtol=1e-10,atol=1e-14)
                for count in env['settings']['threads']:
                    image,_,_=reconstruct(data,mode,count)
                    np.testing.assert_array_equal(image,serial)
            print(f'Numerically revalidated recorded {size} x {size} precision/thread configurations',flush=True)
    print(json.dumps({'passed':True,'cpu_runs_checked':len(raw),'policy_runs_checked':len(adaptive),
        'matched_baseline_runs_checked':len(baselines),'mpi_runs_checked':mpi_count,
        'gpu_runs_checked':gpu_calls,'colab_test_status':colab_test_counts,
        'test_status':{'passed':tests['passed'],'skipped':tests['skipped']},'relative_document_links':'valid'},indent=2))


if __name__=='__main__':main()
