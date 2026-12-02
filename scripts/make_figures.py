#!/usr/bin/env python3
"""Build the repository's scientific figures and exact architecture diagrams."""
import csv
import json
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyBboxPatch,Rectangle
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT,quality
from ct_pipeline import reconstruct
from run_experiments import phantom
from import_colab_run import cuda_tables

FIG=ROOT/"docs/figures"
BLUE="#246b8e";ORANGE="#bf703d";GREEN="#47836c"


def rows(name):
    with (ROOT/"results/final"/name).open() as f:return list(csv.DictReader(f))


def save(fig,name):
    fig.savefig(FIG/name,dpi=170,bbox_inches="tight",facecolor="white")
    if name.endswith('.svg'):
        fig.savefig(FIG/Path(name).with_suffix('.png'),dpi=170,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def scientific():
    cpu=rows("cpu_summary.csv");sizes=sorted({int(r["size"]) for r in cpu})
    data=phantom("head",256)
    high,_,_=reconstruct(data,"fp64",1)
    low,_,_=reconstruct(data,"fp32",1)
    fig,ax=plt.subplots(2,3,figsize=(12,7.5),constrained_layout=True)
    for a,im,title in [(ax[0,0],data["image"],"Analytical phantom"),(ax[0,1],high,"FP64 reconstruction"),(ax[0,2],low,"Full FP32 reconstruction")]:
        a.imshow(im,cmap="gray",vmin=0,vmax=1);a.set_title(title);a.axis("off")
    ax[1,0].imshow(data["sinogram"].T,cmap="gray",aspect="auto")
    ax[1,0].set(title="Sinogram",xlabel="Projection angle index",ylabel="Detector index")
    error=np.abs(high-low.astype(np.float64))
    im=ax[1,1].imshow(np.maximum(error,1e-10),norm=LogNorm(1e-9,1e-4),cmap="magma")
    ax[1,1].set_title("Numerical difference |FP64 - FP32|");ax[1,1].axis("off")
    fig.colorbar(im,ax=ax[1,1],shrink=.8,label="Absolute attenuation difference")
    row=128
    ax[1,2].plot(data["image"][row],color="#777777",label="Phantom",lw=1)
    ax[1,2].plot(high[row],color=BLUE,label="FP64",lw=1.5)
    ax[1,2].plot(low[row],color=ORANGE,label="FP32",ls="--",lw=1)
    ax[1,2].set(title="Central intensity profile",xlabel="Pixel column",ylabel="Attenuation")
    ax[1,2].legend();ax[1,2].grid(alpha=.2)
    fig.suptitle("Parallel CT reconstruction | 256 x 256 | 360 views",fontsize=16,fontweight="bold")
    save(fig,"reconstruction.png")

    fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
    for mode,color in [("fp64",BLUE),("fp32",ORANGE)]:
        for size,style in zip(sizes,[":","--","-"]*3):
            subset=sorted([r for r in cpu if int(r["size"])==size and r["mode"]==mode and int(r["threads"])>0],key=lambda r:int(r["threads"]))
            x=[int(r["actual_threads"]) for r in subset];y=[float(r["median_ms"]) for r in subset]
            lo=[float(r["median_ms"])-float(r["q25_ms"]) for r in subset]
            hi=[float(r["q75_ms"])-float(r["median_ms"]) for r in subset]
            label=f"{size} {mode.upper()}"
            axes[0].errorbar(x,y,yerr=[lo,hi],fmt="o",ls=style,color=color,capsize=2,label=label)
            axes[1].plot(x,[float(r["thread_speedup"]) for r in subset],"o",ls=style,color=color,label=label)
    axes[0].set(xlabel="Actual OpenMP threads",ylabel="Complete in-memory FBP (ms)",title="Median and interquartile range")
    axes[1].set(xlabel="Actual OpenMP threads",ylabel="Speedup over same-precision serial C++",title="Measured thread scaling")
    for a in axes:a.grid(alpha=.2);a.legend(fontsize=8,ncol=2)
    fig.suptitle("Shared-host CPU measurements; no exclusive-core allocation",fontsize=13)
    save(fig,"scaling.png")

    fig,axes=plt.subplots(1,3,figsize=(13,4.2),constrained_layout=True)
    top=max(sizes)
    memory=[next(r for r in cpu if int(r["size"])==top and r["mode"]==mode and int(r["threads"])==0) for mode in ["fp64","fp32"]]
    values=[int(r["principal_buffer_bytes"])/2**20 for r in memory]
    axes[0].bar(["FP64","FP32"],values,color=[BLUE,ORANGE])
    for i,v in enumerate(values):axes[0].text(i,v,f"{v:.2f} MiB",ha="center",va="bottom")
    axes[0].set(ylabel="MiB",title=f"Three main arrays, {top} x {top}",ylim=(0,max(values)*1.2))
    for mode,color in [("fp32",ORANGE),("kahan32",GREEN),("mixed",BLUE)]:
        subset=sorted([r for r in cpu if r["mode"]==mode and int(r["threads"])==0],key=lambda r:int(r["size"]))
        axes[1].semilogy([int(r["size"]) for r in subset],[float(r["max_abs"]) for r in subset],"o-",label=mode,color=color)
    axes[1].set(xlabel="Image width",ylabel="Max numerical error vs FP64",title="Precision changes numerical error")
    axes[1].legend();axes[1].grid(alpha=.2)
    for mode,color,style in [("fp64",BLUE,"-"),("fp32",ORANGE,"--")]:
        subset=sorted([r for r in cpu if r["mode"]==mode and int(r["threads"])==0],key=lambda r:int(r["size"]))
        axes[2].plot([int(r["size"]) for r in subset],[float(r["phantom_rmse"]) for r in subset],"o",ls=style,color=color,label=mode)
    axes[2].set(xlabel="Image width",ylabel="RMSE against phantom",title="Discretization error is much larger")
    axes[2].legend();axes[2].grid(alpha=.2)
    save(fig,"precision.png")

    fig,axes=plt.subplots(1,5,figsize=(14,3.5),constrained_layout=True)
    axes[0].imshow(data["image"],cmap="gray",vmin=0,vmax=1);axes[0].set_title("Phantom")
    for ax,views in zip(axes[1:],[30,90,180,360]):
        subset=dict(data);indices=np.arange(0,360,360//views)
        subset["angles"]=data["angles"][indices];subset["sinogram"]=data["sinogram"][indices]
        image,_,_=reconstruct(subset,"fp32",1)
        ax.imshow(image,cmap="gray",vmin=0,vmax=1)
        ax.set_title(f"{views} views\nPSNR {quality(data['image'],image)['psnr_db']:.2f} dB")
    for ax in axes:ax.axis("off")
    fig.suptitle("Sparse-view FP32 reconstruction; common 0-1 grayscale window",fontsize=13)
    save(fig,"sparse_views.png")

    adaptive=rows("adaptive_summary.csv")
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),constrained_layout=True)
    for case in sorted({r["case"] for r in adaptive}):
        subset=sorted([r for r in adaptive if r["case"]==case and r["mode"]=="sampled"],key=lambda r:float(r["tolerance"]))
        axes[0].semilogx([float(r["tolerance"]) for r in subset],[100*float(r["refined_fraction_median"]) for r in subset],"o-",label=case)
    axes[0].set(xlabel="Requested absolute tolerance",ylabel="Pixels recomputed in FP64 (%)",title="Sampled tile refinement")
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    for mode,color in [("sampled",ORANGE),("auto",BLUE)]:
        subset=sorted([r for r in adaptive if r["case"]=="head" and r["mode"]==mode],key=lambda r:float(r["tolerance"]))
        medians=np.asarray([float(r["median_ms"]) for r in subset])
        lower=medians-np.asarray([float(r["q25_ms"]) for r in subset])
        upper=np.asarray([float(r["q75_ms"]) for r in subset])-medians
        axes[1].errorbar([float(r["tolerance"]) for r in subset],medians,yerr=[lower,upper],fmt="o-",label=mode,color=color,capsize=2)
    baselines=rows('policy_baseline_summary.csv')
    for mode,color in [('fp64','#555555'),('fp32',GREEN)]:
        baseline=next(r for r in baselines if r['case']=='head' and r['mode']==mode)
        label='Uniform '+mode.upper()
        if mode=='fp32':label+=f", max error {float(baseline['max_abs_worst_run']):.1e}"
        axes[1].axhline(float(baseline['median_ms']),ls='--',color=color,label=label)
        axes[1].axhspan(float(baseline['q25_ms']),float(baseline['q75_ms']),color=color,alpha=.08)
    axes[1].set(xscale='log',xlabel="Requested absolute tolerance",ylabel="Median in-memory FBP time (ms)",title="Matched head comparison; median and IQR")
    axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
    fig.suptitle("Heuristic policy: benchmark observations do not constitute an error guarantee",fontsize=12)
    save(fig,"adaptive.png")

    source=ROOT/"results/final/mpi_summary.csv"
    mpi_status=ROOT/'results/final/mpi_status.json'
    if source.exists() and mpi_status.exists() and json.loads(mpi_status.read_text()).get('status')=='measured':
        mpi=rows("mpi_summary.csv");top=max(int(r["size"]) for r in mpi)
        fig,axes=plt.subplots(1,2,figsize=(10.5,4),constrained_layout=True)
        for mode,color in [("fp64",BLUE),("fp32",ORANGE)]:
            subset=sorted([r for r in mpi if int(r["size"])==top and r["precision"]==mode],key=lambda r:int(r["ranks"]))
            x=[int(r["ranks"]) for r in subset]
            axes[0].plot(x,[float(r["native_median_ms"]) for r in subset],"o-",color=color,label=mode)
            axes[1].plot(x,[float(r["helper_median_ms"]) for r in subset],"o-",color=color,label=mode)
        axes[0].set(title="Broadcast + compute + gather",ylabel="Native MPI region (ms)")
        axes[1].set(title="Filter + launcher + files + reconstruction",ylabel="Complete MPI helper (ms)")
        for ax in axes:ax.set_xlabel("MPI ranks");ax.grid(alpha=.2);ax.legend()
        fig.suptitle(f"{top} x {top}, 360 views | startup cost is reported, not hidden",fontsize=12)
        save(fig,"mpi.png")
    else:
        fig,ax=plt.subplots(figsize=(10,4))
        ax.axis('off')
        ax.text(.5,.58,'MPI benchmark not run in this result set',ha='center',fontsize=19)
        ax.text(.5,.4,'Build the optional Open MPI executable and rerun benchmark_mpi.py',ha='center',fontsize=12)
        save(fig,'mpi.png')


def gpu_figure():
    result=json.loads((ROOT/'results/final/cuda_status.json').read_text())
    _,summary=cuda_tables(result)
    if not summary:
        fig,ax=plt.subplots(figsize=(10,4));ax.axis('off')
        ax.text(.5,.5,'No measured GPU result in this result set',ha='center',fontsize=19)
        save(fig,'cuda.png');return
    labels=[r['mode'] for r in summary];x=np.arange(len(labels))
    medians=np.array([r['median_total_ms'] for r in summary])
    lower=medians-np.array([r['q25_ms'] for r in summary])
    upper=np.array([r['q75_ms'] for r in summary])-medians
    colors=[BLUE,ORANGE,GREEN,'#6c8199','#a86c7d','#806d9c']
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.7),constrained_layout=True)
    axes[0].bar(x,medians,color=colors,yerr=[lower,upper],capsize=3)
    for k,v in enumerate(medians):
        axes[0].text(k+.10 if upper[k]>1 else k,v+.6,f'{v:.2f}',
                     ha='left' if upper[k]>1 else 'center',fontsize=9)
    axes[0].set(xticks=x,xticklabels=labels,ylabel='Warm total time (ms)',
                title='Transfer-inclusive median and IQR',ylim=(0,max(r['q75_ms'] for r in summary)*1.16))
    for k,row in enumerate(summary):axes[1].scatter(k,row['max_abs_worst_run'],s=55,color=colors[k],zorder=3)
    axes[1].plot([3.8,5.2],[result['policy_tolerance']]*2,'--',color='#a14343',label='Policy target: sampled / auto')
    axes[1].set(xticks=x,xticklabels=labels,yscale='log',ylabel='Maximum difference vs same-session CPU FP64',
                title='Numerical error of recorded calls',ylim=(1e-15,1e-3))
    axes[1].legend(fontsize=8,loc='lower left')
    for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle(f"{result['gpu']} | {result['size']} x {result['size']} | {result['views']} views | {result['repeats']} repetitions",fontsize=14,fontweight='bold')
    save(fig,'cuda.png')


def canvas(title,height=7):
    fig,ax=plt.subplots(figsize=(12,height));ax.set(xlim=(0,12),ylim=(0,height));ax.axis("off")
    ax.set_title(title,fontsize=16,fontweight="bold",pad=16)
    return fig,ax


def box(ax,x,y,w,h,label,color="#eaf0f4"):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.08",facecolor=color,edgecolor=BLUE,lw=1.3))
    ax.text(x,y,label,ha="center",va="center",fontsize=10,linespacing=1.5)


def arrow(ax,start,end):
    ax.annotate("",xy=end,xytext=start,arrowprops=dict(arrowstyle="->",color="#536575",lw=1.4,connectionstyle="arc3,rad=0"))


def diagrams():
    fig,ax=canvas("Reconstruction pipeline and precision choices")
    box(ax,6,6.3,5,.65,"Analytical phantom -> parallel-beam sinogram")
    for x,label,color in [(2,"FP64 filter and buffers","#eaf0f4"),(6,"FP32 filter and buffers","#f7eadc"),(10,"FP64 filter + selective FP32/64","#e7f1eb")]:
        box(ax,x,4.8,3.5,.8,label,color);arrow(ax,(6,5.9),(x,5.25));arrow(ax,(x,4.35),(6,3.55))
    box(ax,6,2.95,10,1.05,"Backprojection backend\nSerial / OpenMP: all modes  |  MPI: uniform FP64 / FP32\nCUDA source: pixels / refinement tiles")
    arrow(ax,(6,2.35),(6,1.65))
    box(ax,6,1.15,7.7,.8,"Reconstructed image + numerical / phantom errors + measured timings")
    gpu=json.loads((ROOT/'results/final/cuda_status.json').read_text())
    note=('CPU/MPI measured locally; CUDA validated on '+gpu.get('gpu','the recorded device')+' in a separate GPU run.' if gpu.get('hardware_validated') else 'CPU/MPI measured locally; CUDA source included, device execution not validated in this result set.')
    ax.text(6,.22,note,ha="center",fontsize=9,color="#78502c")
    save(fig,"methodology.svg")

    fig,ax=canvas("Parallel decomposition: independent output pixels",height=5.5)
    for center,title,kind in [(2,"OpenMP: shared-memory rows","rows"),(6,"MPI: rank-owned row slabs","rows"),(10,"CUDA refinement: selected tiles","tiles")]:
        ax.text(center,4.9,title,ha="center",fontsize=11,fontweight="bold")
        x0=center-1.5;y0=1.55;step=3/8
        palette=["#b8d1df","#e8ba92","#b7d5c3","#d5c4e3"]
        for row in range(8):
            for col in range(8):
                group=row//2 if kind=="rows" else (row//4)*2+col//4
                ax.add_patch(Rectangle((x0+col*step,y0+(7-row)*step),step,step,facecolor=palette[group],edgecolor="white",lw=.8))
        label={2:"Threads read the same projections.\nStatic row scheduling; no shared sums.",
               6:"Broadcast projections once.\nGather disjoint reconstructed rows.",
               10:"One block owns each selected tile.\nThreads recompute distinct pixels."}[center]
        ax.text(center,.88,label,ha="center",va="center",fontsize=10,linespacing=1.6)
    ax.text(6,.12,"The angle sum remains local to each pixel. No cross-thread or cross-rank image reduction is required.",ha="center",fontsize=10)
    save(fig,"parallel_mapping.svg")

    fig,ax=canvas("Sampled precision policy and runtime-aware fallback",height=8)
    box(ax,6,7.4,5.4,.6,"FP64 filtered projections + FP32 copy")
    box(ax,6,6.1,6.9,.85,"Nine FP32/FP64 sentinel evaluations per tile\nFlag tiles where sampled error x safety factor exceeds tolerance")
    arrow(ax,(6,7.0),(6,6.58))
    box(ax,6,4.65,6.3,.9,"Compare predicted selective cost with uniform FP64\nProbe costs and flagged area estimate the remaining work")
    arrow(ax,(6,5.61),(6,5.16))
    box(ax,2.7,3.05,4.1,.8,"Uniform FP64 fallback\nSkip the full FP32 image pass","#eaf0f4")
    box(ax,9,3.05,4.2,.8,"Full FP32 image pass\nCompact selected tile IDs","#f7eadc")
    arrow(ax,(4.3,4.13),(2.7,3.53));arrow(ax,(7.7,4.13),(9,3.53))
    box(ax,9,1.65,4.2,.75,"Recompute flagged tiles in FP64\nKeep other FP32 pixel values","#e7f1eb")
    arrow(ax,(9,2.58),(9,2.08))
    box(ax,4.8,.47,5.7,.55,"Return image, actual route, costs and selection mask")
    arrow(ax,(2.7,2.57),(4.1,.81));arrow(ax,(9,1.22),(6.6,.81))
    save(fig,"precision_policy.svg")


if __name__=="__main__":
    FIG.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    scientific();diagrams();gpu_figure()
    print("Wrote reconstruction, scaling, precision, sparse-view, adaptive, MPI and methodology figures.")
