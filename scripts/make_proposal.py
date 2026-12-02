#!/usr/bin/env python3
"""Write the short proposal and its editable Markdown from measured pilot data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from make_report import ROOT, STYLES, table, text


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#999999"))
    canvas.setLineWidth(.35)
    canvas.line(.65*inch,.53*inch,7.85*inch,.53*inch)
    canvas.setFont("ReportSans",8)
    canvas.drawString(.65*inch,.35*inch,"CSCI596 | Research proposal | Aditya Subramanian")
    canvas.drawRightString(7.85*inch,.35*inch,str(doc.page))
    canvas.restoreState()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,
                        default=ROOT/"docs/archive/2026-11-18/CSCI596_CT_Research_Proposal_Aditya_Subramanian.pdf")
    args=parser.parse_args()
    data=json.loads((ROOT/"results/precision_pilot.json").read_text())
    rows=[s for s in data["summary"] if s["case"]=="ellipse_head" and s["size"]==256]
    high=next(s for s in rows if s["mode"]=="fp64")
    low=next(s for s in rows if s["mode"]=="fp32")
    adaptive=next(s for s in rows if s["mode"]=="selective" and s["tolerance"]==1e-4)
    tight=next(s for s in rows if s["mode"]=="selective" and s["tolerance"]==1e-6)
    title="Error-Guided Selective Precision for Parallel CT Backprojection"
    meta="Aditya Subramanian | CSCI596 | November 18, 2026"
    references=[
        ("[1] C. Maass, M. Baer, and M. Kachelriess. CT image reconstruction with half precision floating-point values. Medical Physics 38 Suppl. 1, S95 (2011).",
         "https://doi.org/10.1118/1.3528218"),
        ("[2] M. Nourazar and B. Goossens. Accelerating iterative CT reconstruction algorithms using Tensor Cores. J. Real-Time Image Processing 18, 1979-1991 (2021).",
         "https://doi.org/10.1007/s11554-020-01069-5"),
        ("[3] R. Liu et al. GPU-based Branchless Distance-Driven Projection and Backprojection. IEEE Trans. Computational Imaging 3(4), 617-632 (2017).",
         "https://doi.org/10.1109/TCI.2017.2675705"),
        ("[4] V. Nikitin. TomocuPy - efficient GPU-based tomographic reconstruction with asynchronous data processing. J. Synchrotron Radiation 30, 179-191 (2023).",
         "https://doi.org/10.1107/S1600577522010311"),
        ("[5] N. J. Higham. The Accuracy of Floating Point Summation. SIAM J. Scientific Computing 14(4), 783-799 (1993).",
         "https://doi.org/10.1137/0914050")]
    sections=[
        ("1. Goal",[
            "Develop and evaluate a method that chooses numerical precision for image tiles during parallel 2D CT backprojection. The aim is to use inexpensive FP32 computation where it is sufficiently accurate and selectively recompute tiles in FP64, while accounting for the cost of that decision. Numerical accuracy will be measured against a uniform-FP64 reference for the same discrete reconstruction."]),
        ("2. Specific objectives",[
            "1. Design a low-cost error indicator using detector-value slopes and accumulation behavior; measure how often it misses tiles exceeding a requested numerical tolerance.",
            "2. Map selected tiles to a parallel refinement queue. Use cheap input summaries and a calibrated runtime model to choose selective execution or uniform FP64 before paying for the full indicator pass.",
            "3. Compare accuracy and total execution time with uniform FP32, uniform FP64, simpler selection rules, and alternative summation methods on separate development and test phantoms."]),
        ("3. Current knowledge and proposed extension",[
            "Lower precision in CT is established: Maass et al. studied half-precision representation [1], and Nourazar and Goossens used mixed-precision Tensor Cores for iterative CT [2]. Liu et al. analyzed interpolation precision in GPU projection operators [3]. TomocuPy combines low-precision reconstruction with an optimized processing pipeline [4]. Summation-error analysis provides an additional numerical foundation [5].",
            "The proposed extension to parallel image decomposition is a numerical-risk-based tile assignment coupled to a runtime decision. The research question is whether local interpolation sensitivity and accumulation information can select enough of the necessary FP64 work without costing more than they save. The indicator, threshold policy, and runtime model are the proposed project contributions. A literature-wide claim of originality has not been established."]),
        ("4. Techniques to be used",[
            "Use analytical ellipse phantoms and a shared ramp filter to hold the reconstruction model fixed. Develop the selector in C++/OpenMP, then investigate CUDA kernels and a compact queue of selected tiles. Replace the CPU prototype's expensive per-pixel FP64 indicator bookkeeping with cheaper arithmetic or precomputed tile summaries. Compare accumulation-only and slope-aware indicators; include pairwise or compensated accumulation as competing approaches. The initial indicator is heuristic; a summation term alone does not bound all interpolation and coordinate errors."])
    ]
    evaluation=("Evaluate image sizes 128-1024, multiple view counts, tile sizes 8/16/32, and numerical tolerances from 1e-7 to 1e-4 on normalized inputs. Separate phantom families used for policy development from those used for testing. Record maximum numerical error, missed-error frequency, fraction recomputed, and repeated runtime. Measure filtering, selection, refinement, allocation, and CPU-GPU transfers separately and together; compare baselines with identical inputs and timing scope.")
    expected=("The hypothesis is that selective precision can improve runtime at matched numerical accuracy when the indicator is cheap and only a small fraction of pixels needs FP64. Expected outputs are a specified indicator and policy, a parallel prototype, and an empirical map of where the method helps or fails. Speedup is not guaranteed: highly conservative estimates, widespread refinement, or data movement may remove the benefit. No clinical image-quality or dose-reduction claim is proposed.")
    pilot=(f"A CPU proof of concept already runs, and all 13 tests pass. The new experiment contains {data['raw_run_count']} timing runs across two phantom types and two image sizes. For the 256 x 256 head phantom, the table reports one actual CPU thread, 360 views, and five repetitions. Timing includes setup, selection, and recomputation, but excludes the common filter.")
    pilot_result=(f"At tolerance 1e-4, plain FP32 already meets the target, yet the selector recomputes {100*adaptive['refined_pixel_fraction']:.1f}% of pixels. At 1e-6 it recomputes every tile ({tight['wall_median_ms']:.2f} ms). No final tolerance violations occurred in the 16 distinct selective input/tolerance cases. This does not prove a bound. The current method is slower; improving the indicator and decision cost is the research task. CUDA is not yet implemented.")
    pilot_rows=[["Mode", "Median time", "Max error vs FP64"],
        ["FP64",f"{high['wall_median_ms']:.2f} ms","0"],
        ["FP32",f"{low['wall_median_ms']:.2f} ms",f"{low['max_abs_vs_fp64']:.2e}"],
        ["Selective, tolerance 1e-4",f"{adaptive['wall_median_ms']:.2f} ms",f"{adaptive['max_abs_vs_fp64']:.2e}"]]
    STYLES.add(ParagraphStyle("ProposalTitle",fontName="ReportSans-Bold",fontSize=16,
                             leading=20,spaceAfter=12))
    STYLES.add(ParagraphStyle("ProposalRef",fontName="ReportSans",fontSize=8.1,
                             leading=10.5,spaceAfter=5))
    story=[text(title,"ProposalTitle"),text(meta,"ReportSmall")]
    markdown=["# "+title,"",meta,""]
    for name,paragraphs in sections:
        story.append(text(name,"ReportHeading"))
        markdown.extend(["## "+name,""])
        for paragraph in paragraphs:
            story.append(text(paragraph))
            markdown.extend([paragraph,""])
    story.extend([PageBreak(),text("Evaluation and expected results","ProposalTitle"),
                  text("Evaluation plan","ReportHeading"),text(evaluation),
                  text("5. Expected results","ReportHeading"),text(expected),
                  text("Preliminary work and remaining challenge","ReportHeading"),text(pilot),
                  table(pilot_rows,[3.2,1.8,2.2]),Spacer(1,8),text(pilot_result,"ReportSmall"),
                  text("References","ReportHeading")])
    markdown.extend(["## Evaluation plan","",evaluation,"","## 5. Expected results","",expected,"",
                     "## Preliminary work and remaining challenge","",pilot,"",
                     "| Mode | Median time | Max error vs FP64 |","| --- | ---: | ---: |"])
    markdown.extend("| "+" | ".join(row)+" |" for row in pilot_rows[1:])
    markdown.extend(["",pilot_result,"","## References",""])
    for citation,url in references:
        label=escape(url.removeprefix("https://doi.org/"))
        story.append(Paragraph(escape(citation)+f' <link href="{escape(url)}">{label}</link>',STYLES["ProposalRef"]))
        markdown.extend([citation+f" [{url.removeprefix('https://doi.org/')}]({url})",""])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    doc=SimpleDocTemplate(str(args.output),leftMargin=.65*inch,rightMargin=.65*inch,
        topMargin=.55*inch,bottomMargin=.7*inch,title=title,author="Aditya Subramanian")
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    (ROOT/"docs/archive/2026-11-18/RESEARCH_PROPOSAL.md").write_text("\n".join(markdown))
    print(args.output)


if __name__=="__main__":
    main()
