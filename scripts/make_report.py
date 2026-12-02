#!/usr/bin/env python3
"""Create the planning PDF from the recorded CPU pilot, without new timings."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                               Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
PAGE_WIDTH, PAGE_HEIGHT = letter
WIDTH = 7.2 * inch
INK = colors.HexColor("#202020")
FONT_DIR = Path(reportlab.__file__).resolve().parent / "fonts"
for name, filename in [("ReportSans", "Vera.ttf"),
                       ("ReportSans-Bold", "VeraBd.ttf"),
                       ("ReportSans-Oblique", "VeraIt.ttf"),
                       ("ReportSans-BoldOblique", "VeraBI.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / filename)))
pdfmetrics.registerFontFamily("ReportSans", normal="ReportSans", bold="ReportSans-Bold",
                              italic="ReportSans-Oblique", boldItalic="ReportSans-BoldOblique")
STYLES = getSampleStyleSheet()
STYLES.add(ParagraphStyle("ReportTitle", fontName="ReportSans-Bold", fontSize=18,
                          leading=23, spaceAfter=14, textColor=INK))
STYLES.add(ParagraphStyle("ReportHeading", fontName="ReportSans-Bold", fontSize=11.8,
                          leading=16, spaceBefore=10, spaceAfter=7, textColor=INK))
STYLES.add(ParagraphStyle("ReportBody", fontName="ReportSans", fontSize=9.7,
                          leading=13.5, spaceAfter=8, textColor=INK))
STYLES.add(ParagraphStyle("ReportSmall", parent=STYLES["ReportBody"], fontSize=8.7,
                          leading=11.6, spaceAfter=6))
STYLES.add(ParagraphStyle("ReportCell", parent=STYLES["ReportSmall"], fontSize=9,
                          leading=12, spaceAfter=0))
STYLES.add(ParagraphStyle("ReportCode", fontName="ReportSans", fontSize=8.8,
                          leading=12, spaceAfter=5, alignment=TA_LEFT))


def para(value: str, style: str = "ReportBody") -> Paragraph:
    return Paragraph(value, STYLES[style])


def text(value: str, style: str = "ReportBody") -> Paragraph:
    return para(escape(value), style)


def heading(value: str) -> Paragraph:
    return text(value, "ReportHeading")


def table(rows: list[list[str]], widths: list[float]) -> Table:
    cells = [[text(str(value), "ReportCell") for value in row] for row in rows]
    out = Table(cells, colWidths=[v * inch for v in widths], repeatRows=1, hAlign="LEFT")
    out.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eeeeee")),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return out


def figure(path: Path, width: float = WIDTH) -> Image:
    out = Image(str(path))
    out.drawHeight = out.imageHeight * width / out.imageWidth
    out.drawWidth = width
    return out


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#999999"))
    canvas.setLineWidth(0.35)
    canvas.line(0.65 * inch, 0.53 * inch, 7.85 * inch, 0.53 * inch)
    canvas.setFillColor(INK)
    canvas.setFont("ReportSans", 8)
    canvas.drawString(0.65 * inch, 0.35 * inch, "CSCI596 | Planning and CPU feasibility | Aditya Subramanian")
    canvas.drawRightString(7.85 * inch, 0.35 * inch, str(doc.page))
    canvas.restoreState()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "docs/archive/2026-11-18/CSCI596_CT_Project_Plan_Aditya_Subramanian.pdf")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = json.loads((ROOT / "results/feasibility.json").read_text())
    env = report["environment"]
    date = datetime.fromisoformat(env["timestamp_utc"]).astimezone(
        ZoneInfo("America/Los_Angeles")).strftime("%B %d, %Y")
    summary = report["benchmark_summary"]
    sizes = sorted({r["size"] for r in summary})
    numerical = report["numerical_validation"]
    sparse = report["sparse_view_quality"]
    bp512 = next(r for r in summary if r["size"] == 512 and r["backend"] == "openmp" and r["threads"] == 4)
    serial512 = next(r for r in summary if r["size"] == 512 and r["backend"] == "serial_cpp")
    story = []

    # Page 1: project decision and scope.
    story += [text("Parallel 2D CT Reconstruction", "ReportTitle"),
              text("Project plan and CPU feasibility study", "ReportHeading"),
              text(f"Aditya Subramanian | CSCI596 | {date}"),
              heading("Project decision"),
              text("Proceed with a focused implementation and performance study. "
                   "The synthetic-data CPU reconstruction works, its numerical checks pass, "
                   "and the independent output pixels give a clear parallel computing problem."),
              heading("The question"),
              text("How much can CPU threads and a GPU reduce CT reconstruction time while "
                   "producing the same image, and where does overhead limit the benefit?"),
              heading("What is being built"),
              table([["Part", "Current status"],
                     ["Inputs", "Three readable synthetic phantom/sinogram datasets"],
                     ["Reference", "NumPy filtered-backprojection implementation"],
                     ["CPU implementation", "Serial C++ and OpenMP, validated and measured"],
                     ["GPU implementation", "CUDA planned; no compiled or measured GPU result yet"],
                     ["Course deliverables", "Final report/repository and presentation remain to be completed"]], [2.0, 5.2]),
              heading("Positioning and prior work"),
              text("Filtered backprojection is established theory [1], and GPU tomography "
                   "already exists in ASTRA and TIGRE [2,3]. The contribution here is an "
                   "understandable implementation, controlled comparisons, reproducible "
                   "measurements, and an explanation of the results. No new reconstruction "
                   "algorithm or clinical improvement is claimed."),
              heading("Preliminary finding"),
              text(f"At 512 x 512 with 360 views, four requested OpenMP threads reduced "
                   f"backprojection from {serial512['bp_median_ms']:.2f} ms to {bp512['bp_median_ms']:.2f} ms "
                   f"({bp512['bp_speedup_vs_serial_cpp']:.2f}x). This is a shared-host pilot; "
                   "reserved-node measurements are the next evidence needed."),
              PageBreak()]

    # Page 2: inputs and their actual validation status.
    data_rows = [["Image", "Sinogram", "File size", "Validation"]]
    for dataset in report["datasets"]:
        data_rows.append([f"{dataset['shape'][0]} x {dataset['shape'][1]}",
                          " x ".join(map(str, dataset["sinogram_shape"])),
                          f"{dataset['size_bytes']:,} B", "Reopened, finite, hash recorded"])
    story += [text("1. Datasets and readability", "ReportTitle"),
              text("Use the generated data as the primary benchmark. They are small, "
                   "deterministic in their numerical content, and already reconstruct successfully."),
              table(data_rows, [1.1, 1.2, 1.3, 3.6]),
              heading("What the files contain"),
              text("Each NPZ contains a ground-truth image, an angle-by-detector sinogram, "
                   "angles, detector coordinates, pixel and detector spacing, ellipse parameters, "
                   "and a geometry label. Numeric arrays use float64. Angles cover [0, pi) "
                   "uniformly without a duplicate endpoint; the image field of view is [-1, 1]."),
              text("The eight custom ellipses are defined in data/config/ellipse_head.json. "
                   "The ground truth samples these ellipses at pixel centers; projections use "
                   "analytical line integrals through the continuous ellipses. This uses a "
                   "different forward construction from the discrete reconstruction. It is "
                   "an idealized simulation with no noise or scatter."),
              text("All three saved files were reopened using allow_pickle=False. Shape, "
                   "finiteness, coordinate spacing, source type, file size, and SHA-256 checks "
                   "pass. Full hashes are in data/generated/manifest.json."),
              heading("Earlier DICOM archive: pixel readability resolved"),
              text("All 20 images at 512 x 512 were decoded successfully using a lossless "
                   "JPEG decoder; dimensions and pixel variation were checked. These are "
                   "reconstructed images, not the projection measurements needed as FBP "
                   "inputs. HU calibration, acquisition geometry, de-identification, and "
                   "redistribution permission were not established. No patient images are "
                   "included in the project archive."),
              heading("LoDoPaB-CT: optional later comparison"),
              text("The paper describes CT-derived reference images paired with simulated "
                   "low-dose parallel-beam measurements [4]. The Zenodo record lists about "
                   "55 GB of ZIP/HDF5 files [5]. Metadata and documentation were inspected; "
                   "external sample pixels were not downloaded or validated. Adding this "
                   "dataset requires an explicit geometry and scaling adapter."),
              PageBreak()]

    # Page 3: method and checks independent of the benchmark.
    quality_rows = [["Image", "NumPy/C++ max difference", "RMSE", "PSNR"]]
    for row in numerical:
        quality_rows.append([f"{row['size']} x {row['size']}",
                             f"{row['cpp_vs_numpy_max_abs']:.2e}",
                             f"{row['rmse']:.5f}", f"{row['psnr_db']:.2f} dB"])
    story += [text("2. Method and numerical checks", "ReportTitle"),
              heading("Reconstruction in three steps"),
              text("1. Filter every projection with a frequency-domain ramp filter. "
                   "Zero-padding reduces circular wraparound."),
              text("2. For each output pixel, interpolate each filtered projection at "
                   "s = x cos(theta) + y sin(theta), and sum over all views."),
              text("3. Multiply the accumulated value by pi / number of views."),
              heading("Parallel decomposition"),
              text("The OpenMP version assigns image rows to threads with static scheduling. "
                   "Each pixel has its own accumulator and writes one output location, so "
                   "threads do not need atomic updates. Serial C++ and OpenMP use the same "
                   "angle order and float64 arithmetic. The Python ramp filter is shared."),
              heading("Eight tests pass"),
              table([["Check", "Purpose"],
                     ["Disk chord lengths; projection mass", "Check the forward model against physical integrals"],
                     ["Disk intensity; shifted-object location", "Check amplitude scaling and coordinate orientation"],
                     ["NumPy, C++, and OpenMP agreement", "Check reconstruction arithmetic across implementations"],
                     ["Wrong geometry; incomplete/duplicate angles", "Reject incompatible reconstruction inputs"],
                     ["NPZ save/load", "Check serialized-data readability"]], [3.0, 4.2]),
              heading("Measured agreement and reconstruction error"),
              table(quality_rows, [1.1, 2.8, 1.4, 1.9]),
              Spacer(1, 8),
              text("All rows use 360 views. The difference column compares two "
                   "implementations. RMSE and PSNR compare the reconstructed image with "
                   "the sampled phantom; these are separate questions. PSNR uses the "
                   "ground-truth max-minus-min range. Numerical agreement does not establish "
                   "clinical image quality.", "ReportSmall"),
              PageBreak()]

    # Page 4: measured CPU performance.
    time_rows = [["Image", "Serial BP", "OpenMP BP (4)", "BP speedup", "Full FBP speedup"]]
    for size in sizes:
        base = next(r for r in summary if r["size"] == size and r["backend"] == "serial_cpp")
        threaded = next(r for r in summary if r["size"] == size and r["backend"] == "openmp" and r["threads"] == 4)
        time_rows.append([f"{size} x {size}", f"{base['bp_median_ms']:.2f} ms",
                          f"{threaded['bp_median_ms']:.2f} ms",
                          f"{threaded['bp_speedup_vs_serial_cpp']:.2f}x",
                          f"{threaded['fbp_speedup_vs_serial_cpp']:.2f}x"])
    story += [text("3. CPU feasibility measurements", "ReportTitle"),
              text("Three image sizes, 360 views, serial C++, and OpenMP with 1/2/4 "
                   "requested threads. Each configuration is warmed once, then measured "
                   "seven times in shuffled order. The raw CSV contains 84 measured runs."),
              table(time_rows, [1.0, 1.25, 1.65, 1.35, 1.95]),
              Spacer(1, 12),
              figure(ROOT / "results/figures/cpu_pilot.png"),
              heading("Timing scope"),
              text("BP is the native backprojection calculation, including angle setup. "
                   "Full FBP is in-memory filtering plus the backprojection wrapper, including "
                   "output allocation and input checks. Both exclude disk I/O, phantom "
                   "generation, plotting, imports, and initial library loading."),
              text(f"At 512 x 512, full FBP takes {serial512['fbp_median_ms']:.2f} ms in serial "
                   f"and {bp512['fbp_median_ms']:.2f} ms with four requested threads. "
                   "The graph compares each input with its matching serial C++ baseline."),
              heading("Limits of this pilot"),
              text("The shared Linux host exposed nine logical CPUs and an Intel Xeon "
                   "Platinum 8573C. GCC 14.2.0 compiled the native code at -O3, without "
                   "fast-math. Actual OpenMP team sizes, core placement, and CPU quota were "
                   "not established. Timing spread is retained in the raw data and summary "
                   "quartiles. These results demonstrate feasibility; final scaling needs "
                   "a reserved node and recorded resource settings."),
              PageBreak()]

    # Page 5: image quality and interpretable visual results.
    sparse_rows = [["Views", "RMSE", "PSNR"]]
    sparse_rows += [[str(r["views"]), f"{r['rmse']:.5f}", f"{r['psnr_db']:.2f} dB"] for r in sparse]
    story += [text("4. Reconstruction visualization", "ReportTitle"),
              text("All image panels below use the same 256 x 256 phantom. The smaller "
                   "view sets are evenly spaced subsets of the 360-view projections."),
              figure(ROOT / "results/figures/reconstruction_preview.png"),
              Spacer(1, 10),
              table(sparse_rows, [2.4, 2.4, 2.4]),
              heading("What the images support"),
              text("Adding views reduces streaking and improves agreement with this "
                   "phantom. Most of the measured PSNR increase occurs before 180 views "
                   "in this example. These noise-free simulations do not measure clinical "
                   "dose reduction or diagnostic quality."),
              text("The sparse-view CSV contains one illustrative runtime per angle "
                   "count. Repeated timings are needed before presenting a measured "
                   "speed-versus-quality tradeoff. Grayscale panels share the 0-to-1 "
                   "display window. The error panel saturates at 0.3; numerical errors "
                   "above that value are still included in the metrics.", "ReportSmall"),
              PageBreak()]

    # Page 6: executable next actions and compact sources.
    story += [text("5. Next steps and references", "ReportTitle"),
              table([["Stage", "Remaining work", "Evidence required"],
                     ["1: CPU", "Reserved-node scaling; record actual teams and affinity", "Raw repeated timings, error bars, environment/allocation record"],
                     ["2: CUDA", "One thread per pixel; same geometry, filter, and precision", "Compiled GPU run; full-image agreement before timing"],
                     ["3: Compare", "Kernel timing and transfer-inclusive reconstruction", "CUDA events [6], synchronized timings, matched CPU baseline"],
                     ["4: Finish", "Final report/repository and presentation", "Measured claims, reproducible run, contribution and limitations"]], [0.9, 3.0, 3.3]),
              Spacer(1, 8),
              text("Allow roughly 1-2 work sessions per stage; the course due date has "
                   "not been supplied. USC documents GPU resource requests through Slurm "
                   "[7]. No cluster job was submitted. CUDA remains unimplemented and "
                   "untested because this environment has neither nvcc nor a visible GPU.", "ReportSmall"),
              heading("Run the existing CPU checks"),
              text("python3 -m pip install -r requirements.txt", "ReportCode"),
              text("make test", "ReportCode"),
              text("python3 scripts/validate_inputs.py", "ReportCode"),
              text("See README.md for environment setup. make benchmark regenerates "
                   "data, timings, and figures; preserve the original pilot before replacing "
                   "it. docs/PROJECT_PLAN.md includes the ten planning questions, and "
                   "docs/EXPERIMENTS.md defines the full measurement protocol.", "ReportSmall"),
              heading("Sources checked November 18, 2026"),
              para('[1] Kak and Slaney. <i>Principles of Computerized Tomographic Imaging.</i> '
                   'IEEE, 1988; SIAM, 2001. '
                   '<link href="https://slaney.org/pct/pct-toc.html">Author-hosted contents.</link>', "ReportSmall"),
              para('[2] van Aarle et al. <i>Optics Express</i> 24, 25129-25147 (2016). '
                   '<link href="https://doi.org/10.1364/OE.24.025129">doi:10.1364/OE.24.025129.</link> '
                   '<link href="https://astra-toolbox.com/">ASTRA official site.</link>', "ReportSmall"),
              para('[3] Biguri et al. TIGRE: a MATLAB-GPU toolbox for CBCT image reconstruction. '
                   '<i>Biomedical Physics &amp; Engineering Express</i> 2(5) (2016). '
                   '<link href="https://github.com/CERN/TIGRE">CERN repository.</link>', "ReportSmall"),
              para('[4] Leuschner et al. LoDoPaB-CT. <i>Scientific Data</i> 8, 109 (2021). '
                   '<link href="https://doi.org/10.1038/s41597-021-00893-z">doi:10.1038/s41597-021-00893-z.</link>', "ReportSmall"),
              para('[5] Leuschner, Schmidt, and Otero Baguer. LoDoPaB-CT Dataset, version 1.0.0. '
                   '<link href="https://zenodo.org/records/3384092">Zenodo record 3384092.</link>', "ReportSmall"),
              para('[6] NVIDIA. CUDA Programming Guide, Asynchronous Execution. '
                   '<link href="https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html">Official documentation.</link>', "ReportSmall"),
              para('[7] USC CARC. '
                   '<link href="https://www.carc.usc.edu/user-guides/advanced-hpc-programming/gpu-programming">GPU Programming</link> and '
                   '<link href="https://www.carc.usc.edu/user-guides/hpc-systems/using-our-hpc-systems/running-jobs">Running Jobs.</link>', "ReportSmall"),
              text("Course guidance: user-supplied FinalNote.pdf, read for final-project "
                   "format and narrative. No external datasets or reconstruction toolboxes "
                   "were used to produce the benchmark results.", "ReportSmall")]

    doc = SimpleDocTemplate(str(args.output), pagesize=letter,
                            rightMargin=0.65 * inch, leftMargin=0.65 * inch,
                            topMargin=0.58 * inch, bottomMargin=0.7 * inch,
                            title="Parallel 2D CT Reconstruction: Project Plan and CPU Feasibility",
                            author="Aditya Subramanian")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(args.output)


if __name__ == "__main__":
    main()
