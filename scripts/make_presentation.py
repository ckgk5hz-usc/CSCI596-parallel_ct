#!/usr/bin/env python3
"""Build an offline browser presentation and its editable Markdown storyboard."""
import base64
import csv
from html import escape
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from ct_reference import ROOT
from import_colab_run import cuda_tables


def plain(element):
    result=element.text or ''
    for child in element:
        result+=('\n' if child.tag=='br' else plain(child))+(child.tail or '')
    return result


def export_pdf(slides,target):
    import reportlab
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph,Table,TableStyle
    fonts=Path(reportlab.__file__).resolve().parent/'fonts'
    for name,file in [('DeckSans','Vera.ttf'),('DeckSans-Bold','VeraBd.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
    width,height=1152,648;margin=54;usable=width-2*margin
    pdf=canvas.Canvas(str(target/'Parallel_CT_Presentation.pdf'),pagesize=(width,height))
    pdf.setTitle('Parallel CT Reconstruction');pdf.setAuthor('Aditya Subramanian')
    for index,(title,body,figure,notes) in enumerate(slides,1):
        pdf.setFillColor(colors.HexColor('#1e5e7b'));pdf.setFont('DeckSans-Bold',32)
        pdf.drawString(margin,590,title)
        if figure:
            path=ROOT/'docs/figures'/Path(figure).with_suffix('.png')
            image=ImageReader(str(path));iw,ih=image.getSize()
            scale=min(usable/iw,470/ih);w,h=iw*scale,ih*scale
            pdf.drawImage(image,margin+(usable-w)/2,70+(470-h)/2,width=w,height=h,mask='auto')
        else:
            root=ET.fromstring('<root>'+body.replace('<br>','<br/>')+'</root>')
            flow=[]
            style=ParagraphStyle('body',fontName='DeckSans',fontSize=22,leading=30,spaceAfter=14,textColor=colors.HexColor('#17252e'))
            note=ParagraphStyle('note',parent=style,fontSize=16,leading=22)
            for element in root:
                if element.tag=='p':
                    selected=note if element.attrib.get('class')=='note' else style
                    if element.attrib.get('class')=='lead':selected=ParagraphStyle('lead',parent=style,fontSize=29,leading=38,spaceBefore=16)
                    flow.append(Paragraph(escape(plain(element)).replace('\n','<br/>'),selected))
                elif element.tag=='ul':
                    for number,item in enumerate(element,1):
                        flow.append(Paragraph(str(number)+'. '+escape(plain(item)),style))
                elif element.tag=='table':
                    cell=ParagraphStyle('cell',parent=style,fontSize=18,leading=24,spaceAfter=0)
                    data=[[Paragraph(escape(plain(td)),cell) for td in tr] for tr in element]
                    table=Table(data,colWidths=[usable/len(data[0])]*len(data[0]))
                    table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),colors.HexColor('#edf2f5')),
                        ('LINEBELOW',(0,0),(-1,-1),.5,colors.HexColor('#becbd2')),('TOPPADDING',(0,0),(-1,-1),8),
                        ('BOTTOMPADDING',(0,0),(-1,-1),8),('LEFTPADDING',(0,0),(-1,-1),10)]))
                    flow.append(table)
            y=548
            for item in flow:
                _,h=item.wrap(usable,10000)
                y-=getattr(item,'spaceBefore',0)+h
                if y<65:raise ValueError(f'Slide {index} text overflows its page')
                item.drawOn(pdf,margin,y)
                y-=getattr(item,'spaceAfter',14)
        pdf.setStrokeColor(colors.HexColor('#cbd3d8'));pdf.line(margin,43,width-margin,43)
        pdf.setFillColor(colors.HexColor('#62727d'));pdf.setFont('DeckSans',10)
        pdf.drawString(margin,25,'Aditya Subramanian, CSCI596')
        pdf.drawRightString(width-margin,25,f'{index} / {len(slides)}')
        pdf.textAnnotation(notes,Rect=(width-34,15,width-20,30),Open=False)
        pdf.showPage()
    pdf.save()


def main():
    with (ROOT/'results/final/cpu_summary.csv').open() as f:rows=list(csv.DictReader(f))
    top=max(int(r['size']) for r in rows)
    high=next(r for r in rows if int(r['size'])==top and r['mode']=='fp64' and r['threads']=='0')
    low=next(r for r in rows if int(r['size'])==top and r['mode']=='fp32' and r['threads']=='0')
    best=min([r for r in rows if int(r['size'])==top and r['mode']=='fp32' and r['threads']!='0'],key=lambda r:float(r['median_ms']))
    tests=json.loads((ROOT/'results/final/test_status.json').read_text())
    example=json.loads((ROOT/'results/final/policy_counterexample.json').read_text())
    with (ROOT/'results/final/adaptive_summary.csv').open() as f:policy=list(csv.DictReader(f))
    speedups=[float(r['speedup_vs_uniform_fp64']) for r in policy]
    gpu=json.loads((ROOT/'results/final/cuda_status.json').read_text())
    gpu_valid=bool(gpu.get('hardware_validated'))
    _,gpu_summary=cuda_tables(gpu)
    gr={r['mode']:r for r in gpu_summary}
    colab_path=ROOT/'results/final/colab/test_status.json'
    colab=json.loads(colab_path.read_text()) if gpu.get('provenance',{}).get('origin')=='user_provided_colab_console' else None
    slides=[
        ('Parallel CT Reconstruction',
         f'<p class="subtitle">Aditya Subramanian<br>CSCI596, November 2026</p><p class="lead">How much can precision reduction and parallel execution reduce filtered-backprojection time?</p><p>{float(best["speedup_vs_serial_fp64"]):.2f}x combined CPU speedup at {top} x {top}, 360 views on this shared host</p>',
         None,'CT reconstruction combines measurements taken from many angles. Repeating the calculation for every pixel makes it a useful parallel-computing problem. This project asks how much work can be saved with 32-bit numbers and several CPU cores, and whether selective 64-bit recomputation is worthwhile. The headline combines precision reduction and threading; it is not the effect of precision alone.'),
        ('Question and scope',
         '<p>Simulate X-ray measurements from many angles, then rebuild a 2D test image.</p><ul><li>Use the same scan geometry, interpolation and image scale for each comparison.</li><li>Compare 64-bit and 32-bit arithmetic, summation methods and parallel execution.</li><li>Test whether recomputing selected image patches saves work.</li></ul><p class="note">The test objects, called phantoms, are synthetic. Clinical scanner validation is outside this study.</p>',
         None,'A phantom is an artificial object whose correct image is known. The input is a table of simulated X-ray line integrals, called a sinogram. It is generated directly from ellipses rather than from an already reconstructed DICOM image. The same data and geometry are used for every execution path so that numerical and timing differences have a clear comparison.'),
        ('Previous work',
         '<table><tr><th>Work</th><th>Established contribution</th></tr><tr><td>Kak and Slaney</td><td>FBP reconstruction theory</td></tr><tr><td>ASTRA</td><td>GPU projection and reconstruction tools</td></tr><tr><td>Maass et al., 2011</td><td>Lower-precision CT representation</td></tr><tr><td>Nourazar and Goossens, 2021</td><td>Tensor Core mixed precision for iterative CT</td></tr><tr><td>Liu et al., 2017 / Nikitin, 2023</td><td>GPU operator precision and full-pipeline processing</td></tr></table><p class="note">The project contributes an implementation, controlled measurements and a sampled tile policy. A literature-wide first-method claim has not been established.</p>',
         None,'FBP, GPU tomography and lower-precision reconstruction already have substantial prior work. The course extension here is a local tile-selection rule combined with parallel refinement and a timing-based fallback. The project evaluates that rule and its limits; it does not establish a literature-wide first. Primary sources: https://slaney.org/pct/pct-toc.html ; https://doi.org/10.1364/OE.24.025129 ; https://doi.org/10.1118/1.3528218 ; https://doi.org/10.1007/s11554-020-01069-5 ; https://doi.org/10.1109/TCI.2017.2675705 ; https://doi.org/10.1107/S1600577522010311 . Published toolbox speedups are not matched baselines here.'),
        ('Reconstruction method','', 'methodology.svg',
         'Filtered backprojection has two main steps. First, a ramp filter adjusts each projection in the frequency domain. Second, each output pixel gathers an interpolated contribution from every angle. The contributions are summed and scaled by pi divided by the number of views. The known phantom provides a separate image-quality reference, while the serial FP64 calculation provides the numerical reference.'),
        ('Parallel decomposition','', 'parallel_mapping.svg',
         'Each pixel owns its angle sum, so different workers can reconstruct different pixels without updating a shared accumulator. OpenMP assigns rows to threads in one process. MPI assigns row slabs to separate processes and gathers the finished rows. Both preserve the angle order within a pixel and match serial values within each precision mode. CUDA uses the shared pixel expression, but device execution remains unvalidated.'),
        ('FP64 to FP32 reduction',
         f'<table><tr><th>Path</th><th>Filter and interpolation</th><th>Accumulator / output</th></tr><tr><td>FP64</td><td>FP64</td><td>FP64</td></tr><tr><td>FP32</td><td>FP32</td><td>FP32</td></tr><tr><td>Kahan32</td><td>FP32</td><td>Compensated FP32</td></tr><tr><td>Mixed</td><td>FP32</td><td>FP64</td></tr></table><p>Three main arrays: {int(high["principal_buffer_bytes"])/2**20:.2f} MiB in FP64 and {int(low["principal_buffer_bytes"])/2**20:.2f} MiB in FP32.</p><p class="note">These counts exclude the retained master dataset and temporary workspace. They are not peak process memory.</p>',
         None,'FP64 stores a number in eight bytes; FP32 uses four. The full FP32 path keeps filtering, interpolation, accumulation and saved output in single precision. Kahan accumulation compensates for some summation error; the mixed mode accumulates in FP64. Neither can undo earlier coordinate rounding. The reported memory reduction covers three main arrays, not the complete Python process, and the selective paths retain both precisions.'),
        ('CPU precision and thread results','', 'scaling.png',
         f'At {top} pixels per dimension, serial FP64 is {float(high["median_ms"]):.2f} ms and serial FP32 is {float(low["median_ms"]):.2f} ms. The fastest measured FP32 configuration is {float(best["median_ms"]):.2f} ms with {best["actual_threads"]} actual OpenMP threads. Timings include in-memory filtering and wrapper work. This is a shared host.'),
        ('Numerical error and image quality','', 'precision.png',
         f'Maximum full-FP32 numerical error at {top} x {top} is {float(low["max_abs"]):.3e} versus serial FP64. Error against the phantom is larger because the reconstruction is discretized. Those metrics answer different questions.'),
        ('MPI communication and startup','', 'mpi.png',
         'The left panel includes broadcast, local computation and gathering. The right panel adds filtering, temporary files and process startup. Same-precision MPI outputs match serial exactly in the recorded experiments.'),
        ('Sampled precision and runtime fallback','', 'precision_policy.svg',
         'A tile is a small rectangular patch of the image. Nine sentinel positions, at its corners, edge midpoints and center, are calculated in both precisions. Large sampled differences flag the tile for FP64 recomputation. Before the full FP32 pass, a timing estimate can choose uniform FP64 instead. Probing and decision costs remain in total runtime. This is a heuristic decision, not an error certificate.'),
        ('Policy results and a counterexample',
         f'<p>Policy speedup versus matched uniform FP64 ranges from {min(speedups):.2f}x to {max(speedups):.2f}x. There is no consistent acceleration.</p><p class="note">The head and random-ellipse cases met their tested tolerances. A manufactured filtered-projection input gives:</p><table><tr><th>Quantity</th><th>Measured value</th></tr><tr><td>Maximum sentinel difference</td><td>0</td></tr><tr><td>Maximum full-image difference</td><td>{example["max_full_image_error"]:.3e}</td></tr><tr><td>Pixels above tolerance 1e-6</td><td>{example["violating_pixels"]}</td></tr></table><p>Finite tile samples do not certify every output pixel.</p>',
         None,'Uniform FP64 and FP32 baselines were interleaved with policy settings in shuffled order on each phantom. Speedup below one means slower. Probe overhead and widespread refinement limit gains; a small apparent win on this shared host is not a general performance guarantee. The counterexample is an operator input designed to expose sparse sampling, not a patient scan or a claim about clinical error frequency.'),
        ('Findings and reproducible deliverables',
         f'<ul><li>Full FP32 halves the storage of the main numerical arrays.</li><li>The combined CPU precision/thread speedup is {float(best["speedup_vs_serial_fp64"]):.2f}x in the saved experiment.</li><li>MPI communication and startup costs affect one-shot performance.</li><li>Sampled refinement needs a timing decision and has no general error guarantee.</li></ul><p>{tests["passed"]} local checks passed. {tests["skipped"]} CUDA hardware checks were skipped.</p><p class="note">Next: after GPU access, compile and validate the CUDA kernels, then repeat the matched accuracy and timing study. The CPU/MPI results remain the tested baseline.</p>',
         None,'The practical finding is that complete FP32 and ordinary CPU parallelism help in this experiment, while local precision selection is not a consistent win. The repository preserves the code, raw data, references and a counterexample so that this conclusion can be checked. For the GPU follow-up, estimate one working session for compilation and validation, one for matched benchmarks, and one for analysis and updated figures. These depend on GPU access and successful checks. Run make reproduce to regenerate the current evidence.')]
    if gpu_valid:
        slides.insert(7,('GPU precision results','', 'cuda.png',
            f"On {gpu['gpu']}, {gpu['size']} x {gpu['size']} and {gpu['views']} views, warm FP64 takes {gr['fp64']['median_total_ms']:.2f} ms and FP32 takes {gr['fp32']['median_total_ms']:.2f} ms. This is {gr['fp32']['speedup_vs_gpu_fp64']:.2f}x for precision reduction on the same GPU, including transfers, not a CPU/GPU speedup. Maximum FP32 error versus the same-session CPU FP64 reference is {gr['fp32']['max_abs_worst_run']:.3e}. All {sum(len(r['runs']) for r in gpu['results'])} measured calls are preserved. The recorded source hashes match this repository."))
        title,body,figure,notes=slides[0]
        body+=f'<p class="note">GPU validation: {gr["fp32"]["speedup_vs_gpu_fp64"]:.2f}x FP64-to-FP32 speedup on {gpu["gpu"]}, measured separately.</p>'
        slides[0]=(title,body,figure,notes)
        for index,(title,body,figure,notes) in enumerate(slides):
            if title=='Parallel decomposition':
                notes=notes.replace('CUDA uses the shared pixel expression, but device execution remains unvalidated.',
                    'CUDA uses the shared pixel expression and was compiled and validated on the separately recorded '+gpu['gpu']+' session.')
            if title=='Policy results and a counterexample':
                body=body.replace('<p class="note">The head and random-ellipse cases met their tested tolerances. A manufactured filtered-projection input gives:</p>',
                    f'<p class="note">The tested phantom cases met their tolerances. On the GPU, sampled refinement recomputes {100*gr["sampled"]["refined_pixel_fraction_median"]:.1f}% of pixels and takes {gr["sampled"]["median_total_ms"]:.2f} ms versus {gr["fp64"]["median_total_ms"]:.2f} ms for FP64. A manufactured CPU operator input gives:</p>')
            slides[index]=(title,body,figure,notes)
        test_line=f"Local host: {tests['passed']} passed, {tests['skipped']} GPU tests skipped."
        if colab:test_line+=f" Colab: {colab['passed']} passed, {colab['skipped']} MPI test skipped."
        slides[-1]=('Findings and next comparison',
            f'<ul><li>Full FP32 halves the storage of the main numerical arrays.</li><li>The saved CPU precision/thread speedup is {float(best["speedup_vs_serial_fp64"]):.2f}x.</li><li>FP64-to-FP32 reduction on the GPU gives {gr["fp32"]["speedup_vs_gpu_fp64"]:.2f}x warm total speedup.</li><li>Selective precision has measurable overhead and no general error guarantee.</li></ul><p class="note">{test_line}</p><p class="note">Next: collect matched CPU timings in the GPU session before reporting CPU-to-GPU speedup. The current table compares precisions on one GPU.</p>',
            None,'GPU kernels now compile and both reported CUDA hardware tests pass. CPU/MPI validation and GPU validation were executed on separate hosts; their test counts are not one combined suite run. The GPU precision comparison is valid because FP64 and FP32 were measured on the same T4. A CPU/GPU acceleration ratio still needs same-session CPU timings. The complete console capture, source hashes, raw calls and independent summaries are included in the repository.')
    target=ROOT/'presentation';target.mkdir(exist_ok=True)
    sections=[];markdown=['# Parallel CT Reconstruction','', 'Aditya Subramanian, CSCI596, November 2026','']
    for index,(title,body,figure,notes) in enumerate(slides,1):
        if figure:
            path=ROOT/'docs/figures'/figure
            mime='image/svg+xml' if path.suffix=='.svg' else 'image/png'
            encoded=base64.b64encode(path.read_bytes()).decode()
            body+=f'<img class="evidence" src="data:{mime};base64,{encoded}" alt="{escape(title)}">'
        sections.append(f'<section id="slide-{index}"><h1>{escape(title)}</h1><main>{body}</main><aside>{escape(notes)}</aside><footer>Aditya Subramanian <span>{index} / {len(slides)}</span></footer></section>')
        markdown.extend([f'## {index}. {title}',''])
        if figure:markdown.extend([f'![{title}](../docs/figures/{figure})',''])
        markdown.extend(['Speaker notes: '+notes,''])
    style='''
*{box-sizing:border-box}body{margin:0;background:#e9edf0;color:#17252e;font-family:Arial,Helvetica,sans-serif}section{display:none;width:100vw;min-height:100vh;background:white;padding:5vh 6vw 8vh;position:relative}section.active{display:flex;flex-direction:column}h1{font-size:clamp(28px,3vw,46px);margin:0 0 3vh;line-height:1.15;color:#1e5e7b}main{flex:1;font-size:clamp(19px,1.8vw,28px);line-height:1.45}p{margin:.65em 0}li{margin:.55em 0}.subtitle{font-size:clamp(20px,2vw,32px);color:#59666e}.lead{font-size:clamp(28px,3vw,44px);max-width:1050px;margin-top:8vh}.note{font-size:clamp(16px,1.4vw,22px);color:#59666e}.evidence{display:block;max-width:100%;height:68vh;object-fit:contain;margin:0 auto}table{border-collapse:collapse;width:100%;font-size:clamp(17px,1.6vw,25px);margin:2vh 0}th,td{padding:1.1vh 1vw;border-bottom:1px solid #c3cdd3;text-align:left}th{background:#edf2f5}footer{position:absolute;left:6vw;right:6vw;bottom:2vh;font-size:14px;color:#62727d;border-top:1px solid #cbd3d8;padding-top:1vh}footer span{float:right}aside{display:none;font-size:18px;margin-top:2vh;background:#f0f4f6;padding:1em}.notes aside{display:block}.help{position:fixed;right:1vw;top:1vh;font-size:12px;color:#6b7780;z-index:5}@media print{body{background:white}.help{display:none}section,section.active{display:block;width:100%;height:100vh;page-break-after:always;break-after:page}aside{display:none!important}h1{font-size:32pt}main{font-size:19pt}.evidence{height:66vh}@page{size:16in 9in;margin:0}}
'''
    script='''let position=0;const slides=[...document.querySelectorAll('section')];function show(i){position=Math.max(0,Math.min(slides.length-1,i));slides.forEach((s,j)=>s.classList.toggle('active',j===position));location.hash='slide-'+(position+1)}document.addEventListener('keydown',e=>{if(['ArrowRight','PageDown',' '].includes(e.key)){e.preventDefault();show(position+1)}if(['ArrowLeft','PageUp'].includes(e.key)){e.preventDefault();show(position-1)}if(e.key==='Home')show(0);if(e.key==='End')show(slides.length-1);if(e.key.toLowerCase()==='n')document.body.classList.toggle('notes')});const initial=parseInt(location.hash.replace('#slide-',''))-1;show(Number.isFinite(initial)?initial:0);'''
    html='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Parallel CT Reconstruction</title><style>'+style+'</style><div class="help">Arrow keys: slides. N: notes. Browser print: all slides.</div>'+''.join(sections)+'<script>'+script+'</script></html>'
    (target/'index.html').write_text(html)
    (target/'PRESENTATION.md').write_text('\n'.join(markdown))
    export_pdf(slides,target)
    (target/'README.md').write_text(f'# Presentation\n\nOpen `Parallel_CT_Presentation.pdf` for the {len(slides)}-slide presentation. PDF comments contain speaker notes and primary-source links.\n\n`index.html` embeds every figure and works offline. Use arrow keys, Page Up/Page Down, Home/End, or Space. Press N for speaker notes. Browser print produces all {len(slides)} slides.\n\nThe Markdown storyboard is editable. Regenerate the presentation after measurements or figures change with `python3 scripts/make_presentation.py`. The HTML source contains editable text and tables.\n')
    print(f'Created a {len(slides)}-slide PDF and offline HTML presentation, with speaker notes.')


if __name__=='__main__':main()
