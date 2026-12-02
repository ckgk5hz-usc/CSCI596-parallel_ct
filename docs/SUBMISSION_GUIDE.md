# Submission and reading guide

This guide maps the project to the supplied proposal instructions and the course handout `FinalNote.pdf`. The handout asks for a written report or repository plus a presentation (page 1), recommends a problem-finding-significance narrative (pages 2-3), and gives ten research-planning questions (page 6). The repository contains a completed programming study and a short proposal for its selective-precision extension.

## Read the project in this order

1. Read the [README abstract and terms](../README.md#abstract) for the question, main findings and vocabulary.
2. Read the [research proposal](RESEARCH_PROPOSAL.md) for the extension and the five required sections.
3. Use the [presentation](../presentation/Parallel_CT_Presentation.pdf) and [speaker notes](../presentation/PRESENTATION.md) to follow the argument visually.
4. Use [METHODOLOGY.md](METHODOLOGY.md), [RESULTS.md](RESULTS.md) and [RELATED_WORK.md](RELATED_WORK.md) for equations, full comparisons and primary references.
5. Follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md) to build and check the program.

## Explicit proposal requirements

| Required element | Where it is addressed |
| --- | --- |
| Goal | Proposal: Goal. Reduce reconstruction cost while measuring the numerical change. |
| Specific objectives | Proposal: Specific objectives. Four implementable, measurable tasks. |
| Current knowledge / previous work | Proposal: Current state of knowledge and previous work; full citations in RELATED_WORK.md. |
| Techniques to be used | Proposal: Techniques to be used. FBP, FP32/FP64, OpenMP/MPI, sampled tiles and runtime fallback. |
| Expected results | Proposal: Expected results. Hypotheses are separate from the measured outcomes in RESULTS.md. |

## Research-planning questions from the handout

The primary syllabus match is Topic 2: MPI versus OpenMP programming, decomposition and scalability analysis, and data-parallel accelerator programming with CUDA. Topic 6 scripting wrappers is also represented by the Python-to-native interfaces. CT is the scientific application used to demonstrate these techniques. The separately recorded Colab run supplies device evidence for the CUDA portion.

| Question | Project answer and evidence |
| --- | --- |
| Main goal | Compare reconstruction runtime, array storage and numerical accuracy across precision and parallel execution choices. |
| Tangible benefits | FP32 halves the storage of the three main arrays. The saved CPU comparison measures 4.46x combined precision/thread speedup; this is a shared-host observation. |
| Technical difficulty | FP32 affects coordinates, interpolation and sums. Checking precision and recomputing pixels also costs time. |
| Main approach | Matched full-precision baselines, independent output pixels, nine sample checks per tile, and a runtime decision. |
| How the approach addresses the difficulty | Sparse probes replace expensive per-pixel selection work; the runtime decision can choose a uniform FP64 pass. Measured overhead and failures are retained. |
| Specific contribution | The sampled tile selector, parallel refinement and runtime gate are the course extension. Literature-wide first-method novelty is not claimed. |
| Possible other applications | The comparison and measurement workflow could be adapted to other reconstruction operators after separate numerical validation. |
| How progress is measured | Numerical error, tolerance violations, recomputed area, dtype, array bytes and repeated total runtime against matched baselines. |
| Accomplished work | CPU/MPI implementation, 300 CPU calls, 120 policy calls, 40 matched baseline calls and 36 MPI calls. 30 GPU calls are recorded separately. Local tests: 33 passed, 2 skipped. The separate Colab Tesla T4 run reports 34 passed and 1 MPI test skipped. Both CUDA hardware tests passed. These are separate hosts, not a single combined test-suite run. |
| Remaining work and schedule | The proposal gives a follow-up plan for same-session CPU/GPU comparisons and broader device experiments. Completed GPU validation and remaining comparisons are distinguished. |

## Report and presentation checks

The README serves as the written report and landing page. The 13-slide PDF includes the problem, previous work, method, parallel decomposition, precision comparison, results and significance. Speaker notes explain the calculations, recorded GPU validation and remaining comparisons. The storyboard is included as the handout recommends on page 7.

The package credits Aditya Subramanian. The handout's separate requirement to delineate each team member's role applies to team submissions; this package lists one author and makes no claims about additional teammates.

The scope remains explicit: the data are synthetic 2D parallel-beam projections, and the selective method has no general error guarantee or consistent measured acceleration. CUDA status: Compiled, validated and measured on Tesla T4. The [critical review](CRITICAL_REVIEW.md) records the numerical and benchmark checks behind these statements.
