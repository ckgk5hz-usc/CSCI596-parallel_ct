# Presentation outline

This is the storyboard for the research-proposal presentation, not completed
slides. It supersedes the original implementation-only presentation direction.

| Slide | Main point | Visual or evidence |
| --- | --- | --- |
| 1 | Can we choose precision locally without spending more on the decision? | Goal: accurate numerical backprojection with limited FP64 work |
| 2 | Low-precision CT and GPU acceleration are established | Concise prior-work comparison from RELATED_WORK.md |
| 3 | The proposed extension assigns precision to tiles based on numerical risk | FP32 pass, indicator, tile decision, selective FP64 recomputation |
| 4 | The indicator and runtime decision are the research problem | Local detector slopes, accumulation behavior, and complete cost model |
| 5 | The CPU pilot exposes a limitation | 123.88 ms FP64 versus 307.78 ms selective at tolerance 1e-4; explain overconservative selection |
| 6 | Compare alternatives at matched numerical accuracy | Fixed precision, simpler indicators, pairwise/compensated accumulation, separate test phantoms |
| 7 | A speed benefit is a hypothesis to test | Expected success conditions and cases where uniform precision should win |
| 8 | Remaining work and deliverables | Cheaper indicator, CUDA queue and timings, validation, final proposal presentation |

Use the same grayscale window for comparable image panels and a clearly
labeled scale for numerical errors. Distinguish FP64-reference numerical error
from reconstruction error against the phantom. Label the indicator heuristic
and the GPU work planned. Cite the precision and GPU prior work; avoid claiming
that mixed precision itself is new.
