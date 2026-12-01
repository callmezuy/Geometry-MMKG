## E8b: NativE checkpoint, Spatial-VRD (control, seed 42)

(0) Python vs C++ ranks: 0.97871 equal, largest difference 2, 0 unequal among C++ ranks <= 100, |Δ MRR| 1.42e-09 → **pass** (rule amended 01/12/2026, spec 5.2)

### (a) ID vectors: initial vs final (median over entities)

| Entities | cos(initial, final) | ‖final − initial‖ / ‖initial‖ | std of the final vectors |
|---|---|---|---|
| seen | 0.1419 | 4.442 | 0.03151 |
| new | 0.7038 | 4.534 | 0.03585 |

std of the initial uniform distribution 0.00693. Reading: **report numbers**: the numbers are reported without the sentence.

### (b) Attention weights (ID / image / text), weighted by the test triples of each relation

| Entities | ID | image | text |
|---|---|---|---|
| seen | 0.982 | 0.003 | 0.015 |
| new | 0.980 | 0.003 | 0.017 |

### (c) Where the answer stands (every answer of Spatial-VRD is a new entity)

- Share of the seen candidates closer than the answer: **0.224** (random 0.5; 59900 seen candidates per query).
- Percentile of the answer among the new candidates: mean **0.208**, median 0.110 (random 0.5); KS against uniform D = 0.442 (p = 0).
- Reading: **report shape**: the observed shape is written as it is.

### (d) Diagnostic: new entities' ID replaced at test (out-of-distribution input)

| Replacement | MRR | MR | H@1 | H@10 | Δ MRR vs original [95% CI] | Reading |
|---|---|---|---|---|---|---|
| none (original) | 0.0051 | 20448.6 | 0.0000 | 0.0133 | | |
| mean_seen | 0.0353 | 5998.9 | 0.0102 | 0.0765 | +0.0302 [+0.0287, +0.0317] | a cause |
| zero | 0.0352 | 6051.2 | 0.0095 | 0.0771 | +0.0301 [+0.0286, +0.0316] | reported |

Reading of (d1): **a cause**: the random ID part is one cause of the failure (diagnostic, out-of-distribution input).

