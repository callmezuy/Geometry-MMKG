## E12 `Spatial-VRD`: Shapley values of text (T), RGB (R), depth (D) (test, half tie rule)

### main MRR: v(TRD) − v(∅) = 0.2728 (v(∅) = 0.0000)

| Player | φ (mean ± sd over seeds) | Share | φ per seed [95% CI] |
|---|---|---|---|
| T | +0.0221 ± 0.0004 | 8.1 % | +0.0220 [+0.0207, +0.0233] / +0.0217 [+0.0205, +0.0230] / +0.0225 [+0.0212, +0.0237] |
| R | +0.2446 ± 0.0000 | 89.7 % | +0.2445 [+0.2405, +0.2486] / +0.2446 [+0.2405, +0.2486] / +0.2446 [+0.2405, +0.2487] |
| D | +0.0061 ± 0.0002 | 2.2 % | +0.0062 [+0.0054, +0.0069] / +0.0063 [+0.0055, +0.0070] / +0.0060 [+0.0052, +0.0067] |

φ_D / φ_R = 0.025 [0.023, 0.027]: **depth contributes less than RGB**. T-R interaction (reported only): +0.0279.

### in-image MRR: v(TRD) − v(∅) = 0.3444 (v(∅) = 0.1133)

| Player | φ (mean ± sd over seeds) | Share | φ per seed [95% CI] |
|---|---|---|---|
| T | +0.1109 ± 0.0016 | 32.2 % | +0.1128 [+0.1106, +0.1150] / +0.1102 [+0.1080, +0.1123] / +0.1099 [+0.1077, +0.1120] |
| R | +0.1527 ± 0.0011 | 44.3 % | +0.1521 [+0.1487, +0.1554] / +0.1540 [+0.1507, +0.1574] / +0.1521 [+0.1487, +0.1554] |
| D | +0.0807 ± 0.0011 | 23.4 % | +0.0811 [+0.0796, +0.0826] / +0.0795 [+0.0780, +0.0810] / +0.0816 [+0.0801, +0.0831] |

φ_D / φ_R = 0.529 [0.516, 0.543]: **depth contributes less than RGB**. T-R interaction (reported only): -0.0776.

### relation MRR: v(TRD) − v(∅) = 0.4676 (v(∅) = 0.0378)

| Player | φ (mean ± sd over seeds) | Share | φ per seed [95% CI] |
|---|---|---|---|
| T | +0.0535 ± 0.0075 | 11.4 % | +0.0449 [+0.0435, +0.0464] / +0.0587 [+0.0569, +0.0605] / +0.0569 [+0.0551, +0.0587] |
| R | +0.4099 ± 0.0056 | 87.7 % | +0.4163 [+0.4115, +0.4210] / +0.4066 [+0.4019, +0.4113] / +0.4068 [+0.4020, +0.4115] |
| D | +0.0043 ± 0.0057 | 0.9 % | +0.0107 [+0.0100, +0.0116] / +0.0001 [-0.0006, +0.0007] / +0.0020 [+0.0013, +0.0026] |

φ_D / φ_R = 0.010 [0.009, 0.012]: **depth contributes less than RGB**. T-R interaction (reported only): +0.0017.

## E12 `FB15k-237-IMG` (test, half tie rule)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `fixed_no_text` − `rgb_only` | depth vector without text (6.2) | incomplete | | | | |
| `no_depth` − `text_only` | RGB without depth (6.3) | +0.0024 ± 0.0002 | +0.0025 [+0.0001, +0.0047] / +0.0023 [-0.0000, +0.0045] / +0.0026 [+0.0004, +0.0049] | 22.85 (p 0.002) | **equal** |  |
| `fixed` − `no_depth` | depth (E3, half rule) | +0.0011 ± 0.0014 | +0.0027 [+0.0007, +0.0048] / +0.0004 [-0.0015, +0.0022] / +0.0003 [-0.0018, +0.0022] | 1.40 (p 0.295) | **equal** |  |

## E12 `MKG-Y` (test, half tie rule)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `no_depth` − `text_only` | RGB without depth (6.3) | +0.0155 | +0.0155 [+0.0089, +0.0221] | – | **yes** |  |
| `fixed` − `no_depth` | depth (E3, half rule) | -0.0028 | -0.0028 [-0.0080, +0.0024] | – | **equal** |  |

## Readings (pre-registered rules, spec 6)

- **Spatial-VRD, mrr**: depth contributes less than RGB
- **Spatial-VRD, in_image**: depth contributes less than RGB
- **Spatial-VRD, relation**: depth contributes less than RGB
- **6.3 MMKG** (keep C2: MKG-Y): C2 unchanged: depth adds nothing to MMKG, even on a dataset where the images help

