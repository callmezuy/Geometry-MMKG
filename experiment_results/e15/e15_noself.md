# E15 without the query entity (spec 14.4-14.5)

## `Spatial-VRD` (test)

| Cell | Seeds | N | I | R | X | known beats truth in E3 | test MRR (E3) |
|---|---|---|---|---|---|---|---|
| `no_depth` | 3 | 0.2860 ± 0.0002 | 0.5473 ± 0.0009 | 0.5026 ± 0.0016 | 0.3358 ± 0.0007 | 0.625 ± 0.001 | 0.2646 ± 0.0004 |
| `depth_stats_only` | 3 | 0.2955 ± 0.0007 | 0.5517 ± 0.0011 | 0.5055 ± 0.0038 | 0.3471 ± 0.0007 | 0.623 ± 0.004 | 0.2728 ± 0.0002 |
| `box` | 3 | 0.3125 ± 0.0013 | 0.5732 ± 0.0010 | 0.5024 ± 0.0030 | 0.3642 ± 0.0016 | 0.595 ± 0.002 | 0.2906 ± 0.0013 |
| `box_grid9` | 3 | 0.3174 ± 0.0002 | 0.5770 ± 0.0014 | 0.4912 ± 0.0017 | 0.3687 ± 0.0016 | 0.586 ± 0.007 | 0.2966 ± 0.0010 |
| `depth_stats_mlp` | 3 | 0.3381 ± 0.0001 | 0.5561 ± 0.0014 | 0.5499 ± 0.0090 | 0.4097 ± 0.0014 | 0.094 ± 0.010 | 0.3381 ± 0.0001 |
| `box_mlp` | 3 | 0.3813 ± 0.0011 | 0.6193 ± 0.0022 | 0.5772 ± 0.0025 | 0.4416 ± 0.0023 | 0.058 ± 0.006 | 0.3813 ± 0.0010 |

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_mlp` − `depth_stats_only` | A: all entities, without self | +0.0427 ± 0.0006 | +0.0434 [+0.0409, +0.0459] / +0.0423 [+0.0398, +0.0447] / +0.0424 [+0.0399, +0.0448] | 119.67 (p 0.000) | **yes** |  |
| `depth_stats_mlp` − `depth_stats_only` | A: in-image, without self | +0.0043 ± 0.0008 | +0.0051 [+0.0030, +0.0073] / +0.0035 [+0.0014, +0.0057] / +0.0044 [+0.0022, +0.0066] | 9.50 (p 0.011) | **yes** |  |
| `depth_stats_mlp` − `depth_stats_only` | A: relation prediction | +0.0445 ± 0.0082 | +0.0441 [+0.0422, +0.0460] / +0.0364 [+0.0347, +0.0382] / +0.0528 [+0.0508, +0.0548] | 9.41 (p 0.011) | **yes** |  |
| `depth_stats_mlp` − `depth_stats_only` | A: other-image candidates only | +0.0626 ± 0.0007 | +0.0618 [+0.0591, +0.0646] / +0.0629 [+0.0602, +0.0656] / +0.0630 [+0.0603, +0.0656] | 165.73 (p 0.000) | **yes** |  |
| `box_mlp` − `box` | B: all entities, without self | +0.0688 ± 0.0021 | +0.0667 [+0.0638, +0.0696] / +0.0688 [+0.0658, +0.0718] / +0.0709 [+0.0679, +0.0738] | 57.79 (p 0.000) | **yes** |  |
| `box_mlp` − `box` | B: in-image, without self | +0.0461 ± 0.0032 | +0.0426 [+0.0402, +0.0450] / +0.0488 [+0.0464, +0.0513] / +0.0468 [+0.0443, +0.0493] | 25.12 (p 0.002) | **yes** |  |
| `box_mlp` − `box` | B: relation prediction | +0.0747 ± 0.0011 | +0.0735 [+0.0713, +0.0757] / +0.0756 [+0.0733, +0.0778] / +0.0751 [+0.0729, +0.0775] | 120.73 (p 0.000) | **yes** |  |
| `box_mlp` − `box` | B: other-image candidates only | +0.0774 ± 0.0031 | +0.0766 [+0.0735, +0.0797] / +0.0748 [+0.0716, +0.0779] / +0.0808 [+0.0777, +0.0840] | 43.36 (p 0.001) | **yes** |  |
| `depth_stats_mlp` − `box_mlp` | C: all entities, without self | -0.0432 ± 0.0011 | -0.0427 [-0.0454, -0.0398] / -0.0425 [-0.0453, -0.0397] / -0.0445 [-0.0473, -0.0416] | -68.56 (p 0.000) | **yes (negative)** |  |
| `depth_stats_mlp` − `box_mlp` | C: in-image, without self | -0.0632 ± 0.0033 | -0.0594 [-0.0619, -0.0570] / -0.0655 [-0.0680, -0.0631] / -0.0647 [-0.0673, -0.0622] | -33.09 (p 0.001) | **yes (negative)** |  |
| `depth_stats_mlp` − `box_mlp` | C: relation prediction | -0.0273 ± 0.0108 | -0.0246 [-0.0266, -0.0225] / -0.0391 [-0.0412, -0.0370] / -0.0181 [-0.0202, -0.0160] | -4.39 (p 0.048) | **yes (negative)** |  |
| `depth_stats_mlp` − `box_mlp` | C: other-image candidates only | -0.0319 ± 0.0029 | -0.0343 [-0.0373, -0.0313] / -0.0287 [-0.0316, -0.0257] / -0.0328 [-0.0359, -0.0298] | -19.09 (p 0.003) | **yes (negative)** |  |
| `box_grid9` − `box` | C4: all entities, without self (reported only) | +0.0048 ± 0.0013 | +0.0034 [+0.0015, +0.0054] / +0.0052 [+0.0032, +0.0072] / +0.0059 [+0.0039, +0.0079] | 6.36 (p 0.024) | **yes** |  |
| `box_grid9` − `box` | C4: in-image, without self (reported only) | +0.0038 ± 0.0013 | +0.0036 [+0.0019, +0.0053] / +0.0052 [+0.0034, +0.0071] / +0.0026 [+0.0008, +0.0044] | 4.93 (p 0.039) | **yes** |  |
| `box_grid9` − `box` | C4: relation prediction (reported only) | -0.0113 ± 0.0038 | -0.0155 [-0.0170, -0.0140] / -0.0104 [-0.0118, -0.0090] / -0.0080 [-0.0094, -0.0066] | -5.09 (p 0.036) | **yes (negative)** |  |
| `box_grid9` − `box` | C4: other-image candidates only (reported only) | +0.0045 ± 0.0030 | +0.0021 [-0.0000, +0.0042] / +0.0035 [+0.0013, +0.0057] / +0.0079 [+0.0058, +0.0100] | 2.57 (p 0.124) | **unclear** |  |

## `Spatial-VRD-Trans` (test)

| Cell | Seeds | N | I | R | X | known beats truth in E3 | test MRR (E3) |
|---|---|---|---|---|---|---|---|
| `no_depth` | 3 | 0.3868 ± 0.0002 | 0.5879 ± 0.0002 | 0.4759 ± 0.0074 | 0.4612 ± 0.0004 | 0.576 ± 0.005 | 0.3504 ± 0.0005 |
| `depth_stats_only` | 3 | 0.4001 ± 0.0011 | 0.5944 ± 0.0015 | 0.4584 ± 0.0041 | 0.4799 ± 0.0011 | 0.567 ± 0.001 | 0.3627 ± 0.0010 |
| `box` | 3 | 0.4089 ± 0.0013 | 0.6103 ± 0.0014 | 0.4666 ± 0.0063 | 0.4870 ± 0.0004 | 0.519 ± 0.003 | 0.3787 ± 0.0014 |
| `box_grid9` | 3 | 0.4247 ± 0.0009 | 0.6132 ± 0.0006 | 0.4416 ± 0.0048 | 0.5061 ± 0.0011 | 0.527 ± 0.002 | 0.3900 ± 0.0004 |
| `depth_stats_mlp` | 3 | 0.4471 ± 0.0009 | 0.5939 ± 0.0003 | 0.5322 ± 0.0121 | 0.5601 ± 0.0013 | 0.016 ± 0.015 | 0.4471 ± 0.0009 |
| `box_mlp` | 3 | 0.4853 ± 0.0006 | 0.6417 ± 0.0020 | 0.5631 ± 0.0098 | 0.5852 ± 0.0015 | 0.013 ± 0.002 | 0.4853 ± 0.0005 |

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_mlp` − `depth_stats_only` | A: all entities, without self | +0.0470 ± 0.0011 | +0.0461 [+0.0434, +0.0489] / +0.0482 [+0.0454, +0.0510] / +0.0465 [+0.0438, +0.0493] | 74.47 (p 0.000) | **yes** |  |
| `depth_stats_mlp` − `depth_stats_only` | A: in-image, without self | -0.0004 ± 0.0018 | -0.0021 [-0.0044, +0.0002] / -0.0007 [-0.0030, +0.0017] / +0.0014 [-0.0008, +0.0037] | -0.43 (p 0.711) | **equal** |  |
| `depth_stats_mlp` − `depth_stats_only` | A: relation prediction | +0.0738 ± 0.0161 | +0.0670 [+0.0648, +0.0692] / +0.0622 [+0.0600, +0.0644] / +0.0921 [+0.0896, +0.0948] | 7.95 (p 0.015) | **yes** |  |
| `depth_stats_mlp` − `depth_stats_only` | A: other-image candidates only | +0.0802 ± 0.0009 | +0.0802 [+0.0772, +0.0833] / +0.0810 [+0.0781, +0.0841] / +0.0792 [+0.0761, +0.0822] | 149.96 (p 0.000) | **yes** |  |
| `box_mlp` − `box` | B: all entities, without self | +0.0764 ± 0.0017 | +0.0744 [+0.0713, +0.0775] / +0.0774 [+0.0742, +0.0806] / +0.0773 [+0.0742, +0.0804] | 78.11 (p 0.000) | **yes** |  |
| `box_mlp` − `box` | B: in-image, without self | +0.0315 ± 0.0020 | +0.0301 [+0.0276, +0.0325] / +0.0305 [+0.0280, +0.0331] / +0.0338 [+0.0313, +0.0363] | 26.63 (p 0.001) | **yes** |  |
| `box_mlp` − `box` | B: relation prediction | +0.0965 ± 0.0061 | +0.1018 [+0.0991, +0.1045] / +0.0898 [+0.0871, +0.0925] / +0.0981 [+0.0953, +0.1009] | 27.22 (p 0.001) | **yes** |  |
| `box_mlp` − `box` | B: other-image candidates only | +0.0982 ± 0.0017 | +0.0967 [+0.0934, +0.1000] / +0.1001 [+0.0967, +0.1035] / +0.0979 [+0.0946, +0.1013] | 100.54 (p 0.000) | **yes** |  |
| `depth_stats_mlp` − `box_mlp` | C: all entities, without self | -0.0382 ± 0.0014 | -0.0372 [-0.0401, -0.0343] / -0.0376 [-0.0407, -0.0346] / -0.0398 [-0.0428, -0.0369] | -47.26 (p 0.000) | **yes (negative)** |  |
| `depth_stats_mlp` − `box_mlp` | C: in-image, without self | -0.0478 ± 0.0019 | -0.0483 [-0.0507, -0.0459] / -0.0457 [-0.0481, -0.0431] / -0.0494 [-0.0519, -0.0470] | -42.63 (p 0.001) | **yes (negative)** |  |
| `depth_stats_mlp` − `box_mlp` | C: relation prediction | -0.0310 ± 0.0173 | -0.0464 [-0.0488, -0.0441] / -0.0343 [-0.0367, -0.0319] / -0.0122 [-0.0147, -0.0098] | -3.10 (p 0.090) | **yes (negative)** |  |
| `depth_stats_mlp` − `box_mlp` | C: other-image candidates only | -0.0251 ± 0.0021 | -0.0227 [-0.0260, -0.0196] / -0.0268 [-0.0300, -0.0235] / -0.0258 [-0.0290, -0.0226] | -20.51 (p 0.002) | **yes (negative)** |  |
| `box_grid9` − `box` | C4: all entities, without self (reported only) | +0.0158 ± 0.0004 | +0.0154 [+0.0131, +0.0178] / +0.0162 [+0.0138, +0.0185] / +0.0157 [+0.0133, +0.0181] | 72.40 (p 0.000) | **yes** |  |
| `box_grid9` − `box` | C4: in-image, without self (reported only) | +0.0030 ± 0.0019 | +0.0008 [-0.0012, +0.0028] / +0.0046 [+0.0026, +0.0066] / +0.0035 [+0.0015, +0.0054] | 2.65 (p 0.118) | **equal** |  |
| `box_grid9` − `box` | C4: relation prediction (reported only) | -0.0249 ± 0.0053 | -0.0258 [-0.0273, -0.0242] / -0.0298 [-0.0314, -0.0281] / -0.0193 [-0.0208, -0.0178] | -8.15 (p 0.015) | **yes (negative)** |  |
| `box_grid9` − `box` | C4: other-image candidates only (reported only) | +0.0191 ± 0.0007 | +0.0197 [+0.0172, +0.0222] / +0.0192 [+0.0166, +0.0217] / +0.0183 [+0.0157, +0.0209] | 46.01 (p 0.000) | **yes** |  |

## Rules 14.5

- **in_image: no**: non-linear depth does not help pick the right object in the image (Spatial-VRD yes, Spatial-VRD-Trans equal)
- **shortcut: same-image shortcut**: the pair term lifts the truth above the candidates of other images (X Spatial-VRD yes, Spatial-VRD-Trans yes; N Spatial-VRD yes, Spatial-VRD-Trans yes, I Spatial-VRD yes, Spatial-VRD-Trans equal); box_mlp - box: N Spatial-VRD yes, Spatial-VRD-Trans yes, I Spatial-VRD yes, Spatial-VRD-Trans yes, X Spatial-VRD yes, Spatial-VRD-Trans yes
- **relation: box carries more**: non-linear depth carries relation-type information the linear form wastes; the box carries more (A Spatial-VRD yes, Spatial-VRD-Trans yes; C Spatial-VRD yes (negative), Spatial-VRD-Trans yes (negative))
- **form: scorer**: the pair term also helps the box pick the right object: the gain belongs to the scorer, not to depth alone (Spatial-VRD yes, Spatial-VRD-Trans yes)
- **main_model: unchanged**: the main model does not change; the relation rule (if it holds) is reported as an analysis result
