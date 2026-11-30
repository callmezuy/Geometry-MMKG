## E10 `Spatial-VRD` (3 seeds)

### M1: depth gap of the pairs (train triples, data only; reported only)

| Pairs | n | Median gap | Mean gap |
|---|---|---|---|
| true pairs | 76957 | 0.0900 | 0.1174 |
| random box, same image | 76957 | 0.1325 | 0.1670 |
| random box, other image | 76957 | 0.1674 | 0.1980 |

True gap below the same-image partner's in 0.647 of the triples; 2 train triples dropped (an end without an image), 0 without a same-image partner.

| Relation (train ≥ 100) | n | Median gap of the true pairs |
|---|---|---|
| carrying | 221 | 0.0544 |
| covering | 163 | 0.0658 |
| in | 2995 | 0.0672 |
| wearing | 5626 | 0.0688 |
| sitting on | 243 | 0.0714 |
| has | 9982 | 0.0726 |
| with | 542 | 0.0735 |
| riding | 240 | 0.0777 |
| on | 17066 | 0.0784 |
| holding | 1338 | 0.0839 |
| around | 130 | 0.0853 |
| near | 10789 | 0.0869 |
| right of | 865 | 0.0869 |
| hanging from | 133 | 0.0870 |
| left of | 1044 | 0.0891 |
| touching | 145 | 0.0906 |
| attached to | 627 | 0.0934 |
| standing on | 226 | 0.0937 |
| using | 104 | 0.0939 |
| against | 156 | 0.0992 |
| at | 155 | 0.1049 |
| in front of | 3862 | 0.1079 |
| behind | 5400 | 0.1079 |
| looking at | 186 | 0.1180 |
| under | 6047 | 0.1318 |
| above | 6304 | 0.1612 |
| over | 1349 | 0.1754 |

### M2: gain against the depth gap within a relation (main test)

| Pair | β per seed [95% CI] | Verdict | Δ MRR by gap tercile (low / mid / high), mean over seeds | `no_depth`-side slope (difficulty) | Triples used |
|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` (main: depth) | -0.0134 [-0.0193, -0.0073] / -0.0129 [-0.0191, -0.0068] / -0.0138 [-0.0198, -0.0077] | **yes** | +0.0117 / +0.0103 / +0.0037 | -0.2102 | 20645 (0 without an image) |
| `box_grid9` − `box` (depth beyond the box) | -0.0067 [-0.0130, -0.0004] / -0.0094 [-0.0158, -0.0030] / -0.0083 [-0.0146, -0.0020] | **yes** | +0.0062 / +0.0087 / +0.0018 | -0.2267 | 20645 (0 without an image) |

### M3: train median gap vs E6 per-relation Δ (reported only)

| Pair | Relations | Spearman ρ [95% CI] |
|---|---|---|
| `depth_stats_only` − `no_depth` | 15 | -0.629 [-0.885, -0.089] |
| `box_grid9` − `box` | 15 | -0.618 [-0.841, -0.170] |

## E10 `Spatial-VRD-Trans` (3 seeds)

### M1: depth gap of the pairs (train triples, data only; reported only)

| Pairs | n | Median gap | Mean gap |
|---|---|---|---|
| true pairs | 77081 | 0.0872 | 0.1147 |
| random box, same image | 77081 | 0.1326 | 0.1668 |
| random box, other image | 77081 | 0.1685 | 0.1988 |

True gap below the same-image partner's in 0.655 of the triples; 2 train triples dropped (an end without an image), 0 without a same-image partner.

| Relation (train ≥ 100) | n | Median gap of the true pairs |
|---|---|---|
| covering | 165 | 0.0542 |
| carrying | 219 | 0.0556 |
| in | 3046 | 0.0596 |
| wearing | 5614 | 0.0639 |
| has | 10074 | 0.0689 |
| sitting on | 240 | 0.0699 |
| around | 120 | 0.0701 |
| with | 534 | 0.0751 |
| on | 17244 | 0.0753 |
| riding | 228 | 0.0786 |
| hanging from | 130 | 0.0790 |
| right of | 876 | 0.0825 |
| holding | 1356 | 0.0829 |
| near | 10703 | 0.0851 |
| touching | 148 | 0.0853 |
| left of | 1014 | 0.0872 |
| using | 108 | 0.0915 |
| attached to | 613 | 0.0931 |
| at | 174 | 0.0987 |
| against | 156 | 0.1016 |
| standing on | 219 | 0.1040 |
| behind | 5446 | 0.1070 |
| in front of | 3848 | 0.1070 |
| looking at | 181 | 0.1195 |
| under | 6024 | 0.1299 |
| above | 6243 | 0.1598 |
| over | 1358 | 0.1693 |

### M2: gain against the depth gap within a relation (main test)

| Pair | β per seed [95% CI] | Verdict | Δ MRR by gap tercile (low / mid / high), mean over seeds | `no_depth`-side slope (difficulty) | Triples used |
|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` (main: depth) | -0.0057 [-0.0138, +0.0023] / -0.0100 [-0.0180, -0.0020] / -0.0124 [-0.0204, -0.0043] | **unclear** | +0.0125 / +0.0191 / +0.0076 | -0.1459 | 20525 (0 without an image) |
| `box_grid9` − `box` (depth beyond the box) | -0.0011 [-0.0088, +0.0066] / -0.0047 [-0.0122, +0.0029] / -0.0053 [-0.0129, +0.0025] | **unclear** | +0.0121 / +0.0115 / +0.0107 | -0.1630 | 20525 (0 without an image) |

### M3: train median gap vs E6 per-relation Δ (reported only)

| Pair | Relations | Spearman ρ [95% CI] |
|---|---|---|
| `depth_stats_only` − `no_depth` | 15 | -0.446 [-0.797, +0.119] |
| `box_grid9` − `box` | 15 | -0.064 [-0.633, +0.577] |

## E10 `Spatial-VG` (1 seed)

### M1: depth gap of the pairs (train triples, data only; reported only)

| Pairs | n | Median gap | Mean gap |
|---|---|---|---|
| true pairs | 319066 | 0.0953 | 0.1173 |
| random box, same image | 318490 | 0.1351 | 0.1685 |
| random box, other image | 319066 | 0.1757 | 0.2064 |

True gap below the same-image partner's in 0.642 of the triples; 3 train triples dropped (an end without an image), 576 without a same-image partner.

| Relation (train ≥ 100) | n | Median gap of the true pairs |
|---|---|---|
| covering | 598 | 0.0706 |
| carrying | 1316 | 0.0723 |
| with | 10041 | 0.0777 |
| wearing | 33543 | 0.0778 |
| and | 672 | 0.0795 |
| between | 613 | 0.0808 |
| sitting on | 4676 | 0.0823 |
| crossing | 555 | 0.0831 |
| lying on | 560 | 0.0851 |
| hanging from | 1931 | 0.0873 |
| laying on | 879 | 0.0889 |
| painted on | 307 | 0.0893 |
| attached to | 1164 | 0.0902 |
| in | 37173 | 0.0912 |
| on | 93759 | 0.0916 |
| riding | 2631 | 0.0923 |
| outside | 452 | 0.0924 |
| covered in | 519 | 0.0941 |
| holding | 7970 | 0.0942 |
| parked on | 1035 | 0.0947 |
| has | 30345 | 0.0955 |
| of | 11110 | 0.0970 |
| worn by | 426 | 0.0980 |
| to | 202 | 0.0989 |
| from | 231 | 0.1029 |
| using | 444 | 0.1031 |
| walking on | 1535 | 0.1050 |
| flying in | 410 | 0.1076 |
| walking in | 483 | 0.1090 |
| at | 1620 | 0.1098 |
| against | 960 | 0.1106 |
| mounted on | 319 | 0.1114 |
| standing on | 3916 | 0.1137 |
| eating | 1271 | 0.1138 |
| sitting at | 619 | 0.1140 |
| near | 24581 | 0.1143 |
| in front of | 4174 | 0.1163 |
| for | 991 | 0.1178 |
| underneath | 348 | 0.1183 |
| behind | 13847 | 0.1199 |
| along | 961 | 0.1200 |
| looking at | 947 | 0.1214 |
| watching | 629 | 0.1234 |
| under | 5226 | 0.1280 |
| above | 9858 | 0.1288 |
| across | 439 | 0.1302 |
| playing | 516 | 0.1350 |
| over | 1757 | 0.1596 |
| flying | 416 | 0.3093 |

### M2: gain against the depth gap within a relation (main test)

| Pair | β per seed [95% CI] | Verdict | Δ MRR by gap tercile (low / mid / high), mean over seeds | `no_depth`-side slope (difficulty) | Triples used |
|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` (main: depth) | -0.0146 [-0.0171, -0.0121] | **yes** | +0.0098 / +0.0143 / +0.0012 | -0.3080 | 137885 (0 without an image) |

### M3: train median gap vs E6 per-relation Δ (reported only)

| Pair | Relations | Spearman ρ [95% CI] |
|---|---|---|
| `depth_stats_only` − `no_depth` | 48 | -0.276 [-0.525, +0.002] |

## Readings (pre-registered rules, spec 6)

- **Main pair `depth_stats_only - no_depth`: inconsistent**: inconsistent: reported per set, no mechanism is written (Spatial-VRD yes, Spatial-VRD-Trans unclear, Spatial-VG yes)
- **With the box given (`box_grid9 − box`, same rule, does not change the main reading)**: Spatial-VRD yes, Spatial-VRD-Trans unclear

