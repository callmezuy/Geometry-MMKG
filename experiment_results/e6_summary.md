## E6 `Spatial-VRD` (test; 3 seeds)

### Groups

| Group | Test triples | Share | `box` MRR | `box_grid9` MRR | `boxnorm` MRR | `depth_map_only` MRR | `depth_stats_only` MRR | `fixed` MRR | `no_depth` MRR |
|---|---|---|---|---|---|---|---|---|---|
| GEOMETRIC | 15104 | 0.703 | 0.2285 ± 0.0010 | 0.2304 ± 0.0013 | 0.2095 ± 0.0004 | 0.2079 ± 0.0014 | 0.2148 ± 0.0002 | 0.2100 ± 0.0025 | 0.2083 ± 0.0003 |
| POSSESSIVE | 5414 | 0.252 | 0.4425 ± 0.0034 | 0.4579 ± 0.0009 | 0.4023 ± 0.0012 | 0.4020 ± 0.0003 | 0.4130 ± 0.0006 | 0.4169 ± 0.0011 | 0.3992 ± 0.0011 |
| SEMANTIC | 963 | 0.045 | 0.4120 ± 0.0011 | 0.4280 ± 0.0019 | 0.3880 ± 0.0021 | 0.4002 ± 0.0065 | 0.3955 ± 0.0005 | 0.3996 ± 0.0042 | 0.3925 ± 0.0040 |
| MISC | 5 | 0.000 | 0.0159 ± 0.0077 | 0.0224 ± 0.0080 | 0.0253 ± 0.0052 | 0.0332 ± 0.0213 | 0.0208 ± 0.0073 | 0.0179 ± 0.0104 | 0.0260 ± 0.0066 |
| BOX2D | 4266 | 0.199 | 0.1903 ± 0.0010 | 0.1888 ± 0.0021 | 0.1726 ± 0.0008 | 0.1683 ± 0.0017 | 0.1750 ± 0.0009 | 0.1714 ± 0.0022 | 0.1700 ± 0.0014 |
| DEPTH-ORDER | 2618 | 0.122 | 0.2088 ± 0.0016 | 0.2061 ± 0.0010 | 0.1975 ± 0.0004 | 0.1972 ± 0.0025 | 0.2010 ± 0.0012 | 0.1930 ± 0.0016 | 0.1988 ± 0.0013 |
| REST | 17220 | 0.801 | 0.3154 ± 0.0016 | 0.3233 ± 0.0010 | 0.2892 ± 0.0001 | 0.2894 ± 0.0005 | 0.2970 ± 0.0003 | 0.2951 ± 0.0023 | 0.2881 ± 0.0004 |
| OUTSIDE-DEPTH-ORDER | 18868 | 0.878 | 0.3019 ± 0.0016 | 0.3091 ± 0.0011 | 0.2756 ± 0.0001 | 0.2749 ± 0.0007 | 0.2828 ± 0.0001 | 0.2813 ± 0.0018 | 0.2738 ± 0.0006 |

### `depth_stats_only` − `no_depth` by group (depth (main model))

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` | GEOMETRIC (15104 triples) | +0.0065 ± 0.0001 | +0.0065 [+0.0046, +0.0085] / +0.0066 [+0.0046, +0.0086] / +0.0063 [+0.0044, +0.0083] | 85.32 (p 0.000) | **yes** |  |
| `depth_stats_only` − `no_depth` | POSSESSIVE (5414 triples) | +0.0138 ± 0.0016 | +0.0125 [+0.0088, +0.0162] / +0.0134 [+0.0095, +0.0172] / +0.0155 [+0.0119, +0.0192] | 15.43 (p 0.004) | **yes** |  |
| `depth_stats_only` − `no_depth` | SEMANTIC (963 triples) | +0.0031 ± 0.0044 | -0.0012 [-0.0125, +0.0101] / +0.0076 [-0.0048, +0.0195] / +0.0028 [-0.0087, +0.0143] | 1.21 (p 0.350) | **unclear** |  |
| `depth_stats_only` − `no_depth` | MISC (5 triples) | -0.0052 ± 0.0108 | -0.0153 [-0.0547, +0.0090] / +0.0061 [-0.0258, +0.0342] / -0.0063 [-0.0307, +0.0110] | -0.83 (p 0.494) | **—** |  |
| `depth_stats_only` − `no_depth` | BOX2D (4266 triples) | +0.0051 ± 0.0009 | +0.0054 [+0.0020, +0.0090] / +0.0057 [+0.0022, +0.0092] / +0.0040 [+0.0006, +0.0075] | 9.82 (p 0.010) | **yes** |  |
| `depth_stats_only` − `no_depth` | DEPTH-ORDER (2618 triples) | +0.0022 ± 0.0017 | +0.0040 [-0.0010, +0.0089] / +0.0007 [-0.0041, +0.0054] / +0.0018 [-0.0030, +0.0065] | 2.22 (p 0.157) | **equal** |  |
| `depth_stats_only` − `no_depth` | REST (17220 triples) | +0.0089 ± 0.0007 | +0.0082 [+0.0063, +0.0102] / +0.0090 [+0.0070, +0.0110] / +0.0096 [+0.0076, +0.0116] | 22.51 (p 0.002) | **yes** |  |
| `depth_stats_only` − `no_depth` | OUTSIDE-DEPTH-ORDER (18868 triples) | +0.0090 ± 0.0007 | +0.0082 [+0.0063, +0.0100] / +0.0094 [+0.0074, +0.0114] / +0.0094 [+0.0076, +0.0113] | 21.78 (p 0.002) | **yes** |  |

Contribution (group Δ × share): GEOMETRIC +0.0046 (0.70), POSSESSIVE +0.0035 (0.25), SEMANTIC +0.0001 (0.04), MISC -0.0000 (0.00), BOX2D +0.0010 (0.20), DEPTH-ORDER +0.0003 (0.12), REST +0.0072 (0.80), OUTSIDE-DEPTH-ORDER +0.0079 (0.88); full test +0.0082

### `fixed` − `depth_map_only` by group (C3: depth statistics, with the depth vector)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `fixed` − `depth_map_only` | GEOMETRIC (15104 triples) | +0.0020 ± 0.0038 | +0.0035 [+0.0014, +0.0056] / +0.0049 [+0.0027, +0.0072] / -0.0023 [-0.0046, +0.0000] | 0.93 (p 0.452) | **equal** |  |
| `fixed` − `depth_map_only` | POSSESSIVE (5414 triples) | +0.0150 ± 0.0011 | +0.0141 [+0.0101, +0.0181] / +0.0146 [+0.0104, +0.0188] / +0.0162 [+0.0120, +0.0204] | 24.09 (p 0.002) | **yes** |  |
| `fixed` − `depth_map_only` | SEMANTIC (963 triples) | -0.0006 ± 0.0047 | -0.0041 [-0.0159, +0.0071] / -0.0024 [-0.0146, +0.0094] / +0.0047 [-0.0064, +0.0159] | -0.24 (p 0.835) | **equal** |  |
| `fixed` − `depth_map_only` | MISC (5 triples) | -0.0153 ± 0.0222 | -0.0331 [-0.0972, +0.0025] / -0.0224 [-0.0801, +0.0283] / +0.0095 [+0.0011, +0.0223] | -1.20 (p 0.354) | **—** |  |
| `fixed` − `depth_map_only` | BOX2D (4266 triples) | +0.0031 ± 0.0007 | +0.0023 [-0.0013, +0.0059] / +0.0032 [-0.0007, +0.0071] / +0.0037 [-0.0002, +0.0076] | 7.64 (p 0.017) | **unclear** |  |
| `fixed` − `depth_map_only` | DEPTH-ORDER (2618 triples) | -0.0043 ± 0.0010 | -0.0036 [-0.0088, +0.0015] / -0.0038 [-0.0095, +0.0020] / -0.0054 [-0.0108, -0.0000] | -7.32 (p 0.018) | **unclear** |  |
| `fixed` − `depth_map_only` | REST (17220 triples) | +0.0057 ± 0.0029 | +0.0066 [+0.0045, +0.0088] / +0.0080 [+0.0057, +0.0103] / +0.0024 [+0.0002, +0.0047] | 3.40 (p 0.077) | **yes** |  |
| `fixed` − `depth_map_only` | OUTSIDE-DEPTH-ORDER (18868 triples) | +0.0065 ± 0.0024 | +0.0071 [+0.0050, +0.0091] / +0.0085 [+0.0064, +0.0106] / +0.0038 [+0.0017, +0.0059] | 4.62 (p 0.044) | **yes** |  |

Contribution (group Δ × share): GEOMETRIC +0.0014 (0.70), POSSESSIVE +0.0038 (0.25), SEMANTIC -0.0000 (0.04), MISC -0.0000 (0.00), BOX2D +0.0006 (0.20), DEPTH-ORDER -0.0005 (0.12), REST +0.0046 (0.80), OUTSIDE-DEPTH-ORDER +0.0057 (0.88); full test +0.0052

### `depth_map_only` − `no_depth` by group (C3: depth vector, without depth statistics)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_map_only` − `no_depth` | GEOMETRIC (15104 triples) | -0.0004 ± 0.0011 | -0.0012 [-0.0032, +0.0008] / -0.0009 [-0.0029, +0.0010] / +0.0009 [-0.0011, +0.0029] | -0.60 (p 0.609) | **equal** |  |
| `depth_map_only` − `no_depth` | POSSESSIVE (5414 triples) | +0.0028 ± 0.0012 | +0.0013 [-0.0024, +0.0050] / +0.0032 [-0.0004, +0.0069] / +0.0037 [-0.0000, +0.0075] | 3.83 (p 0.062) | **equal** |  |
| `depth_map_only` − `no_depth` | SEMANTIC (963 triples) | +0.0077 ± 0.0040 | +0.0109 [+0.0007, +0.0213] / +0.0090 [-0.0013, +0.0195] / +0.0032 [-0.0075, +0.0136] | 3.30 (p 0.081) | **unclear** |  |
| `depth_map_only` − `no_depth` | MISC (5 triples) | +0.0073 ± 0.0197 | +0.0067 [-0.0251, +0.0409] / +0.0273 [-0.0011, +0.0651] / -0.0121 [-0.0332, +0.0014] | 0.64 (p 0.588) | **—** |  |
| `depth_map_only` − `no_depth` | BOX2D (4266 triples) | -0.0016 ± 0.0013 | -0.0031 [-0.0065, +0.0003] / -0.0011 [-0.0045, +0.0024] / -0.0007 [-0.0041, +0.0026] | -2.25 (p 0.153) | **equal** |  |
| `depth_map_only` − `no_depth` | DEPTH-ORDER (2618 triples) | -0.0016 ± 0.0012 | -0.0028 [-0.0078, +0.0021] / -0.0015 [-0.0065, +0.0033] / -0.0005 [-0.0053, +0.0044] | -2.42 (p 0.137) | **equal** |  |
| `depth_map_only` − `no_depth` | REST (17220 triples) | +0.0014 ± 0.0008 | +0.0007 [-0.0012, +0.0027] / +0.0010 [-0.0009, +0.0030] / +0.0023 [+0.0003, +0.0043] | 2.78 (p 0.108) | **equal** |  |
| `depth_map_only` − `no_depth` | OUTSIDE-DEPTH-ORDER (18868 triples) | +0.0011 ± 0.0008 | +0.0004 [-0.0015, +0.0022] / +0.0009 [-0.0010, +0.0027] / +0.0020 [+0.0001, +0.0039] | 2.23 (p 0.155) | **equal** |  |

Contribution (group Δ × share): GEOMETRIC -0.0003 (0.70), POSSESSIVE +0.0007 (0.25), SEMANTIC +0.0003 (0.04), MISC +0.0000 (0.00), BOX2D -0.0003 (0.20), DEPTH-ORDER -0.0002 (0.12), REST +0.0011 (0.80), OUTSIDE-DEPTH-ORDER +0.0010 (0.88); full test +0.0008

### `fixed` − `depth_stats_only` by group (C3: depth vector, with depth statistics)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `fixed` − `depth_stats_only` | GEOMETRIC (15104 triples) | -0.0048 ± 0.0026 | -0.0043 [-0.0064, -0.0022] / -0.0026 [-0.0046, -0.0005] / -0.0077 [-0.0099, -0.0055] | -3.20 (p 0.086) | **yes (negative)** |  |
| `fixed` − `depth_stats_only` | POSSESSIVE (5414 triples) | +0.0039 ± 0.0008 | +0.0029 [-0.0009, +0.0068] / +0.0044 [+0.0006, +0.0083] / +0.0043 [+0.0003, +0.0083] | 7.97 (p 0.015) | **unclear** |  |
| `fixed` − `depth_stats_only` | SEMANTIC (963 triples) | +0.0040 ± 0.0045 | +0.0080 [-0.0029, +0.0187] / -0.0009 [-0.0126, +0.0106] / +0.0050 [-0.0059, +0.0160] | 1.53 (p 0.265) | **unclear** |  |
| `fixed` − `depth_stats_only` | MISC (5 triples) | -0.0029 ± 0.0075 | -0.0111 [-0.0263, -0.0002] / -0.0012 [-0.0222, +0.0233] / +0.0036 [+0.0007, +0.0066] | -0.66 (p 0.575) | **—** |  |
| `fixed` − `depth_stats_only` | BOX2D (4266 triples) | -0.0036 ± 0.0025 | -0.0062 [-0.0099, -0.0026] / -0.0036 [-0.0072, +0.0001] / -0.0011 [-0.0048, +0.0027] | -2.48 (p 0.132) | **unclear** |  |
| `fixed` − `depth_stats_only` | DEPTH-ORDER (2618 triples) | -0.0080 ± 0.0022 | -0.0104 [-0.0156, -0.0050] / -0.0060 [-0.0112, -0.0009] / -0.0077 [-0.0127, -0.0026] | -6.30 (p 0.024) | **yes (negative)** |  |
| `fixed` − `depth_stats_only` | REST (17220 triples) | -0.0019 ± 0.0026 | -0.0008 [-0.0030, +0.0013] / -0.0000 [-0.0021, +0.0021] / -0.0048 [-0.0071, -0.0027] | -1.27 (p 0.331) | **equal** |  |
| `fixed` − `depth_stats_only` | OUTSIDE-DEPTH-ORDER (18868 triples) | -0.0014 ± 0.0019 | -0.0007 [-0.0027, +0.0012] / +0.0000 [-0.0019, +0.0019] / -0.0036 [-0.0057, -0.0015] | -1.31 (p 0.320) | **equal** |  |

Contribution (group Δ × share): GEOMETRIC -0.0034 (0.70), POSSESSIVE +0.0010 (0.25), SEMANTIC +0.0002 (0.04), MISC -0.0000 (0.00), BOX2D -0.0007 (0.20), DEPTH-ORDER -0.0010 (0.12), REST -0.0015 (0.80), OUTSIDE-DEPTH-ORDER -0.0013 (0.88); full test -0.0022

### `box_grid9` − `box` by group (C4: depth beyond the box)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `box_grid9` − `box` | GEOMETRIC (15104 triples) | +0.0020 ± 0.0023 | +0.0001 [-0.0020, +0.0022] / +0.0012 [-0.0009, +0.0034] / +0.0046 [+0.0025, +0.0067] | 1.47 (p 0.279) | **equal** |  |
| `box_grid9` − `box` | POSSESSIVE (5414 triples) | +0.0155 ± 0.0029 | +0.0121 [+0.0081, +0.0160] / +0.0170 [+0.0131, +0.0209] / +0.0173 [+0.0134, +0.0211] | 9.14 (p 0.012) | **yes** |  |
| `box_grid9` − `box` | SEMANTIC (963 triples) | +0.0159 ± 0.0028 | +0.0135 [+0.0021, +0.0249] / +0.0190 [+0.0073, +0.0308] / +0.0154 [+0.0034, +0.0272] | 9.81 (p 0.010) | **yes** |  |
| `box_grid9` − `box` | MISC (5 triples) | +0.0065 ± 0.0031 | +0.0082 [+0.0001, +0.0211] / +0.0084 [-0.0032, +0.0275] / +0.0030 [-0.0080, +0.0137] | 3.68 (p 0.067) | **—** |  |
| `box_grid9` − `box` | BOX2D (4266 triples) | -0.0015 ± 0.0025 | -0.0039 [-0.0077, -0.0001] / -0.0016 [-0.0053, +0.0020] / +0.0011 [-0.0026, +0.0047] | -1.02 (p 0.414) | **equal** |  |
| `box_grid9` − `box` | DEPTH-ORDER (2618 triples) | -0.0026 ± 0.0013 | -0.0029 [-0.0076, +0.0019] / -0.0038 [-0.0088, +0.0012] / -0.0012 [-0.0062, +0.0040] | -3.49 (p 0.073) | **equal** |  |
| `box_grid9` − `box` | REST (17220 triples) | +0.0079 ± 0.0022 | +0.0056 [+0.0035, +0.0077] / +0.0079 [+0.0057, +0.0100] / +0.0101 [+0.0079, +0.0122] | 6.15 (p 0.025) | **yes** |  |
| `box_grid9` − `box` | OUTSIDE-DEPTH-ORDER (18868 triples) | +0.0072 ± 0.0025 | +0.0047 [+0.0027, +0.0067] / +0.0073 [+0.0054, +0.0093] / +0.0096 [+0.0076, +0.0116] | 5.05 (p 0.037) | **yes** |  |

Contribution (group Δ × share): GEOMETRIC +0.0014 (0.70), POSSESSIVE +0.0039 (0.25), SEMANTIC +0.0007 (0.04), MISC +0.0000 (0.00), BOX2D -0.0003 (0.20), DEPTH-ORDER -0.0003 (0.12), REST +0.0063 (0.80), OUTSIDE-DEPTH-ORDER +0.0063 (0.88); full test +0.0060

### `box` − `depth_stats_only` by group (box vs depth statistics)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `box` − `depth_stats_only` | GEOMETRIC (15104 triples) | +0.0137 ± 0.0011 | +0.0144 [+0.0128, +0.0159] / +0.0143 [+0.0126, +0.0158] / +0.0124 [+0.0108, +0.0139] | 21.10 (p 0.002) | **yes** |  |
| `box` − `depth_stats_only` | POSSESSIVE (5414 triples) | +0.0294 ± 0.0035 | +0.0335 [+0.0302, +0.0368] / +0.0273 [+0.0242, +0.0304] / +0.0275 [+0.0244, +0.0306] | 14.58 (p 0.005) | **yes** |  |
| `box` − `depth_stats_only` | SEMANTIC (963 triples) | +0.0165 ± 0.0016 | +0.0172 [+0.0093, +0.0249] / +0.0147 [+0.0076, +0.0218] / +0.0177 [+0.0099, +0.0256] | 17.71 (p 0.003) | **yes** |  |
| `box` − `depth_stats_only` | MISC (5 triples) | -0.0049 ± 0.0065 | -0.0106 [-0.0245, -0.0002] / -0.0063 [-0.0113, -0.0014] / +0.0021 [-0.0052, +0.0112] | -1.31 (p 0.319) | **—** |  |
| `box` − `depth_stats_only` | BOX2D (4266 triples) | +0.0153 ± 0.0017 | +0.0144 [+0.0114, +0.0175] / +0.0172 [+0.0140, +0.0205] / +0.0142 [+0.0112, +0.0174] | 15.92 (p 0.004) | **yes** |  |
| `box` − `depth_stats_only` | DEPTH-ORDER (2618 triples) | +0.0078 ± 0.0028 | +0.0064 [+0.0030, +0.0098] / +0.0110 [+0.0072, +0.0149] / +0.0058 [+0.0022, +0.0094] | 4.74 (p 0.042) | **yes** |  |
| `box` − `depth_stats_only` | REST (17220 triples) | +0.0184 ± 0.0019 | +0.0205 [+0.0190, +0.0222] / +0.0177 [+0.0161, +0.0192] / +0.0170 [+0.0154, +0.0186] | 16.84 (p 0.004) | **yes** |  |
| `box` − `depth_stats_only` | OUTSIDE-DEPTH-ORDER (18868 triples) | +0.0191 ± 0.0017 | +0.0211 [+0.0195, +0.0227] / +0.0185 [+0.0170, +0.0200] / +0.0179 [+0.0164, +0.0194] | 19.44 (p 0.003) | **yes** |  |

Contribution (group Δ × share): GEOMETRIC +0.0096 (0.70), POSSESSIVE +0.0074 (0.25), SEMANTIC +0.0007 (0.04), MISC -0.0000 (0.00), BOX2D +0.0030 (0.20), DEPTH-ORDER +0.0009 (0.12), REST +0.0147 (0.80), OUTSIDE-DEPTH-ORDER +0.0168 (0.88); full test +0.0178

### `boxnorm` − `no_depth` by group (E2b: per-box scale vs nothing)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `boxnorm` − `no_depth` | GEOMETRIC (15104 triples) | +0.0012 ± 0.0002 | +0.0010 [-0.0009, +0.0030] / +0.0012 [-0.0008, +0.0032] / +0.0013 [-0.0006, +0.0033] | 12.18 (p 0.007) | **equal** |  |
| `boxnorm` − `no_depth` | POSSESSIVE (5414 triples) | +0.0031 ± 0.0008 | +0.0025 [-0.0012, +0.0061] / +0.0040 [+0.0002, +0.0078] / +0.0027 [-0.0008, +0.0062] | 6.62 (p 0.022) | **unclear** |  |
| `boxnorm` − `no_depth` | SEMANTIC (963 triples) | -0.0045 ± 0.0051 | -0.0103 [-0.0215, +0.0009] / -0.0013 [-0.0130, +0.0102] / -0.0018 [-0.0131, +0.0097] | -1.53 (p 0.265) | **unclear** |  |
| `boxnorm` − `no_depth` | MISC (5 triples) | -0.0007 ± 0.0113 | -0.0130 [-0.0565, +0.0176] / +0.0018 [-0.0302, +0.0362] / +0.0093 [-0.0007, +0.0198] | -0.10 (p 0.929) | **—** |  |
| `boxnorm` − `no_depth` | BOX2D (4266 triples) | +0.0026 ± 0.0011 | +0.0015 [-0.0018, +0.0049] / +0.0038 [+0.0003, +0.0072] / +0.0025 [-0.0010, +0.0059] | 3.97 (p 0.058) | **equal** |  |
| `boxnorm` − `no_depth` | DEPTH-ORDER (2618 triples) | -0.0013 ± 0.0013 | -0.0002 [-0.0048, +0.0044] / -0.0010 [-0.0059, +0.0040] / -0.0028 [-0.0073, +0.0018] | -1.70 (p 0.231) | **equal** |  |
| `boxnorm` − `no_depth` | REST (17220 triples) | +0.0011 ± 0.0004 | +0.0007 [-0.0012, +0.0027] / +0.0013 [-0.0007, +0.0034] / +0.0013 [-0.0006, +0.0033] | 5.37 (p 0.033) | **equal** |  |
| `boxnorm` − `no_depth` | OUTSIDE-DEPTH-ORDER (18868 triples) | +0.0018 ± 0.0007 | +0.0010 [-0.0008, +0.0028] / +0.0022 [+0.0002, +0.0041] / +0.0022 [+0.0004, +0.0040] | 4.61 (p 0.044) | **equal** |  |

Contribution (group Δ × share): GEOMETRIC +0.0008 (0.70), POSSESSIVE +0.0008 (0.25), SEMANTIC -0.0002 (0.04), MISC -0.0000 (0.00), BOX2D +0.0005 (0.20), DEPTH-ORDER -0.0002 (0.12), REST +0.0009 (0.80), OUTSIDE-DEPTH-ORDER +0.0016 (0.88); full test +0.0014

### `depth_stats_only` − `boxnorm` by group (E2b: shared scale vs per-box scale)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_only` − `boxnorm` | GEOMETRIC (15104 triples) | +0.0053 ± 0.0003 | +0.0055 [+0.0041, +0.0070] / +0.0054 [+0.0039, +0.0068] / +0.0050 [+0.0035, +0.0065] | 34.90 (p 0.001) | **yes** |  |
| `depth_stats_only` − `boxnorm` | POSSESSIVE (5414 triples) | +0.0107 ± 0.0018 | +0.0100 [+0.0074, +0.0127] / +0.0094 [+0.0066, +0.0122] / +0.0128 [+0.0100, +0.0156] | 10.43 (p 0.009) | **yes** |  |
| `depth_stats_only` − `boxnorm` | SEMANTIC (963 triples) | +0.0075 ± 0.0025 | +0.0091 [+0.0025, +0.0158] / +0.0088 [+0.0019, +0.0161] / +0.0047 [-0.0018, +0.0112] | 5.27 (p 0.034) | **unclear** |  |
| `depth_stats_only` − `boxnorm` | MISC (5 triples) | -0.0045 ± 0.0101 | -0.0024 [-0.0086, +0.0017] / +0.0044 [-0.0025, +0.0159] / -0.0155 [-0.0454, +0.0017] | -0.77 (p 0.522) | **—** |  |
| `depth_stats_only` − `boxnorm` | BOX2D (4266 triples) | +0.0025 ± 0.0013 | +0.0039 [+0.0015, +0.0063] / +0.0019 [-0.0006, +0.0045] / +0.0016 [-0.0011, +0.0042] | 3.41 (p 0.076) | **equal** |  |
| `depth_stats_only` − `boxnorm` | DEPTH-ORDER (2618 triples) | +0.0035 ± 0.0016 | +0.0042 [+0.0007, +0.0077] / +0.0017 [-0.0017, +0.0050] / +0.0046 [+0.0010, +0.0081] | 3.80 (p 0.063) | **unclear** |  |
| `depth_stats_only` − `boxnorm` | REST (17220 triples) | +0.0078 ± 0.0004 | +0.0075 [+0.0061, +0.0090] / +0.0077 [+0.0062, +0.0092] / +0.0083 [+0.0068, +0.0097] | 35.01 (p 0.001) | **yes** |  |
| `depth_stats_only` − `boxnorm` | OUTSIDE-DEPTH-ORDER (18868 triples) | +0.0072 ± 0.0000 | +0.0072 [+0.0058, +0.0085] / +0.0072 [+0.0058, +0.0086] / +0.0073 [+0.0059, +0.0086] | 264.46 (p 0.000) | **yes** |  |

Contribution (group Δ × share): GEOMETRIC +0.0037 (0.70), POSSESSIVE +0.0027 (0.25), SEMANTIC +0.0003 (0.04), MISC -0.0000 (0.00), BOX2D +0.0005 (0.20), DEPTH-ORDER +0.0004 (0.12), REST +0.0063 (0.80), OUTSIDE-DEPTH-ORDER +0.0063 (0.88); full test +0.0068

### E1 auxiliary metrics by group (reported only)

| Group | Cell | In-image MRR | Image-first | Relation MRR |
|---|---|---|---|---|
| GEOMETRIC | `box` | 0.4160 ± 0.0006 | 0.2424 ± 0.0010 | 0.4260 ± 0.0037 |
| GEOMETRIC | `box_grid9` | 0.4199 ± 0.0025 | 0.2410 ± 0.0011 | 0.4158 ± 0.0058 |
| GEOMETRIC | `boxnorm` | 0.3942 ± 0.0019 | 0.2229 ± 0.0020 | 0.4297 ± 0.0010 |
| GEOMETRIC | `depth_map_only` | 0.3997 ± 0.0011 | 0.2173 ± 0.0026 | 0.3766 ± 0.0024 |
| GEOMETRIC | `depth_stats_only` | 0.3975 ± 0.0014 | 0.2314 ± 0.0020 | 0.4299 ± 0.0007 |
| GEOMETRIC | `fixed` | 0.4024 ± 0.0056 | 0.2168 ± 0.0073 | 0.3729 ± 0.0097 |
| GEOMETRIC | `no_depth` | 0.3948 ± 0.0016 | 0.2220 ± 0.0010 | 0.4274 ± 0.0017 |
| POSSESSIVE | `box` | 0.6433 ± 0.0023 | 0.4323 ± 0.0037 | 0.7633 ± 0.0164 |
| POSSESSIVE | `box_grid9` | 0.6518 ± 0.0041 | 0.4482 ± 0.0021 | 0.7454 ± 0.0103 |
| POSSESSIVE | `boxnorm` | 0.6062 ± 0.0015 | 0.3925 ± 0.0017 | 0.7664 ± 0.0184 |
| POSSESSIVE | `depth_map_only` | 0.6193 ± 0.0044 | 0.3891 ± 0.0024 | 0.7549 ± 0.0079 |
| POSSESSIVE | `depth_stats_only` | 0.6115 ± 0.0018 | 0.4066 ± 0.0017 | 0.7646 ± 0.0151 |
| POSSESSIVE | `fixed` | 0.6261 ± 0.0024 | 0.4062 ± 0.0003 | 0.7274 ± 0.0476 |
| POSSESSIVE | `no_depth` | 0.6066 ± 0.0009 | 0.3889 ± 0.0025 | 0.7594 ± 0.0119 |
| SEMANTIC | `box` | 0.5570 ± 0.0002 | 0.4405 ± 0.0023 | 0.2374 ± 0.0038 |
| SEMANTIC | `box_grid9` | 0.5725 ± 0.0045 | 0.4536 ± 0.0064 | 0.2450 ± 0.0072 |
| SEMANTIC | `boxnorm` | 0.5387 ± 0.0009 | 0.4140 ± 0.0035 | 0.2348 ± 0.0069 |
| SEMANTIC | `depth_map_only` | 0.5669 ± 0.0041 | 0.4098 ± 0.0060 | 0.2603 ± 0.0088 |
| SEMANTIC | `depth_stats_only` | 0.5391 ± 0.0029 | 0.4277 ± 0.0042 | 0.2360 ± 0.0057 |
| SEMANTIC | `fixed` | 0.5597 ± 0.0038 | 0.4162 ± 0.0035 | 0.2375 ± 0.0032 |
| SEMANTIC | `no_depth` | 0.5415 ± 0.0047 | 0.4178 ± 0.0021 | 0.2412 ± 0.0048 |
| MISC | `box` | 0.1555 ± 0.0235 | 0.0333 ± 0.0577 | 0.0777 ± 0.0056 |
| MISC | `box_grid9` | 0.1565 ± 0.0118 | 0.0333 ± 0.0577 | 0.0384 ± 0.0063 |
| MISC | `boxnorm` | 0.1323 ± 0.0110 | 0.0333 ± 0.0577 | 0.0476 ± 0.0058 |
| MISC | `depth_map_only` | 0.1382 ± 0.0045 | 0.0667 ± 0.0577 | 0.0277 ± 0.0017 |
| MISC | `depth_stats_only` | 0.1314 ± 0.0143 | 0.0333 ± 0.0577 | 0.0767 ± 0.0305 |
| MISC | `fixed` | 0.1320 ± 0.0135 | 0.0000 ± 0.0000 | 0.0258 ± 0.0030 |
| MISC | `no_depth` | 0.1272 ± 0.0133 | 0.0000 ± 0.0000 | 0.0424 ± 0.0044 |
| BOX2D | `box` | 0.3907 ± 0.0018 | 0.1837 ± 0.0019 | 0.3206 ± 0.0081 |
| BOX2D | `box_grid9` | 0.3895 ± 0.0034 | 0.1817 ± 0.0017 | 0.2850 ± 0.0188 |
| BOX2D | `boxnorm` | 0.3630 ± 0.0007 | 0.1721 ± 0.0010 | 0.3161 ± 0.0060 |
| BOX2D | `depth_map_only` | 0.3638 ± 0.0023 | 0.1640 ± 0.0026 | 0.2297 ± 0.0121 |
| BOX2D | `depth_stats_only` | 0.3680 ± 0.0008 | 0.1734 ± 0.0005 | 0.3140 ± 0.0027 |
| BOX2D | `fixed` | 0.3636 ± 0.0063 | 0.1705 ± 0.0043 | 0.2032 ± 0.0169 |
| BOX2D | `no_depth` | 0.3621 ± 0.0024 | 0.1697 ± 0.0013 | 0.3153 ± 0.0106 |
| DEPTH-ORDER | `box` | 0.3606 ± 0.0007 | 0.2271 ± 0.0036 | 0.1593 ± 0.0051 |
| DEPTH-ORDER | `box_grid9` | 0.3612 ± 0.0012 | 0.2242 ± 0.0025 | 0.1513 ± 0.0058 |
| DEPTH-ORDER | `boxnorm` | 0.3467 ± 0.0054 | 0.2180 ± 0.0096 | 0.1888 ± 0.0055 |
| DEPTH-ORDER | `depth_map_only` | 0.3518 ± 0.0027 | 0.2136 ± 0.0016 | 0.1418 ± 0.0030 |
| DEPTH-ORDER | `depth_stats_only` | 0.3493 ± 0.0028 | 0.2233 ± 0.0050 | 0.1897 ± 0.0049 |
| DEPTH-ORDER | `fixed` | 0.3558 ± 0.0110 | 0.2020 ± 0.0127 | 0.1540 ± 0.0085 |
| DEPTH-ORDER | `no_depth` | 0.3495 ± 0.0031 | 0.2164 ± 0.0025 | 0.1855 ± 0.0054 |
| REST | `box` | 0.5016 ± 0.0004 | 0.3277 ± 0.0015 | 0.5475 ± 0.0041 |
| REST | `box_grid9` | 0.5088 ± 0.0017 | 0.3326 ± 0.0008 | 0.5422 ± 0.0026 |
| REST | `boxnorm` | 0.4766 ± 0.0019 | 0.2994 ± 0.0016 | 0.5526 ± 0.0062 |
| REST | `depth_map_only` | 0.4869 ± 0.0009 | 0.2953 ± 0.0014 | 0.5254 ± 0.0032 |
| REST | `depth_stats_only` | 0.4799 ± 0.0015 | 0.3118 ± 0.0017 | 0.5529 ± 0.0043 |
| REST | `fixed` | 0.4910 ± 0.0044 | 0.2989 ± 0.0063 | 0.5187 ± 0.0196 |
| REST | `no_depth` | 0.4776 ± 0.0009 | 0.2983 ± 0.0015 | 0.5490 ± 0.0046 |
| OUTSIDE-DEPTH-ORDER | `box` | 0.4961 ± 0.0004 | 0.3091 ± 0.0012 | 0.5501 ± 0.0039 |
| OUTSIDE-DEPTH-ORDER | `box_grid9` | 0.5023 ± 0.0011 | 0.3135 ± 0.0014 | 0.5383 ± 0.0014 |
| OUTSIDE-DEPTH-ORDER | `boxnorm` | 0.4689 ± 0.0011 | 0.2819 ± 0.0010 | 0.5497 ± 0.0051 |
| OUTSIDE-DEPTH-ORDER | `depth_map_only` | 0.4778 ± 0.0010 | 0.2769 ± 0.0013 | 0.5117 ± 0.0014 |
| OUTSIDE-DEPTH-ORDER | `depth_stats_only` | 0.4728 ± 0.0012 | 0.2928 ± 0.0011 | 0.5493 ± 0.0037 |
| OUTSIDE-DEPTH-ORDER | `fixed` | 0.4810 ± 0.0038 | 0.2833 ± 0.0046 | 0.4980 ± 0.0214 |
| OUTSIDE-DEPTH-ORDER | `no_depth` | 0.4693 ± 0.0010 | 0.2806 ± 0.0008 | 0.5466 ± 0.0017 |

### Box question (spec 6.2)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `box` − `depth_stats_only` | Q1: box outside BOX2D | +0.0184 ± 0.0019 | +0.0205 [+0.0190, +0.0222] / +0.0177 [+0.0161, +0.0192] / +0.0170 [+0.0154, +0.0186] | 16.84 (p 0.004) | **yes** |  |
| `box` − `depth_stats_only` | Q2: D = Δ(BOX2D) − Δ(rest) | -0.0031 ± 0.0029 | -0.0062 [-0.0096, -0.0028] / -0.0005 [-0.0040, +0.0031] / -0.0027 [-0.0062, +0.0007] | -1.89 (p 0.200) | **unclear** |  |

### Front / back question (spec 6.4; 3 seeds)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` | T1: depth on DEPTH-ORDER | +0.0022 ± 0.0017 | +0.0040 [-0.0010, +0.0089] / +0.0007 [-0.0041, +0.0054] / +0.0018 [-0.0030, +0.0065] | 2.22 (p 0.157) | **equal** |  |
| `depth_stats_only` − `no_depth` | T2: D = Δ(DEPTH-ORDER) − Δ(outside) | -0.0069 ± 0.0024 | -0.0042 [-0.0094, +0.0012] / -0.0087 [-0.0138, -0.0036] / -0.0076 [-0.0127, -0.0026] | -5.00 (p 0.038) | **unclear** |  |
| `box_grid9` − `box` | T3: depth beyond the box on DEPTH-ORDER | -0.0026 ± 0.0013 | -0.0029 [-0.0076, +0.0019] / -0.0038 [-0.0088, +0.0012] / -0.0012 [-0.0062, +0.0040] | -3.49 (p 0.073) | **equal** |  |
| `box_grid9` − `box` | T4: D = Δ(DEPTH-ORDER) − Δ(outside) | -0.0098 ± 0.0020 | -0.0075 [-0.0129, -0.0021] / -0.0111 [-0.0164, -0.0058] / -0.0108 [-0.0162, -0.0054] | -8.58 (p 0.013) | **yes (negative)** | in-image Δ on DEPTH-ORDER +0.0006 |
| `box` − `depth_stats_only` | box vs depth statistics on DEPTH-ORDER (no rule) | +0.0078 ± 0.0028 | +0.0064 [+0.0030, +0.0098] / +0.0110 [+0.0072, +0.0149] / +0.0058 [+0.0022, +0.0094] | 4.74 (p 0.042) | **yes** |  |

### Per relation (≥ 100 test triples; reported only)

| Relation | Group | Test triples | `depth_stats_only` − `no_depth` (per seed) | `box` − `depth_stats_only` (per seed) |
|---|---|---|---|---|
| on | GEOMETRIC | 4905 | +0.0128 (+0.0112 / +0.0139 / +0.0133) | +0.0222 (+0.0256 / +0.0206 / +0.0203) |
| near | GEOMETRIC | 2923 | +0.0022 (+0.0024 / +0.0004 / +0.0039) | +0.0038 (+0.0038 / +0.0038 / +0.0037) |
| has | POSSESSIVE | 2876 | +0.0143 (+0.0145 / +0.0121 / +0.0162) | +0.0293 (+0.0311 / +0.0297 / +0.0272) |
| above | GEOMETRIC | 1677 | +0.0029 (+0.0038 / +0.0038 / +0.0011) | +0.0135 (+0.0138 / +0.0153 / +0.0112) |
| under | GEOMETRIC | 1675 | +0.0063 (+0.0053 / +0.0058 / +0.0078) | +0.0107 (+0.0101 / +0.0100 / +0.0121) |
| behind | GEOMETRIC | 1518 | +0.0013 (+0.0015 / -0.0001 / +0.0025) | +0.0059 (+0.0031 / +0.0088 / +0.0058) |
| wearing | POSSESSIVE | 1504 | +0.0133 (+0.0107 / +0.0160 / +0.0132) | +0.0396 (+0.0515 / +0.0306 / +0.0368) |
| in front of | GEOMETRIC | 1100 | +0.0034 (+0.0075 / +0.0018 / +0.0008) | +0.0103 (+0.0110 / +0.0141 / +0.0059) |
| in | POSSESSIVE | 905 | +0.0140 (+0.0123 / +0.0161 / +0.0137) | +0.0144 (+0.0138 / +0.0147 / +0.0145) |
| holding | SEMANTIC | 381 | +0.0131 (-0.0037 / +0.0180 / +0.0251) | +0.0287 (+0.0321 / +0.0215 / +0.0326) |
| over | GEOMETRIC | 378 | +0.0071 (+0.0044 / +0.0126 / +0.0042) | +0.0089 (+0.0023 / +0.0154 / +0.0090) |
| left of | GEOMETRIC | 266 | +0.0100 (+0.0130 / +0.0133 / +0.0035) | +0.0460 (+0.0491 / +0.0589 / +0.0301) |
| right of | GEOMETRIC | 254 | +0.0029 (+0.0127 / -0.0057 / +0.0018) | +0.0377 (+0.0286 / +0.0422 / +0.0425) |
| attached to | GEOMETRIC | 159 | +0.0049 (-0.0028 / +0.0175 / -0.0001) | -0.0004 (-0.0007 / -0.0038 / +0.0033) |
| with | POSSESSIVE | 124 | +0.0061 (-0.0105 / -0.0106 / +0.0393) | +0.0184 (+0.0149 / +0.0246 / +0.0156) |

## E6 `Spatial-VRD-Trans` (test; 3 seeds)

### Groups

| Group | Test triples | Share | `box` MRR | `box_grid9` MRR | `boxnorm` MRR | `depth_map_only` MRR | `depth_stats_only` MRR | `fixed` MRR | `no_depth` MRR |
|---|---|---|---|---|---|---|---|---|---|
| GEOMETRIC | 15079 | 0.705 | 0.3163 ± 0.0015 | 0.3260 ± 0.0015 | 0.2987 ± 0.0009 | 0.2922 ± 0.0019 | 0.3042 ± 0.0013 | 0.3051 ± 0.0013 | 0.2940 ± 0.0009 |
| POSSESSIVE | 5326 | 0.249 | 0.5322 ± 0.0024 | 0.5486 ± 0.0031 | 0.4929 ± 0.0019 | 0.4846 ± 0.0007 | 0.5048 ± 0.0004 | 0.5045 ± 0.0006 | 0.4838 ± 0.0004 |
| SEMANTIC | 974 | 0.046 | 0.5066 ± 0.0005 | 0.5159 ± 0.0029 | 0.4933 ± 0.0042 | 0.4929 ± 0.0079 | 0.4936 ± 0.0042 | 0.4984 ± 0.0019 | 0.4936 ± 0.0045 |
| MISC | 4 | 0.000 | 0.0724 ± 0.0260 | 0.1184 ± 0.0493 | 0.1691 ± 0.0484 | 0.1189 ± 0.0220 | 0.1121 ± 0.0472 | 0.0994 ± 0.0187 | 0.1047 ± 0.0240 |
| BOX2D | 4328 | 0.202 | 0.3218 ± 0.0014 | 0.3328 ± 0.0033 | 0.3099 ± 0.0021 | 0.3040 ± 0.0034 | 0.3150 ± 0.0006 | 0.3135 ± 0.0008 | 0.3089 ± 0.0049 |
| DEPTH-ORDER | 2582 | 0.121 | 0.2874 ± 0.0048 | 0.2936 ± 0.0048 | 0.2799 ± 0.0035 | 0.2797 ± 0.0050 | 0.2868 ± 0.0046 | 0.2871 ± 0.0062 | 0.2803 ± 0.0031 |
| REST | 17055 | 0.798 | 0.3932 ± 0.0016 | 0.4045 ± 0.0003 | 0.3676 ± 0.0009 | 0.3607 ± 0.0011 | 0.3748 ± 0.0012 | 0.3762 ± 0.0011 | 0.3609 ± 0.0015 |
| OUTSIDE-DEPTH-ORDER | 18801 | 0.879 | 0.3913 ± 0.0015 | 0.4033 ± 0.0010 | 0.3664 ± 0.0007 | 0.3588 ± 0.0008 | 0.3732 ± 0.0004 | 0.3740 ± 0.0003 | 0.3600 ± 0.0005 |

### `depth_stats_only` − `no_depth` by group (depth (main model))

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` | GEOMETRIC (15079 triples) | +0.0101 ± 0.0018 | +0.0122 [+0.0095, +0.0149] / +0.0094 [+0.0066, +0.0120] / +0.0089 [+0.0062, +0.0116] | 9.84 (p 0.010) | **yes** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `depth_stats_only` − `no_depth` | POSSESSIVE (5326 triples) | +0.0210 ± 0.0006 | +0.0216 [+0.0170, +0.0263] / +0.0208 [+0.0161, +0.0255] / +0.0205 [+0.0157, +0.0251] | 62.53 (p 0.000) | **yes** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `depth_stats_only` − `no_depth` | SEMANTIC (974 triples) | -0.0001 ± 0.0008 | +0.0007 [-0.0130, +0.0143] / -0.0008 [-0.0153, +0.0135] / -0.0000 [-0.0143, +0.0137] | -0.12 (p 0.915) | **equal** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `depth_stats_only` − `no_depth` | MISC (4 triples) | +0.0073 ± 0.0398 | +0.0075 [-0.0110, +0.0315] / -0.0326 [-0.1778, +0.0625] / +0.0471 [-0.0478, +0.1664] | 0.32 (p 0.780) | **—** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `depth_stats_only` − `no_depth` | BOX2D (4328 triples) | +0.0061 ± 0.0054 | +0.0022 [-0.0033, +0.0076] / +0.0123 [+0.0070, +0.0175] / +0.0038 [-0.0016, +0.0091] | 1.95 (p 0.191) | **unclear** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `depth_stats_only` − `no_depth` | DEPTH-ORDER (2582 triples) | +0.0065 ± 0.0076 | +0.0150 [+0.0088, +0.0210] / +0.0003 [-0.0063, +0.0070] / +0.0042 [-0.0020, +0.0104] | 1.48 (p 0.277) | **unclear** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `depth_stats_only` − `no_depth` | REST (17055 triples) | +0.0140 ± 0.0028 | +0.0170 [+0.0144, +0.0195] / +0.0116 [+0.0090, +0.0142] / +0.0133 [+0.0107, +0.0159] | 8.76 (p 0.013) | **yes** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `depth_stats_only` − `no_depth` | OUTSIDE-DEPTH-ORDER (18801 triples) | +0.0132 ± 0.0008 | +0.0139 [+0.0114, +0.0164] / +0.0133 [+0.0109, +0.0158] / +0.0124 [+0.0099, +0.0149] | 29.65 (p 0.001) | **yes** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |

Contribution (group Δ × share): GEOMETRIC +0.0072 (0.71), POSSESSIVE +0.0052 (0.25), SEMANTIC -0.0000 (0.05), MISC +0.0000 (0.00), BOX2D +0.0012 (0.20), DEPTH-ORDER +0.0008 (0.12), REST +0.0111 (0.80), OUTSIDE-DEPTH-ORDER +0.0116 (0.88); full test +0.0124

### `fixed` − `depth_map_only` by group (C3: depth statistics, with the depth vector)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `fixed` − `depth_map_only` | GEOMETRIC (15079 triples) | +0.0129 ± 0.0024 | +0.0155 [+0.0129, +0.0182] / +0.0121 [+0.0094, +0.0147] / +0.0110 [+0.0084, +0.0136] | 9.45 (p 0.011) | **yes** | `fixed` is a lower bound: the difference would grow if it were higher |
| `fixed` − `depth_map_only` | POSSESSIVE (5326 triples) | +0.0200 ± 0.0002 | +0.0197 [+0.0151, +0.0244] / +0.0202 [+0.0155, +0.0248] / +0.0200 [+0.0153, +0.0246] | 142.28 (p 0.000) | **yes** | `fixed` is a lower bound: the difference would grow if it were higher |
| `fixed` − `depth_map_only` | SEMANTIC (974 triples) | +0.0055 ± 0.0082 | -0.0018 [-0.0154, +0.0118] / +0.0039 [-0.0090, +0.0168] / +0.0143 [+0.0012, +0.0276] | 1.16 (p 0.366) | **unclear** | `fixed` is a lower bound: the difference would grow if it were higher |
| `fixed` − `depth_map_only` | MISC (4 triples) | -0.0195 ± 0.0406 | -0.0239 [-0.0947, +0.0209] / +0.0231 [-0.1172, +0.1642] / -0.0577 [-0.1453, +0.0229] | -0.83 (p 0.493) | **—** | `fixed` is a lower bound: the difference would grow if it were higher |
| `fixed` − `depth_map_only` | BOX2D (4328 triples) | +0.0095 ± 0.0031 | +0.0080 [+0.0027, +0.0133] / +0.0130 [+0.0077, +0.0182] / +0.0074 [+0.0023, +0.0124] | 5.31 (p 0.034) | **yes** | `fixed` is a lower bound: the difference would grow if it were higher |
| `fixed` − `depth_map_only` | DEPTH-ORDER (2582 triples) | +0.0074 ± 0.0101 | +0.0187 [+0.0126, +0.0248] / -0.0006 [-0.0071, +0.0057] / +0.0041 [-0.0022, +0.0107] | 1.28 (p 0.330) | **unclear** | `fixed` is a lower bound: the difference would grow if it were higher |
| `fixed` − `depth_map_only` | REST (17055 triples) | +0.0155 ± 0.0020 | +0.0177 [+0.0152, +0.0204] / +0.0139 [+0.0114, +0.0165] / +0.0149 [+0.0124, +0.0174] | 13.50 (p 0.005) | **yes** | `fixed` is a lower bound: the difference would grow if it were higher |
| `fixed` − `depth_map_only` | OUTSIDE-DEPTH-ORDER (18801 triples) | +0.0152 ± 0.0005 | +0.0153 [+0.0129, +0.0178] / +0.0157 [+0.0133, +0.0181] / +0.0146 [+0.0122, +0.0171] | 49.06 (p 0.000) | **yes** | `fixed` is a lower bound: the difference would grow if it were higher |

Contribution (group Δ × share): GEOMETRIC +0.0091 (0.71), POSSESSIVE +0.0050 (0.25), SEMANTIC +0.0002 (0.05), MISC -0.0000 (0.00), BOX2D +0.0019 (0.20), DEPTH-ORDER +0.0009 (0.12), REST +0.0124 (0.80), OUTSIDE-DEPTH-ORDER +0.0134 (0.88); full test +0.0143

### `depth_map_only` − `no_depth` by group (C3: depth vector, without depth statistics)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_map_only` − `no_depth` | GEOMETRIC (15079 triples) | -0.0019 ± 0.0010 | -0.0027 [-0.0051, -0.0005] / -0.0021 [-0.0045, +0.0003] / -0.0007 [-0.0031, +0.0016] | -3.09 (p 0.091) | **equal** |  |
| `depth_map_only` − `no_depth` | POSSESSIVE (5326 triples) | +0.0008 ± 0.0009 | +0.0014 [-0.0028, +0.0057] / -0.0003 [-0.0043, +0.0037] / +0.0013 [-0.0028, +0.0054] | 1.43 (p 0.288) | **equal** |  |
| `depth_map_only` − `no_depth` | SEMANTIC (974 triples) | -0.0007 ± 0.0049 | +0.0045 [-0.0072, +0.0163] / -0.0015 [-0.0137, +0.0107] / -0.0051 [-0.0176, +0.0072] | -0.26 (p 0.822) | **equal** |  |
| `depth_map_only` − `no_depth` | MISC (4 triples) | +0.0142 ± 0.0315 | -0.0127 [-0.1253, +0.0897] / +0.0063 [-0.0458, +0.0565] / +0.0489 [-0.0331, +0.1616] | 0.78 (p 0.518) | **—** |  |
| `depth_map_only` − `no_depth` | BOX2D (4328 triples) | -0.0049 ± 0.0025 | -0.0078 [-0.0124, -0.0032] / -0.0031 [-0.0077, +0.0015] / -0.0038 [-0.0083, +0.0008] | -3.33 (p 0.080) | **unclear** |  |
| `depth_map_only` − `no_depth` | DEPTH-ORDER (2582 triples) | -0.0007 ± 0.0037 | -0.0031 [-0.0087, +0.0024] / -0.0025 [-0.0082, +0.0033] / +0.0036 [-0.0021, +0.0095] | -0.31 (p 0.787) | **equal** |  |
| `depth_map_only` − `no_depth` | REST (17055 triples) | -0.0002 ± 0.0009 | +0.0003 [-0.0021, +0.0025] / -0.0013 [-0.0036, +0.0010] / +0.0004 [-0.0018, +0.0027] | -0.35 (p 0.759) | **equal** |  |
| `depth_map_only` − `no_depth` | OUTSIDE-DEPTH-ORDER (18801 triples) | -0.0012 ± 0.0003 | -0.0011 [-0.0032, +0.0010] / -0.0015 [-0.0037, +0.0006] / -0.0010 [-0.0031, +0.0012] | -7.25 (p 0.018) | **equal** |  |

Contribution (group Δ × share): GEOMETRIC -0.0013 (0.71), POSSESSIVE +0.0002 (0.25), SEMANTIC -0.0000 (0.05), MISC +0.0000 (0.00), BOX2D -0.0010 (0.20), DEPTH-ORDER -0.0001 (0.12), REST -0.0002 (0.80), OUTSIDE-DEPTH-ORDER -0.0011 (0.88); full test -0.0011

### `fixed` − `depth_stats_only` by group (C3: depth vector, with depth statistics)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `fixed` − `depth_stats_only` | GEOMETRIC (15079 triples) | +0.0009 ± 0.0005 | +0.0006 [-0.0016, +0.0028] / +0.0006 [-0.0016, +0.0029] / +0.0014 [-0.0008, +0.0037] | 3.21 (p 0.085) | **equal** | `fixed` and `depth_stats_only` are lower bounds: direction unknown |
| `fixed` − `depth_stats_only` | POSSESSIVE (5326 triples) | -0.0002 ± 0.0009 | -0.0005 [-0.0043, +0.0034] / -0.0009 [-0.0047, +0.0028] / +0.0008 [-0.0032, +0.0048] | -0.45 (p 0.697) | **equal** | `fixed` and `depth_stats_only` are lower bounds: direction unknown |
| `fixed` − `depth_stats_only` | SEMANTIC (974 triples) | +0.0048 ± 0.0038 | +0.0020 [-0.0091, +0.0132] / +0.0032 [-0.0082, +0.0147] / +0.0092 [-0.0019, +0.0206] | 2.17 (p 0.162) | **unclear** | `fixed` and `depth_stats_only` are lower bounds: direction unknown |
| `fixed` − `depth_stats_only` | MISC (4 triples) | -0.0127 ± 0.0649 | -0.0441 [-0.1253, +0.0040] / +0.0620 [-0.0034, +0.1717] / -0.0559 [-0.1364, -0.0055] | -0.34 (p 0.768) | **—** | `fixed` and `depth_stats_only` are lower bounds: direction unknown |
| `fixed` − `depth_stats_only` | BOX2D (4328 triples) | -0.0015 ± 0.0012 | -0.0020 [-0.0063, +0.0023] / -0.0023 [-0.0069, +0.0021] / -0.0002 [-0.0046, +0.0043] | -2.21 (p 0.158) | **equal** | `fixed` and `depth_stats_only` are lower bounds: direction unknown |
| `fixed` − `depth_stats_only` | DEPTH-ORDER (2582 triples) | +0.0003 ± 0.0035 | +0.0006 [-0.0052, +0.0062] / -0.0033 [-0.0086, +0.0021] / +0.0035 [-0.0017, +0.0088] | 0.14 (p 0.902) | **equal** | `fixed` and `depth_stats_only` are lower bounds: direction unknown |
| `fixed` − `depth_stats_only` | REST (17055 triples) | +0.0013 ± 0.0006 | +0.0010 [-0.0012, +0.0031] / +0.0010 [-0.0011, +0.0031] / +0.0020 [-0.0001, +0.0042] | 3.90 (p 0.060) | **equal** | `fixed` and `depth_stats_only` are lower bounds: direction unknown |
| `fixed` − `depth_stats_only` | OUTSIDE-DEPTH-ORDER (18801 triples) | +0.0008 ± 0.0005 | +0.0003 [-0.0017, +0.0024] / +0.0009 [-0.0012, +0.0029] / +0.0013 [-0.0008, +0.0034] | 2.91 (p 0.100) | **equal** | `fixed` and `depth_stats_only` are lower bounds: direction unknown |

Contribution (group Δ × share): GEOMETRIC +0.0006 (0.71), POSSESSIVE -0.0001 (0.25), SEMANTIC +0.0002 (0.05), MISC -0.0000 (0.00), BOX2D -0.0003 (0.20), DEPTH-ORDER +0.0000 (0.12), REST +0.0011 (0.80), OUTSIDE-DEPTH-ORDER +0.0007 (0.88); full test +0.0008

### `box_grid9` − `box` by group (C4: depth beyond the box)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `box_grid9` − `box` | GEOMETRIC (15079 triples) | +0.0096 ± 0.0004 | +0.0095 [+0.0068, +0.0121] / +0.0100 [+0.0074, +0.0127] / +0.0094 [+0.0068, +0.0120] | 47.49 (p 0.000) | **yes** |  |
| `box_grid9` − `box` | POSSESSIVE (5326 triples) | +0.0164 ± 0.0039 | +0.0119 [+0.0075, +0.0163] / +0.0186 [+0.0141, +0.0231] / +0.0188 [+0.0143, +0.0233] | 7.30 (p 0.018) | **yes** |  |
| `box_grid9` − `box` | SEMANTIC (974 triples) | +0.0093 ± 0.0033 | +0.0125 [-0.0011, +0.0259] / +0.0058 [-0.0083, +0.0200] / +0.0096 [-0.0040, +0.0234] | 4.83 (p 0.040) | **unclear** |  |
| `box_grid9` − `box` | MISC (4 triples) | +0.0460 ± 0.0261 | +0.0519 [-0.0386, +0.1987] / +0.0175 [-0.0184, +0.0578] / +0.0687 [+0.0014, +0.1882] | 3.05 (p 0.093) | **—** |  |
| `box_grid9` − `box` | BOX2D (4328 triples) | +0.0109 ± 0.0028 | +0.0140 [+0.0087, +0.0191] / +0.0085 [+0.0032, +0.0136] / +0.0104 [+0.0052, +0.0155] | 6.76 (p 0.021) | **yes** |  |
| `box_grid9` − `box` | DEPTH-ORDER (2582 triples) | +0.0062 ± 0.0035 | +0.0022 [-0.0042, +0.0087] / +0.0082 [+0.0021, +0.0146] / +0.0081 [+0.0019, +0.0143] | 3.08 (p 0.091) | **unclear** |  |
| `box_grid9` − `box` | REST (17055 triples) | +0.0114 ± 0.0019 | +0.0093 [+0.0068, +0.0118] / +0.0128 [+0.0103, +0.0154] / +0.0121 [+0.0097, +0.0145] | 10.48 (p 0.009) | **yes** |  |
| `box_grid9` − `box` | OUTSIDE-DEPTH-ORDER (18801 triples) | +0.0120 ± 0.0006 | +0.0113 [+0.0089, +0.0137] / +0.0125 [+0.0101, +0.0149] / +0.0122 [+0.0098, +0.0146] | 34.58 (p 0.001) | **yes** |  |

Contribution (group Δ × share): GEOMETRIC +0.0068 (0.71), POSSESSIVE +0.0041 (0.25), SEMANTIC +0.0004 (0.05), MISC +0.0000 (0.00), BOX2D +0.0022 (0.20), DEPTH-ORDER +0.0007 (0.12), REST +0.0091 (0.80), OUTSIDE-DEPTH-ORDER +0.0106 (0.88); full test +0.0113

### `box` − `depth_stats_only` by group (box vs depth statistics)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `box` − `depth_stats_only` | GEOMETRIC (15079 triples) | +0.0122 ± 0.0009 | +0.0124 [+0.0100, +0.0148] / +0.0129 [+0.0106, +0.0153] / +0.0111 [+0.0088, +0.0135] | 22.58 (p 0.002) | **yes** | `depth_stats_only` is a lower bound: the difference would shrink if it were higher |
| `box` − `depth_stats_only` | POSSESSIVE (5326 triples) | +0.0274 ± 0.0026 | +0.0289 [+0.0247, +0.0332] / +0.0244 [+0.0202, +0.0287] / +0.0289 [+0.0247, +0.0331] | 18.42 (p 0.003) | **yes** | `depth_stats_only` is a lower bound: the difference would shrink if it were higher |
| `box` − `depth_stats_only` | SEMANTIC (974 triples) | +0.0130 ± 0.0038 | +0.0118 [+0.0010, +0.0225] / +0.0100 [-0.0001, +0.0207] / +0.0172 [+0.0071, +0.0277] | 6.01 (p 0.027) | **unclear** | `depth_stats_only` is a lower bound: the difference would shrink if it were higher |
| `box` − `depth_stats_only` | MISC (4 triples) | -0.0397 ± 0.0398 | -0.0811 [-0.2065, -0.0108] / -0.0016 [-0.0117, +0.0083] / -0.0363 [-0.1254, +0.0539] | -1.72 (p 0.227) | **—** | `depth_stats_only` is a lower bound: the difference would shrink if it were higher |
| `box` − `depth_stats_only` | BOX2D (4328 triples) | +0.0068 ± 0.0011 | +0.0077 [+0.0030, +0.0126] / +0.0071 [+0.0026, +0.0116] / +0.0056 [+0.0009, +0.0105] | 10.99 (p 0.008) | **yes** | `depth_stats_only` is a lower bound: the difference would shrink if it were higher |
| `box` − `depth_stats_only` | DEPTH-ORDER (2582 triples) | +0.0006 ± 0.0055 | -0.0026 [-0.0079, +0.0029] / +0.0070 [+0.0015, +0.0127] / -0.0026 [-0.0078, +0.0025] | 0.20 (p 0.862) | **equal** | `depth_stats_only` is a lower bound: the difference would shrink if it were higher |
| `box` − `depth_stats_only` | REST (17055 triples) | +0.0183 ± 0.0004 | +0.0187 [+0.0164, +0.0209] / +0.0178 [+0.0156, +0.0200] / +0.0184 [+0.0162, +0.0206] | 73.94 (p 0.000) | **yes** | `depth_stats_only` is a lower bound: the difference would shrink if it were higher |
| `box` − `depth_stats_only` | OUTSIDE-DEPTH-ORDER (18801 triples) | +0.0181 ± 0.0011 | +0.0191 [+0.0169, +0.0213] / +0.0169 [+0.0147, +0.0190] / +0.0183 [+0.0161, +0.0205] | 27.76 (p 0.001) | **yes** | `depth_stats_only` is a lower bound: the difference would shrink if it were higher |

Contribution (group Δ × share): GEOMETRIC +0.0086 (0.71), POSSESSIVE +0.0068 (0.25), SEMANTIC +0.0006 (0.05), MISC -0.0000 (0.00), BOX2D +0.0014 (0.20), DEPTH-ORDER +0.0001 (0.12), REST +0.0146 (0.80), OUTSIDE-DEPTH-ORDER +0.0159 (0.88); full test +0.0160

### `boxnorm` − `no_depth` by group (E2b: per-box scale vs nothing)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `boxnorm` − `no_depth` | GEOMETRIC (15079 triples) | +0.0047 ± 0.0016 | +0.0064 [+0.0037, +0.0090] / +0.0043 [+0.0017, +0.0070] / +0.0033 [+0.0008, +0.0059] | 5.18 (p 0.035) | **yes** | `boxnorm` is a lower bound: the difference would grow if it were higher |
| `boxnorm` − `no_depth` | POSSESSIVE (5326 triples) | +0.0092 ± 0.0022 | +0.0116 [+0.0072, +0.0162] / +0.0072 [+0.0026, +0.0118] / +0.0087 [+0.0041, +0.0133] | 7.09 (p 0.019) | **yes** | `boxnorm` is a lower bound: the difference would grow if it were higher |
| `boxnorm` − `no_depth` | SEMANTIC (974 triples) | -0.0003 ± 0.0009 | -0.0013 [-0.0150, +0.0125] / -0.0001 [-0.0146, +0.0142] / +0.0005 [-0.0129, +0.0139] | -0.56 (p 0.632) | **equal** | `boxnorm` is a lower bound: the difference would grow if it were higher |
| `boxnorm` − `no_depth` | MISC (4 triples) | +0.0644 ± 0.0695 | -0.0100 [-0.0396, +0.0205] / +0.0756 [-0.1268, +0.2696] / +0.1276 [-0.0127, +0.2679] | 1.61 (p 0.249) | **—** | `boxnorm` is a lower bound: the difference would grow if it were higher |
| `boxnorm` − `no_depth` | BOX2D (4328 triples) | +0.0010 ± 0.0044 | -0.0005 [-0.0059, +0.0048] / +0.0059 [+0.0011, +0.0109] / -0.0025 [-0.0076, +0.0024] | 0.38 (p 0.739) | **equal** | `boxnorm` is a lower bound: the difference would grow if it were higher |
| `boxnorm` − `no_depth` | DEPTH-ORDER (2582 triples) | -0.0004 ± 0.0065 | +0.0067 [+0.0006, +0.0127] / -0.0060 [-0.0123, +0.0003] / -0.0020 [-0.0083, +0.0041] | -0.11 (p 0.921) | **equal** | `boxnorm` is a lower bound: the difference would grow if it were higher |
| `boxnorm` − `no_depth` | REST (17055 triples) | +0.0068 ± 0.0024 | +0.0093 [+0.0069, +0.0118] / +0.0046 [+0.0021, +0.0070] / +0.0064 [+0.0039, +0.0088] | 4.89 (p 0.039) | **yes** | `boxnorm` is a lower bound: the difference would grow if it were higher |
| `boxnorm` − `no_depth` | OUTSIDE-DEPTH-ORDER (18801 triples) | +0.0064 ± 0.0010 | +0.0074 [+0.0051, +0.0099] / +0.0064 [+0.0039, +0.0088] / +0.0055 [+0.0030, +0.0078] | 11.18 (p 0.008) | **yes** | `boxnorm` is a lower bound: the difference would grow if it were higher |

Contribution (group Δ × share): GEOMETRIC +0.0033 (0.71), POSSESSIVE +0.0023 (0.25), SEMANTIC -0.0000 (0.05), MISC +0.0000 (0.00), BOX2D +0.0002 (0.20), DEPTH-ORDER -0.0001 (0.12), REST +0.0054 (0.80), OUTSIDE-DEPTH-ORDER +0.0056 (0.88); full test +0.0056

### `depth_stats_only` − `boxnorm` by group (E2b: shared scale vs per-box scale)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_only` − `boxnorm` | GEOMETRIC (15079 triples) | +0.0054 ± 0.0004 | +0.0058 [+0.0038, +0.0077] / +0.0050 [+0.0030, +0.0070] / +0.0055 [+0.0036, +0.0075] | 24.26 (p 0.002) | **yes** | `depth_stats_only` and `boxnorm` are lower bounds: direction unknown |
| `depth_stats_only` − `boxnorm` | POSSESSIVE (5326 triples) | +0.0118 ± 0.0018 | +0.0100 [+0.0065, +0.0135] / +0.0136 [+0.0099, +0.0171] / +0.0118 [+0.0083, +0.0153] | 11.36 (p 0.008) | **yes** | `depth_stats_only` and `boxnorm` are lower bounds: direction unknown |
| `depth_stats_only` − `boxnorm` | SEMANTIC (974 triples) | +0.0002 ± 0.0015 | +0.0020 [-0.0075, +0.0113] / -0.0007 [-0.0108, +0.0092] / -0.0005 [-0.0105, +0.0094] | 0.28 (p 0.806) | **equal** | `depth_stats_only` and `boxnorm` are lower bounds: direction unknown |
| `depth_stats_only` − `boxnorm` | MISC (4 triples) | -0.0571 ± 0.0660 | +0.0175 [+0.0034, +0.0324] / -0.1082 [-0.2275, -0.0212] / -0.0805 [-0.1782, -0.0009] | -1.50 (p 0.273) | **—** | `depth_stats_only` and `boxnorm` are lower bounds: direction unknown |
| `depth_stats_only` − `boxnorm` | BOX2D (4328 triples) | +0.0051 ± 0.0021 | +0.0026 [-0.0012, +0.0066] / +0.0063 [+0.0025, +0.0102] / +0.0064 [+0.0024, +0.0103] | 4.15 (p 0.053) | **unclear** | `depth_stats_only` and `boxnorm` are lower bounds: direction unknown |
| `depth_stats_only` − `boxnorm` | DEPTH-ORDER (2582 triples) | +0.0069 ± 0.0012 | +0.0083 [+0.0039, +0.0128] / +0.0063 [+0.0013, +0.0113] / +0.0062 [+0.0016, +0.0108] | 10.14 (p 0.010) | **yes** | `depth_stats_only` and `boxnorm` are lower bounds: direction unknown |
| `depth_stats_only` − `boxnorm` | REST (17055 triples) | +0.0072 ± 0.0004 | +0.0077 [+0.0058, +0.0095] / +0.0070 [+0.0051, +0.0090] / +0.0069 [+0.0051, +0.0088] | 30.56 (p 0.001) | **yes** | `depth_stats_only` and `boxnorm` are lower bounds: direction unknown |
| `depth_stats_only` − `boxnorm` | OUTSIDE-DEPTH-ORDER (18801 triples) | +0.0068 ± 0.0003 | +0.0064 [+0.0046, +0.0082] / +0.0070 [+0.0051, +0.0088] / +0.0069 [+0.0051, +0.0087] | 41.01 (p 0.001) | **yes** | `depth_stats_only` and `boxnorm` are lower bounds: direction unknown |

Contribution (group Δ × share): GEOMETRIC +0.0038 (0.71), POSSESSIVE +0.0029 (0.25), SEMANTIC +0.0000 (0.05), MISC -0.0000 (0.00), BOX2D +0.0010 (0.20), DEPTH-ORDER +0.0008 (0.12), REST +0.0057 (0.80), OUTSIDE-DEPTH-ORDER +0.0059 (0.88); full test +0.0068

### E1 auxiliary metrics by group (reported only)

| Group | Cell | In-image MRR | Image-first | Relation MRR |
|---|---|---|---|---|
| GEOMETRIC | `box` | 0.4635 ± 0.0015 | 0.3549 ± 0.0013 | 0.3822 ± 0.0033 |
| GEOMETRIC | `box_grid9` | 0.4627 ± 0.0019 | 0.3730 ± 0.0017 | 0.3574 ± 0.0052 |
| GEOMETRIC | `boxnorm` | 0.4354 ± 0.0008 | 0.3495 ± 0.0019 | 0.3921 ± 0.0097 |
| GEOMETRIC | `depth_map_only` | 0.4358 ± 0.0027 | 0.3311 ± 0.0029 | 0.3607 ± 0.0236 |
| GEOMETRIC | `depth_stats_only` | 0.4408 ± 0.0008 | 0.3531 ± 0.0011 | 0.3778 ± 0.0023 |
| GEOMETRIC | `fixed` | 0.4440 ± 0.0006 | 0.3514 ± 0.0035 | 0.3505 ± 0.0079 |
| GEOMETRIC | `no_depth` | 0.4345 ± 0.0020 | 0.3355 ± 0.0006 | 0.3948 ± 0.0074 |
| POSSESSIVE | `box` | 0.6775 ± 0.0018 | 0.5495 ± 0.0030 | 0.7499 ± 0.0227 |
| POSSESSIVE | `box_grid9` | 0.6790 ± 0.0056 | 0.5740 ± 0.0016 | 0.7205 ± 0.0061 |
| POSSESSIVE | `boxnorm` | 0.6347 ± 0.0019 | 0.5187 ± 0.0051 | 0.7476 ± 0.0228 |
| POSSESSIVE | `depth_map_only` | 0.6355 ± 0.0022 | 0.5027 ± 0.0027 | 0.7215 ± 0.0253 |
| POSSESSIVE | `depth_stats_only` | 0.6455 ± 0.0017 | 0.5284 ± 0.0015 | 0.7314 ± 0.0167 |
| POSSESSIVE | `fixed` | 0.6473 ± 0.0020 | 0.5264 ± 0.0018 | 0.7165 ± 0.0463 |
| POSSESSIVE | `no_depth` | 0.6329 ± 0.0009 | 0.5031 ± 0.0007 | 0.7508 ± 0.0111 |
| SEMANTIC | `box` | 0.6184 ± 0.0040 | 0.5602 ± 0.0081 | 0.2251 ± 0.0010 |
| SEMANTIC | `box_grid9` | 0.6248 ± 0.0019 | 0.5719 ± 0.0059 | 0.2233 ± 0.0111 |
| SEMANTIC | `boxnorm` | 0.5994 ± 0.0078 | 0.5589 ± 0.0026 | 0.2161 ± 0.0078 |
| SEMANTIC | `depth_map_only` | 0.6117 ± 0.0054 | 0.5419 ± 0.0119 | 0.2508 ± 0.0061 |
| SEMANTIC | `depth_stats_only` | 0.6001 ± 0.0076 | 0.5566 ± 0.0068 | 0.2139 ± 0.0010 |
| SEMANTIC | `fixed` | 0.6099 ± 0.0005 | 0.5548 ± 0.0049 | 0.2299 ± 0.0098 |
| SEMANTIC | `no_depth` | 0.6089 ± 0.0027 | 0.5441 ± 0.0059 | 0.2287 ± 0.0007 |
| MISC | `box` | 0.2219 ± 0.0480 | 0.1250 ± 0.0000 | 0.0238 ± 0.0010 |
| MISC | `box_grid9` | 0.2370 ± 0.0182 | 0.2083 ± 0.0722 | 0.0243 ± 0.0008 |
| MISC | `boxnorm` | 0.2941 ± 0.0509 | 0.3750 ± 0.1250 | 0.0224 ± 0.0021 |
| MISC | `depth_map_only` | 0.2626 ± 0.0085 | 0.1250 ± 0.1250 | 0.0217 ± 0.0005 |
| MISC | `depth_stats_only` | 0.2724 ± 0.0305 | 0.2500 ± 0.1250 | 0.0224 ± 0.0012 |
| MISC | `fixed` | 0.2472 ± 0.0183 | 0.2083 ± 0.0722 | 0.0236 ± 0.0020 |
| MISC | `no_depth` | 0.2706 ± 0.0256 | 0.1250 ± 0.1250 | 0.0207 ± 0.0007 |
| BOX2D | `box` | 0.4813 ± 0.0005 | 0.3363 ± 0.0017 | 0.2352 ± 0.0019 |
| BOX2D | `box_grid9` | 0.4818 ± 0.0028 | 0.3563 ± 0.0041 | 0.1800 ± 0.0089 |
| BOX2D | `boxnorm` | 0.4544 ± 0.0026 | 0.3405 ± 0.0025 | 0.2833 ± 0.0178 |
| BOX2D | `depth_map_only` | 0.4535 ± 0.0039 | 0.3318 ± 0.0043 | 0.2406 ± 0.0129 |
| BOX2D | `depth_stats_only` | 0.4600 ± 0.0031 | 0.3448 ± 0.0020 | 0.2342 ± 0.0052 |
| BOX2D | `fixed` | 0.4608 ± 0.0029 | 0.3415 ± 0.0037 | 0.2045 ± 0.0062 |
| BOX2D | `no_depth` | 0.4547 ± 0.0035 | 0.3380 ± 0.0061 | 0.2747 ± 0.0036 |
| DEPTH-ORDER | `box` | 0.4084 ± 0.0048 | 0.3418 ± 0.0040 | 0.1399 ± 0.0053 |
| DEPTH-ORDER | `box_grid9` | 0.4088 ± 0.0067 | 0.3557 ± 0.0060 | 0.1331 ± 0.0115 |
| DEPTH-ORDER | `boxnorm` | 0.3909 ± 0.0031 | 0.3545 ± 0.0031 | 0.1938 ± 0.0128 |
| DEPTH-ORDER | `depth_map_only` | 0.3992 ± 0.0037 | 0.3337 ± 0.0071 | 0.1713 ± 0.0136 |
| DEPTH-ORDER | `depth_stats_only` | 0.3982 ± 0.0055 | 0.3562 ± 0.0016 | 0.1832 ± 0.0093 |
| DEPTH-ORDER | `fixed` | 0.4029 ± 0.0057 | 0.3473 ± 0.0057 | 0.1667 ± 0.0225 |
| DEPTH-ORDER | `no_depth` | 0.3959 ± 0.0033 | 0.3437 ± 0.0015 | 0.1921 ± 0.0245 |
| REST | `box` | 0.5346 ± 0.0019 | 0.4320 ± 0.0013 | 0.5253 ± 0.0076 |
| REST | `box_grid9` | 0.5346 ± 0.0016 | 0.4513 ± 0.0007 | 0.5080 ± 0.0078 |
| REST | `boxnorm` | 0.5022 ± 0.0007 | 0.4166 ± 0.0014 | 0.5206 ± 0.0099 |
| REST | `depth_map_only` | 0.5037 ± 0.0019 | 0.3965 ± 0.0034 | 0.4975 ± 0.0268 |
| REST | `depth_stats_only` | 0.5089 ± 0.0006 | 0.4215 ± 0.0018 | 0.5153 ± 0.0046 |
| REST | `fixed` | 0.5126 ± 0.0007 | 0.4202 ± 0.0025 | 0.4949 ± 0.0134 |
| REST | `no_depth` | 0.5013 ± 0.0018 | 0.3991 ± 0.0015 | 0.5269 ± 0.0085 |
| OUTSIDE-DEPTH-ORDER | `box` | 0.5397 ± 0.0022 | 0.4224 ± 0.0006 | 0.5114 ± 0.0074 |
| OUTSIDE-DEPTH-ORDER | `box_grid9` | 0.5397 ± 0.0005 | 0.4426 ± 0.0007 | 0.4840 ± 0.0070 |
| OUTSIDE-DEPTH-ORDER | `boxnorm` | 0.5064 ± 0.0006 | 0.4076 ± 0.0013 | 0.5109 ± 0.0148 |
| OUTSIDE-DEPTH-ORDER | `depth_map_only` | 0.5065 ± 0.0023 | 0.3902 ± 0.0017 | 0.4832 ± 0.0240 |
| OUTSIDE-DEPTH-ORDER | `depth_stats_only` | 0.5129 ± 0.0010 | 0.4128 ± 0.0010 | 0.4962 ± 0.0055 |
| OUTSIDE-DEPTH-ORDER | `fixed` | 0.5158 ± 0.0013 | 0.4121 ± 0.0023 | 0.4731 ± 0.0143 |
| OUTSIDE-DEPTH-ORDER | `no_depth` | 0.5050 ± 0.0014 | 0.3926 ± 0.0003 | 0.5148 ± 0.0054 |

### Box question (spec 6.2)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `box` − `depth_stats_only` | Q1: box outside BOX2D | +0.0183 ± 0.0004 | +0.0187 [+0.0164, +0.0209] / +0.0178 [+0.0156, +0.0200] / +0.0184 [+0.0162, +0.0206] | 73.94 (p 0.000) | **yes** |  |
| `box` − `depth_stats_only` | Q2: D = Δ(BOX2D) − Δ(rest) | -0.0115 ± 0.0011 | -0.0110 [-0.0164, -0.0057] / -0.0107 [-0.0158, -0.0056] / -0.0128 [-0.0180, -0.0075] | -17.83 (p 0.003) | **yes (negative)** |  |

### Front / back question (spec 6.4; 3 seeds)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` | T1: depth on DEPTH-ORDER | +0.0065 ± 0.0076 | +0.0150 [+0.0088, +0.0210] / +0.0003 [-0.0063, +0.0070] / +0.0042 [-0.0020, +0.0104] | 1.48 (p 0.277) | **unclear** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `depth_stats_only` − `no_depth` | T2: D = Δ(DEPTH-ORDER) − Δ(outside) | -0.0067 ± 0.0072 | +0.0011 [-0.0055, +0.0077] / -0.0130 [-0.0200, -0.0059] / -0.0082 [-0.0148, -0.0013] | -1.62 (p 0.246) | **unclear** | `depth_stats_only` is a lower bound: the difference would grow if it were higher |
| `box_grid9` − `box` | T3: depth beyond the box on DEPTH-ORDER | +0.0062 ± 0.0035 | +0.0022 [-0.0042, +0.0087] / +0.0082 [+0.0021, +0.0146] / +0.0081 [+0.0019, +0.0143] | 3.08 (p 0.091) | **unclear** |  |
| `box_grid9` − `box` | T4: D = Δ(DEPTH-ORDER) − Δ(outside) | -0.0058 ± 0.0029 | -0.0092 [-0.0161, -0.0024] / -0.0042 [-0.0110, +0.0024] / -0.0041 [-0.0106, +0.0024] | -3.51 (p 0.073) | **unclear** | in-image Δ on DEPTH-ORDER +0.0004 |
| `box` − `depth_stats_only` | box vs depth statistics on DEPTH-ORDER (no rule) | +0.0006 ± 0.0055 | -0.0026 [-0.0079, +0.0029] / +0.0070 [+0.0015, +0.0127] / -0.0026 [-0.0078, +0.0025] | 0.20 (p 0.862) | **equal** |  |

### Per relation (≥ 100 test triples; reported only)

| Relation | Group | Test triples | `depth_stats_only` − `no_depth` (per seed) | `box` − `depth_stats_only` (per seed) |
|---|---|---|---|---|
| on | GEOMETRIC | 4791 | +0.0209 (+0.0235 / +0.0169 / +0.0223) | +0.0286 (+0.0297 / +0.0300 / +0.0261) |
| near | GEOMETRIC | 2973 | +0.0023 (+0.0055 / +0.0017 / -0.0001) | +0.0042 (+0.0057 / +0.0008 / +0.0062) |
| has | POSSESSIVE | 2799 | +0.0254 (+0.0284 / +0.0246 / +0.0233) | +0.0326 (+0.0329 / +0.0302 / +0.0348) |
| above | GEOMETRIC | 1734 | +0.0032 (-0.0018 / +0.0099 / +0.0016) | +0.0004 (+0.0039 / -0.0003 / -0.0023) |
| under | GEOMETRIC | 1674 | +0.0103 (+0.0063 / +0.0160 / +0.0085) | -0.0000 (+0.0000 / -0.0005 / +0.0005) |
| wearing | POSSESSIVE | 1528 | +0.0219 (+0.0221 / +0.0209 / +0.0226) | +0.0256 (+0.0254 / +0.0229 / +0.0285) |
| behind | GEOMETRIC | 1513 | +0.0080 (+0.0196 / -0.0015 / +0.0058) | -0.0011 (-0.0056 / +0.0092 / -0.0068) |
| in front of | GEOMETRIC | 1069 | +0.0044 (+0.0083 / +0.0028 / +0.0019) | +0.0030 (+0.0018 / +0.0039 / +0.0034) |
| in | POSSESSIVE | 846 | +0.0080 (+0.0004 / +0.0126 / +0.0110) | +0.0145 (+0.0225 / +0.0098 / +0.0111) |
| over | GEOMETRIC | 377 | +0.0033 (-0.0073 / +0.0126 / +0.0045) | -0.0066 (-0.0012 / -0.0046 / -0.0140) |
| holding | SEMANTIC | 377 | +0.0118 (+0.0090 / +0.0031 / +0.0234) | +0.0155 (+0.0148 / +0.0186 / +0.0130) |
| left of | GEOMETRIC | 281 | +0.0041 (+0.0006 / +0.0084 / +0.0034) | +0.0542 (+0.0489 / +0.0605 / +0.0532) |
| right of | GEOMETRIC | 243 | +0.0039 (+0.0154 / +0.0032 / -0.0068) | +0.0670 (+0.0576 / +0.0744 / +0.0691) |
| attached to | GEOMETRIC | 171 | +0.0119 (+0.0086 / +0.0173 / +0.0098) | +0.0110 (+0.0118 / -0.0063 / +0.0275) |
| with | POSSESSIVE | 149 | +0.0040 (+0.0075 / +0.0018 / +0.0028) | +0.0202 (+0.0276 / +0.0133 / +0.0199) |

## E6 `Spatial-VG` (test; 1 seed)

### Groups

| Group | Test triples | Share | `depth_stats_only` MRR | `fixed` MRR | `no_depth` MRR |
|---|---|---|---|---|---|
| GEOMETRIC | 68367 | 0.495 | 0.2683 | 0.2694 | 0.2604 |
| POSSESSIVE | 53086 | 0.385 | 0.4063 | 0.4069 | 0.3961 |
| SEMANTIC | 15890 | 0.115 | 0.4089 | 0.4098 | 0.4039 |
| MISC | 641 | 0.005 | 0.1598 | 0.1612 | 0.1549 |
| BOX2D | 5022 | 0.036 | 0.2162 | 0.2190 | 0.2100 |
| DEPTH-ORDER | 6395 | 0.046 | 0.2373 | 0.2345 | 0.2321 |
| REST | 132962 | 0.964 | 0.3416 | 0.3425 | 0.3331 |
| OUTSIDE-DEPTH-ORDER | 131589 | 0.954 | 0.3419 | 0.3430 | 0.3333 |

### `depth_stats_only` − `no_depth` by group (depth (main model))

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` | GEOMETRIC (68367 triples) | +0.0079 | +0.0079 [+0.0069, +0.0089] | – | **yes** |  |
| `depth_stats_only` − `no_depth` | POSSESSIVE (53086 triples) | +0.0102 | +0.0102 [+0.0090, +0.0114] | – | **yes** |  |
| `depth_stats_only` − `no_depth` | SEMANTIC (15890 triples) | +0.0050 | +0.0050 [+0.0025, +0.0076] | – | **yes** |  |
| `depth_stats_only` − `no_depth` | MISC (641 triples) | +0.0049 | +0.0049 [-0.0081, +0.0176] | – | **—** |  |
| `depth_stats_only` − `no_depth` | BOX2D (5022 triples) | +0.0061 | +0.0061 [+0.0021, +0.0100] | – | **yes** |  |
| `depth_stats_only` − `no_depth` | DEPTH-ORDER (6395 triples) | +0.0052 | +0.0052 [+0.0018, +0.0085] | – | **yes** |  |
| `depth_stats_only` − `no_depth` | REST (132962 triples) | +0.0085 | +0.0085 [+0.0077, +0.0093] | – | **yes** |  |
| `depth_stats_only` − `no_depth` | OUTSIDE-DEPTH-ORDER (131589 triples) | +0.0086 | +0.0086 [+0.0078, +0.0093] | – | **yes** |  |

Contribution (group Δ × share): GEOMETRIC +0.0039 (0.50), POSSESSIVE +0.0039 (0.38), SEMANTIC +0.0006 (0.12), MISC +0.0000 (0.00), BOX2D +0.0002 (0.04), DEPTH-ORDER +0.0002 (0.05), REST +0.0082 (0.96), OUTSIDE-DEPTH-ORDER +0.0082 (0.95); full test +0.0084

### `fixed` − `no_depth` by group (depth (with the depth vector))

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `fixed` − `no_depth` | GEOMETRIC (68367 triples) | +0.0090 | +0.0090 [+0.0080, +0.0100] | – | **yes** |  |
| `fixed` − `no_depth` | POSSESSIVE (53086 triples) | +0.0108 | +0.0108 [+0.0096, +0.0120] | – | **yes** |  |
| `fixed` − `no_depth` | SEMANTIC (15890 triples) | +0.0059 | +0.0059 [+0.0034, +0.0084] | – | **yes** |  |
| `fixed` − `no_depth` | MISC (641 triples) | +0.0063 | +0.0063 [-0.0073, +0.0197] | – | **—** |  |
| `fixed` − `no_depth` | BOX2D (5022 triples) | +0.0090 | +0.0090 [+0.0048, +0.0131] | – | **yes** |  |
| `fixed` − `no_depth` | DEPTH-ORDER (6395 triples) | +0.0023 | +0.0023 [-0.0011, +0.0057] | – | **equal** |  |
| `fixed` − `no_depth` | REST (132962 triples) | +0.0093 | +0.0093 [+0.0086, +0.0101] | – | **yes** |  |
| `fixed` − `no_depth` | OUTSIDE-DEPTH-ORDER (131589 triples) | +0.0097 | +0.0097 [+0.0089, +0.0104] | – | **yes** |  |

Contribution (group Δ × share): GEOMETRIC +0.0045 (0.50), POSSESSIVE +0.0042 (0.38), SEMANTIC +0.0007 (0.12), MISC +0.0000 (0.00), BOX2D +0.0003 (0.04), DEPTH-ORDER +0.0001 (0.05), REST +0.0090 (0.96), OUTSIDE-DEPTH-ORDER +0.0092 (0.95); full test +0.0093

### `fixed` − `depth_stats_only` by group (depth vector, with depth statistics)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `fixed` − `depth_stats_only` | GEOMETRIC (68367 triples) | +0.0011 | +0.0011 [+0.0002, +0.0020] | – | **equal** |  |
| `fixed` − `depth_stats_only` | POSSESSIVE (53086 triples) | +0.0006 | +0.0006 [-0.0004, +0.0017] | – | **equal** |  |
| `fixed` − `depth_stats_only` | SEMANTIC (15890 triples) | +0.0009 | +0.0009 [-0.0012, +0.0031] | – | **equal** |  |
| `fixed` − `depth_stats_only` | MISC (641 triples) | +0.0014 | +0.0014 [-0.0081, +0.0114] | – | **—** |  |
| `fixed` − `depth_stats_only` | BOX2D (5022 triples) | +0.0029 | +0.0029 [-0.0006, +0.0062] | – | **equal** |  |
| `fixed` − `depth_stats_only` | DEPTH-ORDER (6395 triples) | -0.0028 | -0.0028 [-0.0058, +0.0002] | – | **equal** |  |
| `fixed` − `depth_stats_only` | REST (132962 triples) | +0.0008 | +0.0008 [+0.0002, +0.0015] | – | **equal** |  |
| `fixed` − `depth_stats_only` | OUTSIDE-DEPTH-ORDER (131589 triples) | +0.0011 | +0.0011 [+0.0004, +0.0017] | – | **equal** |  |

Contribution (group Δ × share): GEOMETRIC +0.0006 (0.50), POSSESSIVE +0.0002 (0.38), SEMANTIC +0.0001 (0.12), MISC +0.0000 (0.00), BOX2D +0.0001 (0.04), DEPTH-ORDER -0.0001 (0.05), REST +0.0008 (0.96), OUTSIDE-DEPTH-ORDER +0.0010 (0.95); full test +0.0009

### Front / back question (spec 6.4; 1 seed)

| Pair | Reading | Mean Δ MRR | Δ per seed [95% CI] | t-test over seeds | Verdict | Note |
|---|---|---|---|---|---|---|
| `depth_stats_only` − `no_depth` | T1: depth on DEPTH-ORDER | +0.0052 | +0.0052 [+0.0018, +0.0085] | – | **yes** |  |
| `depth_stats_only` − `no_depth` | T2: D = Δ(DEPTH-ORDER) − Δ(outside) | -0.0034 | -0.0034 [-0.0068, -0.0001] | – | **yes (negative)** |  |

### Per relation (≥ 100 test triples; reported only)

| Relation | Group | Test triples | `depth_stats_only` − `no_depth` (per seed) |
|---|---|---|---|
| on | GEOMETRIC | 46444 | +0.0094 (+0.0094) |
| in | POSSESSIVE | 16700 | +0.0031 (+0.0031) |
| wearing | POSSESSIVE | 15203 | +0.0147 (+0.0147) |
| has | POSSESSIVE | 10414 | +0.0123 (+0.0123) |
| near | GEOMETRIC | 8232 | -0.0008 (-0.0008) |
| of | POSSESSIVE | 6136 | +0.0088 (+0.0088) |
| behind | GEOMETRIC | 5041 | +0.0057 (+0.0057) |
| with | POSSESSIVE | 4446 | +0.0188 (+0.0188) |
| holding | SEMANTIC | 3548 | +0.0092 (+0.0092) |
| above | GEOMETRIC | 2620 | +0.0080 (+0.0080) |
| sitting on | SEMANTIC | 2222 | +0.0059 (+0.0059) |
| standing on | SEMANTIC | 2133 | +0.0087 (+0.0087) |
| under | GEOMETRIC | 1711 | +0.0041 (+0.0041) |
| in front of | GEOMETRIC | 1354 | +0.0032 (+0.0032) |
| riding | SEMANTIC | 1206 | +0.0051 (+0.0051) |
| hanging from | SEMANTIC | 819 | +0.0054 (+0.0054) |
| at | GEOMETRIC | 658 | +0.0364 (+0.0364) |
| eating | SEMANTIC | 616 | -0.0011 (-0.0011) |
| walking on | SEMANTIC | 614 | +0.0055 (+0.0055) |
| over | GEOMETRIC | 588 | +0.0043 (+0.0043) |
| carrying | SEMANTIC | 557 | +0.0238 (+0.0238) |
| laying on | SEMANTIC | 502 | +0.0004 (+0.0004) |
| attached to | GEOMETRIC | 464 | +0.0244 (+0.0244) |
| looking at | SEMANTIC | 350 | -0.0181 (-0.0181) |
| covering | SEMANTIC | 346 | +0.0001 (+0.0001) |
| parked on | SEMANTIC | 339 | +0.0093 (+0.0093) |
| against | GEOMETRIC | 334 | +0.0139 (+0.0139) |
| lying on | SEMANTIC | 312 | +0.0170 (+0.0170) |
| watching | SEMANTIC | 288 | -0.0164 (-0.0164) |
| between | GEOMETRIC | 285 | +0.0100 (+0.0100) |
| sitting at | SEMANTIC | 279 | +0.0172 (+0.0172) |
| flying in | SEMANTIC | 253 | +0.0075 (+0.0075) |
| covered in | SEMANTIC | 248 | -0.0539 (-0.0539) |
| along | GEOMETRIC | 245 | -0.0009 (-0.0009) |
| walking in | SEMANTIC | 234 | -0.0119 (-0.0119) |
| for | MISC | 230 | +0.0197 (+0.0197) |
| and | MISC | 220 | -0.0097 (-0.0097) |
| playing | SEMANTIC | 190 | -0.0070 (-0.0070) |
| worn by | POSSESSIVE | 187 | -0.0061 (-0.0061) |
| flying | SEMANTIC | 185 | +0.0078 (+0.0078) |
| using | SEMANTIC | 172 | +0.0001 (+0.0001) |
| painted on | SEMANTIC | 171 | -0.0090 (-0.0090) |
| crossing | SEMANTIC | 166 | +0.0076 (+0.0076) |
| outside | GEOMETRIC | 153 | +0.0260 (+0.0260) |
| across | GEOMETRIC | 135 | -0.0053 (-0.0053) |
| mounted on | SEMANTIC | 122 | +0.0078 (+0.0078) |
| from | MISC | 110 | -0.0043 (-0.0043) |
| underneath | GEOMETRIC | 103 | +0.0002 (+0.0002) |

## Readings (pre-registered rules, spec 6.2 and 6.4)

- **Box question: row 2**: the box gain is not concentrated on BOX2D; the E2 caveat weakens (Spatial-VRD row 2 (outside BOX2D yes, BOX2D vs rest unclear), Spatial-VRD-Trans row 2 (outside BOX2D yes, BOX2D vs rest yes (negative)))
- **Front / back with the box (T3, T4): inconsistent**: inconsistent between the two sets: Spatial-VRD row 3 (T3 equal, T4 yes (negative), in-image Δ +0.0006), Spatial-VRD-Trans row 5 (T3 unclear, T4 unclear, in-image Δ +0.0004)
- **Front / back without the box (T1, T2): per set**: Spatial-VRD: depth does not change front / back relations (T1 equal, T2 unclear); Spatial-VRD-Trans: unclear on front / back relations (T1 unclear, T2 unclear); Spatial-VG (1 seed): depth helps front / back relations (T1 yes, T2 yes (negative))

