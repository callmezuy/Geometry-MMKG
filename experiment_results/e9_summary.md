## E9 `Spatial-VRD`

Check (0) against the E3 aux files: every checkpoint passed (largest rank difference 1).

### `depth_stats_only` − `no_depth` (main: depth)

| Binning seed → measured on | D = Δ(ambiguous) − Δ(confident) [95% CI] | Δ ambiguous [95% CI] | Δ relation MRR ambiguous / middle / confident | acc@1 ambiguous `A` / `B` | acc@1 confident `A` / `B` |
|---|---|---|---|---|---|
| 42 → 43, 44 | -0.0053 [-0.0083, -0.0023] | -0.0039 [-0.0069, -0.0010] | -0.0039 / +0.0029 / +0.0015 | 0.202 / 0.215 | 0.621 / 0.621 |
| 43 → 42, 44 | +0.0108 [+0.0079, +0.0139] | +0.0114 [+0.0085, +0.0144] | +0.0114 / +0.0027 / +0.0006 | 0.184 / 0.163 | 0.641 / 0.642 |
| 44 → 42, 43 | +0.0057 [+0.0027, +0.0087] | +0.0066 [+0.0036, +0.0096] | +0.0066 / +0.0030 / +0.0009 | 0.210 / 0.201 | 0.626 / 0.626 |

Verdict over the three rotations (not independent: they share measuring seeds): D **unclear** (mean +0.0037), ambiguous Δ **unclear** (mean +0.0047).

### `box_grid9` − `box` (depth beyond the box)

| Binning seed → measured on | D = Δ(ambiguous) − Δ(confident) [95% CI] | Δ ambiguous [95% CI] | Δ relation MRR ambiguous / middle / confident | acc@1 ambiguous `A` / `B` | acc@1 confident `A` / `B` |
|---|---|---|---|---|---|
| 42 → 43, 44 | -0.0223 [-0.0251, -0.0196] | -0.0227 [-0.0254, -0.0200] | -0.0227 / -0.0045 / -0.0004 | 0.176 / 0.212 | 0.621 / 0.621 |
| 43 → 42, 44 | -0.0223 [-0.0252, -0.0193] | -0.0247 [-0.0276, -0.0217] | -0.0247 / -0.0082 / -0.0024 | 0.149 / 0.186 | 0.641 / 0.642 |
| 44 → 42, 43 | -0.0233 [-0.0262, -0.0203] | -0.0266 [-0.0294, -0.0238] | -0.0266 / -0.0089 / -0.0033 | 0.177 / 0.219 | 0.626 / 0.626 |

Verdict over the three rotations (not independent: they share measuring seeds): D **yes (negative)** (mean -0.0226), ambiguous Δ **yes (negative)** (mean -0.0246).

### Confusable pairs (reported only): share of triples labelled x where y scores above x

| x → y | n (x) | `no_depth` | `depth_stats_only` | `no_depth` ambiguous / confident (seed-42 bins) | `depth_stats_only` ambiguous / confident |
|---|---|---|---|---|---|
| behind → in front of | 1518 | 0.199 | 0.176 | 0.206 / 0.217 | 0.179 / 0.195 |
| in front of → behind | 1100 | 0.226 | 0.229 | 0.229 / 0.254 | 0.232 / 0.266 |
| on → above | 4905 | 0.008 | 0.006 | 0.029 / 0.002 | 0.023 / 0.001 |
| above → on | 1677 | 0.676 | 0.689 | 0.579 / 0.926 | 0.598 / 0.937 |

## E9 `Spatial-VRD-Trans`

Check (0) against the E3 aux files: every checkpoint passed (largest rank difference 1).

### `depth_stats_only` − `no_depth` (main: depth)

| Binning seed → measured on | D = Δ(ambiguous) − Δ(confident) [95% CI] | Δ ambiguous [95% CI] | Δ relation MRR ambiguous / middle / confident | acc@1 ambiguous `A` / `B` | acc@1 confident `A` / `B` |
|---|---|---|---|---|---|
| 42 → 43, 44 | -0.0415 [-0.0452, -0.0380] | -0.0467 [-0.0503, -0.0432] | -0.0467 / -0.0167 / -0.0052 | 0.159 / 0.229 | 0.507 / 0.508 |
| 43 → 42, 44 | -0.0299 [-0.0332, -0.0266] | -0.0336 [-0.0368, -0.0304] | -0.0336 / -0.0155 / -0.0037 | 0.138 / 0.190 | 0.518 / 0.519 |
| 44 → 42, 43 | -0.0179 [-0.0214, -0.0146] | -0.0212 [-0.0245, -0.0180] | -0.0212 / -0.0114 / -0.0033 | 0.146 / 0.172 | 0.530 / 0.531 |

Verdict over the three rotations (not independent: they share measuring seeds): D **yes (negative)** (mean -0.0298), ambiguous Δ **yes (negative)** (mean -0.0339).

### `box_grid9` − `box` (depth beyond the box)

| Binning seed → measured on | D = Δ(ambiguous) − Δ(confident) [95% CI] | Δ ambiguous [95% CI] | Δ relation MRR ambiguous / middle / confident | acc@1 ambiguous `A` / `B` | acc@1 confident `A` / `B` |
|---|---|---|---|---|---|
| 42 → 43, 44 | -0.0426 [-0.0458, -0.0394] | -0.0476 [-0.0507, -0.0446] | -0.0476 / -0.0209 / -0.0050 | 0.145 / 0.218 | 0.507 / 0.508 |
| 43 → 42, 44 | -0.0353 [-0.0382, -0.0324] | -0.0402 [-0.0430, -0.0375] | -0.0402 / -0.0224 / -0.0050 | 0.161 / 0.215 | 0.517 / 0.520 |
| 44 → 42, 43 | -0.0458 [-0.0489, -0.0428] | -0.0517 [-0.0546, -0.0488] | -0.0517 / -0.0257 / -0.0059 | 0.136 / 0.214 | 0.530 / 0.532 |

Verdict over the three rotations (not independent: they share measuring seeds): D **yes (negative)** (mean -0.0412), ambiguous Δ **yes (negative)** (mean -0.0465).

### Confusable pairs (reported only): share of triples labelled x where y scores above x

| x → y | n (x) | `no_depth` | `depth_stats_only` | `no_depth` ambiguous / confident (seed-42 bins) | `depth_stats_only` ambiguous / confident |
|---|---|---|---|---|---|
| behind → in front of | 1513 | 0.184 | 0.156 | 0.162 / 0.218 | 0.148 / 0.164 |
| in front of → behind | 1069 | 0.168 | 0.167 | 0.172 / 0.142 | 0.185 / 0.123 |
| on → above | 4791 | 0.010 | 0.004 | 0.016 / 0.005 | 0.005 / 0.001 |
| above → on | 1734 | 0.672 | 0.769 | 0.593 / 0.830 | 0.702 / 0.893 |

## Readings (pre-registered rules, spec 6)

- **Main pair: negative**: depth makes ambiguous decisions worse on at least one set (Spatial-VRD: D unclear, ambiguous Δ unclear, Spatial-VRD-Trans: D yes (negative), ambiguous Δ yes (negative))
- **With the box given (`box_grid9` − `box`, does not change the main reading): negative**: depth makes ambiguous decisions worse on at least one set (Spatial-VRD: D yes (negative), ambiguous Δ yes (negative), Spatial-VRD-Trans: D yes (negative), ambiguous Δ yes (negative))
- The models were trained and selected on entity ranking, not on relation prediction.

