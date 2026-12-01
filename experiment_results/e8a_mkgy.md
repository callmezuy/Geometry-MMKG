## E8a: MKG-Y, queries with seen entities only vs with a new entity

Query cell = known entity / answer (seen = in a train triple). MRR per cell; last column = MRR of a random ranking among the filtered candidates.

| Cell | Queries | MoMoK 2000 ep | MoMoK 4000 ep | GeometryMMKG fixed | GeometryMMKG no_depth | SNAG (authors' features) | random |
|---|---|---|---|---|---|---|---|
| seen/seen | 4550 | 0.4410 | 0.4410 | 0.4302 | 0.4350 | 0.4499 | 0.0007 |
| seen/new | 352 | 0.0003 | 0.0003 | 0.1845 | 0.1684 | 0.0001 | 0.0007 |
| new/seen | 352 | 0.0002 | 0.0002 | 0.2164 | 0.2026 | 0.0890 | 0.0007 |
| new/new | 72 | 0.0157 | 0.0157 | 0.0890 | 0.1318 | 0.0002 | 0.0007 |

### Main test: D = (ID − `GeometryMMKG fixed`) on seen/seen − (same) on the other cells (one seed)

| ID run | D [95% CI] | Verdict | Queries seen/seen / other |
|---|---|---|---|
| MoMoK 2000 ep | +0.1993 [+0.1745, +0.2247] | **yes** | 4550 / 776 |
| MoMoK 4000 ep | +0.1993 [+0.1745, +0.2247] | **yes** | 4550 / 776 |

### Reported only

| ID run | Against | Cells compared | D [95% CI] |
|---|---|---|---|
| MoMoK 2000 ep | GeometryMMKG fixed | seen/seen vs seen/new | +0.1950 [+0.1596, +0.2323] |
| MoMoK 2000 ep | GeometryMMKG fixed | seen/seen vs new/seen | +0.2271 [+0.1899, +0.2654] |
| MoMoK 2000 ep | GeometryMMKG fixed | seen/seen vs new/new | +0.0841 [+0.0439, +0.1288] |
| MoMoK 2000 ep | GeometryMMKG no_depth | seen/seen vs seen/new | +0.1740 [+0.1397, +0.2097] |
| MoMoK 2000 ep | GeometryMMKG no_depth | seen/seen vs new/seen | +0.2084 [+0.1725, +0.2460] |
| MoMoK 2000 ep | GeometryMMKG no_depth | seen/seen vs new/new | +0.1221 [+0.0623, +0.1898] |
| MoMoK 2000 ep | GeometryMMKG no_depth | seen/seen vs all others | +0.1848 [+0.1600, +0.2103] (yes) |
| MoMoK 4000 ep | GeometryMMKG fixed | seen/seen vs seen/new | +0.1950 [+0.1596, +0.2323] |
| MoMoK 4000 ep | GeometryMMKG fixed | seen/seen vs new/seen | +0.2271 [+0.1899, +0.2654] |
| MoMoK 4000 ep | GeometryMMKG fixed | seen/seen vs new/new | +0.0841 [+0.0439, +0.1288] |
| MoMoK 4000 ep | GeometryMMKG no_depth | seen/seen vs seen/new | +0.1740 [+0.1397, +0.2097] |
| MoMoK 4000 ep | GeometryMMKG no_depth | seen/seen vs new/seen | +0.2084 [+0.1725, +0.2460] |
| MoMoK 4000 ep | GeometryMMKG no_depth | seen/seen vs new/new | +0.1221 [+0.0623, +0.1898] |
| MoMoK 4000 ep | GeometryMMKG no_depth | seen/seen vs all others | +0.1848 [+0.1600, +0.2103] (yes) |
| SNAG (authors' features) | GeometryMMKG fixed | seen/seen vs seen/new | +0.2041 [+0.1692, +0.2410] |
| SNAG (authors' features) | GeometryMMKG fixed | seen/seen vs new/seen | +0.1471 [+0.1107, +0.1839] |
| SNAG (authors' features) | GeometryMMKG fixed | seen/seen vs new/new | +0.1085 [+0.0730, +0.1504] |
| SNAG (authors' features) | GeometryMMKG fixed | seen/seen vs all others | +0.1694 [+0.1449, +0.1938] (yes) |
| SNAG (authors' features) | GeometryMMKG no_depth | seen/seen vs seen/new | +0.1831 [+0.1492, +0.2184] |
| SNAG (authors' features) | GeometryMMKG no_depth | seen/seen vs new/seen | +0.1285 [+0.0931, +0.1648] |
| SNAG (authors' features) | GeometryMMKG no_depth | seen/seen vs new/new | +0.1464 [+0.0890, +0.2125] |
| SNAG (authors' features) | GeometryMMKG no_depth | seen/seen vs all others | +0.1549 [+0.1309, +0.1798] (yes) |

## Reading (pre-registered rule, spec 6.1)

- **visual example**: same ID model, same test set: the queries with a new entity drop much more than for the model without an ID table (MoMoK 2000 ep yes, MoMoK 4000 ep yes)

