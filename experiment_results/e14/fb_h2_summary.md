## E14 probe quan hệ: data/FB15k-237-IMG

Cặp valid: 17455. Độ chính xác top-1, trung bình ± độ lệch chuẩn qua seed [0, 1, 2].

| Tập đặc trưng | Độ chính xác |
|---|---|
| const | 0.0108 ± 0.0000 |
| text | 0.9575 ± 0.0011 |
| rgb | 0.8797 ± 0.0046 |
| depth | 0.8574 ± 0.0100 |
| text+rgb | 0.9569 ± 0.0010 |
| text+rgb+depth | 0.9530 ± 0.0023 |
| rgb+depth | 0.8793 ± 0.0031 |
| dstat | 0.6588 ± 0.0139 |
| text+rgb+dstat | 0.9568 ± 0.0011 |
| rgb+dstat | 0.8818 ± 0.0003 |

### Phép so (luật 8.1)

| Cặp | Gain | Theo seed | KTC 95 % | Phán quyết |
|---|---|---|---|---|
| depth − const | +0.8467 | +0.8490, +0.8576, +0.8333 | [+0.8417, +0.8516] | thêm |
| text+rgb+depth − text+rgb | -0.0039 | -0.0015, -0.0048, -0.0054 | [-0.0054, -0.0024] | không thêm |
| dstat − const | +0.6481 | +0.6452, +0.6663, +0.6327 | [+0.6413, +0.6549] | thêm |
| text+rgb+dstat − text+rgb | -0.0001 | +0.0009, -0.0011, -0.0001 | [-0.0015, +0.0014] | không thêm |
| rgb+depth − rgb (chỉ báo) | -0.0003 | +0.0020, +0.0073, -0.0103 | [-0.0027, +0.0019] | không thêm |
| rgb+dstat − rgb (chỉ báo) | +0.0022 | +0.0048, +0.0061, -0.0045 | [+0.0001, +0.0042] | không thêm |

### R² và CKA (H1)

| Nguồn → đích | R² ridge (λ) | R² MLP | CKA |
|---|---|---|---|
| rgb → depth | 0.5959 (1000) | 0.5840 | 0.7920 |
| depth → rgb | 0.4920 (1000) | 0.5060 | 0.7920 |
| rgb → text | 0.1998 (3162.28) | 0.1959 | 0.1496 |
| rgb → dstat | 0.3512 (1000) | 0.3394 | 0.1402 |
| depth → dstat | 0.5546 (316.228) | 0.5373 | 0.2238 |

**Xếp ô:** (a) H1: vector depth mang thông tin quan hệ, nhưng thông tin đó đã có trong RGB và text
