## E14 probe quan hệ: data/MKG-Y

Cặp valid: 2619. Độ chính xác top-1, trung bình ± độ lệch chuẩn qua seed [0, 1, 2].

| Tập đặc trưng | Độ chính xác |
|---|---|
| const | 0.2974 ± 0.0000 |
| text | 0.7262 ± 0.0183 |
| rgb | 0.6607 ± 0.0066 |
| depth | 0.6312 ± 0.0032 |
| text+rgb | 0.7387 ± 0.0267 |
| text+rgb+depth | 0.6921 ± 0.0027 |
| rgb+depth | 0.6550 ± 0.0070 |

### Phép so (luật 8.1)

| Cặp | Gain | Theo seed | KTC 95 % | Phán quyết |
|---|---|---|---|---|
| depth − const | +0.3337 | +0.3303, +0.3379, +0.3330 | [+0.3146, +0.3524] | thêm |
| text+rgb+depth − text+rgb | -0.0466 | -0.0771, -0.0557, -0.0069 | [-0.0550, -0.0384] | chưa rõ |
| rgb+depth − rgb (chỉ báo) | -0.0057 | -0.0050, -0.0088, -0.0034 | [-0.0154, +0.0038] | chưa rõ |

### R² và CKA (H1)

| Nguồn → đích | R² ridge (λ) | R² MLP | CKA |
|---|---|---|---|
| rgb → depth | 0.4977 (1000) | 0.4870 | 0.6688 |
| depth → rgb | 0.4474 (1000) | 0.4559 | 0.6688 |
| rgb → text | 0.1443 (10000) | 0.1334 | 0.1204 |

**Xếp ô:** chưa xếp được: cần bảng `dstat` của H2
