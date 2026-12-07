## E13 thông tin 3D (probe, valid, Spatial-VRD)

Seed probe: [0, 1, 2]. Độ chính xác top-1 (rel52: mọi cặp), trung bình ± độ lệch chuẩn qua seed. z9 = 9 số ZipDepth (bảng của mô hình chính), m9 = 9 số độ sâu theo mét, gc = 3D trong hệ camera, gg = 3D trong hệ trọng lực.

| Bài | text+rgb+box | text+rgb+box+z9 | text+rgb+box+m9 | text+rgb+box+gc | text+rgb+box+gg | text+rgb | text+rgb+z9 | text+rgb+gc | text+rgb+gg |
|---|---|---|---|---|---|---|---|---|---|
| rel52 | 0.6256 ± 0.0012 | 0.6256 ± 0.0024 | 0.6259 ± 0.0035 | 0.6260 ± 0.0022 | 0.6278 ± 0.0005 | 0.5944 ± 0.0010 | 0.5974 ± 0.0011 | 0.5945 ± 0.0037 | 0.5940 ± 0.0031 |
| front | 0.8074 ± 0.0042 | 0.8107 ± 0.0024 | 0.8100 ± 0.0032 | 0.8074 ± 0.0044 | 0.8087 ± 0.0026 | 0.7840 ± 0.0041 | 0.8042 ± 0.0033 | 0.7911 ± 0.0032 | 0.7918 ± 0.0035 |
| vertical | 0.9155 ± 0.0037 | 0.9306 ± 0.0018 | 0.9200 ± 0.0042 | 0.9225 ± 0.0019 | 0.9223 ± 0.0017 | 0.8954 ± 0.0028 | 0.9116 ± 0.0023 | 0.8994 ± 0.0030 | 0.8979 ± 0.0028 |
| horizontal | 0.6079 ± 0.0122 | 0.6287 ± 0.0106 | 0.6252 ± 0.0213 | 0.6321 ± 0.0224 | 0.6218 ± 0.0277 | 0.5216 ± 0.0209 | 0.5509 ± 0.0106 | 0.5475 ± 0.0024 | 0.5440 ± 0.0042 |

### Cổng 3D 7.1: (text+rgb+box+gg) − (text+rgb+box+z9)

| Bài | Gain | Theo seed | Ngưỡng | Qua |
|---|---|---|---|---|
| front | -0.0020 | -0.0068, +0.0010, +0.0000 | +0.020 | không |
| rel52 | +0.0021 | +0.0052, +0.0011, +0.0001 | +0.005 | không |

### Từng bước (chỉ báo, không vào cổng)

| Bài | metric (m9 - z9) | intrinsics (gc - m9) | gravity (gg - gc) | no box: gg - z9 |
|---|---|---|---|---|
| rel52 | +0.0003 | +0.0001 | +0.0018 | -0.0034 |
| front | -0.0007 | -0.0026 | +0.0013 | -0.0124 |
| vertical | -0.0106 | +0.0025 | -0.0002 | -0.0138 |
| horizontal | -0.0035 | +0.0069 | -0.0104 | -0.0069 |

**Đọc theo luật 7.1:** thông tin 3D ước lượng (intrinsics và hướng trọng lực) không thêm gì ngoài box 2D và độ sâu tương đối, ở mức probe; dừng E13 3D ở probe.

