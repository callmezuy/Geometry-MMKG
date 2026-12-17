# Kết quả test: bảng so sánh

Sinh bằng `scripts/results_table.py` lúc 17/12/2026 21:24 (giờ máy) từ file rank test trên HF `callmezuy/geometry-mmkg-results`; chạy lại script khi có kết quả mới. Không chép số nào bằng tay.

- Giao thức: link prediction có lọc (filtered), xếp hạng cả head lẫn tail trên toàn bộ thực thể, không ràng buộc type, luật nửa hạng khi bằng điểm (GeometryMMKG FB15k-237-IMG / MKG-Y: file `_tiehalf`). Checkpoint chọn theo MRR valid, test chạy một lần. Baseline dùng cấu hình đã tune theo cùng ngân sách (P4.0), trừ ô có †.
- MRR và Hits@k nhân 100; MR giữ nguyên. Số là trung bình ± độ lệch chuẩn (mẫu) qua n seed; seed dự kiến: FB15k-237-IMG, Spatial-VRD-Trans, FB15K-237-ind, Spatial-VRD 3 seed (42, 43, 44); MKG-Y 1 seed (42).
- **Đậm** = tốt nhất cột trong bộ dữ liệu đó (MR: thấp nhất). `*` = chưa đủ seed; `†` = xem ghi chú; `–` = chưa có hoặc không chạy (lý do trong ghi chú).
- +D(mean): ô ảnh nhận trung bình đặc trưng RGB và depth; +Dstat: thêm vector thống kê depth; Box: hình học khung bao; Grid9: thống kê depth lưới 3×3 trong khung (RESEARCH_PLAN mục 3.2, E2b, E13).

## Transductive

### FB15k-237-IMG

| Mô hình | n | MRR | MR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|---|---|
| NativE | 3 | 34.65 ± 0.09 | 180.2 ± 0.2 | 25.07 ± 0.10 | 38.31 ± 0.08 | 53.91 ± 0.07 |
| NativE+D(mean) | 3 | 34.64 ± 0.04 | 180.2 ± 0.6 | 25.06 ± 0.04 | 38.35 ± 0.11 | 53.81 ± 0.13 |
| SNAG | 3 | 32.98 ± 0.06 | 157.8 ± 1.0 | 23.39 ± 0.09 | 36.59 ± 0.07 | 52.10 ± 0.11 |
| SNAG+D(mean) | 3 | 33.05 ± 0.08 | 156.9 ± 0.8 | 23.45 ± 0.10 | 36.71 ± 0.06 | 52.19 ± 0.14 |
| MoMoK | 3 | **35.92 ± 0.09** | 168.6 ± 3.3 | **26.51 ± 0.08** | **39.51 ± 0.09** | **54.92 ± 0.04** |
| MoMoK+D(mean) | 3 | 35.67 ± 0.18 | 172.2 ± 2.7 | 26.29 ± 0.14 | 39.23 ± 0.25 | 54.51 ± 0.32 |
| MKGformer | – | – | – | – | – | – |
| Feature-TransE | – | – | – | – | – | – |
| Feature-TransE+D | – | – | – | – | – | – |
| GeometryMMKG w/o Depth | 3 | 32.50 ± 0.04 | 147.7 ± 0.7 | 23.74 ± 0.13 | 35.36 ± 0.10 | 50.25 ± 0.03 |
| GeometryMMKG (depth map) | 3 | 32.61 ± 0.17 | **147.5 ± 1.2** | 23.78 ± 0.24 | 35.59 ± 0.13 | 50.49 ± 0.15 |

### MKG-Y

| Mô hình | n | MRR | MR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|---|---|
| NativE | 1 | 39.75 | 819.7 | 34.94 | **42.00** | 47.88 |
| NativE+D(mean) | 1 | 39.65 | 817.9 | 34.81 | 41.93 | 47.84 |
| SNAG | 1 | **39.81** | 1018.5 | 34.64 | 41.98 | 48.52 |
| SNAG+D(mean) | 1 | 39.00 | 769.1 | 34.02 | 41.01 | 47.75 |
| MoMoK | 1 | 37.66 | 2659.4 | 34.79 | 39.34 | 42.53 |
| MoMoK+D(mean) | 1 | 37.90 | 2683.9 | **35.22** | 39.24 | 42.79 |
| MKGformer | – | – | – | – | – | – |
| Feature-TransE | – | – | – | – | – | – |
| Feature-TransE+D | – | – | – | – | – | – |
| GeometryMMKG w/o Depth | 1 | 39.80 | **328.6** | 34.45 | 41.08 | 50.02 |
| GeometryMMKG (depth map) | 1 | 39.52 | 361.5 | 33.83 | 41.63 | **50.04** |

### Spatial-VRD-Trans

| Mô hình | n | MRR | MR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|---|---|
| NativE | 3 | 40.80 ± 0.06 | 3285.6 ± 256.1 | 25.88 ± 0.33 | **50.98 ± 0.25** | 70.29 ± 0.64 |
| NativE+D(mean) | 3 | **40.84 ± 0.34** | 3285.2 ± 759.8 | 26.16 ± 0.42 | 50.92 ± 0.34 | 69.90 ± 0.49 |
| NativE+Dstat | 3 | 40.40 ± 0.15 | 3212.3 ± 362.9 | 25.38 ± 0.67 | 50.56 ± 0.43 | 70.13 ± 0.81 |
| SNAG | 3† | 37.39 ± 1.19 | 634.2 ± 51.5 | 20.38 ± 1.89 | 47.87 ± 0.58 | **72.39 ± 0.09** |
| SNAG+D(mean) | 3† | 38.72 ± 0.55 | 652.7 ± 57.4 | 23.89 ± 2.07 | 46.46 ± 1.44 | 71.42 ± 0.87 |
| MoMoK | 3 | 39.33 ± 0.26 | 10683.2 ± 706.4 | **31.55 ± 0.16** | 44.24 ± 0.30 | 54.23 ± 0.42 |
| MoMoK+D(mean) | – | – | – | – | – | – |
| MKGformer | – | – | – | – | – | – |
| Feature-TransE | 3 | 37.97 ± 0.15 | 419.8 ± 8.8 | 27.65 ± 0.18 | 43.07 ± 0.17 | 57.86 ± 0.10 |
| Feature-TransE+D | 3 | 38.97 ± 0.43 | 508.2 ± 31.0 | 28.87 ± 0.40 | 44.10 ± 0.54 | 58.23 ± 0.44 |
| Feature-TransE+Dstat | 3 | 38.23 ± 0.31 | **350.1 ± 2.0** | 27.77 ± 0.31 | 43.36 ± 0.36 | 58.50 ± 0.35 |
| GeometryMMKG w/o Depth | 3 | 35.04 ± 0.05 | 590.7 ± 4.6 | 23.30 ± 0.08 | 41.28 ± 0.09 | 57.55 ± 0.19 |
| GeometryMMKG (depth map) | 3† | 36.35 ± 0.09 | 553.4 ± 0.3 | 24.44 ± 0.12 | 42.80 ± 0.07 | 59.26 ± 0.02 |
| GeometryMMKG+Dstat | 3† | 36.27 ± 0.10 | 569.1 ± 9.7 | 24.29 ± 0.08 | 42.75 ± 0.20 | 59.30 ± 0.20 |
| GeometryMMKG+Dstat+Box | 3 | 37.87 ± 0.14 | 532.1 ± 10.2 | 26.19 ± 0.23 | 44.21 ± 0.05 | 60.27 ± 0.13 |
| GeometryMMKG+Box+Grid9 | 3 | 39.00 ± 0.04 | 522.3 ± 9.8 | 26.95 ± 0.01 | 45.67 ± 0.10 | 62.02 ± 0.06 |

Ghi chú:

- **MKGformer, FB15k-237-IMG:** chưa chạy: chưa có notebook (cần transformers 4.x + Lightning 1.x); bể chung ô 10, chỉ FB15k-237-IMG và MKG-Y.
- **Feature-TransE, FB15k-237-IMG:** chưa chạy (bể chung, ô 9: Feature-TransE MMKG).
- **Feature-TransE+D, FB15k-237-IMG:** chưa chạy (bể chung, ô 9: Feature-TransE MMKG).
- **MKGformer, MKG-Y:** chưa chạy: chưa có notebook (cần transformers 4.x + Lightning 1.x); bể chung ô 10, chỉ FB15k-237-IMG và MKG-Y.
- **Feature-TransE, MKG-Y:** chưa chạy (bể chung, ô 9: Feature-TransE MMKG).
- **Feature-TransE+D, MKG-Y:** chưa chạy (bể chung, ô 9: Feature-TransE MMKG).
- † **SNAG, Spatial-VRD-Trans:** config gốc, không tune (luật ngân sách epoch không cho B; quyết 13/12/2026).
- † **SNAG+D(mean), Spatial-VRD-Trans:** config gốc, không tune; epoch tốt nhất trong 10% cuối của trần 8000 (chưa hội tụ).
- **MoMoK+D(mean), Spatial-VRD-Trans:** chọn xong (lần chạy lại 4000 epoch lr 1,5e-4 / mu 1e-5); còn `test`, `formal` seed 43, 44.
- **MKGformer, Spatial-VRD-Trans:** không chạy: bể chung chỉ có FB15k-237-IMG và MKG-Y.
- † **GeometryMMKG (depth map), Spatial-VRD-Trans:** cận dưới: epoch tốt nhất 200 / 200.
- † **GeometryMMKG+Dstat, Spatial-VRD-Trans:** cận dưới: epoch tốt nhất 200 / 200.

## Inductive

### FB15K-237-ind

| Mô hình | n | MRR | MR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|---|---|
| CMR + kNN (bản của bài báo) | 1† | **36.81** | **138.9** | **26.65** | **41.58** | **56.67** |
| CMR không kNN | 1† | 25.81 | 203.4 | 17.53 | 28.27 | 42.19 |
| NativE / SNAG / MoMoK (nguyên bản, 1 seed) | – | – | – | – | – | – |
| Feature-TransE | – | – | – | – | – | – |
| GeometryMMKG w/o Depth | 3 | 23.73 ± 0.08 | 212.0 ± 0.6 | 16.01 ± 0.04 | 25.32 ± 0.13 | 39.47 ± 0.17 |
| GeometryMMKG (depth map) | 3 | 23.76 ± 0.07 | 216.7 ± 1.1 | 16.10 ± 0.09 | 25.48 ± 0.04 | 39.25 ± 0.37 |

### Spatial-VRD

| Mô hình | n | MRR | MR | Hits@1 | Hits@3 | Hits@10 |
|---|---|---|---|---|---|---|
| CMR + kNN (bản của bài báo) | 1† | 15.33 | 34589.0 | 10.87 | 17.49 | 22.06 |
| CMR không kNN | 1† | 1.12 | 8147.8 | 0.22 | 0.84 | 2.36 |
| NativE / SNAG / MoMoK (nguyên bản, 1 seed) | – | – | – | – | – | – |
| Feature-TransE | 3 | 23.45 ± 0.05 | 1566.3 ± 26.1 | 15.04 ± 0.06 | 26.98 ± 0.09 | 39.78 ± 0.12 |
| Feature-TransE+D | 3 | 24.35 ± 0.09 | 1344.0 ± 4.9 | 15.68 ± 0.07 | 28.04 ± 0.15 | 41.15 ± 0.14 |
| Feature-TransE+Dstat | 3 | 24.55 ± 0.04 | 1433.3 ± 20.0 | 15.93 ± 0.10 | 28.27 ± 0.09 | 41.29 ± 0.06 |
| GeometryMMKG w/o Depth | 3 | 26.46 ± 0.04 | 1346.5 ± 9.3 | 17.55 ± 0.07 | 30.53 ± 0.11 | 43.60 ± 0.03 |
| GeometryMMKG (depth map) | 3 | 27.06 ± 0.15 | 1372.1 ± 25.8 | 18.23 ± 0.07 | 31.09 ± 0.40 | 43.96 ± 0.50 |
| GeometryMMKG+Dstat | 3 | 27.28 ± 0.02 | 1323.2 ± 23.5 | 18.18 ± 0.04 | 31.58 ± 0.10 | 44.77 ± 0.11 |
| GeometryMMKG+Dstat+Box | 3 | 29.06 ± 0.13 | **1199.7 ± 5.6** | 19.66 ± 0.13 | 33.62 ± 0.20 | 46.91 ± 0.21 |
| GeometryMMKG+Box+Grid9 | 3 | **29.66 ± 0.10** | 1200.9 ± 20.4 | **20.28 ± 0.05** | **34.21 ± 0.19** | **47.53 ± 0.22** |

Ghi chú:

- † **CMR + kNN (bản của bài báo), FB15K-237-ind:** bộ nhớ kNN chứa cả bộ ba test (như code gốc); 1 lần chạy, config gốc.
- † **CMR không kNN, FB15K-237-ind:** 1 lần chạy, config gốc.
- **NativE / SNAG / MoMoK (nguyên bản, 1 seed), FB15K-237-ind:** chưa chạy (P4.1b / P4.3: mô hình embedding ID trên thực thể chưa thấy).
- **Feature-TransE, FB15K-237-ind:** chưa chạy (bể chung, ô 9: Feature-TransE MMKG).
- † **CMR + kNN (bản của bài báo), Spatial-VRD:** bộ nhớ kNN chứa cả bộ ba test (như code gốc); 1 lần chạy, config gốc.
- † **CMR không kNN, Spatial-VRD:** 1 lần chạy, config gốc.
- **NativE / SNAG / MoMoK (nguyên bản, 1 seed), Spatial-VRD:** chưa chạy (P4.1b / P4.3: mô hình embedding ID trên thực thể chưa thấy).
