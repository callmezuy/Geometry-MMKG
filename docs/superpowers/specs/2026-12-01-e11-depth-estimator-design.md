# E11: kết quả về depth có phụ thuộc mô hình ước lượng depth không (ZipDepth so với Depth Anything V2) — thiết kế

Ngày: 01/12/2026. Thuộc RESEARCH_PLAN P6.0 ("Quyết định còn mở", "Phương án nếu depth hầu như không có ích"; góp ý 2 của
người hướng dẫn). Trạng thái: đã duyệt (01/12/2026), gồm cả phần KG (câu 4).

## 1. Mục đích

Mọi kết quả về depth đến nay dùng một mô hình depth duy nhất (ZipDepth). Bài đang nghiêng về hướng kết quả phần lớn âm
(E6: depth không giúp thứ tự trước / sau; E10: cơ chế "cùng chỗ" chưa nhất quán; C2: depth không giúp KG). Câu phản biện tự
nhiên nhất là: "depth không giúp vì ZipDepth yếu". Probe P2.9 cho thấy Depth Anything V2 (DAV2) tách trước / sau tốt hơn
hẳn (0,816 so với 0,715), nên câu đó không thể bỏ qua. E11 chạy lại các phép thử chính với DAV2, cùng mọi thứ khác.

E11 trả lời bốn câu:
1. Trên scene graph, phần lợi của `depth_stats` có còn với DAV2 không, và có lớn hơn ZipDepth không.
2. Khi đã có box 2D, depth DAV2 có thêm gì không (C4 với DAV2).
3. Với DAV2, depth có giúp quan hệ trước / sau không (E6 T1–T4 với DAV2). Nếu có mà ZipDepth thì không, mắt xích 3 phải viết
   lại lần nữa.
4. Trên KG, vector depth DAV2 có giúp không (C2 với DAV2).

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- Bảng depth DAV2 (mục 5.1), lưu ở repo kết quả private, kèm sha256; dữ liệu v0 không đổi.
- Các ô mới tune như P2.10 và chạy chính thức 3 seed như E3 (mục 5.2, 5.3).
- Tổng hợp bằng `e3_summary` / `e6_summary` (thêm ô và cặp), luật đọc đặt trước (mục 6).

**Không làm**
- Spatial-VG (trích depth 105.814 ảnh và tune thêm; VG lại không có ô box). MKG-Y, FB15K-237-ind.
- Bảng 2 × 2 với DAV2 (vector depth đã vô dụng ở mọi cấu hình; không lặp lại).
- Không đổi mô hình chính, dữ liệu v0, lưới tune, luật biên, luật hội tụ.

**Phải tránh**
- Chọn mô hình depth hay cấu hình theo số test. Đổi luật đọc sau khi thấy số.
- Đưa bảng DAV2 vào repo dataset v0 (giữ v0 nguyên; quy tắc "v0 only").

## 3. Ràng buộc

Code, comment, commit tiếng Anh. Lần chạy dài trên Molab do người dùng bấm. Commit / push / upload khi người dùng bảo.
TDD; chạy mọi file test trước khi báo xong.

## 4. Cách tiếp cận

- **A (chọn): chỉ đổi bản đồ depth, giữ nguyên mọi bước khác.** Cùng box, cùng cắt box, cùng lưới 3 × 3, cùng chuẩn hoá
  min-max theo ảnh, cùng bộ mã hoá DINOv2 cho vector depth, cùng mô hình và giao thức. Hai bản chỉ khác mô hình depth.
- B (bỏ): dùng lại `results/probe/vrd_depth_stats_dav2.pt` của P2.9. Bảng đó tính bằng `scripts/vrd_depth_stats.py` (một
  đường trích khác với `scripts/depth_stats.py` của v0), nên chênh lệch sẽ lẫn cả cách trích.

## 5. Thiết kế

### 5.1 Bảng depth DAV2

- Mô hình: `depth-anything/Depth-Anything-V2-Base-hf`, 518 px, như P2.9 A3. Đầu ra của DAV2 là độ sâu tương đối nghịch (lớn
  = gần); sau min-max theo ảnh, 1 = gần nhất, cùng chiều với bảng ZipDepth.
- **Scene graph (Spatial-VRD, VRD-Trans):** `scripts/depth_stats.py` thêm `--model {zipdepth,dav2}` (mặc định zipdepth).
  - Phép kiểm hồi quy: chạy lại với `--model zipdepth` phải ra đúng từng bit `ent_depth_stats.pt` của v0.
  - Đầu ra `ent_depth_stats_dav2.pt` [n, 9]; VRD-Trans điền lại vector thiếu ảnh theo train của chính nó bằng lệnh `fill`
    như v0.
- **Box + depth DAV2:** `scripts/box_geometry.py` thêm tuỳ chọn lấy `grid9` từ một bảng khác, để dựng `box_grid9` với
  DAV2 (18 số), cùng cách như E2.
- **KG (FB15k-237-IMG):** `scripts/extract_features.py` thêm `--depth-model dav2` cho đường `kg`, ra
  `ent_depth_emb_dav2.pt` [n, 768] (DAV2 → bản đồ depth → DINOv2, trung bình các ảnh như v0, vector điền cho thực thể thiếu
  ảnh). Chạy trên Molab (146.019 ảnh).
- `train.py` thêm `--depth-emb PATH` (mặc định: bảng của dataset), đọc vector depth từ file khác; chỉ là tầng dữ liệu, mô
  hình không đổi. Tên lần chạy kèm thẻ bảng như `--depth-stats` để không trùng.
- Lưu bảng ở `geometry-e11/<dataset>/` của repo kết quả, ghi sha256 vào `e3_cell.json` của ô (như E2b).
- **Ghi chú khi code (01/12/2026):**
  - Kiểm hồi quy đạt: `depth_stats.py vrd` (ZipDepth) chạy bằng code mới ra bảng giống hệt từng bit `ent_depth_stats.pt`
    v0 của Spatial-VRD.
  - Bảng DAV2 hai bộ VRD dựng trên laptop (4.999 ảnh, 93.807 box như ZipDepth, khoảng 5 phút); VRD-Trans bằng `fill
    --model dav2`. sha256: Spatial-VRD `3fd9e1f1…`, VRD-Trans `3bc702e0…` (ghi đủ trong notebook, `E11_SHA256`). Tương quan
    từng ô giữa grid9 ZipDepth và DAV2 trung bình 0,47 (khớp probe P2.9), nên hai mô hình depth cho thông tin thật sự khác
    nhau.
  - **Vector depth DAV2 của FB15k-237-IMG trích trên laptop, không trên Molab:** ảnh FB15k-237 (zip 3 GB) chỉ có trên máy;
    trích trên laptop (`extract_features.py kg --depth-model dav2`, chế độ chỉ depth, khoảng 3,7 giờ) rồi chỉ đưa bảng
    lên repo kết quả, khỏi phải đưa ảnh lên HF. Chế độ này kiểm mặt nạ ảnh trùng `ent_img_mask.pt` của v0.
    Xong 02/12 (`--img-batch 4 --workers 4`, khoảng 2,9 giờ; lần chạy đầu với 8 worker bị kẹt vì hết bộ nhớ ảo trên
    laptop): 14.292 thực thể có ảnh, 0 ảnh lỗi, bảng 14.541 × 768 như bảng ZipDepth, sha256 `cfbb448d…` (ghi đủ trong
    `E11_SHA256`). Cosine trung bình giữa vector DAV2 và ZipDepth của cùng thực thể 0,57.
  - `extract_features.load_depth_model` là định nghĩa duy nhất của hai mô hình depth (`depth_stats.py` dùng lại).
  - Hàm tune dùng chung của notebook (`tune_depth_stats_arm`) nhận thêm biến thể và tham số phụ, để tune `fixed_dav2`
    với `--depth-emb`; E2 / E2b gọi như cũ.

### 5.2 Các ô

| Bộ | Ô mới | Biến thể và đầu vào | So với |
|---|---|---|---|
| Spatial-VRD, VRD-Trans | `dav2_stats` | `depth_stats_only`, `--depth-stats <dav2>:grid9` | `no_depth`, `depth_stats_only` (E3) |
| Spatial-VRD, VRD-Trans | `dav2_box_grid9` | `depth_stats_only`, `--depth-stats <box + dav2>:box_grid9` | `box` (E3) |
| FB15k-237-IMG | `fixed_dav2` | `fixed`, `--depth-emb <dav2>` | `no_depth` (E3) |

### 5.3 Tune và chạy chính thức

- Tune đủ như P2.10 cho từng ô mới: lưới lr {1e-4, 3e-4, 1e-3} × dropout {0,1; 0,3}, luật biên, luật hội tụ, `EPOCH_BUDGET`
  của bộ, seed 42, chỉ valid. Kết quả vào `geometry-e11/<ds>/<ô>/<cấu hình>/`.
- Chạy chính thức theo cơ chế E3: seed 42 với `--expect-valid`, rồi seed 43, 44; kết quả vào `geometry-e3/<ds>/<ô>/` cùng
  các ô E3, để `e3_summary` / `e6_summary` đọc chung và mọi ô cùng tập test.
- Quy tắc bằng điểm: giữ như E3 (các ô E11 là mô hình có ảnh, gần như không có bằng điểm). Nếu E7 đã đổi quy tắc trong
  `core/` trước khi E11 chạy, các ô E11 dùng quy tắc mới và so với số E3 đã kiểm lại theo quy tắc mới (E7 mục 5.4).

### 5.4 Tổng hợp

- `scripts/e3_summary.py`: thêm ô và cặp của mục 6 vào danh sách (không đổi cặp cũ, số E3 đã ghi không đổi).
- `scripts/e6_summary.py`: thêm phép thử trước / sau T1–T4 với ô DAV2 (cùng hàm, cặp mới), câu hỏi box không đổi.

## 6. Cách đọc kết quả (đặt trước khi chạy)

Phán quyết mỗi cặp: E3 mục 6.1 (3 seed; ngưỡng 0,003; mọi seed cùng dấu và mọi khoảng tin cậy loại 0).

### 6.1 Câu 1: phần lợi của depth trên scene graph với DAV2

- Cặp `dav2_stats` − `no_depth` (Δdepth với DAV2) và `dav2_stats` − `depth_stats_only` (DAV2 so với ZipDepth), hai bộ VRD.

| `dav2_stats` − `depth_stats_only` trên hai bộ | Viết |
|---|---|
| "bằng" cả hai | Phần lợi của depth không phụ thuộc mô hình depth (ZipDepth, DAV2) |
| "có" cả hai (DAV2 hơn) | Mô hình depth tốt hơn cho phần lợi lớn hơn: số ZipDepth là cận dưới của giá trị depth |
| "có, âm" cả hai (ZipDepth hơn) | Viết đúng như vậy |
| khác nhau giữa hai bộ, hoặc "chưa rõ" | Chưa nhất quán; báo từng bộ |

- `dav2_stats` − `no_depth` báo kèm phán quyết; nếu "có" cả hai bộ, câu "depth (số độ sâu theo vùng) giúp scene graph" đứng
  được với hai mô hình depth.

### 6.2 Câu 2: C4 với DAV2

`dav2_box_grid9` − `box`: luật C4 của E3 (`read_c4`): "có" cả hai bộ → depth DAV2 thêm được vào box; "bằng" cả hai → không;
còn lại → chưa nhất quán. Báo kèm `dav2_box_grid9` − `box_grid9` (DAV2 so với ZipDepth khi đã có box), chỉ báo.

### 6.3 Câu 3: trước / sau với DAV2

E6 mục 6.4 nguyên văn, với `dav2_stats` thay `depth_stats_only` (T1, T2) và `dav2_box_grid9` thay `box_grid9` (T3, T4).
Luật thêm, đặt trước:
- T3 DAV2 "có" trên cả hai bộ VRD (trong khi T3 ZipDepth không "có" trên cả hai, E6) → viết lại mắt xích 3: "phần lợi ở
  quan hệ trước / sau chỉ xuất hiện với mô hình depth tách được trước / sau (DAV2)"; đây là kết quả dương về giá trị riêng
  của depth ngoài hình học 2D.
- T3 DAV2 không "có" trên cả hai bộ → câu "depth không giúp thứ tự trước / sau" đứng được với hai mô hình depth.

### 6.4 Câu 4: KG với DAV2

`fixed_dav2` − `no_depth` trên FB15k-237-IMG: "bằng" → C2 đứng được với hai mô hình depth; "có" (dương hoặc âm) → C2 phải
viết lại cho DAV2. Ghi kèm giới hạn của E3: đối chứng che ảnh trên FB15k-237-IMG không sạch (Δ_mask +0,0215).

## 7. Ước lượng GPU

| Việc | Ước lượng |
|---|---|
| Bảng DAV2 hai bộ VRD (4.999 ảnh) | khoảng 5 phút trên laptop (P2.9 A3) |
| Vector depth DAV2 FB15k-237-IMG (146.019 ảnh, DAV2 + DINOv2) | khoảng 1–2 giờ trên Molab |
| Tune VRD + VRD-Trans: 2 ô × 2 bộ × khoảng 8 lần × 8–16 phút | khoảng 3–4 giờ |
| Chính thức VRD + VRD-Trans: 2 ô × 2 bộ × 3 seed | khoảng 1–1,5 giờ |
| Tune FB15k-237-IMG `fixed_dav2`: khoảng 8 lần × 42 phút | khoảng 5,6 giờ |
| Chính thức FB15k-237-IMG: 3 seed × 42 phút | khoảng 2,1 giờ |

Tổng khoảng 13–16 giờ GPU (khoảng 2 phiên Molab), cộng E7 (khoảng 28–32 giờ) nếu chạy cùng đợt. **Đã chốt (01/12/2026):**
làm cả phần KG (câu 4, khoảng 9–10 giờ), vì C2 hiện chỉ dựa trên vector ZipDepth, và đây là câu
phản biện đầu tiên với kết quả âm trên KG.

## 8. Ghi vào RESEARCH_PLAN

- Ngay khi duyệt thiết kế: dòng E11 trong P6.0; "Quyết định còn mở" bỏ mục ZipDepth / DAV2.
- Khi có kết quả: C2, C3, C4, mắt xích 3 theo mục 6; P2.9 ghi chú bảng DAV2 mới thay bảng probe.

## 9. Test (viết trước code)

1. `depth_stats.py --model zipdepth` trên vài ảnh giả cho đúng kết quả như trước khi sửa (so bit); `--model dav2` gọi đúng
   tiền xử lý DAV2 (kích thước 518, chuẩn hoá ImageNet) và chiều độ sâu (1 = gần nhất).
2. `box_geometry.py` với bảng grid9 khác: đúng 18 cột, phần box giống hệt bản cũ.
3. `train.py --depth-emb`: đọc đúng file, sai số dòng → lỗi; tên lần chạy có thẻ bảng; không truyền → như cũ.
4. `e3_summary` / `e6_summary`: ô và cặp mới có trong bảng; số các cặp cũ không đổi.
5. `marimo check` sạch cho các ô notebook mới.

## 10. Để người viết code tự quyết

Tên thẻ bảng, tên hàm, chia ô notebook, dựng bảng DAV2 trên laptop hay Molab (FB phải Molab).
