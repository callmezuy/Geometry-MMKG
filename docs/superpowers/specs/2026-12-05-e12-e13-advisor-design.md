# E12 và E13: phần đóng góp của RGB và depth, và thông tin 3D ngoài độ sâu tương đối — thiết kế

Ngày: 05/12/2026. Thuộc RESEARCH_PLAN P6.0 (góp ý người hướng dẫn 05/12/2026, sau khi đọc báo cáo tiến độ). Trạng thái:
đã duyệt (05/12/2026). Người dùng chọn làm cả hai bước và duyệt bốn điểm: (1) giữ ngưỡng cổng ở mục 7; (2) FB15K-237-ind
chỉ chạy theo điều kiện đặt trước ở mục 6.3; (3) không chạy Spatial-VG ở E13; (4) trên FB15k-237-IMG chỉ chạy `rgb_only`,
không chạy `depth_alone_map`, nên không tính Shapley trên bộ này. Mọi luật đọc ở mục 6 và 7 đặt trước khi có số.

## 1. Mục đích

Ba nhận xét của người hướng dẫn (05/12/2026):

1. Kết quả trên scene graph tốt, nhưng cần biết trong kết quả của một mô hình, bao nhiêu phần đến từ RGB và bao nhiêu từ
   depth.
2. Depth có vẻ giúp nhiều khi hai vật ở cùng độ sâu (E10), thay vì nhờ quan hệ 3D giữa hai vật. Thứ tự gần / xa (9 số) có
   giúp, vector depth thì không; còn thông tin khác như intrinsics và extrinsics của camera thì sao.
3. Trên FB15k-237-IMG text giúp còn RGB và depth đều không, mà depth lại suy ra từ RGB. Reviewer dễ hỏi depth có quan trọng
   không hay chỉ làm bài toán phức tạp thêm.

**E12** trả lời ý 1 và ý 3: chia kết quả của mô hình chính trên Spatial-VRD cho ba modality bằng giá trị Shapley, đo depth
trên FB15k-237-IMG khi mô hình buộc phải dựa vào ảnh, và kiểm tra xem trên bộ MMKG mô hình có dùng ảnh hay không. **E13** trả lời ý 2: dựng vị trí 3D của từng vật từ intrinsics và hướng trọng lực ước
lượng, rồi hỏi thông tin 3D này có thêm gì ngoài box 2D và độ sâu tương đối. E13 kèm một nhánh nhỏ về độ mịn của số độ sâu
(1, 4, 9, 16, 25 số), trả lời câu hỏi của người dùng ngày 05/12/2026.

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- E12: hai ô mới trên Spatial-VRD (`rgb_only`, `depth_alone_stats`) và một ô trên FB15k-237-IMG (`rgb_only`), tune như
  P2.10 và 3 seed như E3; một ô `text_only` trên MKG-Y (1 seed); script Shapley và luật đọc (mục 6).
- E13: bảng 3D cho Spatial-VRD (mục 5.1); probe trên valid, không đọc test (mục 5.2); chỉ khi probe qua cổng mới chạy ô
  KGC trên Spatial-VRD và VRD-Trans (mục 5.3).

**Không làm**
- Không đổi mô hình chính (`depth_stats_only` trên MMSG, `fixed` trên MMKG), lưới tune, luật biên, luật hội tụ, cách chọn
  checkpoint, dữ liệu v0. Bảng mới nằm ở repo kết quả private như E11, không vào v0.
- E12 không làm trên VRD-Trans, Spatial-VG; FB15K-237-ind chỉ theo điều kiện ở mục 6.3. Không tính Shapley trên
  FB15k-237-IMG (thiếu ô depth đứng riêng; số E7 đã cho thấy text gánh gần hết). E13 không chạy trên Spatial-VG: ở đó không
  có ô box (`box`, `box_grid9`) để so, và chỉ có 1 seed.
- Không cấp thông tin 3D cho baseline.
- Không đổi số 9 của mô hình chính theo kết quả nhánh độ mịn (mục 7.4): số khác chỉ báo như phân tích độ nhạy.

**Phải tránh**
- Đọc test ở bước probe. Đánh giá test trước khi kiểm seed 42 (như E3 5.3).
- Đặt hoặc đổi luật đọc sau khi thấy số. Chạy thêm phép thử để cứu một giả thuyết; mọi phân tích ngoài luật ghi là khám phá.

## 3. Số đang có

E7 (3 seed, test, MRR theo luật nửa hạng):

| Ô | Spatial-VRD | FB15k-237-IMG |
|---|---|---|
| Mô hình chính (text + RGB + depth) | 0,2728 | 0,3261 |
| Bỏ depth (`no_depth`) | 0,2646 | 0,3250 |
| Bỏ RGB | 0,0132 | 0,3255 |
| Bỏ text | 0,2371 | 0,2664 |
| Chỉ text | 0,0061 | 0,3226 |

Lấy "bỏ từng cái" làm phần đóng góp thì ba phần cộng lại 0,30 trên Spatial-VRD, lớn hơn MRR đầy đủ 0,2728: các modality
không cộng dồn. Trên Spatial-VRD, RGB gánh việc nhận ra vật thuộc ảnh nào (text chỉ là tên lớp vật), nên mức giảm khi bỏ RGB
chủ yếu đo việc đó. Trên FB15k-237-IMG, bỏ RGB gần như không đổi MRR: mô hình hầu như không dùng ảnh.

E10: phần lợi của 9 số lớn hơn ở cặp có hiệu độ sâu nhỏ ("có" trên VRD và VG, "chưa rõ" trên VRD-Trans); quan hệ có hiệu
nhỏ nhất là `carrying`, `covering`, `in`, `wearing`, `has`. Cả ZipDepth và DAV2 đều cho độ sâu tương đối, min-max theo từng
ảnh, không có đơn vị và không có hướng trọng lực.

Probe P2.9 A3 (valid, MLP, 3 seed; `front` = "in front of" so với "behind", 1.026 cặp valid):

| Đặc trưng | `front` | `vertical` |
|---|---|---|
| text + RGB | 0,779 (sd 0,008) | 0,899 |
| text + RGB + 9 số ZipDepth | 0,799 | 0,910 |
| text + RGB + 9 số DAV2 | 0,821 | 0,903 |
| text + RGB + 5 số DAV2 (`stats5`) | 0,810 | |
| text + RGB + 1 số DAV2 (`robust`) | 0,793 | |

## 4. E12: phần đóng góp của từng modality

### 4.1 Các ô

Ba người chơi trên Spatial-VRD: text (T), RGB (R), depth (D). D là đầu vào depth của mô hình chính, tức 9 số độ sâu. Cần
giá trị v(S) của cả 8 tập con S.

| Tập con | Spatial-VRD |
|---|---|
| T R D | `depth_stats_only` (E3) |
| T R | `no_depth` (E3) |
| T D | `depth_stats_no_rgb` (E7) |
| R D | `depth_stats_no_text` (E7) |
| T | `text_only` (E7) |
| **R** | **`rgb_only`** (mới) |
| **D** | **`depth_alone_stats`** (mới) |
| ∅ | tính thẳng, không train (mục 4.3) |

Biến thể mới, cùng cơ chế E7 (thay bảng bằng 0 ở đầu forward, giữ nguyên kiến trúc và số tham số của biến thể gốc):
- `rgb_only` = `no_depth` với `drop_modalities=("text",)`.
- `depth_alone_stats` = `depth_stats_only` với `drop_modalities=("rgb", "text")`. Phần thị giác không còn đặc trưng nào, nên
  như `text_only` nó không nhận mặt nạ ảnh; số hạng 9 số giữ mặt nạ của nó.

Các ô khác:
- FB15k-237-IMG: `rgb_only` (mới, 3 seed), cho cặp `fixed_no_text` − `rgb_only` ở mục 6.2. Không tính Shapley trên bộ này.
- MKG-Y: `text_only` (1 seed), cho mục 6.3. MKG-Y đã có `no_depth` và `fixed` từ E3.
- FB15K-237-ind: `text_only` (1 seed), chỉ khi điều kiện ở mục 6.3 xảy ra.

### 4.2 Tune và chạy chính thức

Như E7: lưới P2.10, điểm biên, luật hội tụ; 3 seed (42, 43, 44) trên test; seed 42 phải lặp lại đúng lần tune (`--expect-valid`)
mới được chấm test. MKG-Y và FB15K-237-ind: 1 seed. Kết quả ở `geometry-e3/<dataset>/<ô>/` như các ô E7.

### 4.3 Giá trị Shapley

Với ba người chơi, phần của người chơi i:

φ_i = 1/3 [v(i) − v(∅)] + 1/6 Σ_{j ≠ i} [v({i, j}) − v({j})] + 1/3 [v(T R D) − v(T R D \ {i})]

Ba phần cộng lại đúng bằng v(T R D) − v(∅). Báo φ_i và tỉ lệ φ_i / [v(T R D) − v(∅)].

- **Theo từng truy vấn.** MRR là trung bình của 1 / hạng, nên φ_i cũng là trung bình của φ_i tính trên từng truy vấn (cùng tổ
  hợp tuyến tính của RR ở 8 ô). Khoảng tin cậy 95 % = bootstrap ghép cặp theo truy vấn trong từng seed (10.000 lần, như
  `compute_metrics.paired_bootstrap`). Seed ghép theo số thứ tự (seed 42 của mọi ô với nhau); báo trung bình ± sd qua 3 seed.
- **v(∅)** không train: mô hình không có đặc trưng nào cho mọi thực thể cùng một biểu diễn, nên mọi ứng viên bằng điểm. Theo
  luật nửa hạng, hạng của truy vấn = 1 + (n − 1) / 2, với n là số ứng viên còn lại sau khi lọc (kể cả đáp án). Tính thẳng từ
  file bộ ba.
- **Ba thước đo:** MRR chính; trên Spatial-VRD thêm MRR trong ảnh và MRR đoán quan hệ (E1, `train.py` đã ghi `in_image`,
  `relation` cho mọi ô scene graph). v(∅) của hai thước đo phụ tính cùng cách (ứng viên cùng ảnh; mọi quan hệ bằng điểm).
  Hai thước đo phụ quan trọng hơn cho ý 1: ở đó phần "tìm đúng ảnh" đã bị loại, nên so RGB với depth về hiểu quan hệ mới công
  bằng.
- Báo thêm tương tác bậc hai (Shapley interaction của cặp T, R) để giải thích vì sao các mức "bỏ từng cái" cộng lại vượt MRR
  đầy đủ. Chỉ báo, không phán quyết.

### 4.4 Script

`scripts/e12_summary.py`: trên Spatial-VRD đọc rank file và metrics của 7 ô train, tính v(∅), φ theo truy vấn, bootstrap,
tỉ lệ; trên FB15k-237-IMG, MKG-Y (và FB15K-237-ind nếu chạy) tính các cặp và phán quyết theo mục 6.2, 6.3. Kiểm: ba φ
cộng lại bằng v(T R D) − v(∅) tới 1e-9; một trò chơi cộng dồn (v(S) = tổng giá trị riêng) cho φ đúng bằng giá trị riêng.

## 5. E13: thông tin 3D và độ mịn của số độ sâu

### 5.1 Bảng 3D (Spatial-VRD, 4.999 ảnh; VRD-Trans dùng chung thực thể)

Mỗi ảnh chạy hai mô hình ước lượng:
- **UniDepthV2** (`lpiccinelli/unidepth-v2-vitl14`, kiểm lại bản và license trước khi chạy): depth theo mét, ma trận
  intrinsics K và đám điểm 3D trong hệ camera (X sang phải, Y xuống dưới, Z ra trước).
- **GeoCalib** (mô hình `pinhole`): hướng trọng lực (roll, pitch) kèm độ bất định. Từ một ảnh không ước lượng được vị trí
  camera, nên "extrinsics" ở đây chỉ là phép quay đưa hệ camera về hệ có trục đứng theo trọng lực. GeoCalib cũng ước lượng
  tiêu cự; chỉ dùng để báo độ khớp với tiêu cự của UniDepthV2, không dùng tính toán.

Với mỗi thực thể, lấy 32 × 32 mẫu trong box (`roi_align`, cùng box và cùng cách cắt box như `depth_stats.py`), rồi tính:
- **`m_grid9`**: 9 số độ sâu theo mét (lưới 3 × 3), không min-max. Tách hiệu ứng "có đơn vị" khỏi hiệu ứng "chiếu lên 3D".
- **`geo3d_cam`** (6 số): trung vị của X, Y, Z trên các mẫu và độ trải P90 − P10 trên từng trục, trong hệ camera. Đây là
  phần thêm của intrinsics.
- **`geo3d_grav`** (6 số): như trên sau khi quay về hệ trọng lực (ngang, cao theo phương thẳng đứng, khoảng cách ngang).
  Đây là phần thêm của extrinsics.

Mọi bảng chuẩn hoá theo trung bình / độ lệch của thực thể train có ảnh; thực thể thiếu ảnh nhận trung bình như các bảng khác.
Box là khung chữ nhật, không phải mặt nạ vật (VRD không có mặt nạ), nên mẫu trong box lẫn nền; dùng trung vị để giảm ảnh
hưởng, và ghi đây là giới hạn.

Vì mô hình chấm điểm theo h + r − t, bảng theo thực thể trở thành hiệu giữa đầu và đuôi: `geo3d_grav` cho mô hình đúng
vector lệch 3D (ngang, cao, xa) giữa hai vật theo mét.

**Bảng độ mịn:** lưới n × n với n = 1, 2, 3, 4, 5 (1, 4, 9, 16, 25 số) trên bản đồ ZipDepth và DAV2, cùng 32 × 32 mẫu
(`depth_stats.py` thêm `--cells`, xem mục 11). n = 3 phải trùng từng bit với bảng `grid9` hiện có.

Bảng lên repo kết quả: `geometry-e13/Spatial-VRD/`.

### 5.2 Probe (laptop, chỉ valid)

`scripts/depth_probe.py` hiện có (MLP 512, 3 seed, train trên ảnh train, 10 % ảnh train giữ lại để dừng sớm, báo trên
valid, không đọc test), nạp bảng mới bằng `--extra`. Bốn bài: `front`, `vertical`, `horizontal`, `rel52`.

| Nhánh | Tập đặc trưng so sánh |
|---|---|
| 3D, khi đã có box | `text+rgb+box` → `+grid9` (ZipDepth) → `+m_grid9` → `+geo3d_cam` → `+geo3d_grav` |
| 3D, không có box | `text+rgb` → `+grid9` → `+geo3d_cam` → `+geo3d_grav` |
| Độ mịn | `text+rgb+grid{1,4,9,16,25}`, ZipDepth và DAV2 |

### 5.3 KGC (chỉ khi probe qua cổng, mục 7)

Ô mới trên Spatial-VRD và VRD-Trans, đưa vào bằng kênh `depth_stats` hiện có (cùng lớp tuyến tính khởi tạo 0, chuẩn hoá,
mặt nạ, depth dropout 0,3), không đổi mô hình:
- `box_geo3d` = box 2D ghép `geo3d_grav` (15 số), so với `box_grid9` (E3).
- `geo3d` = `geo3d_grav` đứng riêng (6 số), so với `depth_stats_only`.
- Nếu cổng độ mịn qua: `depth_stats_only` với lưới n* tốt nhất ở probe, so với `depth_stats_only` (9 số).

Tune như P2.10, 3 seed như E3, kiểm seed 42. Sau đó chạy lại phân tích E6 (nhóm DEPTH-ORDER, T3) và E10 (độ dốc theo hiệu
độ sâu) trên ô mới, chỉ đọc lại file rank.

## 6. E12: cách đọc kết quả (đặt trước khi chạy)

### 6.1 Phần trăm (ý 1)

Báo φ_T, φ_R, φ_D và tỉ lệ của chúng, kèm khoảng tin cậy, cho cả ba thước đo. Đây là số mô tả, không cần phán quyết.
Câu viết trong bài chỉ dựa trên khoảng tin cậy của tỉ lệ φ_D / φ_R (bootstrap theo truy vấn, gộp ba seed):
- Cận trên < 1 → "depth đóng góp ít hơn RGB" trên thước đo đó.
- Chứa 1 → "depth và RGB cùng cỡ".
- Cận dưới > 1 → "depth đóng góp nhiều hơn RGB".
Câu chính cho ý 1 lấy từ MRR trong ảnh và MRR đoán quan hệ trên Spatial-VRD; MRR chính chỉ dùng để nói phần lớn MRR chính
là việc tìm đúng ảnh.

### 6.2 Depth khi mô hình phải dựa vào ảnh (ý 3, FB15k-237-IMG)

Cặp `fixed_no_text` − `rgb_only` (thêm vector depth khi không có text), luật `e3_summary.verdict`:
- "có" (dương) → viết "trên FB15k-237-IMG depth chỉ thêm được khi thiếu text, tức khi mô hình buộc phải dựa vào ảnh".
- "bằng" hoặc "có (âm)" → depth không thêm gì kể cả khi mô hình buộc phải dựa vào ảnh; củng cố C2.
- "chưa rõ" → báo nguyên trạng.

### 6.3 Mô hình có dùng ảnh trên MMKG không (ý 3)

Cặp `no_depth` − `text_only` (phần của RGB khi không có depth), luật `e3_summary.verdict` (MKG-Y: luật 1 seed), trên
FB15k-237-IMG (số có sẵn) và MKG-Y (ô mới):
- Có ít nhất một bộ "có" (dương) và Δdepth của E3 trên bộ đó là "bằng" → C2 giữ nguyên câu: "depth không thêm gì cho MMKG,
  kể cả trên bộ mà ảnh có ích".
- Không bộ nào "có" (dương) → chạy `text_only` trên FB15K-237-ind (1 seed; điều kiện đặt trước 05/12/2026: ở chế độ
  inductive mô hình không học thuộc được thực thể, nên có thể phải dựa vào ảnh nhiều hơn), rồi áp lại luật này với cả ba bộ.
  Cặp trên FB15K-237-ind: `no_depth` − `text_only`, so với Δdepth E3 của bộ đó.
- Sau bước đó vẫn không bộ nào "có" (dương) → C2 phải viết hẹp lại: "trên các bộ MMKG đã thử, mô hình hầu như không dùng ảnh,
  và depth cũng không thêm gì; bài không kiểm được trường hợp ảnh có ích cho MMKG". Ghi vào giới hạn.

## 7. E13: cách đọc kết quả (đặt trước khi chạy)

### 7.1 Cổng 3D (probe)

Gain = (`text+rgb+box+geo3d_grav`) − (`text+rgb+box+grid9`), trên valid. Qua cổng nếu một trong hai:
- `front`: gain trung bình ≥ +0,02 và cả 3 seed dương (1.026 cặp valid, sai số chuẩn của độ chính xác khoảng 0,013);
- `rel52`: gain trung bình ≥ +0,005 và cả 3 seed dương.
Không qua → dừng E13 ở probe; viết "thông tin 3D ước lượng (intrinsics và hướng trọng lực) không thêm gì ngoài box 2D và độ
sâu tương đối, ở mức probe". Các bước trung gian (`m_grid9`, `geo3d_cam`) chỉ báo, cho biết phần nào (đơn vị mét, intrinsics,
trọng lực) đóng góp.

### 7.2 KGC với 3D (nếu qua cổng)

- `box_geo3d` − `box_grid9` "có" (dương) trên cả hai bộ VRD → thông tin 3D có giá trị riêng ngoài box 2D và độ sâu tương đối;
  viết lại mắt xích 3 của P6.0 theo hướng dương. Thêm điều kiện cho câu "nhờ quan hệ 3D": T3 với `box_geo3d` (nhóm
  DEPTH-ORDER) "có" trên cả hai bộ; nếu không thì viết "3D giúp, nhưng không ở quan hệ trước / sau".
- "bằng" trên cả hai bộ → "kể cả khi có intrinsics và hướng trọng lực, depth không thêm gì ngoài độ sâu tương đối"; mắt xích
  3 giữ hướng âm, chắc hơn.
- Còn lại → "chưa nhất quán", báo từng bộ.
- `geo3d` − `depth_stats_only`: chỉ báo.
- E10 trên ô mới (độ dốc theo hiệu độ sâu): chỉ báo; nếu độ dốc của `geo3d` không còn âm thì ghi là quan sát khám phá.

### 7.3 Cổng độ mịn (probe)

Gain = max(`grid16`, `grid25`) − `grid9`, cùng mô hình depth, tập `text+rgb+…`. Qua cổng nếu `front` ≥ +0,02 hoặc `rel52`
≥ +0,005, cả 3 seed dương, với ZipDepth (bản đồ của mô hình chính). Không qua → "9 số là đủ" (báo đường cong 1 / 4 / 9 / 16 /
25 trong phụ lục).

### 7.4 KGC độ mịn (nếu qua cổng)

`depth_stats_only` lưới n* − `depth_stats_only` lưới 9: "có" (dương) trên cả hai bộ → báo "lưới mịn hơn thêm được X" như
phân tích độ nhạy; mô hình chính vẫn giữ 9 số (đã chốt trước khi thấy số test). Còn lại → "9 số là đủ".

## 8. Ước lượng GPU

| Việc | Ước lượng |
|---|---|
| E12 Spatial-VRD: 2 ô × khoảng 10 lần (tune + 2 seed) × 8–16 phút | 3–5 giờ |
| E12 FB15k-237-IMG: `rgb_only`, khoảng 10 lần × khoảng 42 phút | khoảng 7 giờ |
| E12 MKG-Y `text_only`: khoảng 8 lần tune, 1 seed | 2–3 giờ |
| E12 FB15K-237-ind `text_only` (chỉ khi điều kiện mục 6.3 xảy ra), 1 seed | khoảng 5 giờ |
| E13 bảng 3D Spatial-VRD (UniDepthV2 + GeoCalib, 4.999 ảnh) | dưới 1 giờ trên Molab |
| E13 bảng độ mịn (ZipDepth, DAV2) | khoảng 10 phút trên laptop |
| E13 probe | 1–2 giờ trên laptop |
| E13 KGC (nếu qua cổng): 2–3 ô × 2 bộ × khoảng 10 lần × 8–16 phút | 6–16 giờ |
| **Tổng** | **khoảng 13–33 giờ GPU (thêm khoảng 5 giờ nếu chạy FB15K-237-ind)** |

Molab đang chạy tune baseline trên cả 4 sandbox, nên E12 / E13 hoặc chen vào bể chung, hoặc chờ một sandbox rảnh. Bảng 3D
có thể chạy trên laptop nếu UniDepthV2 vừa 4 GB (kiểm trước bằng vài ảnh); nếu không thì Molab.

## 9. Ghi vào RESEARCH_PLAN

Dòng E12, E13 ở P6.0 (thiết kế, trạng thái, kết quả khi có); thêm vào "Góp ý người hướng dẫn" ba ý ngày 05/12/2026; bảng
tuyên bố C1–C6 cập nhật theo mục 6 và 7 khi có số.

## 10. Test (viết trước code)

- Hai biến thể mới (`rgb_only`, `depth_alone_stats`): số tham số bằng biến thể gốc; bảng bị bỏ thành 0 cho mọi thực thể; `depth_alone_stats` không dùng mặt nạ
  ảnh cho phần thị giác nhưng giữ mặt nạ cho 9 số.
- `e12_summary`: tổng ba φ bằng v(T R D) − v(∅); trò chơi cộng dồn cho đúng giá trị riêng; trò chơi đối xứng cho φ bằng
  nhau; v(∅) khớp với hạng của một mô hình cho mọi thực thể cùng điểm, theo luật nửa hạng.
- Bảng độ mịn: n = 3 trùng từng bit `grid9` hiện có.
- Bảng 3D: một ảnh tổng hợp có intrinsics và trọng lực biết trước (mặt phẳng đất nghiêng) cho đúng toạ độ sau khi quay; phép
  quay trọng lực với roll = pitch = 0 là phép đồng nhất.

## 11. Để người viết code tự quyết

Đã chốt khi viết `scripts/e12_summary.py` (05/12/2026, trước khi có số):
- Luật nửa hạng cho mọi ô ở cả ba thước đo. Ô E3 (`depth_stats_only`, `no_depth` trên Spatial-VRD; `fixed`,
  `no_depth` trên MKG-Y) chấm theo luật chặt, nên cần chạy lại `scripts/e7_tie_recheck.py` trên checkpoint của chúng;
  trên scene graph script này nay ghi thêm `ranks_<stem>_test_tiehalf_aux.csv` (hạng trong ảnh và hạng quan hệ). Thiếu
  file thì script tổng hợp từ chối. Hạng quan hệ của ô đã train không có luật hoà (embedding quan hệ liên tục, không
  hai quan hệ nào bằng điểm); v(∅) cho mọi quan hệ bằng điểm, theo mục 4.3.
- Khoảng tin cậy của tỉ lệ φ_D / φ_R: mỗi lần bootstrap rút một bộ chỉ số truy vấn dùng chung cho ba seed (ba seed chấm
  cùng các bộ ba test), lấy trung bình φ qua seed rồi chia. Nếu φ_R > 0 ở dưới 97,5 % số lần rút thì tỉ lệ không có
  nghĩa: không viết câu so sánh, chỉ báo φ.

Đã chốt khi viết bảng độ mịn (06/12/2026, trước khi có số probe):
- `--cells` thêm vào `scripts/depth_stats.py` (script sinh `ent_depth_stats.pt` của mô hình chính và
  `ent_depth_stats_dav2.pt` của E11), không vào `vrd_depth_stats.py`: bảng `grid9` của script probe cũ khác bảng của
  mô hình tới 0,01 (cắt box và nới box nhỏ khác nhau), nên chỉ `depth_stats.py` cho được n = 3 trùng từng bit với bảng
  mô hình đang dùng. Một lần chạy mô hình độ sâu cho mọi n; file `depth_stats_grids[_dav2].pt` (khoá `grid1` … `grid25`,
  NaN cho thực thể không có box) đọc được bằng `depth_probe.py --extra` và `train.py --depth-stats PATH:gridK`.
- Kiểm `grid9` (người dùng duyệt 06/12/2026): ZipDepth trùng từng bit với `ent_depth_stats.pt` (đạt, 93.807 thực thể).
  DAV2 dựng lại trên cùng laptop lệch bảng E11 ở 93.547 / 93.807 thực thể vì nhiễu số của lượt fp16 (trung bình
  5,5·10⁻⁵, P99 4·10⁻⁴, lớn nhất 1,1·10⁻³; ZipDepth cùng code thì trùng từng bit, nên box và cách lấy mẫu không đổi), nên
  ngưỡng của DAV2 là 2·10⁻³ (`GRID9_TOL`). Cổng 7.3 và KGC 7.4 chỉ dùng ZipDepth; đường cong DAV2 lấy cả năm lưới từ cùng
  một lượt chạy. Vượt ngưỡng thì script không ghi file.
- Cổng 7.3 đọc bằng `scripts/e13_summary.py granularity` (chốt 06/12/2026, trước khi chạy probe): một lần
  `depth_probe.py` với `text+rgb` và `text+rgb+z{1,4,9,16,25}`, `text+rgb+d{1,4,9,16,25}` (z = ZipDepth, d = DAV2), nên mọi
  tập dùng cùng cặp, cùng phần giữ lại và cùng seed 0, 1, 2. Gain của K số là trung bình qua seed của hiệu từng seed
  (K − 9); K là số có gain trung bình lớn hơn trong 16, 25 (bằng nhau thì lấy 16); "cả 3 seed dương" xét trên K đó.
  So ngưỡng với dung sai 10⁻⁹ cho sai số làm tròn. Nếu cả `front` và `rel52` qua với hai K khác nhau thì n* là K của
  `rel52` (bài gần KGC nhất). Chỉ số rel52 là độ chính xác top-1 trên mọi cặp valid.

Đã chốt khi viết bảng 3D (`scripts/geo3d_stats.py`, 06/12/2026, trước khi có bảng và số probe 3D):
- UniDepthV2 bản ViT-L (`lpiccinelli/unidepth-v2-vitl14`, repo commit 8d8cfe4; license CC BY-NC 4.0, dùng cho nghiên
  cứu) vừa GPU 4 GB của laptop: đỉnh 3,35 GB ở fp32, khoảng 3,5 giây mỗi ảnh kể cả GeoCalib, nên chạy trên laptop
  (khoảng 5 giờ). Dải điểm ảnh mặc định của mô hình (0,2–0,6 MP). Giữ fp32: thử autocast fp16 trên 6 ảnh cho đúng cùng
  kết quả và cùng tốc độ.
- Lỗi của UniDepth: `get_paddings` tính lại chiều rộng ảnh có tỉ lệ hợp lệ bằng `int(H · W / H)`, có thể mất một
  pixel, đệm −1 cột và trả bản đồ rộng 1 pixel (ảnh 1024 × 685). Lỗi này dính 273 / 5.000 ảnh VRD. Script thay hàm này
  bằng `fixed_paddings`: không đệm khi tỉ lệ nằm trong khoảng cho phép, ngoài khoảng giữ nguyên công thức gốc. Hai
  hàm chỉ khác nhau đúng ở các cỡ ảnh bị lỗi (đã so trên lưới cỡ ảnh 50–1300 px).
- GeoCalib (repo commit 1dedb29, trọng số `pinhole`; code Apache 2.0, trọng số CC BY 4.0): `gravity.vec3d` là hướng
  **lên** trong hệ camera ([0, −1, 0] khi camera thẳng). Đã kiểm trên ảnh VRD: ảnh chụp thẳng cho up_y ≈ −1, ảnh chụp
  chúc xuống cho up_z âm. GeoCalib không tất định trên GPU (hướng lên lệch khoảng 2·10⁻³ giữa hai lần chạy), nên bảng
  không tái tạo được từng bit; ghi sha256 của bản đã dùng.
- Hệ trọng lực: phép quay nhỏ nhất (Rodrigues) đưa hướng lên về [0, −1, 0]; góc yaw giữ theo camera (một ảnh không cho
  biết yaw). `geo3d_grav` = (ngang, độ cao so với camera tính dương lên trên, khoảng cách ngang). Camera thẳng thì phép
  quay là đồng nhất (test).
- Box: cùng luật cắt của bảng độ sâu (`depth_stats.clip_boxes`, tách ra từ `DepthSceneSet`, không đổi phép tính), giữ
  toạ độ ảnh gốc; `roi_align` 32 × 32 trên bản đồ điểm ở độ phân giải gốc (aligned, sampling_ratio 2). Trung vị và
  P90 − P10 dùng phân vị tuyến tính.
- Bảng lưu số thô (không chuẩn hoá), NaN đúng ở thực thể không có ảnh (kiểm với `ent_img_mask.pt`, sai thì không ghi);
  probe và `train.py` tự chuẩn hoá như với các bảng khác. Kèm `geo3d_images.csv` (mỗi ảnh: K, tiêu cự GeoCalib, roll,
  pitch, độ bất định) để báo độ khớp tiêu cự GeoCalib / UniDepthV2 và tỉ lệ ảnh chụp thẳng (up_y < −0,9).
- Probe cổng 7.1 (`scripts/e13_summary.py geo3d`): một lần `depth_probe.py` với 9 tập, mỗi tập thêm **đúng một** bảng
  vào gốc (không cộng dồn): `text+rgb+box` và `text+rgb+box+{z9, m9, gc, gg}`, `text+rgb` và `text+rgb+{z9, gc, gg}`
  (z9 = 9 số ZipDepth `depth_stats_grids.pt:grid9`, trùng từng bit bảng của mô hình chính; m9 = `m_grid9`; gc =
  `geo3d_cam`; gg = `geo3d_grav`). Gain = trung bình qua seed của hiệu từng seed (`+gg` − `+z9`, có box); ngưỡng, điều
  kiện cả 3 seed dương và dung sai 10⁻⁹ như cổng 7.3. Các bước m9 − z9 (đơn vị mét), gc − m9 (intrinsics), gg − gc
  (trọng lực) và nhánh không box chỉ báo.
- Nếu qua cổng: `box_geo3d` = 9 cột `box` của `box_geometry.pt` ghép 6 số `geo3d_grav` (15 số), dựng theo cách của
  `box_grid9`; `geo3d` = `geo3d_grav` (6 số). VRD-Trans dùng chung bảng (cùng thực thể và mặt nạ ảnh).

- Kích thước UniDepthV2 (ViT-S / B / L) nếu bản L không vừa máy; ghi lại bản đã dùng. (Đã chốt: ViT-L, ở trên.)
- Cách xếp ô E12 / E13 vào notebook `geometry.py` (theo mẫu ô E7, E11).

## 12. Câu hỏi đã chốt (05/12/2026)

- FB15K-237-ind: chỉ chạy `text_only` khi điều kiện ở mục 6.3 xảy ra (MKG-Y và FB15k-237-IMG đều không "có").
- Spatial-VG: không chạy ở E13, kể cả khi qua cổng.
- FB15k-237-IMG: chỉ `rgb_only`; không `depth_alone_map`, không Shapley.
- Ngưỡng cổng ở mục 7 giữ nguyên.
