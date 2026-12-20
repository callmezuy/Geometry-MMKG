# E14 và E15: vì sao depth không giúp MMKG và chỉ giúp ít trên scene graph — thiết kế

Ngày: 19/12/2026. Thuộc RESEARCH_PLAN P6.0 (góp ý của một thầy thứ hai, sau khi đọc báo cáo tiến độ 04/12/2026). Trạng
thái: **đã duyệt (19/12/2026)**, cả bốn câu ở mục 13 đã chốt. Mọi luật đọc ở mục 8 đặt trước khi có số. Các câu hỏi cần người
dùng chốt ở mục 13.

## 1. Mục đích

Góp ý của thầy (nhận ngày 19/12/2026, tóm lại):

1. Kết quả ổn và nhiều số, nhưng chưa thành một nghiên cứu hoàn chỉnh: nhóm mới **biết** depth giúp hay không, chưa
   **hiểu vì sao**. Phải hiểu vì sao depth không giúp MMKG thì mới tìm được cách giải quyết.
2. Cách làm: đặt giả thuyết rồi kiểm từng giả thuyết.
3. Ví dụ giả thuyết: depth sinh ra từ RGB, nên DINO(RGB) và DINO(depth) thường mang cùng loại thông tin. Ngoài ra DINO chỉ
   được huấn luyện trên ảnh RGB, dùng cho ảnh depth là sai miền.
4. Kiểm lại cách chuẩn hoá độ sâu: depth vốn là tương đối, nhưng khi đi vào h thì thành tuyệt đối, và TransE được train trên
   giá trị tuyệt đối đó.
5. Thử cách biểu diễn khác TransE: TransE khó mô hình quan hệ phi tuyến giữa depth và quan hệ trong scene graph.

Bản thiết kế này trả lời từng ý:

| Ý | Trả lời bằng | Mục |
|---|---|---|
| 1, 2 | Bốn giả thuyết H1–H4, mỗi giả thuyết có phép thử và luật đọc đặt trước | 5, 6, 7, 8 |
| 3 | H1 (trùng thông tin với RGB), H2 (DINO sai miền) | 5 |
| 4 | Giải thích từ code và số E13 có sẵn, thêm một test; không cần chạy mới | 4 |
| 5 | H4 (phần chấm điểm depth phi tuyến theo quan hệ) | 7 |
| — | H3 (MMKG không có khung cảnh chung): giả thuyết gốc của đề tài, đến nay chưa kiểm trực tiếp | 6 |

**E14** gồm H1, H2, H3, trả lời câu "vì sao depth không giúp MMKG". **E15** gồm H4, trả lời câu "vì sao depth chỉ giúp ít
trên scene graph".

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- E14 H1, H2: probe quan hệ trên FB15k-237-IMG và MKG-Y, đo mức RGB đoán được depth (R²), dựng bảng depth không qua DINO;
  ô KGC cho H2 chỉ khi probe qua cổng (mục 8.2).
- E14 H3: bảng 9 số độ sâu tính trên từng box như một ảnh riêng (Spatial-VRD, VRD-Trans dùng chung), và một ô KGC trên hai
  bộ VRD.
- E15 H4: một biến thể mô hình có phần chấm điểm depth phi tuyến theo quan hệ, chạy trên hai bộ VRD.
- Viết lại chuỗi phân tích của bài theo hướng "vì sao", dùng kết quả H1–H4.

**Không làm**
- Không đổi mô hình chính (`depth_stats_only` trên MMSG, `fixed` trên MMKG), lưới tune, luật biên, luật hội tụ, cách chọn
  checkpoint, dữ liệu v0. Bảng mới nằm ở repo kết quả private như E11 và E13, không vào v0. Kết quả H4 dương cũng không đổi
  mô hình chính, vì mô hình chính đã chốt trước khi thấy số test; H4 chỉ báo như phân tích.
- Không cấp bảng mới cho baseline. Baseline giữ kiến trúc gốc.
- Không chạy E14, E15 trên Spatial-VG và FB15K-237-ind.
- Không dùng thêm một bộ mã hoá mạng nơ-ron học trên ảnh depth ở vòng này (xem mục 13, câu hỏi 2).

**Phải tránh**
- Đọc test ở bước probe. Đánh giá test trước khi kiểm seed 42 (như E3).
- Đặt hoặc đổi luật đọc sau khi thấy số. Chạy thêm phép thử để cứu một giả thuyết. Mọi phân tích ngoài luật ghi là khám phá.

## 3. Số đang có

**Δdepth (E3, test, 3 seed):** MMKG "bằng" trên cả 3 bộ (FB15k-237-IMG +0,0011, FB15K-237-ind +0,0003, MKG-Y −0,0028).
Spatial-VRD +0,0082, VRD-Trans +0,0120 ("có").

**Mô hình có dùng ảnh trên MMKG không (E12, luật 6.3):** trên MKG-Y `no_depth` − `text_only` = +0,0155, "có". Vậy MKG-Y
là bộ mà ảnh có ích nhưng depth vẫn không thêm gì. Đây là bộ quan trọng nhất cho H1, H2. Trên FB15k-237-IMG ảnh gần như
không được dùng (E7: bỏ RGB 0,3255 so với đầy đủ 0,3261).

**Chất lượng đặc trưng (`scripts/feature_quality.py`, đã có):**

| | FB15k-237-IMG | MKG-Y |
|---|---|---|
| Cos trung bình giữa hai thực thể, RGB / depth / text | 0,18 / 0,61 / 0,95 | 0,17 / 0,48 / 0,94 |
| Probe loại thực thể (30 lớp), RGB / depth / text (đa số 0,317) | 0,630 / 0,574 / 0,827 | không có nhãn |
| Trùng 10 láng giềng gần nhất giữa bảng depth và bảng RGB (ngẫu nhiên 0,0007) | 0,154 | 0,091 |

Vector depth tụ lại hơn vector RGB nhiều (cos trung bình 0,61 so với 0,18): dấu hiệu DINO không tách được các ảnh depth với
nhau. Vector depth vẫn đoán được loại thực thể khá tốt (0,574), và láng giềng của nó trùng một phần với láng giềng RGB. Các số
này mới là mô tả, chưa phải phép thử: chưa đo depth có mang thông tin **về quan hệ** mà RGB không có hay không.

**Scene graph, probe P2.9 (valid, MLP, 3 seed):** thêm vector depth (DINO) vào `text+rgb` không tăng (rel52 0,593 → 0,587;
`front` 0,779 → 0,789), còn 9 số độ sâu thì tăng (`front` 0,784 → 0,804, E13). Trên KGC cũng vậy (C3). Vậy ngay trên scene
graph, nơi depth có ích, đường DINO(depth) cũng không mang được phần có ích. Đây là bằng chứng gián tiếp cho H2.

**Độ sâu tuyệt đối và tương đối (E13, probe, có box):** 9 số theo mét (UniDepthV2, không min-max) − 9 số min-max theo ảnh:
rel52 +0,0003, `front` −0,0007. Hai cách cho cùng kết quả (dùng ở mục 4).

**Phần lợi theo thang chung của ảnh (E2b):** 9 số đo trên thang chung hơn bản chuẩn hoá riêng trong từng box (`boxnorm`)
+0,0068, "có" trên cả hai bộ VRD. Nhưng `boxnorm` vẫn giúp được một phần trên VRD-Trans.

## 4. Ý 4: chuẩn hoá độ sâu (trả lời bằng code và số có sẵn)

Các bước hiện tại, đã kiểm trong code ngày 19/12/2026:
1. Bản đồ depth của mỗi ảnh được min-max về [0, 1], 1 là điểm gần nhất (`scripts/depth_stats.py` cho 9 số;
   `scripts/extract_features.py:334-336` cho vector depth đưa vào DINO).
2. 9 số được chuẩn hoá bằng trung bình và độ lệch của thực thể train có ảnh (`fast_dataset.load_depth_stats`): z = (x − μ) / σ.
3. z đi qua lớp tuyến tính W_s dùng chung, khởi tạo 0, rồi cộng vào h sau bước chuẩn hoá độ dài của cổng text–thị giác
   (`geometry_guided_fusion.py:216-222`).

Hệ quả trong TransE: phần depth của h + r − t là W_s (z_h − z_t) = W_s (x_h − x_t) / σ. Giá trị "tuyệt đối" của từng vật
triệt tiêu, chỉ còn hiệu độ sâu giữa hai vật cùng ảnh, tính theo khoảng sâu của ảnh đó. Nên với mô hình chính, lo ngại "TransE
train trên giá trị tuyệt đối" không xảy ra: mô hình chỉ thấy hiệu tương đối. Lo ngại này **đúng** với một bộ chấm điểm nhìn
từng vật riêng (không qua phép trừ), ví dụ bộ phi tuyến của H4. Ở đó 9 số của từng vật là vị trí trong khoảng [0, 1] của ảnh
đó, và mục 7 cho bộ chấm điểm thấy cả hiệu lẫn giá trị của từng vật.

Còn câu hỏi tương đối hay tuyệt đối thì tốt hơn: E13 đã so 9 số theo mét (tuyệt đối, có đơn vị) với 9 số min-max (tương đối),
và hai cách cho cùng kết quả probe (mục 3). Vậy cách chuẩn hoá không phải lý do depth giúp ít.

Không chạy gì mới. Thêm một test (mục 11): biến đổi bản đồ depth thô thành a·D + b (a > 0) thì bảng 9 số không đổi; và phần
depth trong điểm TransE chỉ phụ thuộc x_h − x_t.

Viết vào bài một câu ở phần phương pháp: 9 số là độ sâu tương đối trong ảnh. Kèm một câu ở phụ lục: bản theo mét cho cùng kết
quả.

## 5. E14 H1, H2: depth có mang thông tin quan hệ mà RGB không có không

### 5.1 Ba giải thích có thể cho "Δdepth bằng 0 trên MMKG"

| | Depth có thông tin về quan hệ? | Có thêm gì khi đã có text + RGB? | Giải thích |
|---|---|---|---|
| (a) | Có | Không | **H1:** thông tin trùng với RGB / text |
| (b) | Không, khi qua DINO; có, khi không qua DINO | Có, khi không qua DINO | **H2:** DINO mã hoá sai miền |
| (c) | Không, kể cả khi không qua DINO | Không | Depth của ảnh một thực thể không liên quan tới quan hệ MMKG (gắn với H3) |
| (d) | Có | Có, ở probe | Thông tin có, nhưng mô hình KGC không dùng được (cách gộp hoặc cách chấm điểm) |

Probe dưới đây xếp mỗi bộ MMKG vào một trong bốn ô này, theo luật ở mục 8.1.

### 5.2 Probe quan hệ trên MMKG

Script mới `scripts/e14_mmkg_probe.py`, cùng cách làm với `depth_probe.py`:
- Cặp (đầu, đuôi) lấy từ bộ ba train. Nhãn là tập quan hệ của cặp (nhiều nhãn; top-1 đúng nếu trùng một quan hệ đúng). Báo
  trên cặp của bộ ba valid, không đọc test. 10 % cặp train giữ lại để dừng sớm, chọn theo **đầu** của cặp để không rò thực thể
  giữa phần train và phần giữ lại.
- Đặc trưng là [f(đầu), f(đuôi)] từ các bảng đóng băng có sẵn. Mọi chiều chuẩn hoá theo thống kê train. MLP 512 và tuyến tính,
  seed 0, 1, 2.
- Tập đặc trưng: `text`, `rgb`, `depth` (DINO), `dstat` (bảng mới ở 5.4), `text+rgb`, `text+rgb+depth`, `text+rgb+dstat`,
  `rgb+depth`, `rgb+dstat`, và một mốc `const` (đầu vào hằng, chỉ học tần suất quan hệ).
- Thực thể thiếu ảnh nhận vector "thiếu" chung như mọi bảng.
- Giới hạn cần ghi: MMKG là transductive, nên probe học thuộc được thực thể qua text và RGB. Điều này làm phần thêm của depth
  khó lộ ra hơn, nhưng mô hình KGC cũng ở cùng điều kiện đó.

Bộ: MKG-Y (chính, vì ở đó ảnh có ích) và FB15k-237-IMG. Spatial-VRD đã có probe P2.9 làm đối chiếu.

### 5.3 RGB đoán được depth bao nhiêu (H1)

Cùng script: hồi quy từ vector RGB sang vector depth (ridge, λ chọn trên phần giữ lại; và MLP 1 lớp ẩn 1024), train trên 80 %
thực thể train có ảnh, báo R² trên 20 % còn lại (R² tính chung trên mọi chiều, theo phương sai). Báo thêm:
- R² theo chiều ngược lại (depth → RGB) và R² từ RGB sang text (mốc cho hai modality không sinh ra từ nhau);
- CKA tuyến tính giữa hai bảng;
- R² của `dstat` từ RGB.

Chạy trên MKG-Y, FB15k-237-IMG và Spatial-VRD.

### 5.4 Bảng depth không qua DINO (H2)

Bảng mới `ent_img_dstat` cho MKG-Y và FB15k-237-IMG. Mỗi ảnh của thực thể chạy ZipDepth với đúng pipeline của
`extract_features.py` (cùng ảnh, cùng cỡ đầu vào, min-max theo ảnh). Từ bản đồ đó lấy:
- 9 số: độ sâu trung bình trên lưới 3 × 3 của **cả ảnh** (bố cục gần / xa của khung cảnh);
- 8 số: tỉ lệ điểm ảnh trong 8 khoảng độ sâu bằng nhau trên [0, 1] (phân bố độ sâu).

Thực thể có nhiều ảnh lấy trung bình qua các ảnh, như bảng RGB và depth hiện có. Thực thể thiếu ảnh nhận trung bình của thực
thể train có ảnh. Lưu số thô; probe và `train.py` tự chuẩn hoá. Repo kết quả: `geometry-e14/<bộ>/`.

17 số này mô tả hình học khung cảnh mà không qua bộ mã hoá RGB nào. Nếu chúng thêm được thông tin quan hệ còn DINO(depth) thì
không, lỗi nằm ở DINO (H2).

### 5.5 KGC cho H2 (chỉ khi qua cổng 8.2)

Ô `img_dstat` = `no_depth` cộng `ent_img_dstat` qua kênh `depth_stats` hiện có (cùng lớp tuyến tính khởi tạo 0, chuẩn hoá,
mặt nạ, depth dropout 0,3), không đổi mô hình. So với `no_depth` (E3). FB15k-237-IMG 3 seed, MKG-Y 1 seed (như E3). Tune như
P2.10, kiểm seed 42.

## 6. E14 H3: depth có cần khung cảnh chung không

### 6.1 Giả thuyết và cách kiểm

Giả thuyết gốc của đề tài là depth chỉ có nghĩa khi các thực thể ở chung một khung cảnh. Đến nay giả thuyết này chỉ được ủng
hộ gián tiếp, qua việc so MMKG với MMSG. Hai loại đồ thị còn khác nhau ở nhiều thứ khác (cắt box hay cả ảnh, loại quan hệ,
cấu trúc đồ thị), nên phép so đó chưa tách được nguyên nhân.

Phép thử: giữ nguyên dữ liệu Spatial-VRD, chỉ đưa phần depth về **điều kiện của MMKG**. Mỗi vật có bản đồ depth riêng, ước
lượng từ ảnh cắt theo box của nó, như thể mỗi vật là một ảnh riêng. Nếu phần lợi của depth mất đi, khung cảnh chung là điều
kiện cần, và đó là lời giải thích cho MMKG.

Ba mức, từ giữ nhiều đến giữ ít khung cảnh chung:

| Bảng | Bản đồ depth | Thang | Có sẵn |
|---|---|---|---|
| `grid9` (mô hình chính) | Một bản đồ cho cả ảnh | Chung cho cả ảnh | Có (E3) |
| `boxnorm` | Một bản đồ cho cả ảnh | Riêng trong từng box | Có (E2b) |
| **`crop_grid9`** | **Riêng cho từng box (ảnh cắt)** | **Riêng trong từng box** | **Mới** |

### 6.2 Bảng `crop_grid9`

Mỗi thực thể: cắt vùng box trên ảnh gốc (cùng luật cắt box `depth_stats.clip_boxes`), đưa ảnh cắt vào ZipDepth như một ảnh
riêng (cùng cỡ đầu vào 384 px như bảng chính), min-max trong ảnh cắt, lấy trung bình lưới 3 × 3 trên toàn ảnh cắt (32 × 32
mẫu như bảng chính). Thực thể thiếu ảnh nhận trung bình train như bảng chính. VRD-Trans dùng chung bảng. Repo kết quả:
`geometry-e14/Spatial-VRD/`.

### 6.3 Ô KGC

`crop_stats` = `depth_stats_only` với bảng `crop_grid9` thay `ent_depth_stats.pt` (cùng kênh, không đổi mô hình). Spatial-VRD
và VRD-Trans, tune như P2.10, 3 seed, kiểm seed 42. So với `no_depth` và `depth_stats_only` (E3).

Không cần cổng probe: ô VRD rẻ (8–16 phút mỗi lần), và probe trên 9 số đã cho thấy tín hiệu rel52 rất nhỏ (+0,003, E13), dễ
lẫn trong nhiễu.

## 7. E15 H4: TransE có làm phí thông tin depth không

### 7.1 Giả thuyết

Trong mô hình chính, phần depth của điểm số là W_s (z_h − z_t): một hàm **tuyến tính** của hiệu độ sâu, và W_s dùng chung cho
mọi quan hệ (mục 4). Với dạng này, mỗi quan hệ chỉ "đòi" được một mức chênh độ sâu cố định. Mô hình không biểu diễn được điều
kiện kiểu "đầu gần hơn đuôi, chênh bao nhiêu cũng được", hay "hai vật cùng độ sâu" cho một quan hệ và "khác độ sâu" cho quan
hệ khác. Giả thuyết: dạng tuyến tính này là một lý do depth không giúp quan hệ trước / sau (E6) và không khử được quan hệ mơ
hồ (E9).

Bằng chứng có sẵn hơi ngược chiều: probe MLP (phi tuyến) trên 9 số cũng chỉ thêm `front` +0,020 và rel52 +0,003 (E13). Nhưng
probe phân loại quan hệ khi đã biết cặp vật, khác với xếp hạng ứng viên trong KGC. Nên vẫn kiểm trực tiếp trên KGC; chi phí
nhỏ.

### 7.2 Biến thể `depth_stats_mlp`

Giữ nguyên `depth_stats_only`, cộng thêm vào điểm số một phần chấm điểm depth theo quan hệ:

score(h, r, t) = score_TransE(h, r, t) + w_r · φ([z_h, z_t, z_h − z_t])

- φ: MLP 27 → 64 → 64 (ReLU), dùng chung. w_r ∈ R^64 riêng cho từng quan hệ, khởi tạo 0, nên lúc bắt đầu mô hình giống hệt
  `depth_stats_only`.
- Đầu vào gồm cả giá trị của từng vật (vị trí trong khoảng sâu của ảnh) lẫn hiệu, nên φ biểu diễn được điều kiện dạng bất
  đẳng thức và điều kiện "cùng độ sâu".
- Mặt nạ: thực thể thiếu ảnh có z = 0 và bị bỏ qua như kênh `depth_stats` (phần cộng thêm bằng 0 nếu đầu hoặc đuôi thiếu ảnh).
  Depth dropout 0,3 áp như kênh hiện có.
- Vẫn không có vector ID: chạy được ở chế độ inductive.

Phần cộng thêm phụ thuộc cặp (đầu, đuôi), không tách thành bảng theo thực thể. Vì vậy phải sửa cả ba bộ xếp hạng trong
`core/models/evaluation.py` (toàn bộ thực thể, trong ảnh, đoán quan hệ) và cách nhóm bằng điểm (`tie_groups`: hai thực thể chỉ
bằng điểm khi cùng dòng bảng **và** cùng z). Xếp hạng toàn bộ thực thể chia ứng viên theo khối để vừa bộ nhớ.

### 7.3 Ô KGC

Spatial-VRD và VRD-Trans, tune như P2.10, 3 seed, kiểm seed 42. So với `depth_stats_only` (E3). Nếu qua luật 8.4, đọc lại E6
(nhóm DEPTH-ORDER, phép thử T3) và E9 trên file rank của ô mới, chỉ báo.

## 8. Cách đọc kết quả (đặt trước khi chạy)

### 8.1 Probe MMKG: xếp vào ô (a)–(d) của mục 5.1

Chỉ số: độ chính xác top-1 trên mọi cặp valid. Gain = trung bình qua seed của hiệu từng seed (cùng phần giữ lại, cùng seed).
Ba mức cho một gain:
- "thêm": gain ≥ +0,005 và cả 3 seed dương;
- "không thêm": |gain| < 0,005. Nếu nửa khoảng tin cậy 95 % (bootstrap ghép cặp trên cặp valid, 10.000 lần, gộp 3 seed) lớn
  hơn 0,01 thì hạ xuống "chưa rõ (thiếu độ chính xác)";
- "chưa rõ": các trường hợp còn lại.

Dùng ngưỡng rel52 của E13 (+0,005) vì đây cũng là bài nhiều lớp trên mọi cặp.

Với mỗi bộ (MKG-Y, FB15k-237-IMG), dùng probe MLP:
- "depth có thông tin" khi `depth` − `const` là "thêm"; tương tự cho `dstat`.
- **(a) H1:** depth có thông tin; `text+rgb+depth` − `text+rgb` "không thêm"; và R² ridge từ RGB sang depth ≥ 0,5. Viết:
  "trên bộ này vector depth mang thông tin về quan hệ, nhưng thông tin đó đã có trong RGB và text".
  Nếu hai điều đầu đúng mà R² < 0,5 thì viết: "phần thông tin quan hệ của depth đã có trong text / RGB, dù RGB không đoán được
  phần lớn vector depth". Báo `rgb+depth` − `rgb` để biết phần trùng nằm ở RGB hay ở text.
- **(b) H2:** `text+rgb+dstat` − `text+rgb` "thêm" và `text+rgb+depth` − `text+rgb` "không thêm" → chạy ô KGC 5.5 (cổng 8.2).
- **(c):** cả `depth` và `dstat` không có thông tin, hoặc cả hai "không thêm" và không thuộc (a) → "depth của ảnh một thực thể
  không mang thông tin quan hệ MMKG ngoài RGB / text". Lời giải thích chuyển sang H3 (mục 8.3).
- **(d):** `text+rgb+depth` − `text+rgb` "thêm" → probe đọc được thông tin mà KGC không dùng (Δdepth E3 "bằng"). Viết: "thông
  tin có, nhưng cách mô hình gộp hoặc chấm điểm không dùng được". Không có phép thử mới cho ô này trong vòng này (ghi vào việc
  tiếp theo).
- Hai bộ cho hai ô khác nhau → báo từng bộ. Câu chung cho MMKG lấy theo MKG-Y (bộ mà ảnh có ích, E12), FB15k-237-IMG chỉ đối
  chiếu.

Probe tuyến tính và các số R², CKA khác chỉ báo.

### 8.2 Cổng KGC cho H2

Chạy ô `img_dstat` (mục 5.5) trên một bộ khi bộ đó rơi vào ô (b). Đọc `img_dstat` − `no_depth` bằng `e3_summary.verdict`
(MKG-Y: luật 1 seed):
- "có" (dương) → "depth giúp MMKG khi không qua DINO; DINO(depth) là nút thắt". Câu C2 phải sửa; báo người dùng trước khi viết.
- "bằng" → "thông tin probe đọc được không chuyển thành lợi ích KGC"; C2 giữ nguyên câu, thêm lời giải thích.
- "chưa rõ" → báo nguyên trạng.

### 8.3 H3 (khung cảnh chung)

Luật `e3_summary.verdict` trên hai cặp, cả hai bộ VRD:
- `crop_stats` − `no_depth` "bằng" trên cả hai bộ **và** `depth_stats_only` − `crop_stats` "có" (dương) trên cả hai bộ → H3
  đúng: "đưa scene graph về điều kiện của MMKG (mỗi vật một bản đồ depth riêng) thì phần lợi của depth mất; depth chỉ có ích khi
  các vật được ước lượng trong cùng một khung cảnh". Đây là lời giải thích chính cho C2, thay cho lập luận gián tiếp hiện nay.
- `crop_stats` − `no_depth` "có" (dương) trên cả hai bộ → depth của một vật đứng riêng vẫn có ích; khung cảnh chung không phải
  điều kiện cần. Lời giải thích cho MMKG phải dựa vào H1 / H2 / loại quan hệ, không dựa vào H3.
- Còn lại → "chưa nhất quán", báo từng bộ.

Đặt cạnh `boxnorm` (E2b, chỉ báo): thứ tự `grid9` ≥ `boxnorm` ≥ `crop_grid9` cho biết phần lợi mất dần theo mức mất khung cảnh
chung.

### 8.4 H4 (TransE tuyến tính)

`depth_stats_mlp` − `depth_stats_only`, luật `e3_summary.verdict`, cả hai bộ VRD:
- "có" (dương) trên cả hai bộ → "cách TransE dùng depth (tuyến tính, chung cho mọi quan hệ) làm phí một phần thông tin depth".
  Đọc lại E6 T3 và E9 trên ô mới: nếu T3 "có" trên cả hai bộ thì thêm "và phần bị phí nằm ở quan hệ trước / sau". Mô hình chính
  không đổi.
- "bằng" trên cả hai bộ → "dạng tuyến tính không phải nút thắt; 9 số vốn chỉ mang ít thông tin quan hệ" (khớp với probe MLP).
- Còn lại → "chưa nhất quán", báo từng bộ.

Báo thêm MRR trong ảnh và MRR đoán quan hệ (E1) cho cả hai cặp, chỉ báo.

### 8.5 Viết lại chuỗi phân tích

Sau khi có đủ số, mục "Thí nghiệm và kết quả" của bài thêm một mắt xích "vì sao" sau quan sát chính, xếp theo H3 → H1 / H2 →
H4. Mỗi câu lấy từ đúng nhánh luật ở trên. Bản viết lại gửi người dùng duyệt trước khi sửa RESEARCH_PLAN P6.0.

## 9. Ước lượng GPU

| Việc | Ước lượng |
|---|---|
| E14 probe MMKG + R² (MKG-Y, FB15k-237-IMG, Spatial-VRD) | 2–4 giờ laptop |
| E14 bảng `ent_img_dstat` (ZipDepth trên 146.019 + 43.350 ảnh) | đo trên 200 ảnh trước; ước lượng 1–2 giờ Molab hoặc 5–10 giờ laptop |
| E14 bảng `crop_grid9` (ZipDepth trên 93.807 ảnh cắt) | đo trên 200 ảnh cắt trước; ước lượng 2–4 giờ laptop |
| E14 KGC `crop_stats`: 2 bộ × khoảng 10 lần × 8–16 phút | 3–5 giờ |
| E15 KGC `depth_stats_mlp`: 2 bộ × khoảng 10 lần × 10–20 phút (đánh giá chậm hơn vì phần chấm theo cặp) | 4–7 giờ |
| E14 KGC `img_dstat` (chỉ khi qua cổng 8.2): FB15k-237-IMG 3 seed + MKG-Y 1 seed | khoảng 10 giờ |
| **Tổng** | **khoảng 12–30 giờ GPU (thêm khoảng 10 giờ nếu qua cổng 8.2)** |

Tune baseline trên Molab đã xong 18 / 19 ô (17/12/2026), nên các ô KGC có thể vào bể chung của Molab ngay khi có sandbox rảnh.

Thứ tự đề xuất: probe và R² (laptop, rẻ, cho câu trả lời H1 sớm) → bảng `crop_grid9` → KGC `crop_stats` và `depth_stats_mlp`
(song song trên Molab) → bảng `ent_img_dstat` và probe H2 → KGC `img_dstat` nếu qua cổng.

## 10. Ghi vào RESEARCH_PLAN

Dòng E14, E15 ở P6.0 (thiết kế, trạng thái, kết quả khi có). Thêm vào "Góp ý người hướng dẫn" năm ý ngày 19/12/2026 (ghi là
góp ý của thầy thứ hai). Bảng tuyên bố C1–C6 cập nhật theo mục 8 khi có số. Một session khác cũng đang sửa RESEARCH_PLAN, nên
xem `git diff` ngay trước khi stage và chỉ stage phần của mình.

## 11. Test (viết trước code)

- Chuẩn hoá (mục 4): biến đổi bản đồ depth thô thành a·D + b (a > 0) thì 9 số không đổi (tới sai số float); phần depth trong
  điểm TransE của `depth_stats_only` chỉ phụ thuộc z_h − z_t (cộng cùng một hằng vào z của mọi thực thể thì điểm không đổi).
- Probe MMKG: không đọc file test; phần giữ lại không chung đầu với phần train; mọi tập đặc trưng dùng cùng cặp, cùng phần giữ
  lại, cùng seed; luật top-1 nhiều nhãn.
- R²: Y = A·X chính xác cho R² = 1 trên phần giữ lại; Y độc lập với X cho R² ≈ 0.
- `ent_img_dstat`: 8 tỉ lệ cộng lại bằng 1 cho từng ảnh; ảnh depth hằng cho lưới đều; thực thể thiếu ảnh nhận đúng trung
  bình train.
- `crop_grid9`: box trùng cả ảnh cho cùng 9 số với lưới trên cả ảnh của bản đồ chính (trong dung sai do đổi cỡ ảnh, chốt khi
  viết code); NaN đúng ở thực thể không có ảnh.
- `depth_stats_mlp`: w_r = 0 cho điểm số trùng từng bit với `depth_stats_only`; xếp hạng chia khối bằng xếp hạng không chia;
  phần cộng thêm bằng 0 khi đầu hoặc đuôi thiếu ảnh; `tie_groups` không gộp hai thực thể cùng dòng bảng nhưng khác z.

## 12. Để người viết code tự quyết

- λ của ridge (lưới log từ 10⁻² đến 10⁴, chọn trên phần giữ lại); số chiều ẩn của MLP hồi quy nếu 1024 quá nặng.
- Cỡ khối ứng viên khi xếp hạng `depth_stats_mlp`; ghi lại cỡ đã dùng.
- Cách xếp các ô vào notebook `geometry.py` (theo mẫu ô E7, E11, E13).

Đã chốt khi viết `scripts/e14_mmkg_probe.py` và `scripts/e14_summary.py` (19/12/2026, trước khi có số):
- R²: thực thể có trong bộ ba train và có ảnh, chia 70 / 10 / 20 (seed 0). λ của ridge chọn trên phần 10 % (lưới 10⁻² …
  10⁴, bước nửa bậc), rồi fit lại trên 70 + 10; báo R² trên 20 % chưa dùng vào việc gì. Mục 5.3 ghi "80 / 20": phần 80 % nay
  tách thêm 10 % để chọn λ, nên phần báo cáo không bị dùng để chọn tham số. MLP hồi quy dừng sớm trên cùng phần 10 %. CKA tính
  trên phần 20 %.
- Probe không dựng sẵn ma trận cặp: mỗi batch lấy dòng từ bảng thực thể rồi chuẩn hoá theo thống kê của các cặp train (đầu
  và đuôi riêng, đúng như các cột của ma trận ghép). Kết quả giống hệt bản dựng sẵn (test), nhưng FB15k-237-IMG vừa GPU 4 GB.
- Mọi cặp được giữ, kể cả cặp có thực thể thiếu ảnh (thực thể đó mang vector "thiếu" chung của bảng, như trong mô hình),
  khác `depth_probe.py` (bỏ cặp thiếu ảnh). Theo mục 5.2.
- Khoảng tin cậy của gain: rút lại cặp valid, mỗi cặp lấy trung bình hiệu đúng / sai qua 3 seed (cùng bộ cặp cho 3 seed).
- Nếu (a) và (b) cùng đúng (vector DINO(depth) trùng RGB, còn bảng không qua DINO thêm được) thì xếp ô (b), vì nó mở cổng
  KGC 8.2; (a) ghi kèm như một cờ. Khi chưa có bảng `dstat`, chỉ xếp được (a) hoặc (d); còn lại là "chờ H2".

Đã chốt khi viết `depth_stats_mlp` (20/12/2026, trước khi có số; `core/models/depth_pair.py`):
- φ có ReLU sau cả hai lớp (27 → 64 → ReLU → 64 → ReLU). Không có hệ số tự do theo quan hệ (b_r): nó cộng cùng một hằng
  cho mọi ứng viên của một truy vấn nên không đổi xếp hạng thực thể, chỉ đổi đoán quan hệ.
- Lớp đầu tuyến tính nên tách thành phần của đầu và phần của đuôi: W1 [z_h, z_t, z_h − z_t] + b1 = P(z_h) + Q(z_t), tính một
  lần cho mỗi thực thể; khối (truy vấn × ứng viên) chỉ cần cộng P + Q rồi qua lớp hai. Bằng định nghĩa tới sai số float (test).
- Mặt nạ `keep` dùng đúng mặt nạ của kênh `depth_stats` trong cùng lượt forward (có ảnh, depth không bị dropout), nên một
  ứng viên bị dropout depth thì mất cả W_s z lẫn phần chấm cặp.
- Lớp `pair_scorer` tạo sau mọi tham số khác, nên với cùng seed các tham số chung khởi tạo y như `depth_stats_only`.
- Cỡ khối khi xếp hạng toàn bộ thực thể: `PAIR_BLOCK_BYTES` = 512 MB activation [truy vấn, ứng viên, 64] (512 truy vấn ×
  4.096 ứng viên). Cỡ khối chỉ chia việc; test kiểm xếp hạng với khối 1 ứng viên bằng xếp hạng không chia.
- Log valid thêm `|pair|`: trung bình |phần chấm cặp| trên 4.096 bộ ba train cố định (cho biết phần cộng thêm có được dùng).
- Đo trên laptop RTX 3050 (Spatial-VRD, w_r ngẫu nhiên): một bước train batch 1.024 tốn 1,6 s, đỉnh bộ nhớ 3,9 GB (so với
  0,57 s, 1,7 GB của `depth_stats_only`); đánh giá toàn bộ valid khoảng 80 s so với 50 s. Laptop 4 GB bị tràn bộ nhớ ở batch
  1.024, nên chạy trên Molab.

## 13. Câu hỏi cần người dùng chốt

1. **Đã chốt (19/12/2026): H4 dùng phần chấm điểm phi tuyến cộng thêm (mục 7.2); thay TransE bằng RotatE để vòng sau.**
   Lý do: cộng thêm giữ mọi thứ khác và chỉ đổi đúng điều giả thuyết nói (dạng tuyến tính của phần depth). Thay hàm chấm
   điểm không kiểm được H4, vì 9 số vẫn vào h qua lớp tuyến tính nên phần depth vẫn gần tuyến tính. Nó trả lời câu khác:
   kết luận có phụ thuộc TransE không. Cách đó cũng phải tune lại cả `no_depth` và `depth_stats_only` cho mỗi hàm. Vòng sau
   (kiểm độ vững) dùng RotatE hoặc ComplEx, không dùng DistMult: DistMult đối xứng (điểm (A, r, B) = điểm (B, r, A)) nên không
   phân biệt được quan hệ trước / sau.
2. **Đã chốt (19/12/2026): H2 chưa thêm bộ mã hoá học trên ảnh depth** (như bộ mã hoá depth của ImageBind). 17 số không qua
   mạng nào đã tách được câu hỏi "lỗi do DINO hay do depth". Chỉ cân nhắc nếu ô (b) xảy ra.
3. **Đã chốt (19/12/2026): giữ ngưỡng** R² ≥ 0,5 cho H1 và ±0,005 cho probe (theo rel52 của E13).
4. **Đã chốt (19/12/2026): H3 không có cổng probe, chạy thẳng KGC.**
