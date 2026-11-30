# E10: phép thử cơ chế "hai vật ở cùng chỗ" — thiết kế

Ngày: 29/11/2026. Thuộc RESEARCH_PLAN P6.0 (chuỗi phân tích, mắt xích 3; dòng E6 "quan sát khám phá"; dòng E10).
Trạng thái: đã duyệt (30/11/2026). Hướng làm được người dùng duyệt ngày 29/11/2026, các chi tiết ngày 30/11/2026.

## 1. Mục đích

E6 bác bỏ câu "depth giúp thứ tự trước / sau". Sau khi xem số theo quan hệ, có một quan sát mới: phần lợi của
`depth_stats` lớn ở các quan hệ tiếp xúc (`has`, `wearing`, `on`, `holding`) và nhỏ ở `near`, `behind`, `in front of`.
Giả thuyết: hai vật chạm nhau có gần cùng độ sâu, nên depth là tín hiệu "hai vật ở cùng chỗ" chứ không phải tín hiệu gần /
xa.

Giả thuyết này được đặt ra **sau khi** xem số test theo quan hệ. E10 kiểm nó bằng những đại lượng chưa ai xem: độ chênh độ
sâu giữa hai vật đo trực tiếp trên dữ liệu, và quan hệ giữa độ chênh đó với phần lợi **trong cùng một quan hệ**, ở mức từng
bộ ba. Kết quả của E10 quyết định cách viết mắt xích 3.

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- Script `scripts/e10_summary.py` (đọc dữ liệu v0, file rank E3, kết quả E6), đầu ra `experiment_results/e10_summary.{md,json}`.
- Ba phép đo (mục 5), luật đọc đặt trước (mục 6), ghi vào RESEARCH_PLAN khi người dùng duyệt kết quả.

**Không làm**
- Không train, không đánh giá lại checkpoint, không sửa dữ liệu v0 hay `relation_category.tsv`.
- Không định nghĩa nhóm "quan hệ tiếp xúc" bằng danh sách tay: danh sách đó sẽ chọn theo số đã xem ở E6. Mọi phép thử dùng
  đại lượng liên tục (độ chênh độ sâu), không chọn quan hệ.
- MMKG: không áp dụng (hai thực thể KG không chung ảnh, độ chênh không có nghĩa).
- Kiểm tra nhãn `behind` / `in front of` bằng mắt: không thuộc E10 (cần người gán; đề xuất riêng ở mục 9).

**Phải tránh**
- Đổi định nghĩa độ chênh, cách chia, ngưỡng hay luật đọc sau khi đã thấy số E10.
- Viết giả thuyết như kết quả đặt trước của E6. Bài phải ghi rõ giả thuyết đến từ đâu.

## 3. Ràng buộc

Code, comment, commit tiếng Anh. Commit / push chỉ khi người dùng đồng ý. TDD; chạy mọi file test trước khi báo xong.
Không upload gì lên HF.

## 4. Cách tiếp cận

- **A (chọn): phép thử chính ở mức bộ ba, trong cùng quan hệ.** Mỗi quan hệ có hàng nghìn bộ ba với độ chênh độ sâu khác
  nhau; nếu giả thuyết đúng, trong cùng một quan hệ, bộ ba có độ chênh nhỏ phải được depth giúp nhiều hơn. Phép thử này
  không dùng con số theo quan hệ đã xem ở E6, và có đủ cỡ mẫu (hàng chục nghìn bộ ba).
- B (chỉ làm phụ): tương quan giữa độ chênh trung bình theo quan hệ và Δ theo quan hệ. Chỉ có 15 / 15 / 48 quan hệ có từ
  100 bộ ba test, và Δ theo quan hệ đã được xem, nên chỉ báo.
- C (bỏ): nhóm "tiếp xúc" chọn tay. Lý do ở mục 2.

## 5. Thiết kế

### 5.1 Độ chênh độ sâu

- s = 9 số độ sâu của box (`ent_depth_stats.pt`: trung bình lưới 3 × 3 trên bản đồ ZipDepth chuẩn hoá min-max theo từng
  ảnh, 1 = gần nhất), giá trị thô, không chuẩn hoá theo train.
- **Độ chênh chính:** gap(h, t) = trung bình của |s_h,k − s_t,k| trên 9 ô. Phụ (chỉ báo): |trung bình 9 ô của h −
  trung bình 9 ô của t|.
- Bỏ bộ ba có một đầu không có ảnh (`ent_img_mask.pt` = 0: các dòng này là vector điền, không phải độ sâu thật; Spatial-VRD
  2 thực thể, VG 6). Báo số bộ ba bị bỏ.

### 5.2 Phép đo M1: độ chênh của cặp thật (chỉ dữ liệu)

Trên bộ ba **train** của mỗi bộ (split chưa được xem trong mọi phân tích theo quan hệ):
- Phân bố gap của cặp thật, so với hai đối chứng: cặp ngẫu nhiên **cùng ảnh** (mỗi bộ ba thật ghép đầu h với một box khác
  cùng ảnh, chọn ngẫu nhiên với seed cố định) và cặp ngẫu nhiên **khác ảnh**.
- Theo từng quan hệ (≥ 100 bộ ba train): trung vị gap của cặp thật.
- Chỉ mô tả, không phán quyết. Mục đích: cho thấy cặp thật có gần cùng độ sâu hơn cặp ngẫu nhiên không, và quan hệ nào
  có độ chênh nhỏ.

### 5.3 Phép đo M2 (phép thử chính): phần lợi theo độ chênh, trong cùng quan hệ

- Cặp: `depth_stats_only` − `no_depth` (chính, ba bộ) và `box_grid9` − `box` (phụ, hai bộ VRD: depth thêm vào box).
- Trên bộ ba **test**, mỗi seed: d = RR_A − RR_B mỗi bộ ba (RR như E3); q = hạng phần trăm của gap **trong quan hệ của bộ
  ba** (0 = độ chênh nhỏ nhất của quan hệ đó, 1 = lớn nhất; bằng nhau lấy hạng trung bình). Chỉ dùng quan hệ có ≥ 100 bộ
  ba test; số bộ ba còn lại được báo.
- **Độ dốc β** = hệ số của q trong hồi quy d ~ q + hiệu ứng cố định theo quan hệ (tương đương: hiệp phương sai của d và q
  sau khi trừ trung bình trong từng quan hệ, chia phương sai của q đã trừ trung bình). β < 0 nghĩa là trong cùng quan hệ,
  cặp có độ chênh nhỏ được lợi nhiều hơn.
- Khoảng tin cậy 95 %: bootstrap phân tầng theo quan hệ (lấy mẫu lại có hoàn lại trong từng quan hệ), 10.000 lần, seed cố
  định như E3, chia khúc như `e3_summary.bootstrap`.
- Báo kèm (chỉ báo): Δ trung bình ở tam phân vị gap thấp / giữa / cao (theo q); và độ dốc của RR của `no_depth` theo q
  (để biết cặp có độ chênh nhỏ có vốn dễ hơn không).

### 5.4 Phép đo M3 (phụ): theo quan hệ

- Spearman ρ giữa trung vị gap của cặp thật trên train (M1) và Δ̄ theo quan hệ trên test (E6, `relations` trong
  `e6_summary.json`), quan hệ ≥ 100 bộ ba test. Khoảng tin cậy: bootstrap trên quan hệ, 10.000 lần. Chỉ báo, vì Δ theo
  quan hệ đã được xem.

### 5.5 Đầu vào, đầu ra

- Đầu vào: `data/<bộ>/` (`train2id.txt`, `ent_depth_stats.pt`, `ent_img_mask.pt`, `entity2id.txt` cho id ảnh), bản sao
  `geometry-e3/Spatial-*/` như E6, `experiment_results/e6_summary.json`.
- `python scripts/e10_summary.py --root <geometry-e3> --data-root data --e6 experiment_results/e6_summary.json [--out ...]`.
- Đầu ra markdown và json, không có đường dẫn máy.

## 6. Cách đọc kết quả (đặt trước khi tính)

### 6.1 Phán quyết của M2 trên một bộ, một cặp

- 3 seed: **"có"** khi β < 0 ở cả 3 seed và khoảng tin cậy loại 0 ở cả 3 seed; **"ngược"** khi β > 0 ở cả 3 seed và khoảng
  tin cậy loại 0 ở cả 3 seed; còn lại **"không rõ"**.
- 1 seed (VG): như trên với một seed.
- Không có ngưỡng độ lớn (β là độ dốc, không phải Δ MRR); báo kèm Δ ở tam phân vị thấp và cao để thấy độ lớn.

### 6.2 Viết trong bài (cặp chính `depth_stats_only` − `no_depth`)

| M2 trên ba bộ | Viết |
|---|---|
| "có" trên cả ba | Trong cùng một quan hệ, depth giúp nhiều hơn khi hai vật ở gần cùng độ sâu: depth hoạt động như tín hiệu "hai vật ở cùng chỗ" |
| "có" trên hai bộ VRD, VG khác | Như trên cho VRD; VG (1 seed) báo riêng |
| "có" trên đúng một bộ VRD | Chưa nhất quán; báo từng bộ, không viết cơ chế |
| không bộ VRD nào "có" | Giả thuyết "cùng chỗ" không được ủng hộ; viết thẳng rằng phần lợi nhỏ của depth trên scene graph chưa giải thích được |
| "ngược" trên một bộ VRD trở lên | Ngược giả thuyết: depth giúp nhiều hơn khi hai vật cách xa về độ sâu; viết đúng như vậy |

- Đọc kèm (không đổi câu kết luận): M1 (cặp thật có độ chênh nhỏ hơn cặp ngẫu nhiên cùng ảnh không), M3, độ dốc của RR
  `no_depth` theo q (nếu cặp độ chênh nhỏ vốn dễ hơn, ghi như yếu tố gây nhiễu có thể).
- Cặp phụ `box_grid9` − `box`: cùng luật, câu viết thêm "khi đã có box"; không đổi kết luận của cặp chính.
- Bài luôn ghi: giả thuyết hình thành sau E6; M2 dùng cùng bộ test nhưng một đại lượng chưa được xem (độ chênh, trong
  cùng quan hệ).

## 7. Ước lượng

Chỉ đọc file và numpy trên laptop. Bootstrap M2: 10.000 lần trên tối đa 21 nghìn bộ ba (VRD) và 138 nghìn (VG), cho 2 cặp,
3 seed: vài phút đến khoảng 15 phút.

## 8. Ghi vào RESEARCH_PLAN (khi người dùng duyệt kết quả)

- P6.0: dòng E10 (thiết kế, kết quả, phán quyết); mắt xích 3 của chuỗi phân tích viết lại theo mục 6.2; C3 / C4 (cột trạng
  thái) thêm một câu.

## 9. Đề xuất riêng (không thuộc E10)

Kiểm tra mức mơ hồ của nhãn `behind` / `in front of` trên Spatial-VRD: lấy ngẫu nhiên 50 bộ ba (seed cố định), vẽ ảnh kèm
hai box, người dùng gán "theo người xem" / "theo hướng của vật" / "không rõ". Cần khoảng 30–45 phút của người dùng.

## 10. Test (viết trước code)

1. gap đúng với số tính tay; bộ ba có đầu không có ảnh bị bỏ và được đếm.
2. M1: cặp ngẫu nhiên cùng ảnh luôn cùng ảnh và khác thực thể; khác ảnh luôn khác ảnh; tất định theo seed.
3. q: hạng phần trăm trong quan hệ, bằng nhau lấy hạng trung bình; quan hệ < 100 bộ ba bị bỏ.
4. β: dữ liệu giả có d giảm theo q trong mỗi quan hệ → β < 0, khoảng tin cậy loại 0; d không phụ thuộc q → khoảng tin cậy
   chứa 0; d phụ thuộc quan hệ nhưng không phụ thuộc q trong quan hệ → β ≈ 0 (hiệu ứng cố định khử được); tất định theo seed,
   không phụ thuộc cỡ khúc.
5. Luật 6.1 và bảng 6.2 với phán quyết giả.
6. M3 đọc đúng `e6_summary.json`.

## 11. Để người viết code tự quyết

Tên hàm, định dạng bảng, cách tổ chức bootstrap phân tầng (miễn tất định và đúng 5.3), số cặp ngẫu nhiên mỗi bộ ba ở M1
(đề xuất 1).
