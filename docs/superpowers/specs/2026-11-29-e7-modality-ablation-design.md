# E7: ablation modality (bỏ từng modality khỏi mô hình chính) — thiết kế

Ngày: 29/11/2026. Thuộc RESEARCH_PLAN P6.0 (dòng E7 mới), mục 3.1, mục 4 (điểm 4: quy tắc bằng điểm). Trạng thái: đã duyệt
(29/11/2026). Ba điểm chính đã được người dùng chốt trong phiên 29/11/2026: (1) bỏ từng modality khỏi mô hình chính, thêm dòng
chỉ text làm mức sàn; (2) FB15k-237-IMG và Spatial-VRD, tune như P2.10, 3 seed như E3; (3) đổi quy tắc bằng điểm trong
`core/` và kiểm lại số E3.

## 1. Mục đích

Góp ý của người hướng dẫn (29/11): bài cần trả lời vì sao phân tích depth mà không phân tích image, text. E7 đặt depth
cạnh hai modality kia trong cùng một mô hình: bỏ từng modality khỏi mô hình chính và đo mức giảm, trên một bộ KG và một bộ
scene graph. Kết quả cho biết đóng góp của depth lớn hay nhỏ so với RGB và text, thay vì chỉ có Δdepth đứng một mình.

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- Năm biến thể mới (mục 5.1), tune đủ theo P2.10 và chạy chính thức 3 seed theo E3 trên FB15k-237-IMG và Spatial-VRD.
- Quy tắc bằng điểm mới trong `core/models/evaluation.py` (mục 5.3), dùng cho mọi lần chạy từ nay.
- Đánh giá lại các checkpoint E3 dùng trong bảng E7 theo quy tắc mới (mục 5.4).
- Bảng tổng hợp và phán quyết theo luật đặt trước (mục 6).

**Không làm**
- Bộ khác (MKG-Y, FB15K-237-ind, VRD-Trans, Spatial-VG). Muốn thêm thì hỏi lại.
- Baseline. NativE, SNAG, MKGformer vẫn đếm hạng theo quy tắc cũ; việc đổi cho baseline thuộc E5.
- Không sửa dữ liệu v0, lưới tune, luật biên, luật hội tụ, cách chọn checkpoint, các biến thể đã có.
- Không đánh giá lại test của các lần E3 ngoài 12 checkpoint ở mục 5.4.

**Phải tránh**
- Đánh giá test trước khi kiểm seed 42 (như E3 5.3). Dùng test để chọn bất cứ thứ gì.
- Đặt hoặc đổi luật đọc sau khi đã thấy số test.
- Ghi đè thư mục kết quả đã có trên HF.

## 3. Ràng buộc

Code, comment, commit message tiếng Anh. Lần chạy dài trên Molab do người dùng bấm trên giao diện. Chỉ commit / push /
upload khi người dùng bảo, liệt kê thay đổi trước. TDD: test viết trước, thấy fail rồi mới code; chạy cả bộ `pytest` trước
khi báo xong. Không đụng file có thay đổi chưa commit của session khác.

## 4. Cách tiếp cận

- **A (chọn): thay modality bị bỏ bằng một vector hằng (0) cho mọi thực thể, ngay trong mô hình.** Kiến trúc, số tham số
  và đường tính giữ nguyên như biến thể gốc; modality bị bỏ không mang thông tin nào (một đầu vào hằng qua lớp tuyến tính
  chỉ còn là một bias học được). Cùng lập luận với vector hằng cho thực thể thiếu ảnh (mục 3.2 điểm 1).
- B (bỏ): cắt hẳn nhánh khỏi kiến trúc (ví dụ bỏ cổng text–vision khi không có ảnh). Mỗi dòng của bảng sẽ là một kiến trúc
  khác, nên mức giảm lẫn cả việc bỏ modality với việc đổi kiến trúc.
- C (bỏ): thay bằng bảng đặc trưng xáo trộn giữa các thực thể. Xáo trộn vẫn để lại thông tin phân bố và tạo định danh
  giả cho từng thực thể (cùng vấn đề với vector ngẫu nhiên riêng, mục 3.2 điểm 2).

## 5. Thiết kế

### 5.1 Biến thể

Mô hình chính theo quyết định 26/11: `depth_stats_only` trên scene graph, `fixed` trên KG.

| Dòng | Spatial-VRD | FB15k-237-IMG | Trạng thái |
|---|---|---|---|
| Đủ | `depth_stats_only` (text + RGB + `depth_stats`) | `fixed` (text + RGB + vector depth) | Có (E3) |
| Bỏ depth | `no_depth` | `no_depth` | Có (E3) |
| Bỏ RGB | `depth_stats_no_rgb` (text + `depth_stats`) | `fixed_no_rgb` (text + vector depth) | Mới |
| Bỏ text | `depth_stats_no_text` (RGB + `depth_stats`) | `fixed_no_text` (RGB + vector depth) | Mới |
| Chỉ text | `text_only` | `text_only` | Mới |

- Code: tham số mới `drop_modalities` (tập con của {`text`, `rgb`}, mặc định rỗng) của `GeometryMMKGModel` /
  `GeometryGuidedFusion`. Bảng text hoặc RGB bị thay bằng 0 ở đầu `forward`, trước mọi phép tính.
  - `text_only` = `no_depth` + bỏ `rgb`.
  - `depth_stats_no_rgb` / `depth_stats_no_text` = `depth_stats_only` + bỏ `rgb` / `text`; `VARIANT_DEPTH_STATS` = True.
  - `fixed_no_rgb` / `fixed_no_text` = `fixed` + bỏ `rgb` / `text`.
- **Mặt nạ ảnh khi phần thị giác không còn đặc trưng** (`text_only`, `depth_stats_no_rgb`: không RGB, không vector depth):
  bỏ qua bước thay `v_miss`, mọi thực thể nhận cùng một vector thị giác hằng. Lý do: nếu không, thực thể thiếu ảnh nhận một
  hằng khác, tức mô hình "chỉ text" vẫn biết thực thể nào có ảnh. Số hạng `depth_stats` vẫn dùng mặt nạ như cũ (không có
  ảnh thì không có số độ sâu; Spatial-VRD có 2 thực thể như vậy).
- `fixed_no_rgb`: v = a·0 + (1 − a)·z, nên phần thị giác chỉ còn depth; thực thể thiếu ảnh vẫn nhận `v_miss` (vì thiếu
  cả depth). Với `depth_dropout`, thực thể bị bỏ depth đi đường v = 0, tức không còn thông tin thị giác.
- `fixed_no_text`: 249 thực thể thiếu ảnh của FB15k-237-IMG không còn đặc trưng nào phân biệt, nên có cùng biểu diễn.
  Quy tắc bằng điểm mới (5.3) xử lý trường hợp này; bảng báo số thực thể như vậy.
- Biến thể cũ phải cho kết quả giống hệt từng bit: `drop_modalities` rỗng không thêm phép tính hay lần gọi số ngẫu nhiên.
- Các tuỳ chọn đã đóng băng (`input_norm`, `depth_dropout` 0,3, `text_proj`) giữ nguyên qua `effective_options`.

### 5.2 Tune và chạy chính thức

- **Tune:** đúng P2.10 cho từng biến thể mới: lưới gốc lr {1e-4, 3e-4, 1e-3} × dropout {0,1; 0,3}, luật mở rộng biên,
  luật hội tụ, ngân sách `EPOCH_BUDGET` (FB15k-237-IMG 200, Spatial-VRD 100), seed 42, chỉ valid. Dùng ô "Tune" có sẵn
  (thêm 5 biến thể vào danh sách chọn), kết quả vào `geometry-tune/<ds>/<biến thể>/<cấu hình>/`, chọn bằng
  `tune_summary.choose`.
- **Chạy chính thức:** dùng lại cơ chế E3: thêm các ô mới vào danh sách ô của E3 (`geometry-e3/<ds>/<biến thể>/`, kèm
  `e3_cell.json`), seed 42 với `--expect-valid` (trùng epoch, |Δ MRR valid| ≤ 0,0005), rồi seed 43, 44; số epoch = ngân sách
  của lần tune được chọn; seed 43, 44 không chạy lại theo luật hội tụ.
- Ô chưa `final` sau tune thì không chạy chính thức ô đó.

### 5.3 Quy tắc bằng điểm mới

- **Hiện nay:** hạng = 1 + số ứng viên có điểm cao hơn hẳn đáp án. Ứng viên bằng điểm không bị đếm, nên lợi cho đáp án.
  Với mô hình có đặc trưng ảnh, bằng điểm gần như không xảy ra (RGB của Spatial-VRD có 93.798 vector khác nhau trên
  93.809 thực thể). Bỏ RGB thì khác hẳn: text của Spatial-VRD chỉ có 36.666 vector khác nhau, nên `text_only` và
  `depth_stats_no_rgb` có rất nhiều ứng viên bằng điểm đáp án, và quy tắc cũ phóng đại MRR của chúng.
- **Quy tắc mới:** hạng = 1 + #(cao hơn hẳn) + #(bằng) / 2, như CMR.diff và MoMoK.diff (26/11). "Bằng" = ứng viên không
  bị loại (không phải đáp án, không bị filter) có **biểu diễn đã gộp giống hệt từng bit** với đáp án. Các ứng viên còn lại
  vẫn so "cao hơn hẳn" như cũ.
- **Lý do so biểu diễn chứ không so điểm:** điểm đáp án tính bằng tổng trực tiếp, điểm ứng viên tính bằng `cdist`, nên hai
  biểu diễn giống hệt vẫn có thể lệch ở chữ số cuối (lỗi đã sửa ngày 19/11, P1.1). Hai biểu diễn giống hệt thì điểm bằng
  nhau về mặt toán học, nên nhóm theo biểu diễn là chính xác và không cần chọn dung sai. Các cặp gần bằng nhưng khác biểu
  diễn vẫn theo quy tắc cũ (lần đánh giá che ảnh đo được 0,03–0,13 % hạng lệch 1–2 vì lý do này).
- Áp cho xếp hạng toàn cục (head, tail) và xếp hạng trong ảnh (E1). Đoán quan hệ không đổi: embedding quan hệ là các
  vector học được khác nhau.
- Hạng thành số thực (x.5). File rank ghi số thực; `compute_metrics.py` đã đọc được hạng x.5. Hits@1 chỉ tính hạng ≤ 1,
  nên hạng 1,5 là trượt (như CMR / MoMoK).
- Dùng cả khi chọn checkpoint lúc train (valid), nên tune của biến thể mới không chọn theo MRR bị phóng đại.
- Nhóm biểu diễn giống hệt tính một lần mỗi lần đánh giá, trên bảng thực thể đã gộp. Yêu cầu: chính xác (không dùng hash
  không kiểm), chạy được cả trên Spatial-VG (1,44M × 768) trong bộ nhớ hiện có; cách làm do người viết code chọn.
- Metrics ghi thêm `tie_rule = "half"` và tỉ lệ truy vấn có ít nhất một ứng viên bằng.
- **Ghi chú khi code (01/12/2026, thuộc mục 10 "người viết code tự quyết"):**
  - "Biểu diễn giống hệt" được tính qua **đầu vào giống hệt** mà mô hình dùng (`GeometryMMKGModel.tie_inputs`: text,
    RGB, depth nếu dùng, mặt nạ nếu có, `depth_stats` nếu có; bỏ modality đã bỏ). Lý do: phép nhân ma trận xử lý các dòng
    theo khối khác nhau, nên hai đầu vào giống hệt có thể ra biểu diễn lệch ở bit cuối; nhóm theo bit của biểu diễn sẽ bỏ
    sót đúng các ca cần bắt. Đầu vào giống hệt thì biểu diễn bằng nhau về mặt toán học, nên cách này vẫn chính xác, không
    cần dung sai. Mô hình không khai báo `tie_inputs` (Feature-TransE, mô hình giả trong test) vẫn nhóm theo bit của biểu
    diễn.
  - Nhóm tính bằng băm số nguyên chính xác (int64, không phụ thuộc thứ tự cộng) rồi so từng dòng với dòng đại diện; va
    chạm băm được tách bằng `torch.unique` trên nhóm đó.
  - `train.py` và `e7_tie_recheck.py` ghi thêm `ranks_<stem>_test_ties.csv` (số ứng viên bằng điểm mỗi truy vấn, chỉ khi
    có), để tính lại hạng theo quy tắc cũ = hạng − số bằng / 2 cho mục 6.3.
  - `e3_summary.load_cell` bỏ qua `metrics_*_tiehalf.json` (như `_maskall.json`); số E3 không đổi.

### 5.4 Kiểm lại E3 theo quy tắc mới

- Đánh giá lại test của 12 checkpoint E3 dùng trong bảng E7 (FB15k-237-IMG `no_depth`, `fixed`; Spatial-VRD `no_depth`,
  `depth_stats_only`; 3 seed mỗi ô) theo quy tắc mới, trên laptop như lần che ảnh. Ghi
  `ranks_<stem>_test_tiehalf.csv` và metrics nhỏ vào cùng thư mục `geometry-e3/<ds>/<ô>/`.
- Báo mỗi checkpoint: số nhóm biểu diễn có hơn một thực thể, |Δ MRR| so với số E3 đã ghi.
- **Luật:** |Δ MRR| ≤ 0,0005 ở mọi checkpoint → số E3 trong RESEARCH_PLAN giữ nguyên, ghi một dòng "đã kiểm theo quy tắc
  mới". Lớn hơn → ghi cả hai số cho ô đó và đánh giá lại các phán quyết E3 liên quan theo số mới.
- Bảng E7 dùng số theo quy tắc mới cho **mọi dòng**, kể cả hai dòng lấy từ E3, để mọi dòng cùng một quy tắc.

### 5.5 Tổng hợp

`scripts/e3_summary.py` (hoặc một script E7 import từ nó; người viết code chọn) đọc `geometry-e3/<ds>/`:
- Mỗi ô: MRR, MR, H@1/3/10 test, mean ± std qua seed. Spatial-VRD thêm thước đo phụ E1 (MRR trong ảnh, `image_first`,
  đoán quan hệ), chỉ báo. Cột phụ: tỉ lệ truy vấn có bằng điểm, và MRR theo quy tắc cũ (cho minh bạch).
- Các cặp ở mục 6.2: Δ_s theo seed, Δ̄, bootstrap ghép cặp theo truy vấn trong từng seed, phán quyết theo E3 6.1.
- Đầu ra markdown và json.

## 6. Cách đọc kết quả (đặt trước khi chạy)

Chỉ MRR test chính dùng để phán quyết; các metric khác chỉ báo. Ngưỡng 0,003.

### 6.1 Phán quyết một cặp

Nguyên văn E3 mục 6.1 (3 seed): "có" khi Δ̄ > 0,003, cả 3 seed cùng dấu dương và khoảng tin cậy 95 % bootstrap loại 0
ở cả 3 seed (tương tự cho chiều âm); "bằng" khi |Δ̄| ≤ 0,003; còn lại "chưa rõ".

### 6.2 Các cặp và cách viết trong bài

Ký hiệu: M = mô hình chính, −X = dòng bỏ X.

- **Đóng góp của từng modality** (mỗi bộ): M − (−text), M − (−RGB), M − (−depth). Phán quyết từng cặp.
- **So depth với hai modality kia** (mỗi bộ): (−depth) − (−text) và (−depth) − (−RGB), tức bỏ depth so với bỏ modality
  kia, so trực tiếp hai ô.
  - "có" (dương): bỏ modality kia làm giảm nhiều hơn bỏ depth → viết "trên <bộ>, depth đóng góp ít hơn <modality>".
  - "có, âm": viết "depth đóng góp nhiều hơn <modality>".
  - "bằng": viết "tương đương".
  - "chưa rõ": báo nguyên trạng, không xếp thứ tự.
  - Không viết thứ tự ba modality nếu không có đủ các phán quyết trên.
- **Depth khi không có RGB** (phụ, mỗi bộ): (−RGB) − chỉ text, tức thêm depth (`depth_stats` trên Spatial-VRD, vector
  depth trên FB15k) vào mô hình chỉ có text. Đọc cùng M − (−depth):
  - "có" ở đây nhưng M − (−depth) không "có" → phần depth mang được, RGB đã mang rồi (trùng lặp thông tin). Đây là trường
    hợp đáng chú ý ở FB15k, nơi probe P0.7 cho thấy depth đoán kiểu thực thể gần bằng RGB (57 % so với 63 %).
  - cả hai "có" → depth mang thông tin RGB không có.
  - "bằng" ở đây → depth không thêm gì kể cả khi không có RGB.
- **Mức sàn:** M − chỉ text = đóng góp của toàn bộ phần thị giác. Chỉ báo, không phán quyết riêng.
- Kết quả của một bộ không suy ra cho bộ kia. Bài ghi rõ E7 chỉ làm trên hai bộ.

### 6.3 Bằng điểm

- Ô nào có hơn 1 % truy vấn có ứng viên bằng điểm: bảng ghi chú ô đó. MRR theo quy tắc mới vẫn là số chính.
- Nếu một phán quyết đổi khi tính theo quy tắc cũ, bài ghi rõ trong phụ lục.

## 7. Ước lượng GPU

Từ thời gian mỗi lần của E3 (FB15k-237-IMG khoảng 42 phút cho 200 epoch, Spatial-VRD khoảng 8 phút cho 100 epoch) và số
lần tune trung bình mỗi biến thể của P2.10 (khoảng 8, gồm điểm biên):

| Bộ | Tune | Chính thức | Tổng |
|---|---|---|---|
| FB15k-237-IMG | 3 biến thể × ~8 × 42 phút ≈ 17 giờ | 3 × 3 × 42 phút ≈ 6,3 giờ | ≈ 23 giờ |
| Spatial-VRD | 3 × ~8 × 8 phút ≈ 3,2 giờ | 3 × 3 × 8 phút ≈ 1,2 giờ | ≈ 4,4 giờ |

Tổng khoảng 28 giờ GPU, có thể lên khoảng 32 giờ nếu luật hội tụ nhân đôi ngân sách ở vài ô; khoảng 3 phiên Molab. Đánh
giá lại 12 checkpoint E3 (mục 5.4) chạy trên laptop. Thứ tự đề xuất: kiểm lại E3 (5.4) trước, rồi Spatial-VRD (rẻ, thử cả
đường chạy), rồi FB15k-237-IMG.

## 8. Ghi vào RESEARCH_PLAN

- Mục 3.1: thêm các dòng bỏ modality.
- Mục 4 điểm 4: quy tắc bằng điểm mới cho GeometryMMKG từ commit của E7; baseline đổi ở E5.
- P6.0: dòng E7 (thiết kế này); sau khi chạy: kết quả, phán quyết theo mục 6, kết quả kiểm lại E3 (5.4).

## 9. Test

1. `drop_modalities`: đầu ra không phụ thuộc giá trị của bảng bị bỏ (hai bảng ngẫu nhiên khác nhau → đầu ra giống hệt);
   số tham số bằng biến thể gốc; `text_only` và `depth_stats_no_rgb` không dùng mặt nạ ở phần thị giác, còn số hạng
   `depth_stats` vẫn dùng.
2. Biến thể cũ giống hệt từng bit: `fixed` và `depth_stats_only` 2 epoch trên dữ liệu nhỏ cho cùng loss và MRR với code
   trước E7.
3. Quy tắc bằng điểm, so với brute-force (`tests/test_evaluation.py`): không có biểu diễn trùng → hạng giống hệt quy tắc
   cũ; có biểu diễn trùng → hạng x.5 đúng; biểu diễn trùng mà `cdist` và tổng trực tiếp lệch ở chữ số cuối → vẫn tính là
   bằng; ứng viên trùng nhưng bị filter → không tính; xếp hạng trong ảnh cùng quy tắc.
4. Danh sách ô E3 nhận các ô mới; tổng hợp có đủ các cặp mục 6.2.
5. Script đánh giá lại (5.4) với checkpoint giả: không có biểu diễn trùng → hạng bằng hạng cũ.
6. `marimo check` sạch.

## 10. Để người viết code tự quyết

Tên tham số và hàm phụ, cách tìm nhóm biểu diễn giống hệt (miễn chính xác và chạy được trên VG), tên file của lần đánh giá
lại, tổng hợp nằm trong `e3_summary.py` hay script riêng, định dạng in, chạy đánh giá lại ở laptop hay Molab.
