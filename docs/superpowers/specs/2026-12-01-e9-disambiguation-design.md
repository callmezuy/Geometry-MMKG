# E9: depth có khử được mơ hồ của quyết định quan hệ không — thiết kế

Ngày: 01/12/2026. Thuộc RESEARCH_PLAN P6.0 (chuỗi phân tích mắt xích 4, dòng E9; góp ý 3 của người hướng dẫn). Trạng thái:
đã duyệt (01/12/2026).

## 1. Mục đích

Người hướng dẫn: một cặp vật có độ tin cậy kiểu 0,51 nằm sát ranh giới quyết định; có depth thì độ tin cậy đó có tốt hơn
không. E9 đo đúng câu này trên bài toán đoán quan hệ (h, ?, t) của scene graph: ở những truy vấn mà mô hình không depth
phân vân giữa hai quan hệ, mô hình có depth có quyết định đúng hơn không, và có đúng hơn nhiều hơn so với những truy vấn mà
mô hình không depth đã chắc chắn không.

Chỉ đánh giá lại checkpoint E3 có sẵn (`geometry-e3/<bộ>/<ô>/ckpt_*.pt`, khoảng 10 MB mỗi file), không train, chạy trên
laptop.

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- `scripts/e9_disambiguation.py`, test, đầu ra `experiment_results/e9_summary.{md,json}`.
- Luật đọc đặt trước (mục 6); ghi vào RESEARCH_PLAN khi người dùng duyệt kết quả.

**Không làm**
- Không train, không đổi checkpoint, không hiệu chỉnh nhiệt độ hay biến điểm thành xác suất (điểm TransE là khoảng cách).
- Không làm trên MMKG (đoán quan hệ trên KG không phải câu hỏi của bài) và Spatial-VG (không có ô box, 1 seed).
- Không dùng nhãn đúng để chia nhóm mơ hồ (mục 4).

**Phải tránh**
- Chia nhóm và đo trên cùng một lần chạy (hồi quy về trung bình, mục 4).
- Đổi định nghĩa, ngưỡng, luật đọc sau khi thấy số.

## 3. Ràng buộc

Code, comment, commit tiếng Anh. Commit / push khi người dùng bảo. TDD; chạy mọi file test trước khi báo xong.

## 4. Cách tiếp cận

- **Độ mơ hồ không dùng nhãn:** với mỗi bộ ba test, mô hình `no_depth` cho điểm cả 52 quan hệ; độ mơ hồ = hiệu điểm giữa
  quan hệ đứng thứ nhất và thứ hai (top-1 − top-2, sau filter như `_rank_relation`: các quan hệ đúng khác của cặp (h, t)
  bị bỏ). Hiệu nhỏ = mô hình phân vân, đúng ý "0,51". Không dùng "điểm quan hệ đúng − quan hệ sai cao nhất", vì cách đó
  dùng nhãn và chia nhóm theo chính việc mô hình đúng hay sai.
- **Chia nhóm bằng một seed, đo bằng hai seed còn lại (chọn).** Nếu chia nhóm bằng `no_depth` seed 42 rồi so `depth_stats_only`
  seed 42 với `no_depth` seed 42 trên nhóm mơ hồ, nhóm đó gồm những truy vấn mà riêng lần chạy seed 42 tình cờ phân vân, và
  bất kỳ lần chạy nào khác (kể cả `no_depth` seed khác) cũng sẽ "tốt hơn" ở đó (hồi quy về trung bình). Vì vậy mỗi vòng
  chia nhóm bằng `no_depth` của một seed và đo hiệu của cặp trên hai seed còn lại; ba vòng xoay vòng seed chia nhóm
  (42 → đo 43, 44; 43 → 42, 44; 44 → 42, 43).
- B (bỏ): chia nhóm và đo cùng seed, rồi trừ đi đối chứng "`no_depth` seed khác so với seed chia nhóm". Phức tạp hơn và
  vẫn dựa vào đúng giả định cần tránh.

## 5. Thiết kế

### 5.1 Đầu vào và kiểm tính điểm

- Checkpoint E3 của Spatial-VRD và VRD-Trans: `no_depth`, `depth_stats_only` (cặp chính), `box`, `box_grid9` (cặp phụ:
  depth khi đã có box), 3 seed. Nạp như `scripts/e3_mask_eval.load_model`, cùng đặc trưng và `depth_stats` / bảng box như
  lần chạy E3 (đường bảng và sha256 trong `e3_cell.json`).
- Điểm quan hệ của bộ ba (h, t): s(r') = −‖f(h) + r' − f(t)‖₁ cho mọi r' (như `_rank_relation`).
- **Kiểm (0):** hạng của quan hệ đúng tính lại phải khớp cột `rank_rel` của `ranks_*_test_aux.csv` của E3: mọi hạng lệch
  ≤ 1 và MRR đoán quan hệ lệch ≤ 1e-4 so với `test.relation.mrr`. Không khớp thì dừng ô đó.

### 5.2 Nhóm và đại lượng

- Với mỗi vòng (seed chia nhóm b): g_b = hiệu top-1 − top-2 của `no_depth` seed b trên mỗi bộ ba test; chia ba nhóm theo
  tam phân vị của g_b trên toàn tập test của bộ: **mơ hồ** (1/3 nhỏ nhất), giữa, **chắc**.
- Mỗi bộ ba, trên mỗi seed đo s ≠ b: RR_rel = 1 / hạng quan hệ đúng (filtered); đúng@1 = [hạng = 1]. Hiệu của cặp A − B:
  d = trung bình trên hai seed đo của (RR_rel,A − RR_rel,B).
- **Phép thử chính:** D_b = mean(d | mơ hồ) − mean(d | chắc), khoảng tin cậy 95 % bằng bootstrap phân tầng của E6
  (`e6_summary.diff_bootstrap` trên hai nhóm mơ hồ và chắc, bỏ nhóm giữa; con thứ nhất của `spawn(2)` cho nhóm mơ hồ).
- Báo kèm: Δ_mơ hồ = mean(d | mơ hồ) với bootstrap thường (`e3_summary.bootstrap`), Δ ở cả ba nhóm, đúng@1 theo nhóm của
  mỗi ô, và độ mơ hồ trung bình của mỗi nhóm.

### 5.3 Ma trận nhầm lẫn (chỉ báo)

Cặp dễ nhầm, đặt cứng theo tên: (`behind`, `in front of`), (`on`, `above`), (`under`, `below` nếu có trong bộ), (`near`,
`next to`). Với mỗi cặp (x, y): tỉ lệ bộ ba nhãn x mà mô hình xếp y đứng trên x, cho `no_depth` và `depth_stats_only`
(trung bình 3 seed), và theo nhóm mơ hồ / chắc của vòng seed 42. Chỉ báo; không phán quyết.

## 6. Cách đọc kết quả (đặt trước khi tính)

- Phán quyết qua ba vòng bằng `e3_summary.verdict` trên (D_42, D_43, D_44) và ba khoảng tin cậy: "có" khi trung bình > 0,003,
  cả ba dương, cả ba khoảng tin cậy loại 0; "bằng" khi |trung bình| ≤ 0,003; còn lại "chưa rõ". Ghi rõ: ba vòng không độc
  lập (dùng chung các seed đo), nên phán quyết này chặt về hướng nhưng khoảng tin cậy không cộng dồn.
- Cùng luật cho Δ_mơ hồ.

| Cặp chính `depth_stats_only` − `no_depth` trên hai bộ VRD | Viết |
|---|---|
| D "có" trên cả hai | Depth giúp nhiều nhất ở những quyết định quan hệ mà mô hình không depth phân vân: depth khử mơ hồ |
| D không "có", Δ_mơ hồ "có" trên cả hai | Depth giúp các quyết định mơ hồ, nhưng không nhiều hơn các quyết định đã chắc |
| Δ_mơ hồ "bằng" trên cả hai | Depth không khử được mơ hồ của quyết định quan hệ |
| khác nhau giữa hai bộ, hoặc "chưa rõ" | Chưa nhất quán; báo từng bộ |
| D hoặc Δ_mơ hồ "có, âm" trên một bộ trở lên | Viết đúng như vậy (depth làm quyết định mơ hồ kém đi) |

- Cặp phụ `box_grid9` − `box`: cùng luật, câu thêm "khi đã có box"; không đổi kết luận của cặp chính.
- Luôn ghi: mô hình được train và chọn checkpoint theo xếp hạng thực thể, không theo đoán quan hệ (E1: depth hầu như không
  giúp đoán quan hệ trên toàn test), nên kết quả âm ở đây không có nghĩa depth vô ích cho xếp hạng thực thể.

## 7. Ước lượng

Tải khoảng 24 checkpoint (khoảng 240 MB). Mỗi checkpoint: gộp bảng thực thể (94 nghìn) và tính 21 nghìn bộ ba × 52 quan hệ:
vài giây đến một phút trên laptop. Bootstrap: 3 vòng × 2 cặp × 2 bộ. Tổng dưới 30 phút.

## 8. Ghi vào RESEARCH_PLAN (khi người dùng duyệt kết quả)

P6.0: dòng E9 (thiết kế, kết quả, phán quyết), mắt xích 4 của chuỗi phân tích.

## 9. Test (viết trước code)

1. Điểm và hạng quan hệ: khớp brute-force trên mô hình nhỏ giả; filter bỏ đúng các quan hệ đúng khác của (h, t).
2. Độ mơ hồ top-1 − top-2: đúng trên ví dụ tay, sau filter; không dùng nhãn (đổi nhãn đúng thì độ mơ hồ không đổi).
3. Xoay vòng seed: seed chia nhóm không bao giờ nằm trong seed đo.
4. D và bootstrap: dùng đúng `diff_bootstrap` trên hai nhóm mơ hồ / chắc; dữ liệu giả không khác nhóm → khoảng tin cậy chứa
   0; khác nhóm → loại 0.
5. Hồi quy về trung bình: dữ liệu giả gồm hai "seed" cùng một mô hình cộng nhiễu độc lập; chia nhóm bằng seed này và đo
   bằng seed kia → D ≈ 0 (khoảng tin cậy chứa 0), còn chia và đo cùng seed → D dương (để chứng minh thiết kế tránh được).
6. Luật đọc mục 6 với phán quyết giả.

## 10. Để người viết code tự quyết

Tên hàm, chia khúc, định dạng bảng, có lưu điểm 52 quan hệ ra file trung gian không.
