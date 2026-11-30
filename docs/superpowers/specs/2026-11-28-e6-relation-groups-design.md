# P5.1 + E6: phân tích theo nhóm quan hệ trên MMSG — thiết kế

Ngày: 28/11/2026, sửa 29/11/2026. Thuộc RESEARCH_PLAN P5 (P5.1–P5.4), P6.0 (C3, C4, dòng E6). Trạng thái: đã duyệt
(29/11/2026). Các điểm ở mục 5 đã được người dùng chốt từng điểm trong phiên 28/11/2026. Sửa 29/11/2026 (người dùng duyệt),
theo góp ý của người hướng dẫn: nhóm DEPTH-ORDER thành phép thử chính có luật đặt trước (mục 1 câu 2, mục 6.4), thay vì
chỉ báo.

## 1. Mục đích

E3 đã cho Δ trên toàn bộ test của các cặp MMSG. E6 chia các Δ đó theo nhóm quan hệ, chỉ bằng cách đọc lại file rank test
đã có (không train thêm, chạy trên laptop), để trả lời:

1. **Câu hỏi chính (từ E2 / P6.0):** mức tăng của `box` so với `depth_stats_only` (+0,0178 VRD / +0,0160 VRD-Trans) có
   dồn vào các quan hệ mà nhãn chỉ là phép so sánh vị trí / kích thước hai box (tức box học lại luật gán nhãn) không, và
   box có còn giúp ở phần còn lại không.
2. **Câu hỏi chính thứ hai (góp ý người hướng dẫn, 29/11):** ở các quan hệ trước / sau (`behind`, `in front of`), nơi
   box 2D không quyết định được, depth có giúp không, và khi đã có box thì depth có còn thêm gì không. Nếu lợi ích của depth
   chỉ là thứ hình học 2D cũng cho được, bài không chứng minh được giá trị riêng của depth; nhóm này là chỗ trả lời câu đó.
3. Δdepth và các cặp C3 / C4 / E2b theo nhóm quan hệ (dàn bài P6.0 mục 6), và theo từng quan hệ, chỉ để báo.

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- Chốt P5.1: 4 nhóm của `relation_category.tsv` cộng hai nhóm con BOX2D / DEPTH-ORDER (mục 5.1, 5.2).
- Script `scripts/e6_summary.py`: bảng theo nhóm, theo từng quan hệ, luật đọc câu hỏi box (mục 6), đầu ra
  `experiment_results/e6_summary.{md,json}`.
- Ghi kết quả vào RESEARCH_PLAN khi người dùng duyệt (mục 8).

**Không làm**
- Không train, không đánh giá lại checkpoint; chỉ đọc file rank test và metrics của `geometry-e3/`.
- Không sửa `relation_category.tsv` hay dữ liệu v0. Không sửa `scripts/e3_summary.py` (số E3 đã ghi phải giữ nguyên;
  E6 chỉ import hàm của nó).
- MMKG: quan hệ FB15k / MKG-Y không có phân loại 4 nhóm, E6 chỉ chạy trên 3 bộ MMSG.
- Baseline (phần baseline của P5.2 / P5.3, và P5.5): sau E5. Không viết sẵn phần đọc rank baseline.
- P5.4 (trọng số gate): bỏ (mục 5.6).
- Không upload gì lên HF.

**Phải tránh**
- Đổi danh sách nhóm con, ngưỡng hay luật đọc sau khi đã thấy số theo nhóm.
- Dùng số theo nhóm để chọn lại bất cứ thứ gì (cấu hình, mô hình chính).

## 3. Ràng buộc

Code, comment, commit tiếng Anh. Commit / push chỉ khi người dùng đồng ý, liệt kê thay đổi trước. Không đụng file có
thay đổi chưa commit của session khác (`notebooks/momok.py`, `scripts/momok_molab_run.sh`, đoạn MoMoK trong
RESEARCH_PLAN; phiên +Dstat có thể đang sửa `core/models/feature_transe.py`, `scripts/train.py`, `notebooks/*.py`); khi
ghi RESEARCH_PLAN chỉ stage đoạn của mình. Không in HF token. TDD: test viết trước, thấy fail rồi mới code; chạy cả bộ
`pytest` trước khi báo xong.

## 4. Cách tiếp cận

- **A (chọn): script mới `scripts/e6_summary.py`**, import từ `e3_summary.py` (`load_cell`, `pair_stats`, `bootstrap`,
  `verdict`, `PAIRS`, `THRESHOLD`, `MIN_GROUP`, `N_BOOT`, `BOOT_SEED`, `_ms`, `_pair_row`), thêm phần chia nhóm, bootstrap
  cho hiệu giữa hai phần, thước đo phụ theo bộ ba, phần đóng góp, bảng theo quan hệ, luật đọc câu hỏi box. Ưu:
  `e3_summary.py` và test của nó không đổi. Nhược: thêm một file.
- B (bỏ): cờ `--by-relation` trong `e3_summary.py`. File vốn dài thêm khoảng gấp rưỡi, mỗi lần sửa phải kiểm lại số E3.

Các lựa chọn khác đã cân nhắc và bỏ (mục 5): chia 2 nhóm SPATIAL / SEMANTIC như dòng P5.1 cũ; chọn nhóm con "đoán được
từ box" theo dữ liệu (bộ phân loại chỉ dùng box trên train / valid, lấy quan hệ vượt một ngưỡng), vì phải chọn thêm
ngưỡng và probe P2.9 chỉ chia theo 3 cặp quan hệ, không theo từng quan hệ.

## 5. Thiết kế

### 5.1 Nhóm quan hệ (P5.1, chốt điểm 1)

- Giữ 4 nhóm GEOMETRIC / POSSESSIVE / SEMANTIC / MISC của `data/<bộ>/relation_category.tsv` (phân loại của dự án theo
  định nghĩa Neural Motifs, Zellers et al. 2018; sai lệch ghi ở đầu `scripts/build_vrd_relation_review.py`). Dòng P5.1
  của RESEARCH_PLAN (`SPATIAL_RELS` / `SEMANTIC_RELS`, "quan hệ lưng chừng") sửa cho khớp: `near` thuộc GEOMETRIC,
  `has` / `with` thuộc POSSESSIVE theo định nghĩa đó.
- MISC (`for`, `from`, `and`, `to`) chỉ báo số, không phán quyết trên cả ba bộ: nhóm gom phần còn lại, không có nghĩa
  chung; trên VG vượt 500 bộ ba nhưng VG chỉ 1 seed.
- Số bộ ba test (đếm từ `test2id.txt` của v0):

  | Bộ | GEOMETRIC | POSSESSIVE | SEMANTIC | MISC | Tổng |
  |---|---|---|---|---|---|
  | Spatial-VRD | 15.104 | 5.414 | 963 | 5 | 21.486 |
  | Spatial-VRD-Trans | 15.079 | 5.326 | 974 | 4 | 21.383 |
  | Spatial-VG | 68.367 | 53.086 | 15.890 | 641 | 137.984 |

### 5.2 Nhóm con (chốt điểm 2, theo định nghĩa)

- **BOX2D** = quan hệ mà nhãn chỉ là phép so sánh vị trí hoặc kích thước hai box trên mặt phẳng ảnh: `left of`,
  `right of`, `above`, `under`, `over`, `taller than`, `larger than`, và `underneath` (chỉ có ở VG; cùng nghĩa với
  `under`; quyết định của người viết thiết kế, không ảnh hưởng hai bộ VRD). Probe P2.9: box một mình giải trái / phải
  0,986, trên / dưới 0,956.
- **DEPTH-ORDER** = `behind`, `in front of`: thứ tự trước / sau không suy ra từ box 2D (probe: box 0,804 so với đoán
  lớp đông nhất 0,629), là chỗ depth lẽ ra giúp nhiều nhất. Có luật đọc riêng (mục 6.4).
- **"Ngoài DEPTH-ORDER"** = mọi bộ ba test không thuộc DEPTH-ORDER (dùng cho hiệu D ở 6.4).
- Không thuộc BOX2D: `on`, `near`, `at`, `against`, `along`, `across`, `between`, ... (tiếp xúc / gần, cần hơn vị trí
  hai box).
- Danh sách đặt cứng trong code theo tên quan hệ. Script kiểm mọi tên có trong `relation_category.tsv` của bộ (tên nào
  không có ở bộ đó thì bỏ qua, nhưng phải có ít nhất một tên; VG không có `left of` / `right of` / `taller than` /
  `larger than`); mọi quan hệ của BOX2D và DEPTH-ORDER đều thuộc GEOMETRIC (kiểm, sai thì lỗi).
- Số bộ ba test: BOX2D 4.266 (VRD) / 4.328 (VRD-Trans) / 5.022 (VG); DEPTH-ORDER 2.618 / 2.582 / 6.395. Script tự đếm
  và in.
- **"Phần còn lại"** = mọi bộ ba test không thuộc BOX2D (kể cả GEOMETRIC ngoài BOX2D, POSSESSIVE, SEMANTIC, MISC).

### 5.3 Cái báo cho mỗi nhóm (chốt điểm 4)

Nhóm: GEOMETRIC, POSSESSIVE, SEMANTIC, MISC, BOX2D, DEPTH-ORDER, phần còn lại (ngoài BOX2D), ngoài DEPTH-ORDER.

1. **MRR từng ô theo nhóm:** RR mỗi bộ ba = trung bình 1 / rank head và 1 / rank tail (như `e3_summary._rr`), MRR nhóm
   = trung bình RR trên bộ ba của nhóm; mean ± std qua seed (VG 1 seed).
2. **Mỗi cặp của `e3_summary.PAIRS`** (8 cặp trên hai bộ VRD, 3 cặp trên VG) theo nhóm: Δ_s, Δ̄, bootstrap ghép cặp
   trong từng seed (`pair_stats` trên RR đã lọc theo nhóm), t-test giữa seed (chỉ báo), phán quyết theo 6.1 của thiết
   kế E3. Chỉ phán quyết GEOMETRIC, POSSESSIVE, SEMANTIC, BOX2D, DEPTH-ORDER, phần còn lại khi nhóm ≥ 500 bộ ba; MISC
   và nhóm < 500 ghi "—".
3. **Phần đóng góp** = Δ̄ nhóm × (n nhóm / N test), đặt cạnh tỉ lệ bộ ba n / N; chỉ mô tả. Mỗi bộ ba cho đúng 2 truy
   vấn, nên tổng phần đóng góp của 4 nhóm chính bằng Δ̄ tổng của E3 (kiểm trong script, sai số ≤ 1e-9); tương tự
   BOX2D + phần còn lại.
4. Cặp có ô cận dưới (VRD-Trans `depth_stats_only`, `fixed`, `boxnorm`): ghi chú như E3 (`e3_summary.lower_bound_note`).

### 5.4 Thước đo phụ E1 theo nhóm (chốt điểm 5; chỉ hai bộ VRD, chỉ báo)

- Đọc `ranks_<stem>_test_aux.csv` (`h_id,r_id,t_id,rank_head_img,rank_tail_img,rank_rel`), sắp theo (h, r, t) như file
  rank chính, kiểm cùng tập bộ ba với file rank chính của cùng seed (khác → lỗi).
- Theo từng bộ ba: MRR trong ảnh = trung bình 1 / `rank_head_img` và 1 / `rank_tail_img`; `image_first` = trung bình
  của [rank_head − rank_head_img ≤ 0] và [rank_tail − rank_tail_img ≤ 0] (đúng định nghĩa `_in_image_metrics` của
  `core/models/evaluation.py`); đoán quan hệ = 1 / `rank_rel`.
- Kiểm: trung bình trên toàn test của ba số này khớp `test.in_image.mrr`, `test.in_image.image_first`,
  `test.relation.mrr` trong metrics JSON của seed (sai số ≤ 1e-6; khác → lỗi). Không có bộ ba thiếu hạng trong ảnh:
  `evaluate_link_prediction` báo lỗi khi đầu và đuôi khác ảnh, nên mọi bộ ba test đều có đủ ba hạng.
- Báo mean ± std mỗi ô theo nhóm và Δ̄ của mỗi cặp theo nhóm; không bootstrap, không phán quyết.
- Đọc đoán quan hệ theo nhóm: là đoán cho bộ ba có nhãn thật thuộc nhóm, phụ thuộc tần suất lớp; chỉ so giữa các ô
  trong cùng nhóm, không so giữa nhóm.

### 5.5 Theo từng quan hệ (chỉ báo)

- Quan hệ có ≥ 100 bộ ba test: n, MRR mỗi ô (mean qua seed), Δ̄ của `depth_stats_only` − `no_depth` (cả ba bộ) và
  `box` − `depth_stats_only` (hai bộ VRD), kèm Δ_s từng seed; không phán quyết, không bootstrap.
- Bảng đầy đủ mọi quan hệ (kể cả < 100) và mọi cặp chỉ ở file `.json`.

### 5.6 P5.2–P5.5 (chốt điểm 6)

- P5.1: xong bằng thiết kế này (5.1, 5.2).
- P5.2 (bảng Δdepth 2 × 2): phần GeometryMMKG là bảng kết quả E3 (P6.0), đánh dấu "xem E3"; phần baseline sau E5.
- P5.3: đổi "SPATIAL / SEMANTIC" thành 4 nhóm; phần GeometryMMKG là E6; phần baseline sau E5 (khi đó thêm phần đọc rank
  baseline vào script).
- P5.4: **bỏ**. Mô hình chính trên MMSG (`depth_stats_only`) không có gate; E3 không có ô `gate`; C6 cho thấy gate
  không hơn trọng số cố định; log gate cần train lại, E6 chỉ đọc kết quả có sẵn. Thêm vào danh sách "Cắt bỏ" của P6.0.
- P5.5: ngoài phạm vi (chờ baseline).

### 5.7 Đầu vào, đầu ra, cách chạy (chốt điểm 7)

- Đầu vào: bản sao `geometry-e3/Spatial-*/` tải từ repo HF kết quả (`snapshot_download(...,
  allow_patterns=["geometry-e3/Spatial-*/*"], ignore_patterns=["*.pt"])`) vào scratchpad; dữ liệu v0 ở `data/` (lấy
  `relation_category.tsv`).
- `python scripts/e6_summary.py --root <geometry-e3> --data-root data [--datasets ...] [--n-boot 10000] [--out
  experiment_results/e6_summary]`; mặc định mọi bộ MMSG có thư mục dưới `--root`. Kiểm mọi file rank của một bộ cùng
  tập bộ ba (như `e3_summary.summarize`).
- Đầu ra markdown (in và ghi file) và json, giống E3. File đầu ra chỉ có số tổng hợp, không có đường dẫn máy.
- Bootstrap: 10.000 lần, seed bootstrap cố định như E3; với hiệu giữa hai phần (6.2) dùng mục 6.3.

### 5.8 Hiện trạng: đã có ai xem số theo nhóm chưa

Kiểm ngày 28/11/2026, trước khi tính bất cứ số nào của E6:
- Ô E3 của notebook chỉ hiện bảng `e3_summary.py`, không chia theo nhóm quan hệ; `metrics_*.json` của `train.py` không
  có số theo nhóm; trên HF, `geometry-e3/` không có file `.md` nào của `compute_metrics.py`. Vậy **chưa ai xem số theo
  nhóm của các ô E3**.
- Các lần chạy test cũ (`geometry-pilot/Spatial-VRD/{full,no_depth}`: thiết kế trước khi đóng băng; NativE trên
  Spatial-VRD) có thể đã đi qua `compute_metrics.py`, vốn in bảng theo nhóm. Người dùng không nhớ đã xem. Đó không phải
  ô E3 và không phải mô hình chính hiện tại; bài ghi nguyên trạng.

## 6. Cách đọc kết quả (đặt trước khi tính)

Chỉ MRR test chính dùng để phán quyết; thước đo phụ, phần đóng góp và bảng theo quan hệ chỉ báo. Ngưỡng 0,003.

### 6.1 Phán quyết một cặp trên một nhóm

Nguyên văn 6.1 của thiết kế E3 (`e3_summary.verdict`): 3 seed: "có" khi Δ̄ > 0,003, Δ_s > 0 ở cả 3 seed và khoảng tin
cậy 95 % loại 0 ở cả 3 seed (chiều âm tương tự); "bằng" khi |Δ̄| ≤ 0,003; còn lại "chưa rõ". 1 seed (VG): "có" khi |Δ| >
0,003 và khoảng tin cậy loại 0. Nhóm < 500 bộ ba và MISC: không phán quyết. Khoảng tin cậy nhóm nhỏ rộng hơn tổng, nên
"chưa rõ" sẽ nhiều hơn E3; báo nguyên trạng.

### 6.2 Câu hỏi box (chốt điểm 3; cặp `box` − `depth_stats_only`, hai bộ VRD)

Hai câu, cùng luật 6.1:
1. **Box có còn giúp ngoài BOX2D không:** phán quyết của Δ trên phần còn lại.
2. **Mức tăng có dồn vào BOX2D không:** phán quyết của hiệu D = Δ(BOX2D) − Δ(phần còn lại), với Δ_s, khoảng tin cậy
   theo 6.3.

Đọc mỗi bộ:

| Câu 1 | Câu 2 | Viết trong bài |
|---|---|---|
| có | có | Box tăng nhiều hơn ở BOX2D (một phần là học lại luật gán nhãn), nhưng vẫn giúp ngoài BOX2D |
| có | bằng / chưa rõ / có, âm | Mức tăng không dồn vào BOX2D; giới hạn của E2 yếu đi |
| bằng hoặc có, âm | (bất kỳ) | Mức tăng của box nằm ở BOX2D: dòng `box` chỉ đọc như tham chiếu oracle |
| chưa rõ | (bất kỳ) | Báo nguyên trạng, không kết luận |

Hai bộ cho cùng một dòng → kết luận theo dòng đó; khác dòng → "chưa nhất quán giữa hai bộ", báo từng bộ (quyết định của
người viết thiết kế, theo cách của C4 / E2b ở E3). VRD-Trans `depth_stats_only` là cận dưới, nên Δ của box trên bộ này
có thể bị phóng to; ghi kèm. GEOMETRIC so với phần ngoài GEOMETRIC tính cùng cách (D và Δ phần ngoài) nhưng chỉ báo,
không phán quyết, để câu hỏi chính chỉ có một phép thử đặt trước. Thước đo phụ (5.4) đọc kèm: nếu box học lại luật gán
nhãn, mức tăng ở BOX2D phải hiện ở MRR trong ảnh và đoán quan hệ, không ở `image_first`.

### 6.3 Bootstrap cho hiệu giữa hai phần

Viết cho BOX2D / phần còn lại; DEPTH-ORDER / ngoài DEPTH-ORDER (6.4) tính đúng như vậy, DEPTH-ORDER thay vai BOX2D (con
thứ nhất của `spawn(2)` cho DEPTH-ORDER).

Trong từng seed s: d = RR_A − RR_B theo bộ ba; D_s = mean(d trên BOX2D) − mean(d trên phần còn lại). Bootstrap phân
tầng: mỗi lần lấy mẫu lại có hoàn lại riêng trong BOX2D (n₁ bộ ba) và riêng trong phần còn lại (n₂), tính hiệu hai trung
bình; 10.000 lần, chia khúc như `e3_summary.bootstrap`. Mỗi (bộ, cặp, seed) dùng hai bộ sinh số riêng cho hai phần,
`np.random.SeedSequence(BOOT_SEED).spawn(2)` (con thứ nhất cho BOX2D, con thứ hai cho phần còn lại), mỗi bộ rút chỉ số
theo khúc giống hệt `e3_summary.bootstrap`; nhờ vậy kết quả không phụ thuộc cỡ khúc (quyết định của người viết thiết
kế, chốt trước khi tính). Khoảng tin cậy = phân vị 2,5 / 97,5. Phán quyết bằng `e3_summary.verdict` trên D_s và các
khoảng này.

### 6.4 Câu hỏi trước / sau (DEPTH-ORDER; sửa 29/11/2026)

Bốn phép thử, cùng luật 6.1; hiệu D theo 6.3 (DEPTH-ORDER so với ngoài DEPTH-ORDER):

| # | Cặp | Đo | Bộ |
|---|---|---|---|
| T1 | `depth_stats_only` − `no_depth` | Δ trên DEPTH-ORDER: depth (chưa có box) có giúp trước / sau không | VRD, VRD-Trans, VG (1 seed) |
| T2 | `depth_stats_only` − `no_depth` | D: phần lợi của depth có dồn vào trước / sau hơn phần còn lại không | VRD, VRD-Trans, VG (1 seed) |
| T3 | `box_grid9` − `box` | Δ trên DEPTH-ORDER: khi đã có box, depth có còn thêm gì ở trước / sau không | VRD, VRD-Trans |
| T4 | `box_grid9` − `box` | D: phần depth thêm vào box có dồn vào trước / sau không | VRD, VRD-Trans |

Báo kèm `box` − `depth_stats_only` trên DEPTH-ORDER (phán quyết 6.1, không có luật kết luận riêng): box có hơn depth cả ở
nơi box lẽ ra yếu nhất hay không.

**Câu trả lời chính là T3** (đúng câu người hướng dẫn hỏi: depth có thêm gì ngoài hình học 2D). Đọc mỗi bộ:

| T3 | T4 | Viết trong bài |
|---|---|---|
| có | có | Khi đã có box 2D, depth vẫn cải thiện quan hệ trước / sau, và phần depth thêm vào box tập trung ở đó |
| có | bằng / chưa rõ / có, âm | Khi đã có box, depth cải thiện quan hệ trước / sau, nhưng không nhiều hơn các quan hệ khác |
| bằng | (bất kỳ) | Ở quan hệ trước / sau, depth không thêm gì vào box 2D. Bài phải viết rõ: phần lợi của depth (C4) không nằm ở thứ tự trước / sau |
| có, âm | (bất kỳ) | Thêm depth vào box làm giảm quan hệ trước / sau; viết đúng như vậy |
| chưa rõ | (bất kỳ) | Báo nguyên trạng, không kết luận |

- Hai bộ VRD cho cùng một dòng → kết luận theo dòng đó; khác dòng → "chưa nhất quán giữa hai bộ", báo từng bộ (như 6.2).
- T1 / T2 đọc tương tự cho trường hợp chưa có box ("depth giúp trước / sau", "phần lợi dồn vào trước / sau"), trên ba bộ;
  VG 1 seed, bảng ghi "1 seed". Ba bộ khác nhau → báo từng bộ.
- **Thước đo phụ đọc kèm (5.4, chỉ báo):** E3 cho thấy phần depth thêm vào box chủ yếu nằm ở `image_first` (tìm đúng
  ảnh). Nếu T3 "có" mà Δ̄ MRR trong ảnh trên DEPTH-ORDER ≤ 0,003, câu trong bài thêm vế: "chủ yếu nhờ tìm đúng ảnh của cặp
  vật, không phải nhờ xếp đúng thứ tự trong ảnh". Đoán quan hệ trên DEPTH-ORDER báo kèm, không đổi câu kết luận.
- VRD-Trans `depth_stats_only` là cận dưới (E3 5.4): ghi kèm ở T1 / T2 của bộ này; T3 / T4 không bị ảnh hưởng (`box` và
  `box_grid9` đều đã hội tụ).

## 7. Ước lượng

Chỉ đọc file: khoảng 2 × 7 × 3 + 3 file rank (mỗi file vài MB) cộng file aux; bootstrap 10.000 lần trên tối đa 138 nghìn
bộ ba, khoảng 7 nhóm × 8 cặp × 3 seed × 2 bộ VRD + VG, vài phút trên laptop.

## 8. Ghi vào RESEARCH_PLAN (khi người dùng duyệt kết quả)

- P5.1: viết lại theo 5.1–5.2 (4 nhóm, BOX2D, DEPTH-ORDER, số bộ ba test), đánh dấu xong.
- P5.2, P5.3: như 5.6. P5.4: bỏ, ghi lý do; thêm vào "Cắt bỏ" của P6.0.
- P6.0: dòng E6 (thiết kế này, kết quả, phán quyết câu hỏi box và câu hỏi trước / sau T1–T4); C3, C4 (cột trạng thái) cập nhật theo kết quả; giới
  hạn của E2 (dòng "box gán tay ... học lại luật gán nhãn") cập nhật theo 6.2. Dòng RQ1 ở đầu file ("theo nhóm SPATIAL /
  SEMANTIC") sửa thành 4 nhóm.
- Ghi mục 5.8 (hiện trạng xem số) vào dòng E6.

## 9. Test (viết trước code)

Dữ liệu giả nhỏ theo kiểu `tests/test_e3_summary.py` (thư mục `geometry-e3` giả với `e3_cell.json`, metrics, file rank,
file aux; `relation_category.tsv` giả):
1. Chia nhóm: đúng nhóm theo `relation_category.tsv`; BOX2D / DEPTH-ORDER theo tên; tên không có ở bộ bị bỏ qua; nhóm con
   có quan hệ ngoài GEOMETRIC → lỗi; nhóm con rỗng → lỗi.
2. MRR nhóm và Δ nhóm đúng với số tính tay; phần đóng góp 4 nhóm cộng lại đúng Δ tổng.
3. Nhóm < 500 bộ ba và MISC: phán quyết "—".
4. Bootstrap hiệu: hiệu thật bằng 0 trên dữ liệu đối xứng → khoảng tin cậy chứa 0; hiệu lớn → loại 0; tất định theo
   seed bootstrap; số lần ít (ví dụ 200) cho kết quả giống hệt khi đổi cỡ khúc (nhờ hai bộ sinh số riêng, 6.3).
5. Luật câu hỏi box: mỗi dòng của bảng 6.2 với phán quyết giả; hai bộ khác dòng → "chưa nhất quán".
5b. Luật trước / sau (6.4): mỗi dòng của bảng T3 / T4 với phán quyết giả; hai bộ khác dòng → "chưa nhất quán"; vế "chủ
   yếu nhờ tìm đúng ảnh" xuất hiện đúng khi T3 "có" và Δ̄ trong ảnh ≤ 0,003; D của DEPTH-ORDER dùng con thứ nhất của
   `spawn(2)` cho DEPTH-ORDER.
6. Thước đo phụ: tính lại từ file aux khớp metrics JSON; file aux khác tập bộ ba → lỗi; metrics JSON không khớp → lỗi.
7. Bảng theo quan hệ: chỉ quan hệ ≥ 100 bộ ba trong markdown, đủ mọi quan hệ trong json.
8. `e3_summary.py` không đổi: `tests/test_e3_summary.py` vẫn qua.

## 10. Để người viết code tự quyết

Tên hàm phụ, định dạng bảng markdown, thứ tự cột, cấu trúc json, cách tổ chức code bootstrap phân tầng (miễn tất định và
đúng 6.3).
