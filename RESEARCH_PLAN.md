# Kế Hoạch Nghiên Cứu & Danh Sách Công Việc

**Cập nhật:** 25/12/2026 (E16: C2 với số hạng cặp phi tuyến trên FB15k-237-IMG và MKG-Y, "chưa nhất quán", C2 giữ, P6.0); 23/12/2026 (E14, E15 theo góp ý của thầy thứ hai 19/12: vì sao depth không giúp MMKG và vì sao phần chấm cặp phi tuyến tăng mạnh trên scene graph, P6.0); 05/12/2026 (góp ý người hướng dẫn 05/12, thêm E12 phần đóng góp của từng modality và E13 thông tin 3D, P6.0); 04/12/2026 (E11 FB15k-237-IMG 3 seed: C2 đứng được với DAV2; tune baseline bắt đầu trên Molab, tiến độ ở P4.0; B của MoMoK VRD-Trans, SNAG MKG-Y và FB15k-237-IMG; bảng giờ GPU tính lại; 03/12: E7 FB15k-237-IMG, Feature-TransE E3 Spatial-VRD và VRD-Trans, MoMoK lần 5–6, E11 FB tune; 02/12: E11 hai bộ VRD, E7 Spatial-VRD; trước đó 29/11: P6.0 sửa theo góp ý người hướng dẫn, thêm E6 trước / sau, E7, E8, E9). **Dữ liệu:** v0 (tag `v0` trên HF, mục P0). Mọi thí nghiệm chạy trên dữ liệu v0 và theo giao thức ở mục 4.

---

## 1. Câu hỏi nghiên cứu

| RQ | Câu hỏi | Bằng chứng cần có |
|---|---|---|
| **RQ1** | Depth có cần thiết cho MMKG không? Khi nào thì cần? | Δdepth trên ma trận 2×2 (mục 2); Δdepth theo nhóm quan hệ GEOMETRIC / POSSESSIVE / SEMANTIC / MISC, BOX2D, DEPTH-ORDER (E6) |
| **RQ2** | Nếu cần thì fuse Depth như thế nào? | So sánh các cách fusion trên **cùng một backbone**; phân tích hành vi gate |
| **RQ3** | Một mô hình có dùng được cho cả MMKG và MMSG không? | Hiệu năng trên cả hai loại đồ thị; giải thích vì sao baseline transductive không chuyển được sang MMSG |

**Giả thuyết chính:** Depth có ích khi các thực thể có chung không gian nhìn (MMSG), và gần như trung tính với MMKG khái niệm. Hiệu ứng này phụ thuộc vào **loại đồ thị**, không phụ thuộc vào **chế độ inductive/transductive**.

---

## 2. Thiết kế thí nghiệm

### 2.1. Đại lượng đo chính

> **Δdepth = Metric(có Depth) − Metric(không Depth)**, tính trong **cùng mô hình, cùng dataset, cùng chế độ đánh giá**.

Mọi kết luận về Depth phải dựa trên Δdepth. Không dùng kết quả "GeometryMMKG thắng baseline X" để kết luận về Depth.

### 2.2. Ma trận 2×2 tách hai yếu tố

| | Transductive | Inductive |
|---|---|---|
| **MMKG** (thực thể độc lập) | `FB15k-237-IMG` (chính); `MKG-Y` (phụ) | `FB15K-237-ind` (split của BLP, dùng trong CMR) |
| **MMSG** (chung không gian nhìn) | `Spatial-VRD-Trans` (đối chứng) | `Spatial-VRD`, `Spatial-VG` (chính) |

Kết quả kỳ vọng: Δdepth ≈ 0 ở hàng MMKG và Δdepth > 0 ở hàng MMSG, **ở cả hai cột**.

### 2.3. Vai trò từng dataset

| Dataset | Chế độ | Vai trò |
|---|---|---|
| FB15k-237-IMG | Transductive | Benchmark chính cho MMKG; benchmark chuẩn, so được với số trong paper (MKGformer và các bài sau); mọi baseline chạy nguyên bản |
| MKG-Y | Transductive | Bộ phụ cho MMKG. Ảnh chính thức của MMRNS phủ 96,5% thực thể; thuộc họ benchmark báo MRR nên so được với số công bố của NativE, SNAG, AdaMF-MAT, MyGO, MoMoK. Split giữ nguyên của MMRNS |
| FB15K-237-ind | Inductive | Ô MMKG × inductive. Split của BLP (Daza et al., 2021), được CMR (Zhao et al., SIGIR 2024) thêm ảnh và mô tả; 11.633 / 1.454 / 1.454 thực thể train / valid / test, thực thể valid và test chưa thấy khi train. Giao thức của CMR trùng giao thức mục 4 (xếp hạng đầy đủ, filtered, head + tail), nên so được với số công bố của CMR, MoSE-MI, BLP, StATIK |
| Spatial-VRD | Inductive | Benchmark chính cho MMSG |
| Spatial-VG | Inductive | Chứng minh khả năng mở rộng (1,44M thực thể) |
| Spatial-VRD-Trans | Transductive | **Đối chứng**: tách hiệu ứng inductive khỏi hiệu ứng Depth; baseline chạy nguyên bản |
| DB15K | — | Chỉ dùng cho P3.0b (tái lập NativE bằng đặc trưng gốc của tác giả). Không dùng cho thí nghiệm depth: không nguồn nào phát hành ảnh gốc |

**Không dùng** (lý do ghi trong bài): MKG-W (ảnh chính thức phủ tối đa khoảng 62%), WN18-IMG (19%), VTKG/VISTA (không phát hành ảnh gốc), các bộ gộp nhiều nguồn tự dựng (quan hệ không ghép được giữa nguồn, không so được với bài báo nào).

---

## 3. Mô hình và baseline

### 3.1. GeometryMMKG và các ablation (bắt buộc, chạy trên mọi dataset)

| Biến thể | Mục đích |
|---|---|
| Full (RGB + Depth + Text, gating) | Mô hình đề xuất (thiết kế ở đầu mục P2) |
| w/o Depth (RGB + Text) | Δdepth của chính mô hình |
| Fusion = concat | RQ2 |
| Fusion = mean(RGB, Depth) | RQ2 |
| Fusion = trọng số cố định (scalar học được) | RQ2: gating thích nghi có tốt hơn trọng số tĩnh không |
| + BBox geometry (tùy chọn) | Đối chứng: lợi ích đến từ Depth hay chỉ từ hình học 2D |
| Thiếu ảnh = vector hằng, không mặt nạ (dataset có thực thể thiếu ảnh) | Công bằng với baseline: tách lợi ích của cơ chế xử lý thiếu ảnh khỏi phần còn lại của mô hình |
| Bỏ RGB, bỏ text, chỉ text (E7; chỉ FB15k-237-IMG và Spatial-VRD) | Đặt đóng góp của depth cạnh RGB và text trong cùng mô hình chính |

### 3.2. Baseline

**Mức 1 (làm trước; 3 seed ở các ô chính):**

| Baseline | FB15k-237-IMG, MKG-Y | VRD-Trans | FB15K-237-ind, VRD / VG (inductive) | Δdepth? |
|---|---|---|---|---|
| NativE (Control / +D mean; +Dstat chỉ trên VRD-Trans) | Nguyên bản | Nguyên bản | Nguyên bản trên FB15K-237-ind và Spatial-VRD, 1 seed; không chạy VG | Có, tầng dữ liệu |
| SNAG (COLING 2025) | Nguyên bản | Nguyên bản | Như NativE | Có, tầng dữ liệu (chỉ +D mean) |
| MoMoK (ICLR 2025) | Nguyên bản | Nguyên bản | Như NativE | Chỉ +D mean, tầng dữ liệu (không thêm expert). +D concat không chạy được: số chiều gắn cứng theo tên dataset (P3.6) |
| MKGformer (SIGIR 2022) | Nguyên bản trên FB15k-237-IMG, 1 seed (bản giới hạn, 19/12/2026; FB15k-237-IMG là dataset gốc; so với số arXiv v5 đã sửa lỗi: H@1 0,256 · H@3 0,367 · H@10 0,504 · MR 221, paper không báo MRR). MKG-Y không chạy | Không chạy (bản giới hạn, 19/12/2026) | Không chạy; giải thích: entity-as-token, không inductive, không mở rộng tới 1,44M | Không: đọc ảnh thô, làm mốc tham chiếu |
| CMR (SIGIR 2024) | Không bắt buộc | Không bắt buộc | Nguyên bản trên FB15K-237-ind (số paper: MRR 0,371 · H@1 0,269 · H@10 0,567) và Spatial-VRD; VG không chạy (bi-encoder PLM + ViT trên 1,44M thực thể quá nặng) | Không: đọc ảnh thô, làm mốc tham chiếu. Code CMR bắt buộc mỗi thực thể có đúng một ảnh (tác giả tự crawl bù ảnh còn thiếu, P0.2); cách cấp ảnh cho thực thể thiếu ảnh quyết định ở P3.7 |
| Feature-TransE (RGB+Text / RGB+Depth+Text, MLP; trên 3 bộ MMSG thêm RGB+dstat+Text) | Có | Có | Có: baseline đơn giản cùng đặc trưng, cô lập đóng góp của Router | Có |

Δdepth giữa các mô hình được kiểm chứng trên NativE, SNAG, MoMoK, Feature-TransE và GeometryMMKG. MKGformer và CMR là mốc so sánh với mặt bằng chung của lĩnh vực, không có bản thêm depth.

**Cách cấp depth cho baseline (quyết định 28/11/2026, người dùng duyệt, sau E3 và trước mọi lần tune baseline):**
1. **Bỏ +D concat ở mọi ô** (NativE, SNAG, kể cả ô inductive). +D chỉ còn một dạng, **+D mean**, chung cho cả ba baseline. Lý do,
   không dựa trên số nào của baseline: C6 (cách gộp RGB với depth không quan trọng), E3 (vector depth "bằng" ngay cả trên MMSG),
   và MoMoK chỉ nhận được +D mean (P3.6). Các lần +D concat đã chạy (NativE config gốc trên FB15k-237-IMG và Spatial-VRD) giữ
   lại, chỉ báo như số phụ. Bài ghi vào giới hạn: lấy trung bình có thể làm loãng depth.
2. **Thêm +Dstat**, bản tương ứng với `depth_stats_only`: bảng RGB của Control nối 9 số grid9 (`ent_depth_stats.pt`, chuẩn hoá
   theo thực thể train có ảnh như Feature-TransE; thực thể không có số nhận 0, tức trung bình, khớp quy tắc thiếu ảnh 1), không
   kèm vector depth. Tune riêng như mọi cách cấp khác. Chạy trên: **NativE ở VRD-Trans**; **Feature-TransE ở Spatial-VRD,
   VRD-Trans và Spatial-VG** (P3.1).
3. Không chạy +Dstat cho SNAG, MoMoK (khoảng 60–180 giờ GPU), và không chạy ở ô inductive cho baseline có embedding ID (C1: mô
   hình đã thất bại ở đó, Δ không có nghĩa). MKGformer và CMR đọc ảnh thô, không cấp được ở tầng dữ liệu.
4. **Luật đọc (đặt trước, người dùng duyệt 28/11/2026, trước mọi lần chạy):** phán quyết từng cặp trên từng bộ theo luật E3
   (`e3_summary.verdict`: ngưỡng 0,003, mọi seed cùng dấu, khoảng tin cậy bootstrap của từng seed không chứa 0; 1 seed: |Δ| > 0,003
   và khoảng tin cậy không chứa 0). Kết luận chỉ xét **Spatial-VRD và Spatial-VRD-Trans** (3 seed); Spatial-VG (1 seed) chỉ báo
   phán quyết, như `read_c3` của GeometryMMKG.
   - **+Dstat − Control (`depth_stats_only` − `no_depth`):** hai bộ đều "có" → C3 có thêm Feature-TransE. Có bộ nào "có (âm)" → 9 số
     làm Feature-TransE kém đi; bài ghi C3 chỉ cho GeometryMMKG, báo nguyên trạng. Còn lại ("bằng", "không rõ", một bộ "có" một bộ
     không) → không bác bỏ C3, báo nguyên trạng (lý do khả dĩ: cách cấp ở tầng dữ liệu, 9 số cạnh 768 chiều).
   - **Vector depth khi đã có 9 số (`depth` − `depth_stats_only`):** hai bộ đều "có" → bài ghi vector depth giúp Feature-TransE; vế
     "vector depth không giúp" của C3 không mở rộng sang họ này. Còn lại → vế đó không bị bác bỏ.
   - **NativE +Dstat** (khi chạy): cùng luật cho cặp `dstat` − `control`, chỉ trên Spatial-VRD-Trans, nên một bộ "có" là đủ cho nhánh "có".
5. **Luật đọc +D mean − Control của baseline (đặt trước mọi lần tune, người dùng duyệt 03/12/2026; thiết kế mục 6):** phán quyết từng
   cặp trên từng bộ theo cùng luật E3 (`e3_summary.verdict`). Tính trên MMKG, cho từng baseline riêng, trên FB15k-237-IMG (3 seed)
   và MKG-Y (1 seed):
   - Có bộ "có" (dương) → depth giúp baseline đó trên bộ ấy; C2 viết lại cho đúng phạm vi, báo nguyên trạng.
   - Không bộ nào "có" (dương) và không bộ nào "chưa rõ" (mỗi bộ "bằng" hoặc "có (âm)") → C2 có thêm họ mô hình này; bộ "có (âm)"
     ghi riêng (depth làm baseline kém đi).
   - Còn lại (có bộ "chưa rõ", không bộ nào "có" dương) → không bác bỏ C2, báo nguyên trạng.
   - Trên Spatial-VRD-Trans: +D mean − Control chỉ báo (C3 nói vector depth không giúp; lấy trung bình RGB với depth có thể làm
     loãng, ghi giới hạn như điểm 1). NativE +Dstat − Control: luật ở điểm 4. So sánh giữa các baseline, hay giữa baseline với
     GeometryMMKG, chỉ báo, không phán quyết. Script: `scripts/baseline_tune_summary.py` (bảng tune), `scripts/e5_summary.py` (luật này).

**Mức 2 (chỉ làm nếu còn GPU; 1 seed):** AdaMF-MAT (COLING 2024; sinh vector đối kháng cho modality thiếu), IKRL và TBKGC (đã có sẵn trong `baselines/NativE/mmkgc/module/model/`), BLP-TransE (mốc chỉ dùng text cho FB15K-237-ind). MyGO lên mức 2 nếu code tách token đã được phát hành.

**Chỉ trích số từ paper, không chạy lại** (ghi lý do một dòng trong bài): RSME, TransAE, VBKGC, OTKGE, IMF, QEB, VISTA, LAFA, SGMPT, MyGO (nếu không lên mức 2), MCKGC (không có code hoặc không đưa depth vào được); KICGPT, MKGL, K-ON, GLTW, ELMM (dùng LLM, ngoài ngân sách tính toán); GraIL, NBFNet, ULTRA (thuần cấu trúc, không dùng modality); StATIK, StAR, kNN-KGE (chỉ dùng text; số trên FB15K-237-ind lấy từ CMR).

**Lưu ý so số với paper:** hai họ benchmark tách biệt. Họ FB15k-237-IMG (MKGformer, RSME, SGMPT, LAFA, ELMM) thường chỉ báo Hits@k và MR. Họ DB15K / MKG-W / MKG-Y của MMRNS (NativE, SNAG, AdaMF-MAT, MyGO, MoMoK) báo MRR. Khi đối chiếu số paper chỉ so cùng dataset và cùng metric. Trên MKG-Y, baseline gốc dùng đặc trưng của tác giả còn mình dùng đặc trưng DINOv2 (tiêu chí 4 của P3.0), nên số của mình có thể lệch số paper; phần tái lập với đặc trưng gốc nằm ở P3.0 tiêu chí 1.

**Thiếu ảnh (xử lý ở tầng dữ liệu, không sửa kiến trúc baseline).** Depth suy ra từ RGB nên thực thể thiếu ảnh thì thiếu cả RGB lẫn depth. Không bỏ thực thể, không suy đoán bù.
1. **Baseline dùng bảng đặc trưng (NativE, SNAG, Feature-TransE, ...):** dùng chung một bảng đặc trưng; mọi thực thể thiếu ảnh nhận **cùng một vector hằng** = trung bình đặc trưng của các thực thể có ảnh (tính trên thực thể train, riêng cho RGB và depth). Nhiều ảnh cho một thực thể: lấy trung bình đặc trưng DINOv2. Không sửa code mô hình: lớp chiếu học được biến vector hằng `c` thành `Wc + b`, gần tương đương một vector "thiếu" học được.
2. **Không dùng vector ngẫu nhiên riêng cho từng thực thể** (cách hay gặp trong các bộ MMKG): ở chế độ transductive nó đóng vai trò embedding theo ID miễn phí, và bản có depth nhận thêm một bảng ID như vậy, làm Δdepth dương giả. Ngoại lệ duy nhất là cơ chế có sẵn trong code gốc của baseline (SNAG đọc `missing.json` trên bộ MKG, P3.0d), vì quy tắc P3 giữ nguyên code gốc.
3. **Baseline đọc ảnh thô (MKGformer, ...):** giữ nguyên cách gốc (MKGformer: ảnh toàn 0 cho thực thể thiếu ảnh, chọn ngẫu nhiên tối đa 7 ảnh chia 1 chính / 3 phụ / 3 RCNN).
4. **GeometryMMKG:** mặt nạ có/không + một vector "thiếu" học được thay cho phần thị giác (RGB và depth) của thực thể thiếu ảnh (P2.6). Đây là **thiết kế của mô hình đề xuất**, không phải quy tắc chung. Kèm ablation dùng cùng vector hằng như baseline, không mặt nạ (mục 3.1), để phần chênh lệch với baseline không bị quy cho cách xử lý thiếu ảnh.

Δdepth (RQ1) không bị ảnh hưởng bởi lựa chọn này vì luôn so trong cùng một mô hình: bản có và không có depth thiếu ở cùng thực thể và được xử lý như nhau.

**Baseline ở ô inductive:** NativE, SNAG, MoMoK chạy nguyên bản: thực thể chưa thấy giữ embedding ID ngẫu nhiên, chỉ phần đặc trưng mang thông tin. Không viết bản "feature-only" (thay embedding ID bằng MLP của đặc trưng là sửa kiến trúc). Mọi baseline giữ kiến trúc gốc; depth chỉ vào ở tầng dữ liệu (quy tắc ở P3).

---

## 4. Giao thức đánh giá thống nhất

1. **Filtered link prediction**, xếp hạng **cả head và tail**, lấy trung bình.
2. Không gian ứng viên = toàn bộ `entity2id` (N), không dùng type constraint. FB15K-237-ind cũng vậy: ứng viên gồm cả thực thể đã thấy và chưa thấy, đúng như CMR.
3. Filter set = train ∪ valid ∪ test (toàn bộ triplet đúng).
4. Bằng điểm: rank = 1 + số ứng viên có điểm *tốt hơn hẳn* (giống OpenKE), cho mọi mô hình. **Sẽ đổi (E7, duyệt
   29/11/2026):** GeometryMMKG dùng rank = 1 + #(cao hơn hẳn) + #(bằng) / 2, "bằng" = biểu diễn đã gộp giống hệt từng bit
   với đáp án, như CMR.diff / MoMoK.diff; các lần E3 được kiểm lại theo quy tắc mới. Baseline đổi ở E5.
5. Metric: MRR, MR, Hits@1/3/10.
   - **Thước đo phụ trên MMSG (E1, P6.0)**, chỉ để báo, không dùng chọn checkpoint: xếp hạng trong cùng ảnh (ứng viên
     là các thực thể cùng ảnh với thực thể đã biết; cùng filter và quy tắc bằng điểm; MRR, H@1, H@3, số ứng viên) và
     đoán quan hệ (h, ?, t) trên mọi quan hệ (filtered; MRR, H@1, H@5). Baseline chỉ có file rank toàn cục nên chỉ có
     cận dưới của thước đo trong ảnh (hạng trong ảnh ≤ hạng toàn cục) và không có đoán quan hệ. Thực thể đã biết (h
     khi đoán đuôi, t khi đoán đầu) vẫn là ứng viên như ở thước đo chính; báo thêm tỉ lệ nó vượt đáp án và bản bỏ nó
     khỏi ứng viên.
6. **Mọi mô hình dump rank theo từng triplet** ra `ranks_<model>_<dataset>.csv` (`h, r, t, rank_head, rank_tail`). **Một script chung duy nhất** (`scripts/compute_metrics.py`) tính metric và phân tích theo nhóm quan hệ.
7. Chọn checkpoint theo MRR trên valid, đánh giá trên test một lần.
8. Seed cố định (42), chạy **3 seed (42, 43, 44)** cho các cấu hình chính và báo mean ± std.
   - **Cấu hình chính** = các cặp có Depth / không Depth của mỗi mô hình trên FB15k-237-IMG, FB15K-237-ind, Spatial-VRD và VRD-Trans (các ô dùng để kết luận Δdepth).
   - **Chỉ 1 seed (42):** kiểm tra tái lập paper (P3.0b), ablation fusion phụ (RQ2) nếu thiếu GPU, MKG-Y, Spatial-VG, và baseline ở ô inductive.
   - Lý do: khoảng tin cậy bootstrap chỉ phản ánh dao động do mẫu test, không phản ánh dao động do huấn luyện.
9. Ghi rõ trong bài: VG validation dùng tập con 5.000 mẫu (GeometryMMKG).
10. Với dataset có thực thể thiếu ảnh: báo trên test đầy đủ, kèm bảng chia nhóm theo số đầu bộ ba có ảnh (cả hai / một / không). Nhóm **"không"** là đối chứng âm: Δdepth ở đó phải xấp xỉ 0. Chỉ kết luận từ nhóm "không" khi nhóm đủ lớn: FB15k-237-IMG chỉ có 14 triplet test ở nhóm này, MKG-Y chỉ có 2 (P0.1, P0.3), nên nhóm so sánh chính là nhóm "một" (FB15k-237-IMG: 1.247 triplet). **Đối chứng che ảnh (quyết định 27/11/2026, người dùng duyệt, trước khi có số test; thiết kế E3 mục 5.8 và 6.4):** đánh giá lại checkpoint E3 của 3 bộ MMKG (`no_depth`, `fixed`, mọi seed) trên test với mask = 0 cho **toàn bộ** bảng thực thể (mọi thực thể dùng `v_miss`; che riêng hai đầu thì đáp án mất ảnh còn ứng viên khác vẫn có, hạng bị kéo xuống giả tạo), `scripts/e3_mask_eval.py`. Δ_mask = `fixed` − `no_depth`; phán quyết theo luật E3 (mục 6.1 của thiết kế) không phải "có" thì đối chứng sạch, ngược lại Δdepth trên test đầy đủ của bộ đó phải đọc so với Δ_mask. Chỉ đổi cách đánh giá, không đụng dữ liệu, đặc trưng, huấn luyện hay việc chọn checkpoint; bài ghi rõ test được đánh giá thêm lần này và MRR tuyệt đối khi che không có nghĩa (đầu vào lệch phân phối lúc train). FB15k-237-IMG báo thêm Δdepth trên thực thể vật lý so với thực thể trừu tượng (ảnh Bing của khái niệm trừu tượng ít mang thông tin hình học).

---

## 5. Danh sách công việc

### P0. Dữ liệu v0

Sáu bộ, mỗi bộ một repo HF public, tag `v0`; cấu trúc file, lệnh dựng lại và đặc trưng ở `data/README.md`, thẻ dataset ở `hf_cards/`. Mọi lệnh dựng lại cho kết quả giống hệt từng byte.

| Dataset | Train / Valid / Test | Thực thể | Quan hệ | Nguồn |
|---|---|---:|---:|---|
| FB15k-237-IMG | 272.115 / 17.535 / 20.466 | 14.541 | 237 | split + văn bản KG-BERT, ảnh MKGformer |
| FB15K-237-ind | 215.082 / 42.164 / 52.870 | 14.541 | 237 | split BLP; văn bản, ảnh, `entity2id` của FB15k-237-IMG |
| MKG-Y | 21.310 / 2.665 / 2.663 | 15.000 | 28 | split, ảnh, mô tả chính thức của MMRNS; id của NativE |
| Spatial-VRD | 76.959 / 8.571 / 21.486 | 93.809 | 52 | `sg_dataset` của VRD + `relation_review.tsv` |
| Spatial-VRD-Trans | 77.083 / 8.550 / 21.383 | 93.809 | 52 | chia lại Spatial-VRD, phân tầng theo quan hệ |
| Spatial-VG | 319.069 / 26.372 / 137.984 | 1.441.984 | 50 | VG150-curated `no_part_whole` (`VG-SGG.h5`) |

- [x] **P0.1 FB15k-237-IMG** (`scripts/build_fb15k237_img.py`).
  - Split KG-BERT giữ nguyên (`dev.tsv` thành `valid.txt`), giống hệt bản trong `baselines/MKGformer/MKG/dataset/FB15k-237/`; không trùng, không rò rỉ sang train; valid có 8 và test có 29 thực thể không xuất hiện trong train (đặc điểm của split chuẩn, giữ nguyên). `entity2id` / `relation2id` theo thứ tự `entities.txt` / `relations.txt`. Văn bản: `entity2text.txt` (tên ngắn), `entity2textlong.txt` (26 thực thể không có mô tả dài thì dùng tên ngắn), `relation2text.txt`.
  - Ảnh: kho ảnh MKGformer (Google Drive id `197c4fCLVC6F7sCBqZIDwm5tjWeGJnZ5-`, `data/raw/fb15k237/fb15k_wn18_images.zip`, 3,03 GB), `image_index.tsv` (`entity \t zip member \t status`), 146.019 ảnh, đọc được hết.
  - **Ảnh giữ chỗ** (không thể hiện gì về thực thể: icon ảnh hỏng dùng chung cho 510 thực thể, "image no longer available", ảnh trắng/đen hoặc 1×1, thumbnail mặc định của MTV, Vimeo, timeanddate.com) vẫn nằm trong index, chỉ được đánh dấu. Ba luật: (1) md5 thuộc danh sách đã duyệt bằng mắt `scripts/fb15k237_image_placeholders.tsv` (59 hash; đã duyệt mọi md5 dùng chung cho ≥3 thực thể, 200 ảnh gần trùng nhất, mọi ảnh có std RGB 1–8); (2) dHash cách một mẫu trong danh sách ≤2 bit (chỉ dùng mẫu có std ≥10); (3) gần một màu (std RGB <3). 21 thực thể màu (đuôi của quan hệ `*/colors`, như Maroon) được miễn luật 1 và luật 3. Kết quả: 1.541 ảnh giữ chỗ (1,06%).
  - Độ phủ: **14.292 / 14.541 thực thể (98,29%)** có ít nhất một ảnh thật; 1–48 ảnh mỗi thực thể (trung vị 10). Test chia theo số đầu bộ ba có ảnh: cả hai 19.205 / một 1.247 / không 14.
- [x] **P0.2 FB15K-237-ind** (`scripts/build_fb15k237_ind.py`).
  - Nguồn: bản lưu trên Zenodo (record 4501273, `FB15k-237.tar.gz`, md5 khớp; link surfdrive trong README của BLP đã chết). Split `ind-*.tsv` giống hệt từng byte với `data/FB15k237_ind/` trong repo CMR.
  - Khớp Table 1 của CMR (11.633 / 215.082; 1.454 / 42.164; 1.454 / 52.870; 237 quan hệ). Thực thể train / valid / test không giao nhau; triplet train chỉ chứa thực thể train; quan hệ ở valid và test đều có trong train. Gộp ba split được đúng 310.116 triplet của FB15k-237.
  - Dùng chung `entity2id`, `relation2id`, văn bản và `image_index.tsv` với FB15k-237-IMG, nên đặc trưng dùng chung được (điền lại vector hằng theo train của bộ này, P0.7). Kèm `{train,valid,test}_entities.txt`.
  - Cấu trúc test: 27.801 triplet chỉ có đầu là thực thể mới, 22.536 chỉ có đuôi, 2.533 có cả hai; 962 thực thể valid xuất hiện trong test. BLP và CMR xếp hạng test trên toàn bộ 14.541 thực thể.
  - Ảnh: 98,14% thực thể test có ảnh. Test chia theo số đầu có ảnh: cả hai 49.338 / một 3.494 / không 38.
  - **Khác CMR về ảnh:** CMR dùng một ảnh "tốt nhất" mỗi thực thể (`fb15k_best_img.pickle`, không có trong repo) và tự crawl bù ảnh cho thực thể thiếu (bộ ảnh để trên BaiduNetDisk). Mình dùng kho MKGformer và không bù ảnh (mục 3.2); ghi rõ khi so với số paper.
- [x] **P0.3 MKG-Y** (`scripts/build_mkgy.py`).
  - Split, ảnh (`MKG-Y_img.zip`, 6,3 GB) và mô tả chính thức trong Drive của MMRNS (folder `1sFC-P9RKnikqNXjmLcj0IX7x5zvRs-Yj`, về `data/raw/mmrns_official/`). Ánh xạ qua `entity2id` / `relation2id` của NativE thì trùng `baselines/NativE/benchmarks/MKG-Y/` cả thứ tự; giữ id của NativE để đặc trưng gốc của tác giả khớp dòng. Không trùng, không rò rỉ sang train; valid có 371, test có 352 thực thể không xuất hiện trong train (split gốc, giữ nguyên).
  - Ghép thư mục ảnh với thực thể (tên thư mục bị Windows sửa): trùng y nguyên 14.244, trùng sau chuẩn hoá Windows 222, trùng sau khi chỉ giữ chữ và số 15; mỗi tầng chỉ nhận khi ra đúng một thực thể chưa ghép (`image_folder_match.tsv`).
  - Ảnh: 43.353 file, 3 file không đọc được, 79 bản trùng trong cùng thực thể, 7 khung gần một màu; đã duyệt bằng mắt mọi md5 dùng chung cho ≥2 thực thể và mọi ảnh có std RGB <12, không có ảnh giữ chỗ nào khác (`scripts/mkgy_image_placeholders.tsv` rỗng).
  - **Độ phủ 14.481 / 15.000 thực thể (96,54%)**, 1–3 ảnh mỗi thực thể. Test chia theo số đầu có ảnh: cả hai 2.496 / một 165 / **không 2**.
  - Văn bản: `entity2textlong.txt` là mô tả MMRNS (12.316 thực thể), 2.684 thực thể còn lại dùng tên; `entity2text.txt` là tên.
- [x] **P0.4 Spatial-VRD** (`scripts/build_vrd_relation_review.py`, `scripts/clean_splits.py`, đọc JSON gốc qua `scripts/vrd_raw.py`).
  - Annotation dạng tự do trong `sg_dataset` (1.310 predicate gốc), không phải bản 70 predicate của Lu et al. 2016. Predicate được gán vào **cùng bộ từ vựng với Spatial-VG** (50 predicate curated) cộng các nhãn riêng của VRD (`left of`, `right of`, `touching`, `around`, `taller than`, `larger than`, `facing`, `pulling`, `cutting`): **52 quan hệ**, loại 1,0% triplet, đảo chiều 115 triplet bị động. Luật làm việc trên từ (không so chuỗi con) để giữ thông tin hướng. Bảng ánh xạ: `data/Spatial-VRD/relation_review.tsv`; các dòng cần duyệt đang theo đề xuất mặc định (cột `needs_review`).
  - **Loại triplet tự nối** (chủ thể và đối tượng là cùng một box), cùng quy tắc với bước tiền xử lý VG150 của Xu et al. (CVPR 2017, `data_tools/vg_to_roidb.py`: "sub and obj can't be the same box"), được VG150-curated giữ nguyên. Trong JSON gốc của VRD có 431 quan hệ như vậy (train 347, test 84), chữ đi kèm ghi hai vật khác nhau (ví dụ "man wearing jacket" với `objects: [7, 7]`), tức lỗi chỉ số; sau khi gán nhãn còn 391 (bỏ ngày 21/11/2026, sau bước chia valid theo ảnh nên ảnh của mỗi split không đổi). Lý do bỏ cả ở train: mô hình có quan hệ gần phép đồng nhất (RotatE) xếp hạng 1 các triplet này mà không cần học gì (NativE v0 trước khi sửa: toàn bộ H@1 đến từ 77 triplet tự nối của test). FB15k-237-IMG / FB15K-237-ind giữ nguyên các triplet tự nối của split chuẩn để so được với số công bố.
  - Loại triplet trùng trong từng split; không có triplet valid/test nằm trong train. Test = ảnh test gốc của VRD; valid = 10% số ảnh train (chia theo tiền tố `image_id`), nên 100% thực thể valid/test chưa thấy trong train.
  - 4.999 / 5.000 ảnh: ảnh test `4392556686_44d71ff5a0_o.gif` (ảnh duy nhất dạng GIF; 23 object, 23 relationship) không có thực thể nào trong `entity2id`, nên test có 999 ảnh.
- [x] **P0.5 Spatial-VG** (`scripts/clean_splits.py --vg-h5`).
  - Từ **VG150-curated, biến thể `no_part_whole`** (Neau et al., ICCVW 2023, repo `Maelic/VG_curated`), **không phải VG150 chuẩn** (Xu et al., 2017). File H5 và dicts ở `data/Spatial-VG/`. Dùng **split chính thức theo ảnh của H5**; loại triplet trùng trong từng split.
- [x] **P0.6 Spatial-VRD-Trans** (`scripts/make_transductive_split.py --stratify relation`).
  - Chia lại Spatial-VRD thành transductive: 0 thực thể valid/test chưa thấy trong train. Phân tầng theo quan hệ để phân bố nhóm quan hệ khớp Spatial-VRD (GEOMETRIC train/test 70,3/70,5%, POSSESSIVE 25,1/24,9%; Spatial-VRD 70,4/70,3%); không phân tầng thì triplet POSSESSIVE (hay dính thực thể bậc 1) ít được tách ra và test lệch về GEOMETRIC.
- [x] **Nhóm quan hệ** (`relation_category.tsv` ở mỗi bộ MMSG): GEOMETRIC / POSSESSIVE / SEMANTIC / MISC, dùng cho P5. Đã đối chiếu với Neural Motifs (Table 1): paper chỉ cho ví dụ, số lớp và tỉ lệ của từng nhóm, không công bố danh sách đầy đủ. Bảng của mình khớp mọi ví dụ trong paper, nhưng phải trình bày là *phân loại của chúng tôi theo định nghĩa của Zellers et al.*, kèm bảng đầy đủ ở phụ lục. Chi tiết sai lệch ghi trong `scripts/build_vrd_relation_review.py`.
- [x] **P0.7 Đặc trưng** (`scripts/extract_features.py`): xong cả 6 bộ; Spatial-VG chạy trên Molab (`notebooks/extract-vg-features.py`, 18/11/2026).
  - RGB: **DINOv2 ViT-B/14** (`facebook/dinov2-base`, `pooler_output`, 768 chiều, đóng băng, không có lớp chiếu). Depth: ZipDepth (384 px) → bản đồ float, min-max theo từng ảnh → cắt theo box bằng `roi_align` → cùng DINOv2. Text: RoBERTa-base, trung bình token theo mask, `entity2textlong.txt` nếu có, tối đa 512 token (bị cắt: FB15k-237 24, MKG-Y 154, VRD 0). Bản đồ depth giữ dạng float từ đầu đến cuối và mọi bộ mã hoá đều là mạng pretrained, không có lớp khởi tạo ngẫu nhiên.
  - MMKG (chế độ `kg`): đọc `image_index.tsv`, chỉ ảnh `ok`; đặc trưng thực thể = trung bình các ảnh, RGB và depth tính riêng. Scene graph: một box mỗi thực thể; box nằm hẳn ngoài ảnh (lỗi chú thích, VRD 2 box) tính là thiếu ảnh.
  - Thực thể thiếu ảnh nhận **một vector hằng** = trung bình đặc trưng các thực thể train có ảnh (riêng RGB, depth; `ent_fill.pt`), kèm `ent_img_mask.pt`. Không lưu bảng thô riêng: GeometryMMKG thay đúng các dòng có mặt nạ 0 bằng vector học được. Lệnh `fill` điền lại theo train của bộ khác cùng `entity2id` (FB15K-237-ind từ FB15k-237-IMG, VRD-Trans từ VRD).
  - Bảng cho baseline (+D ở tầng dữ liệu): `ent_rgb_depth_mean_emb.pt` (768) và `ent_rgb_depth_concat_emb.pt` (1536); không xuất cho Spatial-VG (baseline không chạy VG; bảng concat khoảng 8,9 GB).
  - VG chạy trên Molab (RTX PRO 6000 96 GB, batch DINOv2 1024 / ZipDepth 64, 44 phút cho 105.814 ảnh); ZipDepth là bản sao trong repo (upstream commit `91f3fd21`, md5 checkpoint khớp); kết quả đẩy lên HF dưới dạng pull request, duyệt rồi merge. Ảnh VG lấy từ bản sao private `callmezuy/vg-images-raw` (chép nguyên 3 file zip từ máy, đúng kích thước gốc), vì Stanford chỉ cho tải khoảng 1 MB/s. 6 box (ảnh số 5763) nằm hẳn ngoài ảnh, tính là thiếu ảnh.
  - Hiệu năng RTX 3050 4 GB: batch DINOv2 64 (175 ảnh/s); RoBERTa với mô tả 512 token giữ khoảng 2 GB bộ nhớ đệm, phải `empty_cache` trước bước ảnh. Thời gian: VRD 20 phút, MKG-Y 22 phút, FB15k-237 43 phút.
  - Chất lượng (`scripts/feature_quality.py`, chỉ trên thực thể có ảnh; probe hồi quy logistic, 80/20):

    | Dataset | Thiếu ảnh (điền) | Cosine TB RGB / depth / text | Probe RGB / depth / text (đa số) | 10-NN depth ∩ RGB (ngẫu nhiên) |
    |---|---|---|---|---|
    | FB15k-237-IMG | 249 | 0,18 / 0,61 / 0,95 | 63,0 / 57,4 / 82,7% (31,7%; 30 kiểu top-50 của BLP) | 15,4% (0,07%) |
    | MKG-Y | 519 | 0,17 / 0,48 / 0,94 | không có nhãn | 9,1% (0,07%) |
    | Spatial-VRD | 2 | 0,07 / 0,38 / 0,96 | 40,3 / 11,7 / 98,8% (4,5%; 543 lớp vật thể) | 3,7% (0,01%) |
    | Spatial-VG | 6 | 0,07 / 0,35 / 0,99 | 40,1 / 13,6 / 100% (8,2%; 150 lớp vật thể) | 1,5% (0,005%) |

    Text VRD gần 100% vì mô tả chứa tên lớp; text VG **chính là** tên lớp (150 chuỗi khác nhau), nên probe text = 100% và cần nói rõ trong bài. **Lưu ý cho RQ1:** ở FB15k-237, depth của ảnh web đoán kiểu thực thể gần bằng RGB (57% so với 63%): depth toàn ảnh mã hoá cả "thể loại ảnh" (chân dung, bản đồ, logo), không chỉ hình học, nên Δdepth > 0 ở MMKG không tự động là bằng chứng về thông tin hình học; cần đối chứng (ví dụ depth xáo trộn giữa các thực thể cùng kiểu) khi phân tích.
- [x] **P0.8 Phát hành v0 trên HF** (`scripts/publish_hf.py`, thẻ ở `hf_cards/`).
  - Tag `v0` (public): `callmezuy/fb15k237-img`, `callmezuy/fb15k237-ind`, `callmezuy/mkg-y`, `callmezuy/spatial-vrd`, `callmezuy/spatial-vrd-trans`, `callmezuy/spatial-vg` (đặc trưng merge từ PR #1 sau khi kiểm tra kích thước, mặt nạ, vector điền, log; tag 18/11/2026).
  - Private: `callmezuy/vg-images-raw` (ảnh VG gốc, chỉ để notebook tải nhanh; không gắn tag).
  - Thống kê: `experiment_results/dataset_stats.md` (`scripts/dataset_stats.py`, kiểm tra chi tiết từng bộ); bảng kiểu paper T1–T7 (tổng quan, modality, cấu trúc đồ thị, mức inductive, scene graph, nhóm quan hệ, đối chiếu số công bố) ở `experiment_results/dataset_tables.{md,tex}` (`scripts/dataset_tables.py`, 19/11/2026).

### P1. Hạ tầng đánh giá

- [x] **P1.1** `core/models/evaluation.py`: xếp hạng cả head và tail, trả về dict (MRR/MR/Hits gộp hai chiều + từng chiều), `return_ranks`, `save_ranks()`. Kiểm tra bằng `tests/test_evaluation.py` (so với brute-force). **Sửa 19/11/2026:** điểm đáp án đúng (cộng trực tiếp) và điểm ứng viên (`torch.cdist`) lệch nhau ở chữ số cuối, nên đôi khi đáp án đúng bị đếm là "tốt hơn chính nó" (rank +1); thực thể bị lọc cũng có thể bị đếm lệch. Nay đáp án đúng và các thực thể bị lọc bị loại ngay trong phép so sánh. Ảnh hưởng (Spatial-VRD, lần chạy thử): khoảng 16% bộ ba test có rank +1, MRR bị báo thấp khoảng 0,012–0,015. Thêm test mô hình phụ thuộc quan hệ, test này bắt được lỗi. Baseline không bị: `Tester` / `ValidSelector` của NativE, SNAG lấy điểm đáp án đúng từ chính mảng điểm ứng viên.
- [x] **P1.2** `core/reproducibility.py` (`set_seed`, `seed_worker`); `scripts/train.py` dùng `SEED = 42` và lưu `ranks_geometry_<ds>_seed<SEED>_test.csv`.
- [x] **P1.3** `scripts/compute_metrics.py`: metric tổng, theo nhóm (`relation_category.tsv`), theo từng quan hệ; `--reference` cho ΔMRR với khoảng tin cậy bootstrap ghép cặp. (Chưa xuất LaTeX.)
- [x] **P1.4** NativE `Tester.run_link_prediction(rank_file=...)` + tham số `-rank_file`; in metric Python cạnh metric C++ để đối chiếu. Đã kiểm tra với lib giả theo đúng luật OpenKE; **cần xác nhận hai bộ số khớp nhau ở lần chạy thật đầu tiên**.
- [x] **P1.5** SNAG: giống NativE. MKGformer (submodule upstream): `scripts/patch_mkgformer.py`, ghi rank khi đặt `MKG_RANK_FILE`, rank theo luật đếm chặt (MKGformer gốc dùng argsort nên khi bằng điểm thì xếp tùy ý).
- [x] **P1.6** Bảng thực thể đã fuse được giữ trên GPU nếu chiếm < 50% VRAM trống (`keep_on_gpu=None`), ngược lại để trên CPU.
- [ ] **P1.7** Đánh giá cả head và tail trên VG (138K triplet × 1,44M thực thể × 2 chiều) rất nặng; đo thời gian trên Molab trước khi chạy P4.4.

### P2. Mô hình đề xuất

**Thiết kế (quyết định 18/11/2026).** Thực thể = hàm của đặc trưng đóng băng (text t, RGB x, depth z), không có embedding theo ID, nên cùng một mô hình chạy ở cả bốn ô 2×2. (1) Gộp RGB–depth thành vision v theo `fusion_mode` (P2.1). (2) Thực thể thiếu ảnh: v ← một vector học được `v_miss` (P2.6). (3) Cổng text–vision: u = W_v v, g = σ(W_tg[t; u]), h = LN(t + Dropout(g ⊙ u)) / √d (P2.3). LN không có gain/bias học được, nên mọi thực thể có chuẩn L2 bằng 1 như TransE gốc (quyết định 19/11/2026): với gain học được, mô hình tự co/giãn cả không gian, làm margin và nhiệt độ đổi ý nghĩa trong lúc train (đo trên Spatial-VRD: khoảng cách tới đáp án đúng 435 lúc khởi tạo, 88 sau 1 epoch; với chuẩn cố định: 35,9 → 32,3 sau 3 epoch). (4) Điểm TransE L1 với embedding quan hệ. Train: âm mẫu **hai phía trong batch** (mọi thực thể khác nhau của batch thay head và thay tail, như BLP); bỏ âm mẫu là đáp án đúng **theo train** (không dùng valid/test khi train); loss margin có trọng số self-adversarial (detach), trung bình hai phía. **Bỏ GCN:** ở chế độ inductive, cạnh của thực thể test chỉ nằm trong chính các bộ ba test (dùng để truyền tin là rò rỉ), còn chỉ dùng đồ thị train thì thực thể test không có hàng xóm, biểu diễn train và test khác bản chất. **Bỏ loss căn chỉnh** text/RGB/depth: nó được tính trên đặc trưng đóng băng nên không có gradient. Code: `core/fusion/geometry_guided_fusion.py`, `core/models/{end_to_end,kg_reasoning}.py`, `core/data_engineering/fast_dataset.py`.

- [x] **P2.1** Cờ ablation (mục 3.1): `use_depth`, `fusion_mode` ∈ {`gate`: G = σ(W_g[x; z]), v = G⊙x + (1−G)⊙z; `concat`: Linear(2d→d); `mean`; `fixed`: một scalar học được α, v = σ(α)x + (1−σ(α))z}, `missing_mode` ∈ {`learned_mask`, `constant`}. Biến thể có tên (`VARIANTS`): `full`, `no_depth` (v = x), `concat`, `mean`, `fixed`, `constant`; thêm `constant_fixed` (22/11/2026), `depth_map_only` và `depth_stats_only` (24/11/2026, P2.10).
  - `scripts/train.py --data --variant --epochs --seed` cùng các siêu tham số (`--lr --margin --adv-temp --batch-size --dropout --weight-decay --valid-every --valid-max`). Đánh giá valid mỗi `--valid-every` epoch và sau epoch cuối, giữ checkpoint có MRR valid cao nhất, test một lần. Spatial-VG: valid trên tập con 5.000 bộ ba cố định (seed 0, chung cho mọi biến thể và seed; mục 4.9). Ghi `ranks_geometry_<ds>_<variant>_seed<s>_test.csv`, `metrics_…json` (test, valid tốt nhất, epoch tốt nhất, lịch sử từng epoch, tham số, commit) và checkpoint.
  - Nhiệt độ self-adversarial mặc định 1 (như RotatE): chạy thử 3 epoch trên Spatial-VRD, số âm mẫu hiệu dụng (exp entropy của trọng số, ghi trong log mỗi epoch) giảm từ khoảng 1.300 xuống 250 trên khoảng 1.980 ứng viên; nhiệt độ 2 chỉ còn khoảng 9, gần với chỉ lấy âm mẫu khó nhất.
  - Khoảng cách L1 trong loss dùng backward tự viết, chia khúc (`L1CDist`): backward của `torch.cdist(p=1)` dựng tensor B×C×d (khoảng 6 GB với batch 1024).
  - Kiểm tra: `tests/test_negatives.py` (mặt nạ âm mẫu, thực thể lặp trong batch, chỉ lọc theo train, gradcheck của L1). Chạy 1 epoch đủ 6 biến thể trên Spatial-VRD bằng RTX 3050 4 GB: khoảng 1 phút/epoch train.
  - **Tuning** (quyết định (d), đổi 19/11/2026): **tune riêng từng biến thể trên cùng một lưới** (cùng số cấu hình cho mỗi biến thể và cho baseline, tiêu chí 5). Lý do: lần chạy thử cho thấy các biến thể cần cấu hình khác nhau (trên Spatial-VRD `full` học thuộc sau epoch 20, `no_depth` thì không), nên dùng chung cấu hình thắng của `no_depth` có thể làm Δdepth âm chỉ vì tham số. Lưới và ngân sách epoch chốt **sau** khi đóng băng thiết kế (P2.8).
- [ ] **P2.2** Gate có điều kiện theo quan hệ: `G = σ(W_g[x; z] + b_r)`, b_r là bias theo quan hệ (tương đương W[x; z; one-hot(r)]), khởi tạo 0. Cài dưới cờ `--rel-gate` (P2.8, thử đầu tiên). Biểu diễn thực thể khi đó phụ thuộc quan hệ (như phép chiếu theo quan hệ của TransR): train fuse ứng viên một lần cho mỗi quan hệ trong batch, đánh giá fuse toàn bộ thực thể một lần cho mỗi quan hệ.
- [x] **P2.3** Cross-attention với chuỗi dài 1 (softmax luôn bằng 1, tương đương `Linear(h_vision)` cộng residual) được thay bằng **cổng text–vision**: u = W_v v, g = σ(W_tg[t; u]), h = LN(t + Dropout(g ⊙ u)); text quyết định từng chiều nhận bao nhiêu thông tin thị giác, g log được như gate RGB–depth (P2.4).
- [ ] **P2.4** Log trọng số gate (phần dành cho Depth) theo từng triplet test để phân tích ở P5.
- [ ] **P2.5** *(Tùy chọn)* Modality BBox geometry (x, y, w, h chuẩn hóa, diện tích).
- [x] **P2.6** Thiếu ảnh: đọc `ent_img_mask.pt`; với `learned_mask`, vision v của thực thể có mặt nạ 0 được thay bằng **một** vector học được `v_miss`, sau bước gộp RGB–depth. RGB và depth thiếu cùng lúc (cùng nguồn ảnh) nên một vector ở tầng vision là đủ, và thực thể thiếu ảnh đi qua đúng cùng một phép tính ở mọi biến thể; đặt hai vector riêng trước gate thì bản có và không có depth sẽ cho đầu ra khác nhau. Biến thể `constant` bỏ qua mặt nạ, đọc bảng đã điền vector hằng như baseline. Kiểm tra `tests/test_missing_modality.py`: cùng tham số chung thì thực thể thiếu ảnh cho đầu ra giống hệt giữa `no_depth` và mọi `fusion_mode`; đầu ra không phụ thuộc giá trị RGB/depth của dòng thiếu; `constant` thì có; batch toàn thực thể thiếu ảnh không tạo gradient cho phần gộp RGB–depth. (Loss căn chỉnh đã bỏ, xem đầu mục P2.)
- [x] **P2.7** `notebooks/geometry.py` (Molab, theo mẫu `native.py`): chọn 1 trong 6 dataset, tải `v0` từ HF (chỉ file `*2id`, bảng đặc trưng, mặt nạ, `relation_category.tsv`), kiểm tra bảng đặc trưng; ô HF token dạng mật khẩu; chọn biến thể, seed, tham số; mỗi biến thể chạy `scripts/train.py`, xong là đẩy log, rank, metric, checkpoint lên `geometry-mmkg-results/geometry/<dataset>/<variant>/`; biến thể đã có metric của seed đó thì bỏ qua. Cell cuối chạy `compute_metrics.py` so với `no_depth` (Δdepth). `marimo check` sạch. **Chưa chạy trên Molab.** Số chính thức trong bài **không** lấy từ `geometry/` (ô train thủ
  công dùng một cấu hình chung cho mọi biến thể) mà từ `geometry-e3/` (ô E3, P6.0).
- [ ] **P2.8** Hoàn thiện thiết kế trước khi tune (thứ tự: thiết kế → đóng băng → tune → chạy chính thức; quyết định 19/11/2026).
  - **Lần chạy thử** (seed 42, cấu hình mặc định, 100 epoch, code `0455091`, còn lỗi đánh giá ở P1.1):

    | Dataset | `full`: epoch tốt nhất / MRR valid | `no_depth`: epoch tốt nhất / MRR valid | Ghi chú |
    |---|---|---|---|
    | Spatial-VRD | 20 / 0,178 | 90 / 0,217 | `full` học thuộc: valid tụt còn 0,099 ở epoch 100 trong khi loss train vẫn giảm |
    | MKG-Y | 100 / 0,164 | 100 / 0,089 | chưa hội tụ (21 batch/epoch); valid còn tăng mạnh |
    | FB15k-237-IMG | 90 / 0,277 | 100 / 0,280 | gần hội tụ, không học thuộc |

    Các lần chạy này đã lỡ tính và xem số test (chế độ dev chưa có); từ nay giai đoạn phát triển chỉ nhìn valid.
    Kết quả của chúng đã chuyển sang `geometry-pilot/` trong repo kết quả (19/11/2026), để `geometry/` chỉ chứa lần chạy chính thức.
    Phân tích checkpoint VRD: phần depth của gate gần như hằng (trung bình 0,34, sd giữa thực thể 0,03), tức gate chưa thích nghi
    theo thực thể; vật thể ở ảnh khác chiếm gần hết các ứng viên xếp trên đáp án đúng (khoảng 1.300–1.600 so với 4 vật thể cùng ảnh).
  - **Chế độ dev** (`train.py --dev`, ô "Chế độ dev" trong notebook): chỉ đánh giá valid, không bao giờ chạy test, không ghi rank;
    kết quả ở `geometry-dev/<dataset>/<cờ>/<biến thể>/`. Mỗi lần đánh giá valid ghi phần depth của gate (trung bình, độ lệch giữa
    thực thể, giữa quan hệ). Notebook có bảng tổng hợp valid của mọi lần chạy dev.
  - **Các cờ thử, theo thứ tự, cộng dồn** (mặc định tắt; cùng cờ cho mọi biến thể, biến thể không dùng được cờ thì bỏ cờ đó):
    1. `--rel-gate`: gate theo quan hệ (P2.2). Nhắm vào: gate hằng; giả thuyết "quan hệ không gian cần depth".
    2. `--input-norm`: LayerNorm riêng (có tham số) cho RGB và depth trước khi gộp. Nhắm vào: hai bảng DINOv2 khác thang.
    3. `--depth-dropout P` (P = 0,3): lúc train, mỗi thực thể bỏ depth với xác suất P (đi đường không depth). Nhắm vào: `full`
       học thuộc trên VRD.
    4. `--text-proj`: phép chiếu học được cho text (khởi tạo đơn vị) trước residual và cổng. Nhắm vào: text không được biến đổi.
    Các cờ 1 và 4 khởi tạo sao cho mô hình lúc đầu giống hệt bản không có cờ. Kiểm tra: `tests/test_model_options.py`
    (gồm loss nhóm theo quan hệ khớp với cách tính từng câu hỏi, thực thể thiếu ảnh vẫn cho cùng đầu ra với mọi cờ).
  - **Giao thức:** Spatial-VRD và FB15k-237-IMG, seed 42, cấu hình mặc định, 100 epoch, `full` và `no_depth` (thêm biến thể
    khác nếu cờ ảnh hưởng tới nó). **Luật giữ một cờ:** MRR valid của các biến thể chịu ảnh hưởng tăng trung bình trên hai bộ và
    không tụt quá 0,005 ở bộ nào. Ghi mọi lần thử vào đây, kể cả lần không cải thiện. Mục tiêu là mô hình tốt hơn nói chung,
    không phải làm Δdepth dương.
  - **Nhật ký các vòng** (MRR valid tốt nhất / epoch; seed 42, 100 epoch, cấu hình mặc định, Molab RTX PRO 6000):

    | Vòng | Cờ | VRD `full` | VRD `no_depth` | FB15k `full` | FB15k `no_depth` | Quyết định |
    |---|---|---|---|---|---|---|
    | 0 | không (`base`, code `1c81cfd`) | 0,1887 / 20 | 0,2315 / 100 | 0,2977 / 90 | 0,3013 / 100 | mốc so sánh |
    | 1 | `rel_gate` | 0,1853 / 20 | (= vòng 0) | 0,2963 / 70 | (= vòng 0) | **bỏ** (−0,0034 / −0,0014) |
    | 2 | `input_norm` | 0,1928 / 20 | 0,2384 / 100 | 0,2970 / 100 | 0,3011 / 100 | **giữ** (`full` +0,0041 / −0,0007; `no_depth` +0,0069 / −0,0002) |
    | 3 | + `depth_dropout 0.3` | 0,2059 / 30 | (= vòng 2) | 0,3028 / 100 | (= vòng 2) | **giữ** (+0,0131 / +0,0058) |
    | 4 | + `text_proj` | 0,2364 / 30 | 0,2512 / 70 | 0,3225 / 100 | 0,3253 / 100 | **giữ** (`full` +0,0305 / +0,0197; `no_depth` +0,0128 / +0,0242) |
    | 5 (P2.9) | + `depth_stats` DAV2 `grid9` | 0,2492 / 30 | (= vòng 4) | (không chạy) | (không áp dụng) | **giữ** (+0,0128, chỉ VRD) |
    | 5b (P2.9) | + `depth_stats` ZipDepth `grid9` | 0,2466 / 30 | (= vòng 4) | (không chạy) | (không áp dụng) | +0,0102; DAV2 − ZipDepth = +0,0026 (cỡ nhiễu) |

    Vòng 0 (19/11/2026): lặp lại lần chạy thử với code đã sửa lỗi đánh giá; MRR valid cao hơn lần chạy thử 0,011–0,021, epoch
    tốt nhất và hình dạng đường valid giống. VRD `full` vẫn học thuộc: loss train 1,11 ở epoch 100 (so với 2,37 của `no_depth`),
    valid tụt từ 0,189 (epoch 20) xuống 0,106. Phần depth của gate: VRD 0,34 ở epoch tốt nhất (sd giữa thực thể 0,03), tăng dần lên
    0,44; FB15k ở yên quanh 0,50 (giá trị lúc khởi tạo), sd 0,03, tức gate gần như không học. VRD `no_depth` và FB15k cả hai biến
    thể còn tăng nhẹ ở epoch 100.

    Vòng 1 (19/11/2026): `rel_gate` làm MRR valid của `full` giảm nhẹ ở cả hai bộ (trung bình −0,0024), nên bỏ theo luật giữ cờ.
    Bias theo quan hệ gần như không rời 0: độ lệch phần depth giữa các quan hệ chỉ 0,0006 (VRD) và 0,0014 (FB15k), nhỏ hơn nhiều so
    với độ lệch giữa thực thể (0,02–0,03); đường valid và loss train gần trùng vòng 0, chênh lệch cỡ nhiễu. Kết luận chỉ là: với
    cấu hình mặc định, gate theo quan hệ không học được gì thêm; chưa kiểm định được giả thuyết "quan hệ không gian cần depth".
    Chi phí: 10,2 s/epoch so với khoảng 4,7 trên VRD, 108 s/epoch so với khoảng 13 trên FB15k (182 phút cho 100 epoch).
    Vì bias theo quan hệ gần như không học, vòng 1 xấp xỉ một lần chạy lại vòng 0 với dòng ngẫu nhiên khác, nên chênh lệch
    0,001–0,003 của nó là ước lượng thô cho mức nhiễu giữa hai lần chạy cùng seed.

    Vòng 2 (19/11/2026): `input_norm` đạt luật giữ cờ ở cả hai biến thể (trung bình `full` +0,0017, `no_depth` +0,0034; không bộ
    nào tụt quá 0,005), nên **giữ** và bật ở các vòng sau. Mức tăng nằm ở VRD (+0,004 và +0,007); FB15k gần như không đổi. Mức tăng
    của `full` chỉ hơi lớn hơn mức nhiễu ước lượng ở vòng 1, nên chưa chắc chắn; các lần chạy 3 seed sau khi đóng băng sẽ cho biết.
    Trước khi chạy đã lường trước tác dụng nhỏ: `pooler_output` của DINOv2 đã đi qua LayerNorm, nên độ lớn từng vector RGB và depth
    vốn gần nhau. Trên VRD `full` vẫn học thuộc (đỉnh ở epoch 20, valid còn 0,115 ở epoch 100); khoảng cách với `no_depth` tăng lên
    −0,046. Phần depth của gate ở FB15k nhích từ 0,50 lên 0,53.
    Ghi chú dữ liệu (`feature_quality.json`): vector depth giống nhau hơn hẳn vector RGB (cosine trung bình giữa thực thể: VRD 0,38
    so với 0,07; FB15k 0,61 so với 0,18), tức các mảnh depth dồn về một hướng chung trong không gian DINOv2. LayerNorm theo từng vector
    không sửa được điều này.

    Vòng 3 (19/11/2026): `depth_dropout 0.3` (cộng `input_norm`) tăng MRR valid của `full` ở cả hai bộ (+0,0131 VRD, +0,0058 FB15k,
    trung bình +0,0095, lớn hơn rõ mức nhiễu) → **giữ**. Học thuộc trên VRD giảm nhưng chưa hết: đỉnh dời từ epoch 20 sang 30,
    loss train ở epoch 100 là 2,08 (vòng 2: 1,16), valid ở epoch 100 là 0,174 (vòng 2: 0,115). Phần depth của gate giảm (VRD 0,32 →
    0,25, FB15k 0,53 → 0,36) và khác nhau giữa thực thể nhiều hơn ở FB15k (sd 0,03 → 0,06). So với `no_depth` (vòng 2): VRD −0,0325,
    FB15k +0,0017 (cỡ nhiễu). Chỉ thử P = 0,3; P có đưa vào lưới tune hay không quyết định lúc chốt lưới (lưu ý tiêu chí 5: cùng số
    cấu hình cho mọi biến thể).

    Vòng 4 (19/11/2026): `text_proj` (cộng hai cờ đã giữ) tăng mạnh ở cả hai biến thể và cả hai bộ (`full` +0,0305 VRD, +0,0197
    FB15k; `no_depth` +0,0128, +0,0242) → **giữ**. Đây là mức tăng lớn nhất trong 4 vòng: text là xương sống của biểu diễn, và
    vector RoBERTa đi thẳng vào mà không được biến đổi là nút thắt chính. Thêm 590 nghìn tham số (VRD `full` 3,59 triệu). Trên VRD
    `full` vẫn học thuộc (đỉnh epoch 30, còn 0,2075 ở epoch 100); `no_depth` đạt đỉnh ở epoch 70 rồi đi ngang. FB15k cả hai biến thể
    còn tăng nhẹ ở epoch 100 (valid H@10 khoảng 0,49, MR khoảng 155). So với `no_depth`: VRD −0,0148, FB15k −0,0028 (cỡ nhiễu).
  - **Thiết kế chốt sau P2.8:** `input_norm` + `depth_dropout 0.3` + `text_proj`; bỏ `rel_gate`. So với vòng 0, MRR valid `full`
    tăng +0,048 (VRD) và +0,025 (FB15k), `no_depth` +0,020 và +0,024. Giới hạn của giao thức: thử tham lam theo thứ tự cố định, một
    seed, nên `rel_gate` chỉ được thử trên cấu hình cũ (tham số của nó gần như không học, nên không thử lại); chọn cờ trên valid làm
    valid hơi lạc quan, test chưa bị đụng tới.
- [ ] **P2.9** Có làm tiếp thiết kế sau P2.8 không (quyết định 19/11/2026: kiểm tra trước, tối đa 3 vòng cờ nữa với cùng luật,
  rồi đóng băng).
  - [x] **A. Probe depth** (`scripts/depth_probe.py`, kết quả `experiment_results/depth_probe.{md,_mlp.json,_linear.json}`):
    đặc trưng depth có chứa thông tin về quan hệ không gian mà RGB, text và khung 2D không có không? Cặp vật cùng ảnh trong
    Spatial-VRD, bộ phân loại nhỏ (MLP 512 ẩn và tuyến tính) trên đặc trưng cố định, train trên ảnh train (giữ 10% ảnh để dừng
    sớm), báo trên valid, không đọc test, 3 seed. Tác vụ: 52 quan hệ; "in front of" / "behind" (thứ tự sâu, nơi depth phải giúp);
    trên / dưới và trái / phải (đối chứng 2D). `box` = khung chuẩn hoá của hai vật và hình học cặp (lấy từ annotation).
    Kết quả (MLP, độ chính xác top-1; tuyến tính cho cùng kết luận):

    | Đặc trưng | 52 quan hệ | trước / sau | trên / dưới | trái / phải |
    |---|---|---|---|---|
    | đoán lớp đông nhất | 0,243 | 0,629 | 0,563 | 0,503 |
    | rgb | 0,487 | 0,748 | 0,847 | 0,509 |
    | depth | 0,452 | 0,723 | 0,833 | 0,504 |
    | rgb + depth | 0,500 | 0,757 | 0,875 | 0,572 |
    | text + rgb | 0,593 | 0,779 | 0,899 | 0,534 |
    | text + rgb + depth | 0,587 | 0,789 | 0,904 | 0,497 |
    | box | 0,565 | **0,804** | **0,956** | **0,986** |
    | text + rgb + box | **0,621** | 0,808 | 0,920 | 0,644 |

    (sd giữa seed 0,001–0,02.) Kết luận: (1) vector depth có tín hiệu (hơn hẳn đoán bừa) nhưng yếu hơn RGB, kể cả ở tác vụ
    trước / sau là nơi depth lẽ ra mạnh nhất; khi đã có text + RGB, thêm depth chỉ đổi −0,006 đến +0,010, tức thông tin gần như
    trùng lặp. Khớp với kết quả KG (Δdepth ≤ 0). (2) Khung 2D một mình đoán trước / sau (0,804) tốt hơn mọi tổ hợp đặc trưng ảnh,
    và là thứ duy nhất giải được trái / phải (mảnh cắt không biết vị trí của vật trong ảnh). Mô hình hiện tại không có thông tin
    này. Giới hạn: ghép 24 chiều của box với 1.536+ chiều đặc trưng ảnh làm bộ phân loại kém hơn box một mình (ví dụ trái / phải
    0,644 so với 0,986, chỉ 1.717 mẫu train), nên probe không trả lời sạch được câu "depth có thêm gì ngoài box"; và probe phân loại
    quan hệ cho một cặp đã biết, khác với bài toán xếp hạng của KG.
  - **Nguyên tắc (19/11/2026): không dùng tọa độ box làm đặc trưng của mô hình.** Box chỉ có ở 3/6 dataset (scene graph), các quan
    hệ như left of / above được gán nhãn từ chính vị trí hai khung (probe: box một mình giải trái / phải 0,986), và baseline KGC không
    nhận box. Box vẫn được dùng như hiện tại để xác định vùng của thực thể (cắt RGB / depth), tương đương "ảnh của thực thể" ở MMKG.
    Kết quả với box trong probe chỉ dùng để phân tích.
  - [x] **A2. Số độ sâu theo vùng** (`scripts/vrd_depth_stats.py` → `results/probe/vrd_depth_stats.pt`; probe
    `--depth-stats`, kết quả `experiment_results/depth_probe_a2_{mlp,linear,mlp_pca64}.json`). Giả thuyết: cắt mảnh depth rồi đưa qua
    DINOv2 làm mất thang so sánh chung giữa các vật cùng ảnh (DINOv2 gần như bỏ qua mức sáng tuyệt đối, LayerNorm ở đầu ra, mảnh nào
    cũng co về 224×224). `dstat` = 5 con số trên depth map đã chuẩn hoá theo ảnh, trong vùng của vật: trung bình, trung vị, phân vị
    10 / 90, độ lệch chuẩn (cùng ZipDepth, cùng vùng như lúc trích đặc trưng; 1,5 phút trên RTX 3050). Kiểm tra nhanh: với
    "in front of", vật đầu gần hơn (trung vị lớn hơn) ở 71% cặp, "behind" 29%, "near" và "wearing" 50%.
    Thay đổi so với `text + rgb` khi thêm từng loại depth (3 seed):

    | Probe | trước / sau: + vector depth | trước / sau: + `dstat` | 52 quan hệ: + vector depth | 52 quan hệ: + `dstat` |
    |---|---|---|---|---|
    | MLP | +0,010 | **+0,022** | −0,006 | +0,006 |
    | tuyến tính | +0,001 | +0,008 | +0,002 | +0,003 |
    | MLP, PCA 64 chiều | −0,005 | **+0,017** | −0,008 | +0,002 |

    Kết luận: giả thuyết được ủng hộ. 10 con số (5 cho mỗi vật) mang thông tin thứ tự sâu nhiều hơn vector 1.536 chiều: `dstat` một
    mình đoán trước / sau ngang vector depth (0,715 so với 0,723), và thêm vào text + RGB thì tăng đều ở cả ba kiểu probe, còn vector
    depth thì không. Thêm cả hai không hơn `dstat` một mình. Nhưng mức tăng nhỏ (trước / sau +0,02; 52 quan hệ +0,006), và "in front
    of" / "behind" chỉ chiếm khoảng 12% bộ ba của VRD, nên lợi ích trên KG nếu có cũng khiêm tốn. Ngoài khung 2D thì `dstat` không thêm
    gì (box + `dstat` so với box: −0,013 đến +0,004), tức phần lớn thông tin gần / xa trùng với vị trí trong ảnh. Ở FB15k / MKG-Y mỗi
    thực thể là một ảnh riêng, không có thang chung giữa các thực thể, nên `dstat` không có nghĩa "gần / xa hơn vật kia".
  - [x] **A3. Mô hình depth và cách tính số độ sâu** (`scripts/vrd_depth_stats.py --model {zipdepth,dav2}`, kết quả
    `experiment_results/depth_probe_a3_{mlp,linear}.json`). Tài liệu: Sharifzadeh et al. (bản ICLR 2020) cho thấy đưa depth map
    qua mạng pretrained trên RGB thì không tăng (predicate R@50 45,8–48,9 so với 90,5 khi train từ đầu trên depth), khớp chẩn đoán
    vector DINOv2 của depth yếu; ADVRD (Gan & He, KBS 2022) và DM-KG (arXiv 2607.12319) đều tách một giá trị độ sâu cho mỗi vật (trung
    bình theo vùng có trọng số / trung vị trong khoảng P10–P90) rồi lấy hiệu giữa hai vật; mức tăng do depth trong các bài này nhỏ
    (Sharifzadeh: VRD predicate R@50 90,34 → 90,47, zero-shot 70,06 → 72,28). So hai mô hình: ZipDepth (bản đang dùng, mô hình
    nhẹ) và Depth Anything V2 base (`depth-anything/Depth-Anything-V2-Base-hf`, 518 px; 5 phút cho 5.000 ảnh trên RTX 3050); ba cách
    tính: `stats5` (5 số như A2), `robust` (trung vị trong khoảng P10–P90, 1 số), `grid9` (trung bình lưới 3×3). Tỉ lệ vật đầu gần hơn
    (trung vị): "in front of" 0,706 (ZipDepth) / 0,784 (DAV2), "behind" 0,286 / 0,147, "above" 0,144 / 0,216, "under" 0,831 / 0,698;
    tương quan giữa hai mô hình chỉ 0,47. ZipDepth dựa nhiều vào vị trí dọc (thấp hơn = gần hơn), DAV2 tách thứ tự sâu rõ hơn.
    Probe MLP (3 seed; tuyến tính cùng xu hướng):

    | Số độ sâu | trước / sau, một mình | trước / sau, + text + rgb | trên / dưới, + text + rgb | 52 quan hệ, + text + rgb |
    |---|---|---|---|---|
    | (không, text + rgb) | | 0,779 | 0,899 | 0,593 |
    | ZipDepth `stats5` | 0,715 | 0,801 | 0,909 | 0,599 |
    | ZipDepth `grid9` | 0,729 | 0,799 | 0,910 | 0,598 |
    | DAV2 `stats5` | **0,816** | 0,810 | 0,903 | 0,594 |
    | DAV2 `robust` | 0,815 | 0,793 | 0,897 | 0,594 |
    | DAV2 `grid9` | 0,813 | **0,821** | 0,903 | 0,599 |

    Kết luận: mô hình depth quan trọng hơn cách tính. 10 số của DAV2 một mình đoán trước / sau 0,816, hơn text + RGB (0,779) và ngang
    khung 2D (0,804); thêm vào text + RGB tăng tới +0,042 (`grid9`; tuyến tính +0,042), so với +0,020 của ZipDepth. Trung vị đơn
    lẻ (`robust`) yếu nhất khi ghép. Ở 52 quan hệ mức tăng vẫn nhỏ (tối đa +0,006), vì trước / sau chỉ khoảng 12% bộ ba.
    **Ghi chú (02/12/2026):** bảng probe này đã được thay bằng bảng DAV2 dựng lại trên dữ liệu v0 (E11, `geometry-e11/`).
    Trong KGC đầy đủ (E11, 3 seed, test) lợi thế trước / sau của DAV2 ở probe không thành MRR: DAV2 "bằng" ZipDepth trên cả
    hai bộ VRD.
  - [ ] **Vòng 5 (quyết định 19/11/2026: thử trên KG trước, chưa đổi dữ liệu v0).** Cờ `--depth-stats PATH[:KEY]` (train.py,
    notebook ô "Số độ sâu"): h ← h + W_s s sau bước chuẩn hoá, s = `grid9` của DAV2 (9 số, chuẩn hoá bằng trung bình / độ lệch của
    thực thể train có ảnh), W_s tuyến tính không bias, khởi tạo 0 (lúc đầu mô hình giống hệt bản không cờ). Vì cộng sau chuẩn hoá,
    h + r − t chứa đúng W_s (s_h − s_t), tức hiệu độ sâu đầu − đuôi như ADVRD. Số hạng bằng 0 với thực thể thiếu ảnh và với thực thể
    bị depth_dropout bỏ depth; `no_depth` không dùng cờ này (thông tin depth). Log thêm độ lớn trung bình của W_s s (biểu diễn không
    có nó có chuẩn 1). Kiểm tra: `tests/test_model_options.py` (khởi tạo 0, bỏ qua thực thể thiếu ảnh, tuyến tính theo hiệu độ sâu,
    p = 1 bằng `no_depth`, loss và đánh giá truyền đúng s, chuẩn hoá chỉ dùng thực thể train). File `probe/vrd_depth_stats_dav2.pt`
    nằm trong repo kết quả private (chỉ có cho Spatial-VRD). Giao thức: chỉ Spatial-VRD (số độ sâu không có nghĩa so sánh ở MMKG),
    `full` với thiết kế chốt (+ `input_norm`, `depth_dropout 0.3`, `text_proj`), seed 42, 100 epoch; mốc là vòng 4 (0,2364). **Luật
    giữ:** MRR valid tăng > 0,005 (hơn mức nhiễu). Đạt thì mới tính trích lại depth bằng DAV2 cho cả 6 dataset (phiên bản dữ liệu
    mới, chạy lại các run baseline có depth).

    **Kết quả (19/11/2026, code `3a66fa6`):** MRR valid tốt nhất **0,2492** (epoch 30; H@1 0,167, H@10 0,409, MR 1162) so với 0,2364
    của vòng 4 → **+0,0128, đạt luật giữ.** Cao hơn vòng 4 ở mọi lần đánh giá (+0,010 đến +0,017 từ epoch 10 đến 100), nên không phải
    nhiễu của một điểm. |W_s s| trung bình 0,16–0,19 (biểu diễn không có nó có chuẩn 1), tức mô hình dùng số độ sâu thật. So với
    `no_depth` vòng 4 (0,2512): −0,002, cỡ nhiễu (vòng 4: −0,0148). Học thuộc vẫn còn (đỉnh epoch 30, 0,2166 ở epoch 100). Chưa tách
    được phần tăng do cách biểu diễn (số độ sâu thay vì vector DINOv2) và do mô hình depth (DAV2 thay vì ZipDepth): cần thêm lần
    chạy cùng cờ với `grid9` của ZipDepth.

    **Vòng 5b (19/11/2026, cùng cờ, `grid9` của ZipDepth):** MRR valid tốt nhất **0,2466** (epoch 30; H@1 0,165, H@10 0,405, MR
    1216), +0,0102 so với vòng 4. DAV2 hơn ZipDepth 0,0026 (0,002–0,004 ở mọi lần đánh giá, một seed, cỡ nhiễu). Vậy khoảng 80% mức
    tăng đến từ **cách biểu diễn** (số độ sâu giữ thang chung của ảnh, cộng tuyến tính để TransE thấy hiệu độ sâu), phần còn lại
    nhỏ từ mô hình depth. Probe cho DAV2 hơn hẳn ở trước / sau (0,816 so với 0,715) nhưng ZipDepth hơn ở trên / dưới (0,865 so với
    0,800), và trước / sau chỉ khoảng 12% bộ ba, nên trên KG hai mô hình gần nhau.
  - **Quyết định (19/11/2026, người dùng duyệt):**
    - **Thiết kế đóng băng:** `input_norm` + `depth_dropout 0.3` + `text_proj` + `depth_stats` (ZipDepth `grid9`, bảng của dataset,
      `--depth-stats data`); bỏ `rel_gate`. `depth_stats` **chỉ dùng cho 3 bộ scene graph** (Spatial-VRD, Spatial-VRD-Trans,
      Spatial-VG): ở MMKG mỗi thực thể là một ảnh riêng, không có cảnh chung để so gần / xa. Ghi rõ quy tắc này trong bài.
    - **Mô hình depth: ZipDepth** (giữ nhất quán với `ent_depth_emb.pt` của v0; DAV2 chỉ hơn 0,0026, cỡ nhiễu).
    - **Dữ liệu: cách (a)**: thêm `ent_depth_stats.pt` (n × 9) + `depth_stats.json` vào repo HF của 3 bộ scene graph rồi dời tag
      `v0`; không file nào khác đổi. Script `scripts/depth_stats.py` (cùng depth map, cùng box, cùng cắt box như
      `extract_features.py`; dòng thiếu ảnh = trung bình thực thể train; kiểm tra tập có số độ sâu đúng bằng `ent_img_mask.pt`).
      VRD-Trans dùng lại giá trị của VRD, chỉ điền lại dòng thiếu ảnh theo train của nó (`fill`). VG chạy trên máy
      (RTX 3050; notebook `notebooks/vg-depth-stats.py` để dự phòng trên Molab). Bảng VRD lệch bản probe trung bình 0,0004
      (batch fp16 khác).
    - **Baseline có nhận số độ sâu không: quyết sau** (trước khi chạy chính thức).
    - **Mặc định trong code = thiết kế đóng băng** (19/11/2026): `train.py` bật sẵn `--input-norm`, `--depth-dropout 0.3`,
      `--text-proj`, `--depth-stats auto` (bảng của dataset trên 3 bộ scene graph, báo lỗi nếu bộ scene graph thiếu bảng; tắt
      trên MMKG). Ablation tắt bằng `--no-input-norm`, `--depth-dropout 0`, `--no-text-proj`, `--depth-stats none`.
      Notebook chọn sẵn các cờ này và luôn truyền tường minh bật / tắt. Kiểm tra: `tests/test_train_cli.py`.
- [ ] **P2.10** Tune GeometryMMKG (quyết định 19/11/2026, người dùng duyệt; thiết kế đã đóng băng ở P2.9).
  - **Ngân sách epoch** (tối đa; checkpoint chọn theo valid): FB15k-237-IMG 200 và FB15K-237-ind 200 (valid mỗi 10 epoch);
    MKG-Y 1000 (valid mỗi 50; 21 batch / epoch, lần chạy thử vẫn tăng mạnh ở epoch 100); Spatial-VRD và VRD-Trans 100 (mỗi 10;
    đỉnh ở epoch 30–70); Spatial-VG 100 (mỗi 10, tập con 5.000 bộ ba). **Luật hội tụ (đặt trước):** nếu epoch tốt nhất của cấu
    hình được chọn nằm trong 10% cuối ngân sách, chạy lại cấu hình đó với ngân sách gấp đôi.
  - **Lưới (6 cấu hình):** lr ∈ {1e-4, 3e-4, 1e-3} × dropout ∈ {0,1; 0,3}. Cố định: margin 5, nhiệt độ self-adversarial 1,
    batch 1024, weight decay 1e-5, `depth_dropout` 0,3. Baseline cũng 6 cấu hình, xuất phát từ config gốc (tiêu chí 5; lưới
    của từng baseline đề xuất riêng).
  - **Phạm vi: cách A**, tune riêng **mọi** biến thể: 6 biến thể (full, no_depth, concat, mean, fixed, constant) trên
    FB15k-237-IMG và Spatial-VRD; full và no_depth trên MKG-Y, FB15K-237-ind, VRD-Trans, Spatial-VG (khoảng 50 giờ GPU cho phần
    tune). Lý do: so sánh fusion (RQ2) công bằng, không chỉ Δdepth.
  - **Giao thức:** seed 42, chế độ dev (chỉ valid, không bao giờ test); mỗi biến thể chọn cấu hình có MRR valid cao nhất; sau
    đó chạy chính thức (3 seed cho các ô chính, mục 4.8), mỗi lần test đúng một lần.
  - **Code:** `train.py --tune --lr --dropout` (bật `--dev`; tên file và thư mục kèm cấu hình `lr<lr>-do<dropout>`; số epoch
    và khoảng valid mặc định theo `EPOCH_BUDGET` của dataset); `scripts/tune_summary.py` chọn cấu hình tốt nhất mỗi biến thể
    (bằng MRR thì lấy lr nhỏ hơn, rồi dropout nhỏ hơn) và áp luật hội tụ; notebook có mục "Tune" chạy cả lưới cho các biến thể
    đã chọn, bỏ qua điểm đã có trên HF (`geometry-tune/<dataset>/<biến thể>/<cấu hình>/`), và bảng tổng hợp. Kiểm tra:
    `tests/test_train_cli.py`; chạy thử 2 điểm lưới × 2 epoch trên VRD trên máy (lr 1e-3 đã cho MRR valid 0,232 sau 2 epoch so
    với 0,162 của lr 1e-4, nên lưới lr có ý nghĩa).
  - **Kết quả Spatial-VRD (20/11/2026, code `9ed7ce5`, 36/36 lần chạy, không lỗi). ĐÃ THAY THẾ:** tính trên dữ liệu trước khi
    bỏ các triplet tự nối (P0.4, 21/11/2026); file đã chuyển sang `superseded/geometry-tune/Spatial-VRD`, chạy lại theo quyết
    định 22/11/2026 bên dưới. Giữ bảng này chỉ để lưu lại. Cấu hình chọn và MRR valid tốt nhất:

    | Biến thể | lr / dropout | MRR valid | Epoch tốt nhất |
    |---|---|---|---|
    | concat | 1e-3 / 0,1 | **0,2620** | 30 |
    | fixed | 1e-3 / 0,1 | **0,2620** | 30 |
    | mean | 1e-3 / 0,1 | 0,2614 | 30 |
    | no_depth | 3e-4 / 0,1 | 0,2527 | 30 |
    | full (gate) | 1e-4 / 0,1 | 0,2465 | 30 |
    | constant (gate, không mặt nạ) | 3e-4 / 0,1 | 0,2463 | 10 |

    Cả 6 biến thể đạt luật hội tụ. Lần chạy `full` lr 1e-4 / dropout 0,1 cho đúng số của vòng 5b (0,2465 so với 0,2466), tức
    quy trình lặp lại được. Nhận xét: (1) depth **giúp** khi gộp đơn giản: concat / fixed / mean hơn `no_depth` khoảng +0,009;
    (2) gate (thiết kế chính) **kém nhất** trong các cách gộp có depth và kém `no_depth` 0,006: valid giảm đều từ epoch 30 trong
    khi phần depth của gate tăng từ 0,16 lên 0,32, tức gate dùng depth để học thuộc; `fixed` thì ngược lại, trọng số depth giảm từ
    0,38 xuống 0,10 và ổn định; (3) dropout 0,3 luôn kém 0,1 khoảng 0,04 và cấu hình chọn của `full` nằm ở biên dưới của lr, tức
    tối ưu có thể nằm ngoài lưới (dropout < 0,1, lr < 1e-4).
  - **Quyết định (20/11/2026, người dùng duyệt, đặt trước khi có kết quả FB15k-237-IMG):**
    - **Chọn cách gộp cho `full`:** cách gộp có MRR valid trung bình cao nhất trên Spatial-VRD và FB15k-237-IMG (mỗi biến thể
      lấy cấu hình đã tune của nó), chọn trong {gate, concat, mean, fixed}, là `full` của 4 dataset còn lại (MKG-Y,
      FB15K-237-ind, VRD-Trans, Spatial-VG). Trong bài: cách gộp được chọn như một siêu tham số trên valid, cùng ngân sách tune;
      nếu không phải gate thì RQ2 trả lời là gate thích nghi không tốt hơn cách gộp tĩnh. Biến thể `constant` giữ cách gộp của
      `full` được chọn.
    - **Luật mở rộng biên (mọi mô hình, kể cả baseline):** thang lr {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}, thang dropout
      {0; 0,1; 0,3; 0,5}. Nếu cấu hình chọn của một biến thể nằm ở biên của khoảng đã thử theo một trục (và chưa chạm biên tự
      nhiên, ví dụ dropout 0), thêm điểm một bậc ra ngoài theo trục đó, giữ trục kia ở giá trị đã chọn; lặp lại cho tới khi cấu
      hình chọn nằm bên trong, tối đa 2 bậc ra ngoài lưới gốc mỗi hướng. `tune_summary.py` tính các điểm cần thêm; notebook chạy
      chúng. Điểm thêm cũng chỉ nhìn valid.
  - **Kết quả FB15k-237-IMG (xong 22/11/2026; code `a77d949` / `6d6342b`; 49 lần chạy, tất cả trên GPU).** Gồm lưới gốc
    36 lần, 12 điểm mở rộng biên và 1 lần chạy lại 400 epoch:

    | Biến thể | lr / dropout | MRR valid | Epoch tốt nhất |
    |---|---|---|---|
    | fixed | 1e-3 / 0,1 | **0,3302** | 110 |
    | no_depth | 1e-3 / 0 | **0,3302** | 170 |
    | mean | 1e-3 / 0,3 | 0,3275 | 150 |
    | concat | 1e-3 / 0,1 | 0,3264 | 130 |
    | full (gate) | 1e-4 / 0,1 | 0,3247 | 190 |
    | constant | 1e-4 / 0,1 | 0,3244 | 150 |

    - **Lưới đã bao đủ.** Mọi điểm mở rộng biên đều kém hơn hoặc ngang cấu hình đã chọn. Ngoại lệ duy nhất là `no_depth`, với
      dropout 0 hơn dropout 0,1 khoảng 0,0025; dropout 0 là biên tự nhiên nên không mở rộng thêm.
    - **Luật hội tụ cho `full`:** lần chạy 400 epoch đạt đỉnh ở đúng epoch 190 (0,3247), rồi dao động trong khoảng
      0,322–0,325 đến epoch 400. Như vậy mô hình đã hội tụ, và ngân sách 200 epoch là đủ.
    - **Cách các biến thể xếp hạng:** MRR các biến thể chỉ cách nhau khoảng 0,006. Gate kém hơn ba cách gộp tĩnh, và depth
      không giúp trên FB15k: `no_depth` bằng biến thể có depth tốt nhất.
    - **Cách đặt tên lần chạy lại:** lần chạy lại hội tụ mang hậu tố `-ep<epochs>` trong tên cấu hình (`train.py`
      `config_tag`) để không trùng lần chạy theo ngân sách. `tune_summary.py` đề xuất lần chạy lại đúng một lần, xét hội tụ trên
      lần chạy dài nhất của cấu hình đã chọn, và chọn cấu hình tốt nhất trên mọi lần chạy. Chế độ "Mở rộng biên" của notebook
      chạy cả hai luật.
  - **Kết quả Spatial-VRD trên `v0` mới (xong 22/11/2026; 47 lần, tất cả trên GPU).** Dữ liệu là
    76.959 / 8.571 / 21.486 bộ ba. Gồm lưới gốc 36 lần và 11 điểm mở rộng biên:

    | Biến thể | lr / dropout | MRR valid | Epoch tốt nhất | Tốt nhất trong lưới gốc |
    |---|---|---|---|---|
    | concat | 1e-4 / 0 | **0,2670** | 60 | 0,2586 (1e-4 / 0,1) |
    | fixed | 1e-3 / 0 | 0,2650 | 20 | 0,2576 (1e-3 / 0,1) |
    | mean | 1e-3 / 0 | 0,2643 | 30 | 0,2583 (1e-3 / 0,1) |
    | constant | 1e-4 / 0 | 0,2566 | 30 | 0,2446 (1e-4 / 0,1) |
    | no_depth | 3e-4 / 0 | 0,2560 | 20 | 0,2497 (3e-4 / 0,1) |
    | full (gate) | 1e-4 / 0 | 0,2542 | 30 | 0,2446 (1e-4 / 0,1) |

    - **Dropout 0 thắng ở cả 6 biến thể,** hơn dropout 0,1 khoảng +0,006 đến +0,012. Dropout 0 là biên tự nhiên, nên lưới kết
      thúc ở đó. Các điểm lr một bậc ra ngoài (3e-5, 3e-3) đều kém hơn.
    - **Hạn chế:** ở dropout 0, mỗi biến thể chỉ được thử với đúng một lr (lr đã chọn ở dropout 0,1). Luật mở rộng biên đã chốt
      trước không đòi thử thêm, vì lr đã chọn nằm bên trong khoảng lr đã thử. Phải ghi điều này trong bài.
    - **Thứ hạng giữ nguyên như trên dữ liệu cũ:**
      - các cách gộp tĩnh hơn `no_depth` khoảng +0,008 đến +0,011;
      - gate kém `no_depth` 0,002.
    - **Mức MRR:** ở dropout 0,1, mức thấp hơn dữ liệu cũ khoảng 0,003–0,004, đúng bằng phần MRR mà các triplet tự nối từng
      đóng góp.
    - **`constant` gần như trùng `full`** vì Spatial-VRD chỉ có 2 thực thể thiếu ảnh.
  - **Kết quả luật chọn cách gộp (22/11/2026; luật đặt ngày 20/11):** MRR valid trung bình trên Spatial-VRD và FB15k-237-IMG,
    mỗi biến thể lấy cấu hình đã tune của nó:

    | Cách gộp | Spatial-VRD | FB15k-237-IMG | Trung bình |
    |---|---|---|---|
    | **fixed** | 0,2650 | 0,3302 | **0,2976** |
    | concat | 0,2670 | 0,3264 | 0,2967 |
    | mean | 0,2643 | 0,3275 | 0,2959 |
    | gate | 0,2542 | 0,3247 | 0,2895 |

    - **Kết quả:** `full` của 4 dataset còn lại (MKG-Y, FB15K-237-ind, Spatial-VRD-Trans, Spatial-VG) dùng cách gộp **fixed**,
      tức một trọng số vô hướng học được giữa RGB và depth. Notebook tune `fixed`, `no_depth` và `constant_fixed` ở các bộ này (Spatial-VG không có
      `constant_fixed`, xem bên dưới).
    - **Cách ghi trong bài:**
      - ba cách gộp tĩnh tương đương nhau, vì cách biệt 0,001 nhỏ hơn mức nhiễu;
      - gate thích nghi kém rõ, khoảng −0,007 đến −0,008 (trả lời RQ2);
      - lợi ích của depth chỉ thấy trên scene graph: trên VRD, `fixed` hơn `no_depth` +0,009, còn trên FB15k hai biến thể bằng
        nhau.
    - **Biến thể `constant_fixed` (quyết định 22/11/2026, người dùng duyệt):** theo luật ngày 20/11, biến thể vector hằng
      giữ cách gộp của `full` được chọn. Vì vậy thêm biến thể mới `constant_fixed`: cách gộp `fixed`, vector hằng cho thực
      thể thiếu ảnh, không mặt nạ. Nó khác `fixed` đúng ở cách xử lý thiếu ảnh, nên chênh lệch `fixed` − `constant_fixed` là
      phần lợi của mặt nạ + vector học được.
      - Giữ nguyên `constant` (gate) cùng kết quả đã có, để không lẫn tên.
      - Tune như mọi biến thể khác (lưới gốc + mở rộng biên + luật hội tụ) trên FB15k-237-IMG, Spatial-VRD, MKG-Y,
        FB15K-237-ind và Spatial-VRD-Trans.
      - **Không chạy ở Spatial-VG:** chỉ 6 box thiếu ảnh trên 1,44 triệu thực thể, nên biến thể này gần như trùng `fixed`
        (giống `constant` trùng `full` trên VRD với 2 thực thể thiếu ảnh), trong khi mỗi lần chạy VG rất đắt. Ghi lý do
        này trong bài.
  - **Kết quả tune đến 23/11/2026** (code `c924941` / `69ab9d0`; thời gian mỗi lần đều đặn ở mức GPU: VRD-Trans 8 phút
    cho 100 epoch, MKG-Y 19 phút cho 1000 epoch). FB15K-237-ind và Spatial-VG chưa chạy.
    - **Spatial-VRD, `constant_fixed` (8 lần, xong):** 1e-3 / 0, MRR valid 0,2649, epoch tốt nhất 20. Bằng `fixed` (0,2650),
      đúng như dự kiến vì chỉ có 2 thực thể thiếu ảnh.
    - **Spatial-VRD-Trans (28 lần, xong: lưới gốc, mở rộng biên, luật hội tụ):**

      | Biến thể | lr / dropout | MRR valid | Epoch tốt nhất / ngân sách | Hội tụ |
      |---|---|---|---|---|
      | fixed | 3e-4 / 0 | **0,3611** | 200 / 200 | Chưa, sau khi đã gấp đôi ngân sách |
      | constant_fixed | 1e-3 / 0 | 0,3565 | 90 / 100 | Có |
      | no_depth | 1e-3 / 0 | 0,3503 | 100 / 200 | Có (lần chạy 200 epoch vẫn đạt đỉnh ở epoch 100) |

      - **Dropout 0 thắng ở cả 3 biến thể,** như trên Spatial-VRD.
      - **`fixed` chưa hội tụ sau khi đã gấp đôi.** Luật hội tụ chỉ chạy lại một lần (quyết định 23/11/2026, người dùng
        duyệt: giữ luật, không chạy thêm). Ghi trong bài là hạn chế. Chiều của nó: train thêm chỉ có thể làm `fixed` tăng,
        nên Δdepth đang bị tính thấp đi, không bị thổi phồng.
      - **Δdepth:** `fixed` hơn `no_depth` +0,011. So cùng 100 epoch thì `fixed` 3e-4 / 0 đạt 0,3565, còn khoảng +0,006.
      - **Ngân sách 100 epoch hơi ngắn cho bộ này:** nhiều cấu hình đạt đỉnh đúng ở epoch cuối.
      - **MRR cao hơn hẳn Spatial-VRD** (0,36 so với 0,265) dù mô hình không có embedding theo ID. Giả thuyết: mỗi box có
        một vector đặc trưng riêng, nên khi thực thể đã xuất hiện trong train, mô hình có thể nhớ luôn vector đó, và vector
        này gần như đóng vai một ID. Cần tính đến điều này khi so VRD-Trans với VRD (P5.5).
    - **MKG-Y (25 lần, xong 23/11: lưới gốc, mở rộng biên, luật hội tụ).** 519 / 15.000 thực thể thiếu ảnh:

      | Biến thể | lr / dropout | MRR valid | Epoch tốt nhất / ngân sách | Hội tụ |
      |---|---|---|---|---|
      | fixed | 3e-4 / 0,3 | 0,3785 | 1100 / 2000 | Có (bản 1000 epoch: 0,3784 ở epoch 950) |
      | constant_fixed | 3e-3 / 0,3 | 0,3777 | 800 / 1000 | Có (điểm 1e-2 / 0,3 kém hơn: 0,3696) |
      | no_depth | 1e-3 / 0,3 | 0,3770 | 400 / 1000 | Có |

      - **Ba biến thể cách nhau khoảng 0,0015, tức cỡ nhiễu.** Như vậy depth không giúp, giống FB15k-237-IMG. Mặt nạ và
        vector học được cũng không hơn vector hằng.
      - **Dropout 0,3 thắng ở cả 3 biến thể,** ngược với hai bộ VRD. Các điểm dropout 0,5 đều kém hơn.
    - **FB15k-237-IMG, `constant_fixed` (8 lần, xong 23/11):** 1e-3 / 0,1, MRR valid 0,3300, epoch tốt nhất 70. Bằng
      `fixed` (0,3302) và `no_depth` (0,3302).
    - **FB15K-237-ind (18 lần, xong lưới gốc 24/11; còn mở rộng biên).** 249 / 14.541 thực thể thiếu ảnh; 33 phút mỗi
      lần:

      | Biến thể | lr / dropout | MRR valid | Epoch tốt nhất / 200 | Còn phải chạy |
      |---|---|---|---|---|
      | no_depth | 1e-3 / 0,3 | 0,2557 | 30 | 3e-3 / 0,3; 1e-3 / 0,5 |
      | fixed | 3e-4 / 0,3 | 0,2551 | 50 | 3e-4 / 0,5 |
      | constant_fixed | 1e-3 / 0,3 | 0,2551 | 30 | 3e-3 / 0,3; 1e-3 / 0,5 |

      - **Ba biến thể cách nhau 0,0006, tức cỡ nhiễu:** bộ MMKG thứ ba mà depth không giúp.
      - Epoch tốt nhất rất sớm (20–130 / 200) và dropout 0,3 thắng ở cả 3 biến thể, tức mô hình học thuộc nhanh khi thực
        thể valid chưa từng thấy.
      - Mức tuyệt đối thấp hơn nhiều so với số công bố của CMR (MRR test 0,371).
    - **Spatial-VG (12 lần, xong lưới gốc 24/11; còn mở rộng biên).** Valid là tập con cố định 5.000 bộ ba (mục 4.9);
      35 phút mỗi lần với 1,44 triệu thực thể:

      | Biến thể | lr / dropout | MRR valid | Epoch tốt nhất / 100 | Còn phải chạy |
      |---|---|---|---|---|
      | fixed | 3e-4 / 0,1 | **0,3221** | 70 | 3e-4 / 0 |
      | no_depth | 3e-4 / 0,1 | 0,3105 | 90 | 3e-4 / 0 |

      - **Δdepth = +0,012,** cùng cỡ với hai bộ VRD. `fixed` hơn `no_depth` ở cả 6 cấu hình (+0,010 đến +0,015), nên
        chênh lệch ổn định dù tập valid nhỏ.
      - Dropout 0,1 hơn 0,3 khoảng 0,04 ở mọi lr; luật biên thêm điểm dropout 0 (nơi hai bộ VRD đạt tốt nhất).
    - **Tổng hợp đến 25/11 (MRR valid của cấu hình chọn; FB15K-237-ind và Spatial-VG chưa mở rộng biên):**

      | Dataset | fixed | no_depth | constant_fixed | Δdepth (fixed − no_depth) |
      |---|---|---|---|---|
      | FB15k-237-IMG | 0,3302 | 0,3302 | 0,3300 | 0,000 |
      | MKG-Y | 0,3785 | 0,3770 | 0,3777 | +0,0015 |
      | FB15K-237-ind | 0,2551 | 0,2557 | 0,2551 | −0,0006 |
      | Spatial-VRD | 0,2650 | 0,2560 | 0,2649 | +0,009 |
      | Spatial-VRD-Trans | 0,3611 | 0,3503 | 0,3565 | +0,011 (+0,006 nếu cùng 100 epoch) |
      | Spatial-VG | 0,3221 | 0,3105 | — (không chạy) | +0,012 |

      - **Δdepth chỉ dương trên scene graph,** nhất quán trên cả 6 bộ: 3 bộ MMKG không vượt cỡ nhiễu (−0,0006 đến
        +0,0015), 3 bộ MMSG từ +0,009 đến +0,012. Bảng 2 × 2 bên dưới tách phần lợi này giữa vector depth và số độ sâu
        theo vùng.
      - **`constant_fixed` bằng `fixed` ở mọi bộ:** cơ chế mặt nạ + vector học được cho thực thể thiếu ảnh (P2.6) không
        cho lợi ích đo được, có thể vì ảnh thiếu ít (FB15k 1,7%, MKG-Y 3,5%). Không trình bày nó như một đóng góp. Mặt tốt:
        chênh lệch với baseline không thể quy cho cách xử lý thiếu ảnh.
      - **Dropout tốt nhất khác theo loại dữ liệu:** 0 trên hai bộ VRD (Spatial-VG: 0,1 trong lưới gốc, điểm 0 chưa chạy),
        0,1 trên FB15k-237-IMG, 0,3 trên MKG-Y và FB15K-237-ind. Đây là lý do phải tune riêng từng dataset.
    - **Mở rộng biên FB15K-237-ind và Spatial-VG (xong; kiểm 27/11/2026 từ metric trên HF):** 10 lần, tất cả `--tune`,
      không có số test, commit `55a27f7` (FB15K-237-ind) và `2f12eab` (Spatial-VG); mọi biến thể giờ "final".
      - FB15K-237-ind: `fixed` 3e-4 / 0,5 → **0,2563** (epoch 80 / 200), thành cấu hình chọn (dropout 0,5 là đầu thang,
        dừng ở đó). `no_depth`: 1e-3 / 0,5 → 0,2539 và 3e-3 / 0,3 → 0,2521, giữ 1e-3 / 0,3 (0,2557). `constant_fixed`:
        1e-3 / 0,5 → 0,2545 và 3e-3 / 0,3 → 0,2508, giữ 1e-3 / 0,3 (0,2551).
      - Spatial-VG: dropout 0 thắng ở cả hai. `fixed` 3e-4 / 0 → **0,3314** (epoch 70 / 100). `no_depth` 3e-4 / 0 →
        0,3214 ở epoch 100 / 100, chạy lại 200 epoch theo luật hội tụ → **0,3216** (epoch 170 / 200, hội tụ). Như ở hai
        bộ VRD, ở dropout 0 chỉ thử một lr.
      - Spatial-VG `depth_stats_only` (mô hình chính trên MMSG) được tune thêm cho E3 (thiết kế E3 mục 5.2), cùng lưới
        và cùng luật. **Xong 28/11/2026** (7 lần, tất cả `--tune`, không có số test, commit `31d7f51`): lưới gốc tốt
        nhất 3e-4 / 0,1 → 0,3220 (epoch 70); điểm biên 3e-4 / 0 → **0,3295** (epoch 90 / 100), thành cấu hình chọn.
        "final": lr nằm giữa lưới, dropout 0 là đầu thang, epoch tốt nhất 90 không vượt 90 % ngân sách nên không chạy lại
        200 epoch. Δ (valid) so với `no_depth` +0,0079.
    - **Tổng hợp cuối (MRR valid của cấu hình chọn, 27/11/2026):**

      | Dataset | fixed | no_depth | constant_fixed | Δdepth (fixed − no_depth) |
      |---|---|---|---|---|
      | FB15k-237-IMG | 0,3302 | 0,3302 | 0,3300 | 0,000 |
      | MKG-Y | 0,3785 | 0,3770 | 0,3777 | +0,0015 |
      | FB15K-237-ind | 0,2563 | 0,2557 | 0,2551 | +0,0006 |
      | Spatial-VRD | 0,2650 | 0,2560 | 0,2649 | +0,009 |
      | Spatial-VRD-Trans | 0,3611 | 0,3503 | 0,3565 | +0,011 (+0,006 nếu cùng 100 epoch) |
      | Spatial-VG | 0,3314 | 0,3216 | — (không chạy) | +0,0098 |

      Kết luận không đổi so với bảng 25/11: 3 bộ MMKG trong cỡ nhiễu (0 đến +0,0015), 3 bộ MMSG +0,009 đến +0,011.
  - **Bảng 2 × 2 của depth trên scene graph (quyết định 24/11/2026, người dùng duyệt).**
    - **Vấn đề:** trên scene graph, "có depth" gồm hai phần: vector depth (DINOv2 của ảnh depth) và các số độ sâu theo
      vùng (`depth_stats`, P2.9). Trên MMKG chỉ có vector depth. Probe P2.9 cho thấy vector depth gần như không thêm gì,
      nên chênh lệch MMKG / MMSG có thể chỉ phản ánh việc có `depth_stats` hay không, và cần biết nhánh vector depth (cùng
      câu hỏi RQ2 về cách gộp RGB với depth) có còn cần khi đã có `depth_stats` hay không.
    - **Thiết kế:** hai biến thể mới, cùng thiết kế đóng băng, tune đủ (lưới gốc + mở rộng biên + luật hội tụ) trên
      Spatial-VRD và Spatial-VRD-Trans:

      | | Không `depth_stats` | Có `depth_stats` |
      |---|---|---|
      | **Không vector depth** | `no_depth` | `depth_stats_only` |
      | **Có vector depth** | `depth_map_only` | `fixed` |

      - `depth_map_only` = `fixed` không có `depth_stats`. `depth_stats_only` = `no_depth` cộng số hạng W_s s. Mọi
        biến thể có depth khác vẫn dùng `depth_stats` trên scene graph như trước (`VARIANT_DEPTH_STATS` trong
        `core/models/end_to_end.py`).
      - `depth_dropout` 0,3 áp dụng cho mọi đầu vào depth của một thực thể: vector và số độ sâu bị bỏ cùng lúc ở
        `fixed`, và bỏ riêng số độ sâu ở `depth_stats_only`. Số lần gọi số ngẫu nhiên không đổi với các biến thể cũ: đã
        kiểm tra trên Spatial-VRD, `fixed` 2 epoch cho cùng loss và MRR với code `69ab9d0`.
      - **Không làm trên MMKG:** số hạng W_s (s_h − s_t) là hiệu độ sâu giữa đầu và đuôi, chỉ có nghĩa khi hai thực thể
        nằm trong cùng một ảnh (cùng không gian nhìn, định nghĩa MMSG). Hai thực thể KG có ảnh khác nhau, nên hiệu này
        không có nghĩa. Bài phải ghi rõ lý do này. **Không tune trên Spatial-VG** (quá đắt).
      - **Đọc kết quả:** `depth_map_only` ≈ `no_depth` nghĩa là vector depth không giúp ở đâu cả. Nếu `depth_stats_only`
        ≈ `fixed` thì nhánh vector depth là thừa, và RQ2 phải viết lại theo hướng đó.
    - **Kết quả Spatial-VRD (xong 25/11/2026; mỗi biến thể mới 8 lần, lưới gốc + mở rộng biên; cả hai hội tụ, không cần
      thêm điểm):** MRR valid của cấu hình chọn.

      | | Không `depth_stats` | Có `depth_stats` | Δ do `depth_stats` |
      |---|---|---|---|
      | **Không vector depth** | `no_depth` 0,2560 (3e-4 / 0, ep 20) | `depth_stats_only` 0,2670 (1e-4 / 0, ep 50) | +0,011 |
      | **Có vector depth** | `depth_map_only` 0,2566 (1e-3 / 0, ep 20) | `fixed` 0,2650 (1e-3 / 0, ep 20) | +0,008 |
      | **Δ do vector depth** | +0,0006 | −0,002 | |

      - **Toàn bộ Δdepth +0,009 của Spatial-VRD đến từ `depth_stats`:** thêm số độ sâu tăng khoảng +0,01 dù có hay không
        có vector depth; thêm vector depth không đổi gì (+0,0006 khi không có số độ sâu, −0,002 khi có). Hai yếu tố gần
        như không tương tác. `depth_map_only` ≈ `no_depth` khớp với probe P2.9.
      - Không phụ thuộc riêng cấu hình được chọn: ở cả 6 cấu hình chung của lưới (lr 1e-4 / 3e-4 / 1e-3 × dropout
        0,1 / 0,3), `depth_map_only` không cao hơn `no_depth` (−0,0007 đến −0,015), còn `depth_stats_only` không thấp
        hơn `fixed` (0 đến +0,012).
      - **Giới hạn:** 1 seed, MRR valid. Chênh lệch dưới khoảng 0,003 (như `depth_stats_only` − `fixed`) chưa phân biệt
        được với nhiễu.
    - **Kết quả Spatial-VRD-Trans (xong 25/11/2026; `depth_map_only` 8 lần, `depth_stats_only` 9 lần; cả hai không cần
      thêm điểm biên):** MRR valid của cấu hình chọn.

      | | Không `depth_stats` | Có `depth_stats` | Δ do `depth_stats` |
      |---|---|---|---|
      | **Không vector depth** | `no_depth` 0,3503 (1e-3 / 0, ep 100; nhân đôi: vẫn ep 100) | `depth_stats_only` 0,3636 (3e-4 / 0, ep 200 / 200) | +0,013 |
      | **Có vector depth** | `depth_map_only` 0,3464 (1e-3 / 0, ep 90) | `fixed` 0,3611 (3e-4 / 0, ep 200 / 200) | +0,015 |
      | **Δ do vector depth** | −0,004 | −0,0025 | |

      - **Lặp lại đúng kết quả Spatial-VRD:** `depth_stats` cho khoảng +0,013 đến +0,015, vector depth không giúp (−0,004
        và −0,0025).
      - `depth_stats_only` và `fixed` vẫn có epoch tốt nhất ở cuối sau khi nhân đôi ngân sách (luật hội tụ chỉ chạy lại
        một lần, báo như giới hạn), nên số của hai ô này là cận dưới. So cùng 100 epoch ở 3e-4 / 0: `depth_stats_only`
        0,3590, `fixed` 0,3565, so với `no_depth` 0,3503 và `depth_map_only` 0,3464. Kết luận không đổi.
      - Ở cả 6 cấu hình chung của lưới (bản 100 epoch), `depth_map_only` thấp hơn `no_depth` (−0,003 đến −0,017), còn
        `depth_stats_only` cao hơn `fixed` (+0,004 đến +0,021).
    - **Tổng hợp 2 bộ (12 cặp cấu hình chung):** thêm vector depth không lần nào làm tăng MRR (0 trên 12, chênh từ
      −0,0007 đến −0,017). Thêm `depth_stats` vào mô hình đã có vector depth không lần nào làm giảm (0 đến +0,021). Như
      vậy Δdepth dương trên scene graph là của số độ sâu theo vùng (hiệu độ sâu giữa đầu và đuôi trong cùng ảnh), còn nhánh
      vector depth (DINOv2 trên ảnh depth) không có ích, thậm chí hơi có hại. Giới hạn: 1 seed, MRR valid, không làm trên
      Spatial-VG.
    - **Mô hình chính:** đã chọn ở P6.0 E2 (26/11/2026): `depth_stats_only` trên MMSG. Cách viết RQ2 và đóng góp về
      depth theo C3 / C4 của P6.0.
  - **Chạy tiếp khi bị ngắt (20/11/2026):** sau mỗi lần valid, `train.py` ghi `resume_<stem>.pt`. File gồm model, optimizer,
    trạng thái RNG, checkpoint tốt nhất và lịch sử, và được ghi nguyên khối nên không bị hỏng nếu bị ngắt giữa lúc ghi. Lần chạy
    sau có cùng stem và cùng tham số huấn luyện sẽ train tiếp từ đó, với cùng batch và dropout như khi không bị ngắt. Nếu tham
    số khác thì từ chối. Các epoch đã chạy tiếp được ghi vào `resumed_at` trong metric, và file bị xoá khi chạy xong. Notebook
    GeometryMMKG đẩy file này cùng log lên repo private `geometry-mmkg-resume`, cách nhau ít nhất N phút (mặc định 10). Khi bấm
    lại, notebook tải về để chạy tiếp. Baseline không có cơ chế này, vì phải sửa code gốc.
  - **Quyết định (22/11/2026, người dùng duyệt), sau khi bỏ triplet tự nối của Spatial-VRD (P0.4, 21/11/2026):**
    - **Giữ thiết kế đóng băng (P2.9).** Dữ liệu dev cũ chỉ khác ở 43/8.614 bộ ba valid (0,5%), nên MRR valid lệch tối đa khoảng
      0,005. Mỗi quyết định thiết kế hoặc được xác nhận thêm trên FB15k-237-IMG (không đổi), như `input_norm`, `depth_dropout`
      và `text_proj`, hoặc có cách biệt lớn hơn mức đó, như số độ sâu theo vùng (+0,010 đến +0,013). `rel_gate` đã bị bỏ nên
      không bị ảnh hưởng.
    - **Tune lại Spatial-VRD từ đầu** (lưới gốc và mở rộng biên) trên `v0` mới. Luật chọn cách gộp dùng kết quả VRD mới này.

### P3. Baseline

**Quy tắc bắt buộc: baseline phải chạy đúng kiến trúc gốc. Không sửa code can thiệp vào kiến trúc.**
- *Kiến trúc* = mọi thứ quyết định cách mô hình tính điểm một bộ ba: các module và lớp (projection, pooling, fusion, attention, expert, generator), cách gộp modality, hàm score, cách khởi tạo embedding. Giữ nguyên code gốc của tác giả, kể cả các số chiều gắn cứng.
- *Được phép sửa* (ngoài kiến trúc, mỗi thay đổi ghi vào phụ lục kèm diff so với mã gốc): đường dẫn và nạp dữ liệu; giao thức đánh giá (ghi rank, filtered head + tail, luật bằng điểm dưới bảng tiêu chí); chọn checkpoint theo valid (`ValidSelector`); seed; sửa lỗi tương thích phiên bản thư viện (ví dụ `weights_only=False`); cờ có sẵn trong code gốc (ví dụ `type_constrain=False`, `-use_pool 0`).
- *Đưa depth vào baseline:* chỉ ở **tầng dữ liệu**. Ghép đặc trưng RGB và depth (trung bình hoặc nối) rồi đưa vào ô ảnh có sẵn, khi mô hình gốc tự lấy số chiều từ dữ liệu; hoặc dùng một đường N-modality mà tác giả đã phát hành sẵn. Không thêm nhánh, lớp hay expert mới.
- Nếu một baseline không nhận được dữ liệu của mình mà không sửa kiến trúc (ví dụ gắn cứng số chiều đặc trưng), thì **không chạy baseline đó ở ô ấy** và giải thích trong bài. Không viết bản chỉnh sửa.
- Baseline transductive (embedding theo ID) ở ô inductive: **chạy nguyên bản**, 1 seed, trên FB15K-237-ind và Spatial-VRD; không chạy trên Spatial-VG (1,44M thực thể, tốn GPU mà không thêm thông tin). `entity2id` chứa mọi thực thể nên code gốc chạy được; số đo được là mức mô hình gốc tổng quát hoá sang thực thể mới, báo đúng như vậy. Δdepth ở hàng inductive dựa chủ yếu trên GeometryMMKG và Feature-TransE; CMR là mốc tham chiếu inductive nguyên bản.
- Phụ lục: `baselines/PROVENANCE.md` (nguồn mã gốc, bảng thay đổi theo loại được phép) và `baselines/patches/<baseline>.diff` (diff đầy đủ với mã gốc).

Bảng dưới là các tiêu chí phải đạt trước khi đưa số baseline vào bài:

| # | Tiêu chí | Trạng thái |
|---|---|---|
| 0 | **Kiến trúc baseline giữ nguyên code gốc**; mọi thay đổi ngoài kiến trúc có diff trong phụ lục | [x] NativE, SNAG (P3.0d); [ ] MoMoK, CMR khi thêm vào |
| 1 | Chạy lại được số của paper gốc trên dataset gốc bằng script gốc (sai lệch khoảng ±1 MRR), với `-select_on original`. Mục đích: chứng minh code đã sửa (rank_file, ValidSelector) vẫn giống code gốc khi tắt các phần thêm | [x] NativE trên DB15K (−0,84), SNAG trên MKG-Y (−0,48) (P3.0b, 19/11/2026); MoMoK trên MKG-Y (−0,08), CMR trên FB15K-237-ind (−0,3) (P3.6, P3.7, 26/11/2026) |
| 2 | **Mọi model chọn checkpoint theo valid MRR, chỉ đụng tới test một lần** | [x] code (P3.0a) |
| 3 | Cùng giao thức đánh giá (filtered, head+tail, không ràng buộc type, luật bằng điểm: xem ghi chú dưới bảng) | [x] P1; [ ] luật bằng điểm thống nhất (dưới bảng; code NativE / SNAG xong 03/12/2026, chưa chạy trên Molab) |
| 4 | Cùng feature (`ent_*_emb.pt`, 768 chiều) cho mọi model; ghi rõ là không dùng feature gốc của baseline | [x] dữ liệu; [ ] ghi trong bài |
| 5 | Tuning siêu tham số với **cùng ngân sách** trên valid cho mọi model, kể cả GeometryMMKG; xuất phát từ config gốc của tác giả | [ ] code máy tune NativE / SNAG / MoMoK xong 03/12/2026 (P3.3, P3.6; luật ngân sách epoch B và B đã biết ở P4.0); đang chạy trên Molab từ 03/12/2026 (tiến độ ở P4.0); chưa có ô nào tune xong |
| 6 | 3 seed cho các ô chính, báo mean ± std; Δ kèm khoảng tin cậy bootstrap | [ ] chạy chính thức seed 43, 44 của baseline nằm sau bước tune (P4.0); script tổng hợp `scripts/baseline_tune_summary.py` và `scripts/e5_summary.py` xong 03/12/2026; đủ 19 / 19 ô, đã đọc 21/12/2026 (P6.0, E5) |
| 7 | Đặt tên phân biệt: `NativE` (gốc) / `NativE+D(mean)` / `NativE+Dstat` (depth đưa vào ô ảnh ở tầng dữ liệu); tương tự cho SNAG, MoMoK. `+D(concat)` bỏ từ 28/11/2026 (mục 3.2), chỉ còn ở các lần đã chạy. Feature-TransE có bốn tên: `Feature-TransE` (`no_depth`) / `+D` (vector depth, không 9 số) / `+D+Dstat` (vector depth và 9 số) / `+Dstat` (`depth_stats_only`); không gọi `depth` là `fixed`. Trên MMKG (FB15k-237-IMG, MKG-Y, FB15K-237-ind) `depth` = [text; RGB; depth] không có 9 số, tức `+D`. Trên MMSG `depth` = `+D+Dstat`, ô `+D` để trống; bảng MMSG xếp 2 × 2 theo đầu vào (hàng: có / không vector depth; cột: có / không 9 số), kèm chú thích: Feature-TransE nối đặc trưng rồi đưa qua MLP, không có bước gộp; ô +D+Dstat nhận cùng đầu vào với `fixed` nhưng không cùng cơ chế | [ ] |

**Luật bằng điểm (27/11/2026).** Rank = 1 + số ứng viên điểm cao hơn + ½ số ứng viên bằng điểm (đáp án không tính; các đáp án đúng khác đã lọc ra). Đây là rank kỳ vọng khi xếp ngẫu nhiên các ứng viên bằng điểm ("realistic rank", Berrendorf và cs. 2020; Sun và cs., ACL 2020 chỉ ra luật chỉ đếm ứng viên cao hơn làm phồng số của mô hình cho nhiều điểm bằng nhau). Với điểm liên tục thì gần như không có bằng điểm, và luật này cho đúng số của luật cũ (1 + số cao hơn).
- Lý do đổi: CMR + kNN trên Spatial-VRD chọn λ = 1, tức điểm chỉ còn từ bộ nhớ kNN. Mỗi câu hỏi chỉ khoảng 32 thực thể có điểm khác 0, hơn 93 nghìn thực thể còn lại bằng 0. Luật cũ xếp đáp án ngoài nhóm kNN ở khoảng hạng 30 thay vì khoảng 47 nghìn (rank lớn nhất trong file test là 33, MR 23,1), làm MRR test phồng lên 0,194 so với 0,158 theo thứ tự sắp xếp của chính code CMR (P3.7).
- Đã áp dụng: CMR (`gm_rank` trong `baselines/patches/CMR.diff`; λ cũng chọn trên valid theo luật này), MoMoK (`get_protocol_metrics`; điểm sigmoid float32 bão hoà đúng 1,0 khi logit lớn hơn khoảng 17), `scripts/compute_metrics.py` (đọc rank lẻ x,5).
- **Đã áp dụng trong code, chưa chạy trên Molab (03/12/2026):** NativE / SNAG (`ValidSelector.filtered_rank`, `Tester.py`; rank test tính bằng bộ chấm Python nửa hạng, rank C++ giữ làm số đối chiếu: lệch quá 1e-4 MRR thì script thoát với mã 4).
- **Chưa áp dụng:** GeometryMMKG (`core/models/evaluation.py`, phiên E1/E2), MKGformer (`scripts/patch_mkgformer.py`) vẫn chỉ đếm ứng viên cao hơn. Điểm của chúng là khoảng cách hoặc tích vô hướng liên tục, nên chênh lệch dự kiến bằng 0. Việc còn lại: chuyển sang cùng luật, hoặc đếm số bằng điểm trong một lần chạy của mỗi mô hình và ghi là 0 (hoặc không đáng kể) trước khi đưa số vào bài.

- [x] **P3.0a Chọn checkpoint theo valid.** SNAG gốc (`Trainer.run`) cứ mỗi 100 epoch chạy Tester trên **test**, giữ weights có MRR test cao nhất và early-stop theo MRR test (rò rỉ test); NativE `WCGTrainerKuai16KGP` cũng in metric test trong lúc train.
  - `mmkgc/config/ValidSelector.py` (giống hệt nhau trong NativE và SNAG): đánh giá valid bằng Python (filtered, head+tail; luật nửa hạng từ 03/12/2026, trước đó là luật bằng điểm chặt), giữ weights tốt nhất trong RAM (chỉ tham số học được), tùy chọn early-stop và tập con có seed.
  - Tham số: `-select_on {valid,original}` (mặc định `valid`; `original` = hành vi gốc), `-valid_steps`, `-patience` (0 = tắt, giữ nguyên ngân sách epoch), `-valid_max` (0 = toàn bộ).
  - Đã gắn vào `WCGTrainerGP`, `WCGTrainerDB15KGP`, `WCGTrainerKuai16KGP`, SNAG `Trainer` và các run script. Kiểm tra: `tests/test_valid_selector.py`. **Chưa chạy end-to-end** với lib C++ thật (chỉ có trên Linux/Molab).
  - Ở chế độ `valid`, SNAG đặt tên checkpoint `-MRR<x>` theo **MRR valid**; nếu file cùng tên đã tồn tại, `run_mmkgc.py` nạp file cũ (hành vi gốc), nên xoá `checkpoint/` giữa các lần chạy.
- [x] **P3.0b Kiểm tra tái lập** (tiêu chí 1). Cả hai đạt (MRR lệch ≤ 1 điểm); bản SNAG `select_on=valid` xong 03/12/2026 (bên dưới).

  | Seed 42, test | MRR | H@1 | H@3 | H@10 | MR |
  |---|---:|---:|---:|---:|---:|
  | NativE DB15K, paper | 37.16 | 28.01 | 42.25 | 54.13 | |
  | NativE DB15K, mình | 36.32 (−0.84) | 27.28 (−0.73) | 41.35 (−0.90) | 53.02 (−1.11) | 685.3 |
  | SNAG MKG-Y, paper | 39.5 | 35.4 | 41.1 | 47.1 | |
  | SNAG MKG-Y, mình | 39.02 (−0.48) | 34.53 (−0.87) | 41.08 (−0.02) | 46.40 (−0.70) | 1293.4 |

  Số C++ và số Python tính lại từ rank CSV trùng nhau ở cả hai lượt. NativE train đủ 1000 epoch rồi đánh giá test một lần (2 giờ 15 phút trên RTX PRO 6000). SNAG gốc đánh giá test mỗi 100 epoch và early-stop theo MRR test: dừng ở epoch 1900/8000, giữ checkpoint MRR test 0,3902 (19,5 phút).
  - NativE/DB15K: `notebooks/native-db15k-sanity.py` tải embedding gốc từ Google Drive của tác giả (visual `[12842, 4096]`, textual/numeric `[12842, 768]`) và chạy đúng `scripts/run_db15k.sh` với `-select_on=original`, model `AdvRelRotatEDB15K` gốc. Số mục tiêu (arXiv 2406.17605, Table 2/3, NativE "All"): **MRR 37.16 · H@1 28.01 · H@3 42.25 · H@10 54.13**. Kết quả ở `geometry-mmkg-results/native/DB15K-sanity/`.
  - [x] SNAG trên **MKG-Y** (đổi từ MKG-W, 18/11/2026): split và id MKG-Y của tác giả SNAG giống hệt `data/MKG-Y` (và của NativE) theo nội dung, nên lần tái lập này vừa kiểm tra code SNAG vừa kiểm tra dữ liệu v0; sau này SNAG trên MKG-Y v0 chỉ khác đặc trưng (của tác giả so với của mình). Script gốc: `run_base.sh 0 MKG-Y 1 0 Mformer_hd_mean 0.2 0.7 epoch 1 2 Y001`, thêm `-select_on=original -rank_file`.
    - Số mục tiêu (arXiv 2403.06832, Table 1 "MKGC performance on DB15K, MKG-W and MKG-Y", dòng "SnAg (Ours)", cột MKG-Y; đọc trực tiếp bản v1 11/03/2024 và v4 15/01/2025, hai bản giống nhau): **MRR .395 · H@1 .354 · H@3 .411 · H@10 .471**. Bản không có GMNM ("- w/o GMNM"): .387 / .345 / .407 / .457. Paper ghi "hidden dimension d = 256": khớp script (`EMB_DIM=128`, RotatE dùng `dim_e = 2·dim = 256`). Paper không nói cách chọn checkpoint cho MKGC; code gốc chọn theo MRR test (P3.0a), phải ghi rõ trong bài.
    - `notebooks/snag-mkgy-sanity.py`: tải zip của tác giả từ Drive, kiểm tra sha256 của zip và của `MKG-Y-{visual,textual}.pth` (`[15000, 383]`, `[15000, 384]`), `missing.json` (756 thiếu ảnh, 2.684 thiếu mô tả), chỉ giải nén ba file đó. Lệnh = `run_base.sh` (đã kiểm tra trên máy: mở rộng script bằng một `python` giả, ra đúng 21 tham số giống notebook, `CUDA_VISIBLE_DEVICES=0`), cộng `-select_on=original -rank_file`. Nút thứ hai (tuỳ chọn): `-select_on=valid -valid_steps=100 -patience=10` (luật gốc, chỉ thay test bằng valid) để đo mức lạc quan do chọn theo test. Kết quả về `geometry-mmkg-results/snag/MKG-Y-sanity/`. Bản `original` đã chạy (19/11/2026); bản `valid` xong 03/12/2026.
    - **Kết quả `valid` (03/12/2026, Molab, code `d4ca450`, seed 42, đặc trưng của tác giả):** valid đánh giá mỗi 100 epoch, tốt nhất 0,3661 ở epoch 1699, dừng sớm ở epoch 2699 (10 lần không tăng), 27 phút. Test một lần trên checkpoint đó: **MRR 0,3885** · H@1 0,3428 · H@3 0,4086 · H@10 0,4666 · MR 1085,7; rank Python trùng C++. So với bài báo −0,65 điểm MRR (vẫn trong ngưỡng 1 điểm); so với bản `original` chọn theo test (0,3902), cách chọn theo test của code gốc lạc quan hơn 0,17 điểm MRR. Đường valid: 0,040 (99) / 0,200 / 0,312 / 0,343 / 0,356 / 0,358 / 0,361 / 0,3635 (799) rồi đi ngang 0,362–0,366 tới 2699; E = 1199 theo luật ngân sách epoch (chỉ tham khảo, vì dùng đặc trưng của tác giả; ngân sách SNAG trên v0 chốt từ lần chạy config gốc trên v0, thiết kế `docs/superpowers/specs/2026-12-03-baseline-tune-design.md`).
    - Quyết định (19/11/2026): coi là tái lập được khi **MRR lệch ≤ 1 điểm** so với paper (H@k chỉ báo kèm); chạy cả bản `select_on=valid` ngay sau bản gốc. Nếu lệch nhiều: báo nguyên nhân khả dĩ trước, không sửa kiến trúc.
    - **Kết quả `original` (19/11/2026, Molab RTX PRO 6000, torch 2.11, commit `aea72de` + cài `unidecode`, seed 42, 1 lần chạy): MRR 39.02 · H@1 34.53 · H@3 41.08 · H@10 46.40** (MR 1293), lệch so với paper −0.48 · −0.87 · −0.02 · −0.70 điểm → **đạt ngưỡng (|ΔMRR| ≤ 1)**. Rank C++ và Python trùng nhau (2.663 bộ ba test, head + tail). MRR test đạt đỉnh ở epoch 899, dừng sớm ở epoch 1899 (10 lần đánh giá test liên tiếp không vượt), tổng 19,5 phút. Như vậy code (lib C++, patch ghi rank), split MKG-Y và embedding gốc cho ra đúng số của tác giả; checkpoint được chọn theo test như code gốc (P3.0a).
- [x] **P3.0d Mã gốc cho NativE và SNAG** (18/11/2026).
  - NativE: `AdvRelRotatEDB15K.py` giống từng byte với `zjukg/NativE` commit `c72291c` (giữ pooling gắn cứng VGG 4096, chỉ dùng cho P3.0b). Dữ liệu của mình dùng `AdvRelRotatE` (`run_adv_wgan_gp.py`, script gốc `run_mkgy.sh`), vốn tự lấy số chiều từ dữ liệu. Không dùng đường 4-modality (`AdvRelRotatEKuai16K` bắt buộc đủ ảnh, text, audio, video).
  - SNAG: repo GitHub `zjukg/SNAG` không chứa code MKGC; mã gốc là file zip "Dataset and Code" trên Google Drive (`1jIYo7JWXNNi7LZqBIsl103FL8tHcoW-q`, sha256 trong PROVENANCE). `AdvMixRotatE.py` giống từng byte với bản đó. Cờ gốc `use_pool`: khi `use_pool=1` và tên dataset không chứa "MKG", nó pooling cứng theo VGG 4096 chiều, nên dùng `-use_pool 0` cho FB15k-237-IMG và VRD.
  - `notebooks/native.py`: một notebook cho cả 5 dataset (tải `v0` từ HF), ba kịch bản `control` / `dmean` / `dstat` (`dstat` chỉ trên Spatial-VRD-Trans: bảng RGB nối 9 số độ sâu, do `scripts/native_dstat.py` dựng và kiểm trong notebook; `dconcat` đã xoá từ 28/11/2026, mục 3.2). Mỗi kịch bản là một `-dataset` riêng, symlink tới cùng benchmark và tới bảng đặc trưng tương ứng. Cell setup kiểm tra bảng đặc trưng (đúng số thực thể, hữu hạn, dòng thiếu ảnh đúng là vector hằng). Tham số mặc định = `run_mkgy.sh` (dim 250, margin 4, batch 1024, neg 128, lr 1e-4, 1000 epoch), đánh giá valid mỗi 50 epoch. Kịch bản đã có rank CSV trên repo kết quả thì bỏ qua. **Chưa chạy trên Molab.**
  - `scripts/prepare_snag_data.py`: dữ liệu cho SNAG dưới tên dataset riêng (ví dụ `MKG-Y-v0`), không dùng tên của tác giả; ghi `benchmarks/<tên>/` (kèm `type_constrain.txt` theo logic `n-n.py` của tác giả, thử trên split MKG-Y của tác giả ra đúng file của họ), embedding `<tên>-{visual,textual}.pth`, và gộp khoá vào `missing.json` (giữ khoá của tác giả). Code gốc đọc `missing.json` khi tên dataset chứa "MKG" và điền `mean + std·randn` vào các dòng có trong danh sách. Trên MKG-Y: **visual** = 519 thực thể không có ảnh (đều nằm trong 756 thực thể thiếu ảnh của tác giả); **textual** = 2.684 thực thể không có mô tả, **trùng khớp danh sách của tác giả** (`entity2id` giống hệt). Như vậy SNAG thay text-tên của 2.684 thực thể này bằng nhiễu, đúng như code gốc làm với dữ liệu của tác giả, trong khi các model khác vẫn thấy text-tên.
- [ ] **P3.1** Feature-TransE (2-modal và 3-modal).
  - **Code (25/11/2026):** `core/models/feature_transe.py`, do một cộng tác viên viết. Bản dùng cho 6 lần chạy ngày 19/11/2026 có sha256 `2b200bc2…`, đã đối chiếu với `config.json` của các lần chạy. Kiến trúc: nối [text; RGB] (bản `depth`: [text; RGB; depth]) → Linear → ReLU → Dropout → Linear → chuẩn hoá L2 về độ dài 1 → điểm TransE L1. Không có embedding theo ID, cổng hay vector học được cho thực thể thiếu ảnh. Thực thể thiếu ảnh đọc vector hằng (mục 3.2, quy tắc 1). Số tham số trên FB15k-237-IMG: 1.953.024 / 2.542.848.
  - Sửa duy nhất: `forward_fusion` nhận và bỏ qua `geo` (từ P2.9, `in_batch_loss` truyền tham số này cho mọi mô hình; thiếu nó thì code gốc lỗi). Phép tính không đổi.
  - Chạy qua `scripts/train.py --model feature_transe --variant {no_depth,depth,depth_stats_only}` (`depth_stats_only` chỉ trên ba bộ MMSG): cùng loss, cách lấy mẫu âm, chọn checkpoint, ngân sách epoch, `--tune`, chạy tiếp khi bị ngắt và `tune_summary.py` với GeometryMMKG; thư mục `results/feature-transe{,-tune,-dev}/`. Các tuỳ chọn của GeometryMMKG bị tắt cho mô hình này. Script huấn luyện riêng của cộng tác viên không đưa vào repo. Kiểm tra: `tests/test_feature_transe.py` (số tham số, bỏ qua `geo` và mặt nạ, CLI, chạy trọn trên dữ liệu nhỏ, từ chối bảng có dòng thiếu ảnh khác vector hằng).
  - **Kết quả của cộng tác viên (19/11/2026, ngoài giao thức tune):** FB15k-237-IMG, 100 epoch, batch 512, lr 1e-4, dropout 0,1; test MRR `no_depth` 0,2825 / 0,2842 / 0,2846 (seed 42 / 43 / 44, trung bình 0,2838), `depth` 0,2801 / 0,2811 / 0,2818 (0,2810). Δdepth −0,0028 [−0,0041; −0,0015]. Chỉ là một điểm lưới với batch khác quy trình chung, nên chỉ dùng tham khảo.
  - **Số độ sâu theo vùng (quyết định 25/11/2026):** trên 3 bộ scene graph, bản `depth` nối thêm 9 số độ sâu (`ent_depth_stats.pt`, chuẩn hoá theo thực thể train có ảnh; thực thể thiếu ảnh nhận 0, tức một hằng số) vào đầu vào, để nhận đúng thông tin depth như GeometryMMKG (`--depth-stats auto`; tag `dstat` trong tên). Trên FB15k / MKG-Y mô hình giữ nguyên từng tham số như bản của cộng tác viên. Kiểm tra trong `tests/test_feature_transe.py`.
  - **Kiểm tra bản đưa vào (25/11/2026, Molab, code `2f12eab`):** chạy lại đúng config của cộng tác viên (FB15k-237-IMG, `no_depth`, seed 42, batch 512, 100 epoch) qua `train.py --model feature_transe`. MRR valid trùng tới 6 chữ số ở cả 10 lần đánh giá, cùng epoch tốt nhất 40 (0,289223); test MRR 0,2825 · MR 180,6 · H@1 0,2004 · H@3 0,3047 · H@10 0,4480, giống hệt lần chạy cũ. Loss in ra lệch ở chữ số thứ tư chỉ do cách lấy trung bình (theo batch / theo bộ ba). 7,6 giây/epoch.
  - **Biến thể `depth_stats_only` trên 3 bộ MMSG (quyết định 28/11/2026, mục 3.2; đã có trong code):** `[text; RGB; 9 số độ sâu]`,
    không vector depth, để tách vector depth và `depth_stats` như C3. Bản `depth` (`[text; RGB; depth; 9 số]`) ứng với `fixed` về
    đầu vào. Kiến trúc giữ nguyên (nối đầu vào → MLP), chỉ đổi đầu vào: `FeatureTransE` nhận số độ sâu khi không có vector depth,
    `train.py --variant depth_stats_only` (stem `feature-transe_<bộ>_depth_stats_only_dstat_seed<s>`; trên FB15k / MKG-Y từ chối vì
    thiếu số độ sâu), kèm test trong `tests/test_feature_transe.py` và `tests/test_train_cli.py`. Tune đủ trên Spatial-VRD, VRD-Trans
    (3 seed) và Spatial-VG (1 seed). Kết quả: dòng "Kết quả trên MMSG" bên dưới.
  - **Notebook:** `notebooks/geometry.py` có ô chọn mô hình (GeometryMMKG / Feature-TransE) cho ô Tune và ô E3; tên và lệnh tune
    dựng trong `scripts/model_runs.py`, `e3_cells` / `e3_summary` nhận mô hình. Kết quả Feature-TransE ghi vào
    `feature-transe-tune/` và `feature-transe-e3/` (3 biến thể × 3 bộ; seed như E3: Spatial-VRD và VRD-Trans 42 / 43 / 44, Spatial-VG
    42). Bảng E3 của Feature-TransE theo luật đọc ở mục 3.2 điểm 4. NativE `dstat`: chờ máy tune của NativE (phiên khác).
  - **Tên trong bài:** `Feature-TransE` / `+D` / `+D+Dstat` / `+Dstat`, như P3 bảng tên dòng 7: trên MMKG `depth` là `+D`; trên MMSG `depth` là `+D+Dstat`, ô `+D` trống, bảng xếp 2 × 2 theo đầu vào.
  - **Kết quả trên MMSG (đọc từ `feature-transe-tune/`, `feature-transe-e3/` ngày 03/12/2026; code `d4ca450`):**
    - **Tune (valid MRR, cấu hình chọn):**

      | Bộ | `no_depth` | `depth` (+D+Dstat) | `depth_stats_only` (+Dstat) |
      |---|---|---|---|
      | Spatial-VRD (8 cấu hình mỗi biến thể, cả ba chọn lr 1e-4 / dropout 0, 100 epoch, hội tụ) | 0,2293 | 0,2380 | 0,2403 |
      | Spatial-VRD-Trans (cả ba chọn lr 3e-3 / dropout 0,3) | 0,3814 (200 epoch, muộn cả sau khi nhân đôi) | 0,3960 (như vậy) | 0,3833 (100 epoch, hội tụ) |

      Trên VRD-Trans, `no_depth` và `depth` là cận dưới (epoch tốt nhất trong 10 % cuối sau khi nhân đôi; luật hội tụ chỉ
      áp một lần, ghi khi báo).
    - **E3 Spatial-VRD (3 seed, test; seed 42 khớp lần tune, valid +0,0000, cùng epoch tốt nhất 10):**

      | Ô | MRR | MR | H@1 | H@10 | MRR trong ảnh | Đoán quan hệ MRR |
      |---|---|---|---|---|---|---|
      | `no_depth` | 0,2345 ± 0,0005 | 1566 | 0,1504 | 0,3978 | 0,4368 | 0,5269 |
      | `depth` (+D+Dstat) | 0,2435 ± 0,0009 | 1344 | 0,1568 | 0,4115 | 0,4492 | 0,5418 |
      | `depth_stats_only` (+Dstat) | 0,2455 ± 0,0004 | 1433 | 0,1593 | 0,4129 | 0,4455 | 0,5330 |

      Cặp theo luật mục 3.2 điểm 4: +Dstat − Control **+0,0110 "có"** (cả 3 seed dương, khoảng tin cậy từng seed không
      chứa 0); vector depth khi đã có 9 số (`depth` − `depth_stats_only`) −0,0020 "bằng"; +D+Dstat − Control +0,0090 "có".
      Cùng hướng với C3 của GeometryMMKG trên bộ này. **Chưa kết luận:** luật cần cả Spatial-VRD và Spatial-VRD-Trans.
    - **E3 Spatial-VRD-Trans (3 seed, test; đọc 03/12/2026; seed 42 khớp lần tune, valid +0,0000, cùng epoch tốt nhất 200 /
      190 / 90):**

      | Ô | MRR | MR | H@1 | H@10 | MRR trong ảnh | Đoán quan hệ MRR |
      |---|---|---|---|---|---|---|
      | `no_depth` (cận dưới) | 0,3797 ± 0,0015 | 420 | 0,2765 | 0,5786 | 0,5507 | 0,5036 |
      | `depth` (+D+Dstat, cận dưới) | 0,3897 ± 0,0043 | 508 | 0,2887 | 0,5823 | 0,5479 | 0,4961 |
      | `depth_stats_only` (+Dstat) | 0,3823 ± 0,0031 | 350 | 0,2777 | 0,5850 | 0,5593 | 0,4767 |

      `no_depth` và `depth`: 2 / 3 seed có epoch tốt nhất trong 10 % cuối sau khi nhân đôi; `depth_stats_only`: 1 / 3 seed.
      Cặp theo luật mục 3.2 điểm 4:
      - +Dstat − Control: +0,0026 ± 0,0043, **"bằng"** (theo seed −0,0014 / +0,0023 / +0,0071; vế sau là cận dưới nên hiệu
        có thể nhỏ hơn nữa).
      - Vector depth khi đã có 9 số (`depth` − `depth_stats_only`): +0,0074 ± 0,0056, **"chưa rõ"** (+0,0130 / +0,0017 /
        +0,0075; seed 43 có khoảng tin cậy chứa 0; vế trước là cận dưới nên hiệu có thể lớn hơn).
      - +D+Dstat − Control: +0,0100 ± 0,0055, "có" (cả hai vế là cận dưới, không rõ hướng).
    - **Kết luận theo luật đặt trước (28/11/2026):**
      - **C3 không bị bác bỏ với Feature-TransE, báo nguyên trạng.** +Dstat − Control "có" trên Spatial-VRD nhưng "bằng" trên
        VRD-Trans, nên C3 không mở rộng sang Feature-TransE. Không bộ nào "có (âm)".
      - **Vế "vector depth không giúp" không bị bác bỏ.** `depth` − `depth_stats_only` "bằng" trên Spatial-VRD, "chưa rõ" trên
        VRD-Trans.
      - Đọc thêm (không phải kết luận): trên VRD-Trans, vector depth tăng MRR chính (+0,007 đến +0,010) nhưng không tăng MRR
        trong ảnh (−0,003 so với `no_depth`, −0,011 so với `depth_stats_only`), còn `depth_stats_only` tăng MRR trong ảnh
        (+0,009) và có MR thấp nhất. Cả hai biến thể có depth đều giảm đoán quan hệ (−0,008 / −0,027). Lý do khả dĩ cho "bằng"
        như luật đã ghi: 9 số cấp ở tầng dữ liệu, đứng cạnh 768 chiều; ghi vào giới hạn.
    - **Còn lại:** Spatial-VG (tune + 1 seed; chỉ báo, không vào kết luận). Tạm dừng trên Molab (19/12/2026).
  - **Kết quả trên MMKG (ô 9 của bể chung Molab; đọc từ `feature-transe-e3/` bằng `e3_summary` ngày 20/12/2026; code tune và E3
    `7049b2f`):**

    | Bộ (seed) | Cấu hình chọn (valid MRR, epoch tốt nhất / ngân sách) | Test MRR `no_depth` | Test MRR `depth` (+D) | +D − Control [khoảng tin cậy từng seed] | Phán quyết |
    |---|---|---|---|---|---|
    | FB15k-237-IMG (3) | `no_depth` lr 1e-3 / dropout 0,5 (0,3151, 70 / 200); `depth` lr 3e-3 / dropout 0,5 (0,3134, 80 / 200) | 0,3100 ± 0,0011 | 0,3111 ± 0,0016 | +0,0011 ± 0,0026 (−0,0010 [−0,0031; +0,0011] / +0,0041 [+0,0019; +0,0062] / +0,0003 [−0,0018; +0,0025]) | **bằng** |
    | MKG-Y (1) | cả hai lr 1e-3 / dropout 0,3; `no_depth` 0,3402, 850 / 1000; `depth` 0,3391, 1650 / 2000 (chạy lại theo luật hội tụ) | 0,3593 | 0,3530 | −0,0063 [−0,0120; −0,0007] | **có (âm)** |
    | FB15K-237-ind (3) | `no_depth` lr 1e-3 / dropout 0,3 (0,2164, 150 / 200); `depth` lr 3e-4 / dropout 0,3 (0,2101, 100 / 200) | 0,1980 ± 0,0018 | 0,1898 ± 0,0017 | −0,0082 ± 0,0035 (−0,0087 / −0,0114 / −0,0044, khoảng tin cậy từng seed không chứa 0) | **có (âm)** |

    - Seed 42 của mọi ô khớp lần tune (valid +0,0000, cùng epoch tốt nhất). Không ô nào là cận dưới theo luật tune.
      FB15K-237-ind `depth` seed 43 có epoch tốt nhất 190 / 200 (trong 10 % cuối), nên Δ của seed này (lớn nhất, −0,0114) có
      thể hơi lớn hơn thực; hai seed kia (epoch 100 và 170) vẫn âm.
    - Nhóm theo ảnh (chỉ phán quyết khi ≥ 500 bộ ba): FB15k-237-IMG 'cả hai' +0,0008 bằng, 'một' +0,0069 chưa rõ; MKG-Y 'cả
      hai' −0,0048 chưa rõ; FB15K-237-ind 'cả hai' −0,0081 và 'một' −0,0093, đều có (âm).
    - **Đọc theo luật điểm 5 của mục 3.2 (FB15k-237-IMG và MKG-Y; dùng cho Feature-TransE vì ô 9 thêm họ này cho C2):** không
      bộ nào "có" (dương), không bộ nào "chưa rõ" → **C2 có thêm họ Feature-TransE**. MKG-Y "có (âm)": depth làm Feature-TransE
      kém đi (1 seed, ghi riêng). Thêm FB15K-237-ind (bộ thứ ba của C2 ở GeometryMMKG) cũng không đổi kết luận: "có (âm)".
    - So với GeometryMMKG cùng đặc trưng (chỉ báo, không phán quyết): GeometryMMKG "bằng" trên cả ba bộ MMKG, còn Feature-TransE
      (không có Router, nối đặc trưng vào MLP) bị depth kéo xuống ở MKG-Y và FB15K-237-ind. Lý do khả dĩ, chưa kiểm: không có
      cổng để giảm trọng số depth, nên vector depth (thêm 768 chiều nhiễu với MMKG) đi thẳng vào MLP.
- [ ] **P3.3** SNAG: notebook trên dữ liệu v0 (dùng `prepare_snag_data.py`), chạy nguyên bản trên mọi ô trừ Spatial-VG.
  - Kiểm lại (22/11/2026): embedding ID `nn.Embedding(N, 2·dim)`; số chiều ảnh và text lấy từ tensor (`-use_pool 0` cho tên không chứa "MKG"); bảng đặc trưng đóng băng. Tham số (dim 128, 1 lớp Mformer; dựng trên CPU): FB15k-237-IMG 27,1 triệu tổng / 4,8 triệu train được (+D concat 38,5 / 5,0), Spatial-VRD 169 / 25 triệu. Config gốc `run_base.sh`: 8000 epoch, batch 1024, 32 mẫu âm, margin 12, lr 1e-4, dừng sớm 10 lần đánh giá. Chọn theo valid: đã có (P3.0a).
  - **Máy tune (code xong 03/12/2026, chưa chạy trên Molab):** `notebooks/snag.py` (mới; dữ liệu v0 qua `prepare_snag_data.py`, cài lib C++, chạy ở nền qua `scripts/baseline_molab_run.py snag`). Cờ thêm vào `run_mmkgc.py` (loại "giao thức đánh giá", `baselines/PROVENANCE.md`): `-skip_test`, `-best_ckpt`, `-test_only`, `-record`, `-valid_batch` (số câu mỗi lô khi chấm valid; mặc định 1, tức từng câu, xem mục (f) ở P4.0). SNAG giữ dừng sớm của tác giả, B là trần epoch. **Lần config gốc còn thiếu** (FB15k-237-IMG, MKG-Y, VRD-Trans): trước tiên `--dry-run` với giây/epoch của lần `smoke`, rồi `--epochs` = 8000 nếu ước lượng dưới 11 giờ, không thì giá trị lớn nhất trong thang {500, 1000, 2000, 4000, 8000} vừa dưới 11 giờ (dự kiến 4000 trên FB15k-237-IMG). B của SNAG chưa biết.
- [x] **P3.4** MKGformer trên FB15k-237-IMG (dataset gốc của paper, so trực tiếp được với số công bố). Notebook phải dùng ảnh và mô tả thật (`dataset/FB15k-images`, mô tả KG-BERT), không được để thư mục ảnh rỗng hay text giả.
  - **Bản giới hạn (người dùng duyệt 19/12/2026):** chỉ FB15k-237-IMG, config gốc của tác giả (pretrain 15 epoch, rồi 12 epoch
    huấn luyện chính), **seed 42**, không tune; không chạy VRD-Trans (kế hoạch cũ) và MKG-Y. Lý do: giảm mức dùng GPU trên
    Molab (P4.0, "Chạy thưa trên Molab"); MKGformer không có bản +D nên không ảnh hưởng kết luận Δdepth, và FB15k-237-IMG là bộ duy
    nhất so được với số công bố. Bài ghi rõ là 1 seed. Trần: một lần chạy thử vài phút và một phiên chạy thật (ước 6–7 giờ);
    lần chạy thử ước quá 11 giờ hoặc môi trường không chạy được trên GPU của Molab thì bỏ, dùng số paper (không có MRR).
  - Kiểm lại (22/11/2026): BERT-base + CLIP ViT-B/32, mỗi thực thể và quan hệ là một token mới (`resize_token_embeddings`), không inductive. Tham số: 226,0 triệu gốc, 237,3 triệu trên FB15k-237-IMG, 298,1 triệu trên VRD-Trans. Chọn checkpoint theo valid (`ModelCheckpoint` theo `Eval/hits10`, dừng sớm theo `Eval/mrr` patience 5), không rò test; tiêu chí 2 muốn MRR valid thì đổi `monitor` (thay đổi loại "chọn checkpoint"). Thiếu ảnh: tensor 0.
  - **Phụ thuộc:** `requirements.txt` ghim transformers 4.19, pytorch_lightning 1.3.1, torch 1.7. `modeling_unimo.py` import `apply_chunking_to_forward` từ `transformers.modeling_utils`, không còn ở transformers 5 (Molab: 5.20), và `pl.Trainer.from_argparse_args` không còn ở Lightning 2. Cần môi trường riêng (transformers 4.x, Lightning 1.9) chạy được trên GPU Blackwell; kiểm trước khi viết notebook.
  - **Notebook (viết 21/12/2026): `notebooks/mkgformer.py`** + `scripts/mkgformer_molab_run.sh` (chế độ chạy thử / chạy thật), bảng thay đổi ở `baselines/PROVENANCE.md` mục MKGformer.
    - Môi trường: venv Python 3.10 riêng, torch 2.7.1+cu128, transformers 4.19.0 (đúng bản tác giả), Lightning 1.9.5 qua `scripts/mkgformer_main.py` (Lightning 1.3 / 1.7 từ chối lớp lr scheduler của torch 2; launcher trả lại `Trainer.num_gpus` / `num_processes` / `tpu_cores` với giá trị của 1.3.1 trên một GPU, chỉ dùng để tính lịch lr; thêm `--max_steps 1000000000` vì mặc định `max_steps` đổi từ None sang -1 làm lịch lr có -1 bước, lr = 0 suốt: lần chạy thật đầu tiên 21/12/2026 không học gì, bỏ). Python của Molab chỉ chuẩn bị dữ liệu và đẩy HF.
    - Dữ liệu (`scripts/prepare_mkgformer_data.py`): split v0 (trùng từng dòng với bản của tác giả), tập ứng viên 14.541 thực thể theo `entity2id` (file `entity2textlong.txt` của tác giả có 14.951, tức 410 thực thể không nằm trong triple nào cũng bị xếp hạng), văn bản thực thể v0 (trùng của tác giả), văn bản quan hệ của tác giả (là đầu vào của mô hình; khác bản KG-BERT của v0), ảnh status ok của `image_index.tsv` (144.478 ảnh, 249 thực thể không ảnh → tensor 0).
    - Khác config gốc: `--seed 42` (gốc 7), `--num_workers 16` (gốc 4). Chọn checkpoint giữ của tác giả (`Eval/hits10` trên valid).
    - Kết quả lên `geometry-mmkg-results/mkgformer/FB15k-237-IMG/` (rank test ở thư mục này cho `results_table.py`; log, metric, hai checkpoint ở `seed42/`). Checkpoint pha 1 lên HF ngay khi xong, nên phiên sau bỏ qua pha 1; pha 2 không chạy tiếp giữa chừng.
    - Số bước thật: pha 2 train trên 2 × (số cặp (h, r) + số cặp (t, r)) = 299.378 ví dụ (MKGformer gộp theo cặp), tức 3.119 bước / epoch ở batch 96, không phải 544.230 như ước ở P4.0. Với 0,28 giây / bước: khoảng 15 phút / epoch GPU.
    - **Kết quả (23/12/2026), seed 42, config gốc, không tune:** test (strict, lọc, gộp đầu + đuôi, 14.541 ứng viên) MRR 0,3381, MR 257,0, H@1 0,2547, H@3 0,3686, H@10 0,5027; paper H@1 0,256, H@3 0,367, H@10 0,504, MR 221 (14.951 ứng viên, không có MRR). Rank theo luật đếm chặt trùng với metric MKGformer tự in (không có điểm bằng nhau đáng kể). Checkpoint tốt nhất ở epoch cuối (11; H@10 valid 0,4952 → 0,5075 từ epoch 5 đến 11, dừng sớm không kích hoạt). Pha 2 mất 5 giờ 16 phút (khoảng 25 phút / epoch, gồm valid); pha 1 khoảng 27 phút. HF: `geometry-mmkg-results/mkgformer/FB15k-237-IMG/` (rank, `seed42/` log, metric, `run_info.json`, hai checkpoint).
    - Phiên Molab đã dùng: 3 thay vì trần 1, do lỗi môi trường của mình, không do mô hình: 21/12 lr = 0 suốt (Lightning 1.9 `max_steps` = -1, bỏ, đã xoá khỏi HF); 22/12 xong pha 1 (đúng, giữ trên HF) nhưng không có kết quả pha 2; 23/12 pha 2 xong, bước đẩy HF cuối lỗi vì chế độ offline (đẩy tay từ notebook, cùng nội dung; script đã sửa).
  - `--task_name` chỉ nhận `fb15k-237` / `wn18`: VRD-Trans phải đặt thư mục ảnh theo quy ước `m.xxx` của nhánh `fb15k-237` (tầng dữ liệu).
  - CPU: mỗi ví dụ mở tới 7 ảnh mỗi epoch (1 + 3 aux + 3 rcnn). Đo trên laptop (22/11/2026, ảnh kho MKGformer trung bình 13 KB): khoảng 720 ảnh/giây/nhân, tức khoảng 27 phút/epoch FB15k-237-IMG với 4 worker (config gốc), khoảng 7 phút với 16. Phần GPU chưa đo (`scripts/time_baselines.py mkgformer-gpu`).
- [ ] **P3.5** Kiểm tra file embedding gốc của tác giả NativE (DB15K) xem họ điền gì cho thực thể thiếu ảnh, ghi vào phụ lục; P3.0b vẫn dùng embedding gốc đó.
- [ ] **P3.6** MoMoK (mức 1): ~~clone repo `zjukg/MoMoK` làm submodule~~ (quyết định 25/11/2026: không giữ code trong repo, xem dưới); gắn chọn checkpoint theo valid và ghi rank theo P1; depth vào ở tầng dữ liệu, không thêm expert, không sửa kiến trúc; ở ô inductive chạy nguyên bản như NativE. Kiểm tra tái lập (tiêu chí 1) trên MKG-Y bằng đặc trưng gốc của tác giả.
  - **Máy tune MoMoK (code xong 03/12/2026, chưa chạy trên Molab; thiết kế `docs/superpowers/specs/2026-12-03-baseline-tune-design.md`):** `baselines/patches/MoMoK.diff` thêm `--skip_test 1` (lần tune không chấm test; chỉ chạy được với `--select_on valid`), `--best_ckpt FILE` (trọng số valid tốt nhất), `--test_only FILE` (không train: nạp trọng số rồi chấm test một lần), `--record FILE` (bản ghi JSON của lần chạy; `--record` từ chối file `--resume` có từ trước bản vá). Hàng đợi sinh từ `scripts/baseline_tune.py` (lưới, thang, luật ngân sách B, luật chọn / biên / hội tụ) và `scripts/baseline_runs.py`; chạy bằng `scripts/baseline_molab_run.py momok` (chế độ author / base / edge / converge / test / formal / smoke), notebook `notebooks/momok.py` (mục Tune). Lần 7 (VRD-Trans) còn đang chạy trên Molab; B của MoMoK trên VRD-Trans chờ lần này (P4.0).
  - **Đưa vào (25/11/2026), không chép code:** MoMoK và CMR không có giấy phép, repo này public, nên repo chỉ giữ diff của mình (`baselines/patches/MoMoK.diff`, `CMR.diff`); `scripts/setup_baseline.py <tên> --dest DIR` clone repo của tác giả ở commit cố định rồi áp diff (`--no-patch` cho code nguyên bản). Bảng thay đổi trong `baselines/PROVENANCE.md`.
    - Thay đổi MoMoK (đều ngoài kiến trúc): ma trận nhãn dựng trên GPU (giống hệt từng phần tử, giữ hàm gốc `get_batch_numpy` để so); `get_protocol_metrics` (rank theo luật bằng điểm của giao thức, ghi rank); `--select_on valid` (mặc định: valid mỗi `eval_freq` epoch và sau epoch cuối, test một lần) / `original` (hành vi gốc); sửa lỗi tuple; `random.seed`.
    - Dữ liệu: `scripts/prepare_momok_data.py` (tên dataset `FB15K-237-branch-<dataset>-v0[-Dmean]`, tức chọn nhánh 768 / 768 của tác giả theo tên; từ chối tên chứa `MKG` và bảng concat).
    - **Chạy tiếp khi bị ngắt (25/11/2026; người dùng duyệt: mọi baseline trừ NativE được thêm nếu làm được):** `--resume FILE` lưu toàn bộ trạng thái sau mỗi lần đánh giá (model, estimator, hai optimizer, lr scheduler, thứ tự hiện tại của `corpus.train_indices`, kết quả tốt nhất, trạng thái ngẫu nhiên). `scripts/momok_resume_check.py`: bản bị ngắt sau epoch 1 rồi chạy tiếp cho dòng metric valid giống hệt bản chạy liền ở cả 4 epoch (MKG-Y thu nhỏ, CPU).
    - Kiểm tra: `tests/test_momok_patch.py` (cần `MOMOK_DIR`): nhãn giống hệt bản numpy; rank khớp cách đếm vét cạn có điểm bằng nhau (bằng điểm tính ở mức trung bình, 27/11/2026). Chạy thử 2 epoch MKG-Y trên máy (25/11/2026): valid mỗi epoch, test một lần, 2.663 dòng rank; `compute_metrics.py` cho cùng MRR / MR với log của MoMoK.
    - **Chạy trên Molab (chuẩn bị 26/11/2026): `notebooks/momok.py` + `scripts/momok_molab_run.sh`**, hàng đợi 4 lần chạy, lệnh README của MKG-Y (lr 5e-4, mu 1e-4, dim 300, 2000 epoch, đánh giá mỗi 100 epoch):
      1. MKG-Y, đặc trưng gốc của tác giả (`embeddings/MKG-Y/*.pth` trong file Drive của README, sha256 `215df99c…`), `--select_on original`: kiểm tra tái lập (tiêu chí 1), so với MRR 37,91 / H@1 35,09 của bài báo theo đúng cách báo của code gốc.
      2. Như 1, `--select_on valid`: đặc trưng gốc theo giao thức của mình.
      3. FB15k-237-IMG v0, Control, seed 42; 4. MKG-Y v0, Control, seed 42: lần chạy config gốc để chốt số epoch (P4.0), đồng thời là điểm tune seed 42 của config này (c1).
      - **Lần 1 xong (26/11/2026, Molab, khoảng 4 giờ 40 phút cho 2000 epoch): tái lập đạt.** Test theo cách báo của code gốc (giá trị tốt nhất của từng metric qua các lần đánh giá trên test): MRR **37,83** (bài báo 37,91, lệch −0,08), H@1 35,02 (35,09), H@3 39,34, H@10 43,07. Log ở `geometry-mmkg-results/momok/MKG-Y-sanity/MKG-Y_authors-features_select-original/`. Lần 1 dùng metric gốc của MoMoK, nên luật bằng điểm mới (27/11/2026) không ảnh hưởng.
      - Lần 2 đã bắt đầu bằng bản vá cũ (chỉ đếm ứng viên cao hơn). Lần 2–4 dùng `get_protocol_metrics` để chọn checkpoint và chấm test, và bản vá chỉ được áp khi script khởi động. Vì vậy lần 2 được chạy lại từ đầu bằng bản vá mới (commit `6aab9c3`): xoá trạng thái của nó trên `callmezuy/momok-resume`, rồi khởi động lại.
      - **Lần 2 xong (26/11/2026, khoảng 37 phút):** chọn trên valid, test một lần, rank của giao thức trên `data/MKG-Y`. Test MRR **0,3759**, MR 2577,2, H@1 0,3479, H@3 0,3900, H@10 0,4241 (2.663 bộ ba). So với lần 1 (0,3783, chọn trên test), cách chọn theo test của code gốc lạc quan hơn 0,24 điểm MRR.
        - Valid MRR tốt nhất ở **epoch 2000**, tức epoch cuối (0,3468 → 0,3480 → 0,3495 ở epoch 1800 → 1900 → 2000), nên 2000 epoch chưa bão hoà. Cần tính đến điều này khi chốt số epoch (P4.0).
        - Bằng điểm: 2 trong 5.326 rank là số lẻ x,5 (cả hai quanh hạng 4.000). Số rank lẻ chỉ đếm được các ca có số ứng viên bằng điểm là số lẻ, nên đây là cận dưới; ảnh hưởng tới MRR không đáng kể.
        - Kết quả ở `geometry-mmkg-results/momok/MKG-Y-sanity/MKG-Y_authors-features_select-valid/`.
      - **Lần 3 và 4 xong (26/11/2026; v0, Control, config README của MKG-Y, seed 42, chọn trên valid, test một lần):**

        | Lần | Thời gian | Valid MRR tốt nhất | Test MRR | MR | H@1 | H@3 | H@10 |
        |---|---|---|---|---|---|---|---|
        | 3. FB15k-237-IMG (20.466 bộ ba test) | khoảng 3 giờ 28 phút (6,1 giây/epoch) | 0,3631 ở **epoch 600** | **0,3579** | 165,3 | 0,2646 | 0,3935 | 0,5458 |
        | 4. MKG-Y (2.663 bộ ba test) | khoảng 34 phút | 0,3492 ở **epoch 2000** | **0,3770** | 2634,6 | 0,3494 | 0,3887 | 0,4266 |

        - Số epoch tốt nhất khác nhau theo dataset. FB15k-237-IMG đạt đỉnh ở epoch 600, sau đó valid không tăng nữa trong 1.400 epoch còn lại. MKG-Y vẫn tăng tới epoch cuối, giống lần 2. Đây là dữ liệu cho việc chốt số epoch (P4.0).
        - MKG-Y v0 (đặc trưng của mình) cho test MRR 0,3770, gần bằng đặc trưng gốc của tác giả (0,3759, lần 2).
        - Bằng điểm: FB15k-237-IMG không có rank x,5 nào trong 40.932 rank; MKG-Y có 3 trong 5.326.
        - Kết quả ở `geometry-mmkg-results/momok/{FB15k-237-IMG,MKG-Y}/<run>/`. Hàng đợi 4 lần chạy đã xong.
      - **Thêm vào hàng đợi (27/11/2026, cho ngân sách epoch ở P4.0):** 5. MKG-Y v0, Control, seed 42, **4000 epoch** (`MKG-Y_control_author-config_seed42_ep4000`); 6. Spatial-VRD-Trans v0, Control, config gốc, seed 42 (`Spatial-VRD-Trans_control_author-config_seed42`). Các lần đã xong được bỏ qua khi bấm ▶.
      - **Lần 5 và 6 xong (đọc 03/12/2026; seed 42, chọn trên valid, test một lần):**

        | Lần | Valid MRR tốt nhất | Test MRR | MR | H@1 | H@3 | H@10 |
        |---|---|---|---|---|---|---|
        | 5. MKG-Y v0, 4000 epoch (khoảng 1 giây/epoch) | 0,3492 ở **epoch 2000** | 0,3770 | 2634,6 | 0,3494 | 0,3887 | 0,4266 |
        | 6. Spatial-VRD-Trans v0, config gốc 2000 epoch (14 giây/epoch) | 0,3423 ở **epoch 1300** | **0,3441** | 20.980,7 | 0,2780 | 0,3899 | 0,4668 |

        - Lần 5: valid tăng tới epoch 2000 rồi giảm dần (0,3476 ở 2100, 0,337 quanh 3500–4000), nên chọn lại đúng
          checkpoint epoch 2000 như lần 4; test trùng lần 4 ở mọi chữ số đã báo.
        - Lần 6 theo nhóm quan hệ: GEOMETRIC 0,3658, POSSESSIVE 0,2686, SEMANTIC 0,4192. MR rất lớn (khoảng 21 nghìn), tức
          nhiều đáp án bị xếp rất xa.
        - **Log valid bị mất một phần:** cả hai lần bị ngắt rồi chạy tiếp (lần 5 sau epoch 1000, lần 6 sau epoch 1300). Dòng
          valid in ra stdout, mà stdout ghi vào file theo khối, nên phần chưa ghi xuống đĩa mất khi sandbox bị giết; tqdm in
          ra stderr nên còn. Lần 6 vì vậy chỉ còn valid từ epoch 1300 trở đi (P4.0). Đã sửa 03/12/2026:
          `scripts/momok_molab_run.sh` và `scripts/cmr_molab_run.sh` đặt `PYTHONUNBUFFERED=1`.
      - **Thêm vào hàng đợi (03/12/2026):** 7. Spatial-VRD-Trans v0, Control, config gốc, seed 42, **1300 epoch**
        (`Spatial-VRD-Trans_control_author-config_seed42_ep1300`), để lấy lại đường valid của lần 6 cho ngân sách epoch (P4.0).
      - Split và id MKG-Y trong repo MoMoK trùng hoàn toàn với MKG-Y v0 (kiểm 26/11/2026), nên rank của lần 2 tính bằng `compute_metrics.py` trên `data/MKG-Y`. Chạy thử trên máy với đặc trưng gốc (2 epoch, cả hai chế độ chọn): chạy được, rank khớp log của MoMoK.
      - Trạng thái chạy tiếp lên repo private `callmezuy/momok-resume` sau mỗi lần đánh giá (`scripts/momok_hf.py`, khoảng 1,9 GB mỗi lần chạy, chỉ giữ bản mới nhất); kết quả lên `geometry-mmkg-results/momok/<dataset>/<run>/`.
  - **Đọc code (22/11/2026, commit `99c2df1` ngày 12/06/2025, trong scratchpad):**
    - Kiến trúc `RelMoE`: ba bảng theo thực thể đều train được: embedding cấu trúc theo ID (`nn.Embedding(N, dim)`), bảng ảnh và bảng text khởi tạo từ đặc trưng (`nn.Embedding.from_pretrained(..., freeze=False)`). Mỗi modality qua một MoE 3 expert có cổng theo quan hệ, rồi gộp bằng attention. Có 4 bộ chấm điểm TuckER (cấu trúc, ảnh, text, gộp), huấn luyện 1-N (KvsAll, BCE, label smoothing 0,1), cộng loss thông tin tương hỗ (CLUB, trọng số `mu`) giữa các expert. Hệ quả: đặc trưng chỉ là giá trị khởi tạo của một bảng theo thực thể. Ở ô transductive depth chỉ đổi điểm xuất phát; ở ô inductive mọi thực thể, kể cả thực thể mới, đều nhận gradient khi làm mẫu âm.
    - **Số chiều gắn cứng theo tên dataset** (`RelMoE.__init__`). Nhánh `"FB15K-237"` / `"Kuai"`: ảnh và text 768 → (12, 64) → AdaptiveAvgPool (4, 64) → 256. Nhánh `"MKG"`: giữ nguyên ảnh nhưng text phải 384 chiều. Tên không khớp nhánh nào thì `img` không được gán và chương trình lỗi. Bảng sai chiều không báo lỗi mà làm lệch dòng: bảng 1536 chiều qua nhánh FB15K-237 thành 2N dòng (dựng thử: 29.082 dòng cho 14.541 thực thể).
    - **Kết luận:** +D concat (1536) không chạy được ở ô nào, vì không nhánh nào nhận ảnh 1536 cùng text 768. MoMoK chỉ có Control và +D mean.
    - **Cần quyết định:** đặc trưng 768/768 của mình chỉ khớp nhánh `FB15K-237`. MKG-Y, Spatial-VRD và VRD-Trans phải mang tên dataset chứa `FB15K-237` (và không chứa `MKG`) để vào nhánh này. Hai cách: coi tên như một công tắc có sẵn của tác giả (giống `-use_pool 0` của SNAG, ghi trong PROVENANCE), hoặc không chạy MoMoK ở các bộ đó.
    - Tham số (dim 300, r_dim 256, 3 expert, dựng trên CPU): 97,7 triệu (FB15k-237-IMG, MKG-Y), 161,8 triệu (Spatial-VRD / VRD-Trans, trong đó 76 triệu là các bảng theo thực thể). Bốn tensor lõi TuckER chiếm 83,6 triệu.
    - Config gốc (README, MKG-Y): lr 5e-4, mu 1e-4, dim 300, 2000 epoch, batch 1024. Dropout cố định trong các lớp. Không có dừng sớm (`patience` khai báo nhưng không dùng). Không dùng mẫu âm (huấn luyện 1-N).
    - **Chọn checkpoint rò test nặng hơn SNAG:** mỗi 100 epoch đánh giá trên **test**, rồi báo giá trị lớn nhất của **từng metric riêng rẽ** qua các lần đánh giá (MRR và H@1 có thể lấy từ hai epoch khác nhau). Bài báo không nói chọn trên tập nào. Ngoài ra `get_validation_pred` trả về tuple còn `train.py` đọc như dict, nên code phát hành lỗi ngay lần đánh giá đầu (đã xác nhận khi chạy thử). Rank phá hoà ngẫu nhiên. Cần thêm (ngoài kiến trúc): đánh giá valid mỗi N epoch và giữ trọng số tốt nhất, rank theo luật bằng điểm chặt, ghi rank.
    - Thiếu ảnh: tiền xử lý gốc điền ảnh trung bình, khớp quy tắc vector hằng của mình.
    - Tái lập: cần đặc trưng gốc trên Google Drive của tác giả. Mục tiêu MKG-Y: MRR 37,91, H@1 35,09 (Table 1). Bản `original` chỉ tái lập được con số "max từng metric trên test".
    - Phụ thuộc: torch 2.0, numpy, scikit-learn, tqdm. `torch.where` với điều kiện uint8 chỉ cảnh báo trên torch 2.5; cần kiểm trên torch 2.11.
    - **Thời gian:** mỗi batch dựng ma trận nhãn B × N trên CPU (Spatial-VRD: 1024 × 93.809, khoảng 384 MB mỗi batch). **Đo trên Molab (25/11/2026):** 21,8 giây/epoch trên FB15k-237-IMG và 92,5 giây/epoch trên Spatial-VRD (bộ nhớ GPU đỉnh chỉ 0,8 / 3,2 GB), tức khoảng 12,3 và 52 giờ cho 2000 epoch, đều vượt 12 giờ (P4.0). Đo tách từng phần: 72% / 86% thời gian là `get_batch` dựng ma trận nhãn trên CPU; dựng cùng tensor trên GPU (giống hệt từng phần tử) đưa về 6,4 / 13,6 giây/epoch. **Đã quyết (25/11/2026): dựng nhãn trên GPU** (P4.0).
- [ ] **P3.7** CMR (mức 1): clone repo `OreOZhao/CMR`; chạy nguyên bản trên FB15K-237-ind, đối chiếu số paper (MRR 0,371), đây là kiểm tra tái lập cho ô inductive. Thêm ghi rank theo P1. Chạy trên Spatial-VRD (text = tên lớp vật thể, ảnh = vùng cắt theo box). Code CMR đọc đúng một ảnh mỗi thực thể và không chạy được nếu thực thể thiếu ảnh (P0.2). Cách cấp ảnh cho thực thể thiếu ảnh ở tầng dữ liệu, không sửa code: **đã quyết 25/11/2026, một ảnh nhiễu dùng chung** (bên dưới). Ảnh dùng cho CMR: ảnh `ok` đầu tiên trong `image_index.tsv`, hoặc ảnh CMR chọn nếu lấy được `fb15k_best_img.pickle`.
  - **Đưa vào (25/11/2026), không chép code:** `baselines/patches/CMR.diff` qua `scripts/setup_baseline.py cmr`. Thay đổi: khai báo `--mem`, `--adapter-model` (code gốc lỗi ngay bước train đầu vì thiếu); `--seed` được dùng (code ghi đè 202303); task `SpatialVRD_ind`; `--freeze-vit` (gọi `_freeze_module` có sẵn); `torch.optim.AdamW(eps=1e-6)`; rank chặt cạnh rank gốc, `--rank-file`, `--rank-tensor`, `--rank-lambda`. Đã chạy trên Molab (bên dưới).
    - **Dữ liệu (25/11/2026): `scripts/prepare_cmr_data.py`** ghi `data/<Task>/{train,valid,test}.txt.json`, `relations.json`, `img_entities.json` (file `triplet.EntityDict` đọc; `preprocess.py` phát hành chỉ ghi `entities.json` không có đường dẫn ảnh) và `img_data/<Task>/`. Ứng viên = toàn bộ `entity2id` (mục 4.2).
      - FB15K-237-ind (`FB15k237_ind`): giữ nguyên file bộ ba của tác giả sau khi kiểm trùng đúng split của mình (cùng bộ ba, cùng thứ tự, chuỗi quan hệ khớp `relations.json`); tên và mô tả theo đúng `preprocess.py` (mô tả cắt 50 từ; 14.515 / 14.541 thực thể có mô tả); ảnh = ảnh `ok` đầu tiên trong `image_index.tsv`.
      - Spatial-VRD (`SpatialVRD_ind`): bộ ba từ file v0; text = `entity2text.txt` (cùng text mọi mô hình nhận), không có mô tả; ảnh = vùng cắt theo box, cùng luật box với `extract_features.py`.
      - Thực thể thiếu ảnh: một ảnh nhiễu chung (seed 0, 384 px, PNG, sha256 `1fd6a78e…`); script kiểm tập này trùng đúng `ent_img_mask.pt` (FB15K-237-ind 249, Spatial-VRD 2).
      - Chạy trên máy: cả hai bộ qua mọi phép kiểm; `doc.py` của CMR nạp được 430.164 / 153.918 ví dụ ở chế độ `--mm --prefix 4`.
    - **Lần chạy đầu trên Molab (25/11/2026):** dữ liệu và đường ảnh nạp đúng; 1,03 giây/bước, khoảng 12,5 phút/epoch (train + valid). Sandbox Molab khởi động lại hai lần (sau khoảng 37 phút và 2 giờ 47 phút), lần chạy dừng ở epoch 13; valid tăng đều (Acc@1 trong batch 4,4 → 10,5; MMAcc@1 19,4 → 24,5 ở epoch 0 → 12). Log đã lên `geometry-mmkg-results/cmr/FB15K-237-ind/train/` (checkpoint đã xoá ngày 26/11/2026, sau lần chạy chính thức). Code gốc không chạy tiếp được, nên lần chạy chính thức bắt đầu lại.
    - **Chạy tiếp khi bị ngắt (25/11/2026):** `--resume <model_dir>` (diff của mình): sau mỗi epoch lưu model, optimizer, lr scheduler, GradScaler, bộ đệm âm mẫu pre-batch, kết quả tốt nhất, trạng thái ngẫu nhiên vào `resume.pt`. Lúc đánh giá dùng `--workers` tiến trình nạp dữ liệu thay cho 1–2 (thứ tự giữ nguyên). Kiểm tra `scripts/cmr_resume_check.py` (CPU, 64 bộ ba, 3 epoch: bản bị ngắt + chạy tiếp phải trùng từng dòng valid với bản chạy liền); script chạy trên Molab chạy bước này trước lần train mới. **Kết quả trên Molab (25/11/2026): bản bị ngắt sau epoch 0 rồi chạy tiếp trùng từng dòng valid với bản chạy liền ở cả 3 epoch.**
    - **Notebook `notebooks/cmr.py`** + `scripts/cmr_molab_run.sh`: cài đặt, khôi phục từ repo private `callmezuy/cmr-resume` (chỉ giữ bản mới nhất, lịch sử được gộp sau mỗi lần tải), train, đánh giá (λ chọn trên valid, test một lần cho bản không kNN và bản kNN), đổi rank sang id của mình (`scripts/cmr_ranks.py`) và tải kết quả lên `geometry-mmkg-results`. Sandbox khởi động lại thì mở lại notebook, nhập token, bấm chạy.
      - Dung lượng HF: gộp lịch sử không giải phóng chỗ (HF vẫn giữ và tính file lớn của các commit cũ, khoảng 4 GB mỗi epoch), nên lần chạy chính thức chạm giới hạn private storage ở epoch 6. `scripts/cmr_hf.py` giờ xoá hẳn các file lưu mà bản mới nhất không dùng, sau mỗi lần gộp.
    - **Lần chạy chính thức trên FB15K-237-ind (25–26/11/2026, Molab, config README + ViT đóng băng, 1 lần chạy):**
      - Train mất 6 giờ 56 phút, khoảng 12,5 phút/epoch (P4.0 ước lượng 2–6,5 giờ). Dừng sớm sau epoch 32; epoch tốt nhất là 28 (valid Acc@1 trong batch 11,69, MMAcc@1 24,35). Đánh giá mất 2 giờ 24 phút, trong đó kNN khoảng 2 giờ.
      - λ = 0,975 chọn trên valid (MRR valid 0,368, bảng text-mm, theo metric của chính code CMR; từ 27/11/2026 λ chọn theo rank của giao thức, xem Spatial-VRD bên dưới).
      - Test (rank của mình theo luật cũ chỉ đếm ứng viên cao hơn, filtered, head + tail, mọi thực thể, 52.870 bộ ba):

        | Bản | MRR | MR | H@1 | H@3 | H@10 |
        |---|---|---|---|---|---|
        | CMR + kNN (bản của bài báo) | **0,3681** | 138,9 | 0,2665 | 0,4158 | 0,5667 |
        | CMR không kNN | 0,2581 | 203,4 | 0,1753 | 0,2827 | 0,4219 |
        | Số trong bài báo | 0,371 | | 0,269 | | 0,567 |

      - **Tái lập đạt:** MRR lệch −0,003 so với bài báo, trong ngưỡng 1 điểm. Kết quả này đạt được dù dùng kho ảnh MKGformer và ảnh nhiễu chung, không dùng ảnh crawl bù của tác giả.
      - Bộ nhớ kNN (chứa cả bộ ba test, như code) đóng góp +0,11 MRR.
      - Rank, metric, log và checkpoint nằm ở `geometry-mmkg-results/cmr/FB15K-237-ind/fb15k237_ind-20261125-182037/`.
    - **Spatial-VRD (chuẩn bị 26/11/2026):** `scripts/cmr_molab_run.sh` nhận `CMR_TASK=SpatialVRD_ind` (notebook chọn dataset). Cùng lệnh train của README, ViT đóng băng, cùng quy trình đánh giá. Ảnh vùng cắt lấy từ file zip ảnh VRD của Kaggle (sha256 `b858225e…`, bản sao private `callmezuy/vrd-images-raw` cho Molab). Mỗi dataset có repo lưu trạng thái riêng (`callmezuy/cmr-resume-spatial-vrd`), nên hai lần chạy không gộp lịch sử hay dọn file của nhau.
    - **Lần chạy trên Spatial-VRD (26/11/2026, Molab, 1 lần chạy):**
      - Train mất 2 giờ 15 phút (khoảng 4,2 phút/epoch). Dừng sớm sau epoch 31; epoch tốt nhất là 27 (valid Acc@1 trong batch 3,70, trong khi train khoảng 24). Sandbox khởi động lại sau khi train xong; bản chạy tiếp nạp checkpoint tốt nhất rồi đánh giá, không train lại.
      - Valid (theo metric của code CMR): không kNN MRR 0,012. Có kNN thì MRR tăng dần theo λ, tốt nhất ở **λ = 1,0** (mép lưới, tức điểm chỉ còn từ bộ nhớ kNN), MRR 0,189.
      - Test, rank theo luật cũ (chỉ đếm ứng viên cao hơn): không kNN MRR 0,0112, H@10 0,024, MR 8148; kNN λ = 1,0 MRR 0,1943, H@1 0,141, H@10 0,225, **MR 23,1**. Code CMR tự chấm bản kNN được MRR 0,158, MR 62.148. **Số kNN này sai:** luật cũ xếp đáp án nằm ngoài khoảng 32 hàng xóm kNN (điểm 0, bằng với hơn 93 nghìn thực thể khác) ngay sau các hàng xóm (rank lớn nhất 33). Từ đó có luật bằng điểm mới (dưới bảng tiêu chí ở P3); số trên không đưa vào bài.
      - **Đánh giá lại với luật bằng điểm mới (26/11/2026, commit `6aab9c3`, cùng checkpoint, không train lại).** λ chọn trên valid theo rank của giao thức vẫn là 1,0 (MRR valid 0,1831; theo metric của code CMR là 0,1885). Test, 21.486 bộ ba:

        | Bản | MRR | MR | H@1 | H@3 | H@10 |
        |---|---|---|---|---|---|
        | CMR + kNN (λ = 1,0) | **0,1533** | 34.589 | 0,1087 | 0,1749 | 0,2206 |
        | CMR không kNN | 0,0112 | 8148 | 0,0022 | 0,0084 | 0,0236 |

        Luật cũ cho bản kNN MRR 0,1943, tức phồng 0,041. Bản không kNN không đổi (điểm liên tục). Kết quả ghi đè ở `geometry-mmkg-results/cmr/Spatial-VRD/spatialvrd_ind-20261126-133038/eval/`.
      - **FB15K-237-ind đánh giá lại cùng lúc:** λ vẫn là 0,975, và cả hai bản test giữ nguyên số đến 4 chữ số (kNN 0,3681, không kNN 0,2581). Đúng như dự kiến, vì ở λ < 1 điểm là liên tục.
      - Nhận xét cho bài: bản thân mô hình CMR gần như không học được trên Spatial-VRD (MRR không kNN 0,011). Một giả thuyết, chưa kiểm: nhiều thực thể là vật cùng loại có cùng tên (chẳng hạn rất nhiều "person"), nên phần text không phân biệt được. Phần lớn MRR của bản kNN đến từ bộ nhớ chứa cả bộ ba test.
    - **Thực thể thiếu ảnh (quyết định 25/11/2026): một ảnh nhiễu dùng chung** cho mọi thực thể thiếu ảnh (249 ở FB15K-237-ind; 2 box ở Spatial-VRD), sinh một lần với seed cố định và lưu kèm mã hash. Lý do: gần nhất với câu "padded with random values" của bài báo, và vẫn là một hằng số như quy tắc chung cho baseline (mục 3.2), nên không thành một tín hiệu định danh riêng cho từng thực thể. Không dùng bộ ảnh BaiduNetDisk của tác giả cho lần chạy chính: README nói tác giả crawl bù ảnh từ Wikidata và Google / Bing, bộ ảnh được upload ngày 20/02/2025 (sau bài báo), không có hash; cho riêng CMR thêm ảnh thì không còn cùng kho ảnh với các mô hình khác. Chỉ dùng nếu tải được, và chỉ cho lần kiểm tái lập (ghi rõ khác biệt về ảnh khi so với MRR 0,371).
  - **Đọc code (22/11/2026, commit `bcd23a6` ngày 20/02/2025, trong scratchpad):**
    - Kiến trúc: bi-encoder theo SimKGC. Một BERT-base mã hoá truy vấn (h, r), một BERT-base khác mã hoá thực thể. ViT-B/16 (`vit-base-patch16-224`) mã hoá đúng một ảnh mỗi thực thể, ánh xạ thành 4 token tiền tố cho BERT thực thể. Loss InfoNCE trong batch theo cả hai chiều, cộng pre-batch. Lúc suy luận cộng thêm điểm kNN từ bộ nhớ FAISS các vector truy vấn. **Không có embedding ID**, nên chạy được inductive. 307,3 triệu tham số, như nhau ở mọi dataset. Code để ViT train được (hàm đóng băng có nhưng không được gọi), trong khi bài báo nói ViT đóng băng.
    - Dữ liệu: mỗi ví dụ mở hai ảnh từ file mỗi epoch (`Image.open` → 384 px → processor 224). Text = tên + mô tả, cộng tên hàng xóm trong đồ thị train khi mô tả dưới 20 từ (`--use-link-graph`). `entities.json` cần trường `entity_imgpath`; `preprocess.py` phát hành đã comment phần đọc `fb15k_best_img.pickle`, nên phải tự ghi `entities.json` ở tầng dữ liệu.
    - Config gốc (README): batch 768, lr 1e-5, tối đa 50 epoch, AMP, pre-batch 2, prefix 4, warmup 400, weight decay 1e-4. Dừng sớm sau 3 epoch không tăng Acc@1 trong batch trên valid (bài báo gọi là "Hits@1 on the validation set"). Suy luận: k = 32, λ = 0,95; bài báo nói λ và k được tìm trên valid.
    - Chọn checkpoint theo valid, không rò test lúc train. **Rủi ro lúc suy luận:** `evaluate.py --is-test` với task có đuôi `_ind` nạp cả **bộ ba test** vào bộ nhớ kNN (chỉ bỏ hàng xóm có cùng (h, r) với câu hỏi), dùng lại chỉ mục đã cache nếu có, và in metric của 42 giá trị λ trên test. Bài báo ghi "memorized all the triples with both seen and unseen entities in KS". Đề xuất: chọn λ và việc có dùng kNN hay không trên valid; báo hai số: CMR không kNN (`--knn_topk 0`, cờ có sẵn) và CMR + kNN đúng như code, ghi rõ bộ nhớ chứa bộ ba test.
    - Lỗi trong code phát hành, sửa ngoài kiến trúc: `trainer.py` đọc `args.mem` nhưng `config.py` không khai báo (lỗi ngay bước train đầu); `knowledge_store.py` và `predict.py` đọc `args.adapter_model` không khai báo; `from transformers import AdamW` không còn ở transformers 5 (thay bằng `torch.optim.AdamW`); seed bị ghi đè cứng 202303; `--task` bị giới hạn bằng `choices`, nên Spatial-VRD cần thêm một tên task (đuôi `_ind` để giữ cùng hành vi suy luận).
    - Thời gian (ước lượng): giải mã ảnh đo trên laptop khoảng 260 ảnh/giây/nhân, tức khoảng 20 phút/epoch FB15K-237-ind với 4 worker và khoảng 5 phút với 16. Phần GPU chưa đo (`scripts/time_baselines.py cmr-gpu`). Một lần chạy FB15K-237-ind ước lượng 2–12 giờ, tuỳ số epoch trước khi dừng sớm. CMR không chạy tiếp được khi bị ngắt (chỉ nạp được trọng số, mất optimizer và lịch lr).
    - **Đo trên Molab (25/11/2026, phần GPU, đầu vào tổng hợp):** batch 768 với ViT train được (đúng code phát hành) **hết bộ nhớ 96 GB**; batch 384 cần 80 GB, 10,3 phút/epoch FB15K-237-ind; batch 768 với ViT đóng băng (như bài báo) cần 48,1 GB, khớp GPU A6000 48 GB của tác giả, 6,5 phút/epoch. Nhiều khả năng tác giả chạy với ViT đóng băng. **Đã quyết (25/11/2026): đóng băng ViT theo bài báo** (P4.0).
- [ ] **P3.8** *(Mức 2, chỉ làm nếu còn GPU)* AdaMF-MAT, IKRL, TBKGC, BLP-TransE; MyGO nếu code tách token đã phát hành.

### P4. Chạy thí nghiệm (Molab)

- [ ] **P4.0 Ngân sách GPU cho baseline (lập 22/11/2026, đo trên Molab 25/11/2026, chưa quyết).** Số tham số và tổng giờ GPU dưới đây tính bằng hai script dùng một lần (dựng model trên CPU; nhân số lần chạy với thời gian mỗi lần), không lưu trong repo; mọi kết quả của chúng đã ghi ở đây và ở P3.3–P3.7. Công cụ đo thời gian: `scripts/time_baselines.py` (MoMoK, SNAG, NativE chạy thật vài epoch; CMR, MKGformer đo riêng phần GPU và phần giải mã ảnh).
  - **Đo trên Molab (25/11/2026, RTX PRO 6000 96 GB, `time_baselines.py`, 4 epoch mỗi phép đo):**

    | Baseline, dataset | Giây / epoch | Một lần đánh giá valid | Ghi chú |
    |---|---|---|---|
    | MoMoK, FB15k-237-IMG | 21,8 | 32 giây | Bộ nhớ GPU đỉnh 0,8 GB: phần chậm là dựng ma trận nhãn B × N trên CPU |
    | MoMoK, Spatial-VRD | 92,5 | 86 giây | Như trên, N = 93.809 |
    | SNAG, FB15k-237-IMG | 7,0 | 59 giây | |
    | SNAG, Spatial-VRD-Trans | 2,3 | 186 giây | ValidSelector duyệt từng bộ ba trên 93.809 thực thể |
    | NativE, MKG-Y | 2,0 | 8 giây | |
    | MKGformer, FB15k-237-IMG (chỉ GPU, fp32, batch 96) | 26,4 phút | | 0,28 giây / bước; CPU đo trên laptop khoảng 7 phút / epoch với 16 worker, nên GPU là nút thắt |
    | CMR, batch 768, ViT train được (code phát hành) | **hết bộ nhớ** | | Không vừa 96 GB |
    | CMR, batch 384, ViT train được | 10,3 phút (FB15K-237-ind) | | Bộ nhớ đỉnh 80 GB |
    | CMR, batch 768, ViT đóng băng (như bài báo) | 6,5 phút (FB15K-237-ind) | | Bộ nhớ đỉnh **48,1 GB**, khớp GPU A6000 48 GB của tác giả |

    Ngoài ra, MoMoK `get_validation_pred` trả về tuple trên cả hai bộ, xác nhận `train.py` gốc lỗi ở lần đánh giá đầu.
  - **Hệ quả:**
    - **MoMoK theo config gốc (2000 epoch) không chạy xong trong một phiên 12 giờ ở bộ nào trừ MKG-Y và FB15K-237-ind:** FB15k-237-IMG khoảng 12,3 giờ, Spatial-VRD khoảng 52 giờ, VRD-Trans khoảng 55 giờ. Kể cả 400 epoch, VRD vẫn khoảng 10,5 giờ.
    - **CMR không chạy được đúng như code phát hành:** batch 768 với ViT train được không vừa 96 GB. Chỉ có hai cách: ViT đóng băng như bài báo (một thay đổi so với code, cần quyết định), hoặc giảm batch (đổi config gốc, ảnh hưởng số mẫu âm trong batch).
    - SNAG dừng sớm theo valid. Nếu chạy đủ 8000 epoch thì FB15k-237-IMG mất khoảng 17 giờ, nên phải dựa vào dừng sớm (MKG-Y: dừng ở epoch 1899).
  - **Bảng tài nguyên hiện hành (25/11/2026, theo các quyết định đã chốt; thay hai bảng thời gian / tổng giờ phía dưới, được giữ làm lịch sử).** Molab RTX PRO 6000 96 GB, một lần chạy phải xong trong 12 giờ. **đo** = chạy trọn trên Molab; *suy* = suy từ giây/epoch đo được; còn lại là ước lượng.

    | Baseline (config chạy) | Tham số FB15k / VRD | FB15k-237-IMG | MKG-Y | VRD-Trans | FB15K-237-ind | Spatial-VRD | Spatial-VG | Ghi chú |
    |---|---|---|---|---|---|---|---|---|
    | NativE (1000 epoch) | 31,2 / 192,5 triệu | **7,7–8,2 đo** | 0,6 *suy* | ≈ 3,3 | 5,5–7 | **3,3 đo** (đã xong) | không chạy | 27,6 s/epoch FB15k; chạy song song không nhanh hơn |
    | SNAG (dừng sớm theo valid; 2000–8000 epoch) | 27,1 / 169 triệu (train được 4,8 / 25) | 4,2–16,8 *suy* | **0,33 đo** | 2,3–9,4 *suy* | 3,8–15,4 *suy* | 2,3–9,4 *suy* | không chạy | 7,0 / 2,3 s/epoch; mỗi lần valid 59 s (FB15k) / 186 s (VRD-Trans) |
    | MoMoK (nhãn dựng trên GPU, 2000 epoch) | 97,7 / 161,8 triệu | 3,7 *suy* | ≈ 0,7 *suy* | ≈ 8,5 *suy* | ≈ 3,3 *suy* | ≈ 8,1 *suy* | không chạy | 6,4 / 13,6 s/epoch; chỉ Control và +D mean |
    | MKGformer (15 + 12 epoch, fp32) | 237,3 / 298,1 triệu | 5,3–7 *suy* | — | 1,5–3 | — | — | — | GPU 26 phút/epoch FB15k, 17 GB; CPU nạp ảnh nhanh hơn GPU |
    | CMR (ViT đóng băng, ≤ 50 epoch, dừng sớm 3) | 307,3 triệu | — | — | — | 2–6,5 *suy* | 0,6–2 *suy* | — | GPU 6,5 phút/epoch FB15K-237-ind, 48 GB |
    | Feature-TransE (như GeometryMMKG) | 1,95 / 2,54 triệu (FB15k, không / có depth) | ≈ 0,7 | ≈ 0,3 | ≈ 0,13 | ≈ 0,5 | ≈ 0,13 | ≈ 0,6 | 7,5 s/epoch FB15k ở batch 512 (lần chạy của cộng tác viên) |

    **Kế hoạch chạy theo phương án đã chọn** ((a) + (c1) + (c2); ngân sách epoch đoán trước: NativE 400, SNAG trần 2000, MoMoK 1000, chốt lại sau một lần chạy config gốc cho mỗi (baseline, dataset); không tính lợi của (f)):

    | Baseline | Tune | Chính thức (thêm seed 43, 44) | Ô inductive (1 seed, config gốc) | Giờ GPU (giữa) |
    |---|---|---|---|---|
    | NativE | 72 (24 × FB15k, MKG-Y, VRD-Trans) | 12 | 3 (FB15K-237-ind; VRD đã xong) | khoảng 160 |
    | SNAG | 72 | 12 | 6 | khoảng 235 |
    | MoMoK | 48 (16 × 3 bộ; 2 kịch bản) | 8 | 4 | khoảng 155 |
    | MKGformer | 0 (config gốc) | 0 | — | khoảng 8 (FB15k-237-IMG, VRD-Trans) |
    | CMR | 0 (config gốc) | 0 | 2 lần (FB15K-237-ind, Spatial-VRD) | khoảng 5 |
    | Feature-TransE | 96 (16 × 6 bộ) | 16 | — (không có ID: tune ở mọi ô) | khoảng 45 |
    | **Tổng** | | | | **khoảng 610 giờ** (500–1.050), khoảng 55 phiên Molab |

    SNAG chiếm nhiều nhất vì chưa biết nó dừng sớm ở epoch nào trên FB15k-237-IMG. Lần chạy config gốc sẽ cho biết, và đánh giá valid theo lô (f) giảm phần 59–186 giây mỗi lần valid. *(Đã bỏ (f) ngày 03/12/2026, xem mục quyết định ngay dưới: chấm theo lô không nhanh hơn trên Molab.)*
  - *(Lịch sử, 25/11/2026 trước khi dựng nhãn MoMoK trên GPU; đã thay bằng bảng trên.)* Thời gian mỗi lần chạy, config gốc (giờ; **đo** = chạy trọn trên Molab, *suy* = suy từ giây/epoch đo được, còn lại là ước lượng):

    | Baseline | FB15k-237-IMG | MKG-Y | VRD-Trans | FB15K-237-ind | Spatial-VRD |
    |---|---|---|---|---|---|
    | NativE (1000 epoch) | **7,7–8,2 đo** | 0,6 *suy* | ≈ 3,3 (VRD đo) | 5,5–7 | **3,3 đo** |
    | SNAG (dừng sớm ở 2000 / 3000 / đủ 8000 epoch) | 4,2 / 6,3 / 16,8 *suy* | **0,33 đo** (dừng theo test) | 2,3 / 3,5 / 9,4 *suy* | 3,8 / 5,8 / 15,4 *suy* | 2,3 / 3,5 / 9,4 *suy* |
    | MoMoK (2000 epoch) | **12,3 *suy*** | 1,5–2,5 *suy* | **≈ 55 *suy*** | 10,2 *suy* | **≈ 52 *suy*** |
    | MKGformer (15 + 12 epoch) | 5,3–7 *suy* | — | 1,5–3 | — | — |
    | CMR (ViT đóng băng, ≤ 50 epoch, dừng sớm 3) | — | — | — | 2–6,5 *suy* | 0,6–2 *suy* |
    | Feature-TransE (như GeometryMMKG) | ≈ 0,7 | ≈ 0,3 | ≈ 0,13 | ≈ 0,5 | ≈ 0,13 |

  - **Số lần chạy theo tiêu chí 5:** mỗi (mô hình, dataset, kịch bản) khoảng 8 lần tune (lưới 6 + điểm biên, như GeometryMMKG: 49 và 47 lần cho 6 biến thể) cộng 3 seed chính thức ở FB15k-237-IMG và VRD-Trans, 1 seed ở MKG-Y. Kịch bản: NativE, SNAG 3; MoMoK 2; MKGformer, CMR 1; Feature-TransE 2. Baseline có ID ở ô inductive: 1 seed, config gốc, không tune.
  - Tổng giờ GPU sau khi có số đo (thấp / giữa / cao; NativE đã xong 3 lần VRD và 3 lần FB15k):

    | Phương án | Tổng | Trong đó MoMoK (giữa) | Điểm yếu khi bị phản biện |
    |---|---|---|---|
    | Đúng tiêu chí 5 | 2.360 / **2.550** / 3.330 | 1.640 | Không khả thi; MoMoK ở FB15k và hai bộ VRD không chạy xong trong 12 giờ |
    | (a) Giảm ngân sách epoch (NativE 1000 → 400, SNAG trần 2000, MoMoK 2000 → 400), chốt trước từ đường valid của một lần chạy config gốc, vẫn chọn theo valid, kèm luật hội tụ | 900 / **1.030** / 1.560 | 450 | "Baseline bị train ngắn hơn tác giả": cần dẫn đường valid đã đi ngang (NativE FB15k từ khoảng epoch 150) và luật hội tụ; MoMoK VRD 400 epoch vẫn sát 12 giờ |
    | (b) Chỉ tune Control, kịch bản depth dùng lại cấu hình | 1.510 / **1.630** / 2.090 | 1.090 | Lệch nguyên tắc "tune riêng từng biến thể" đã áp cho GeometryMMKG; Δdepth của baseline có thể bị kéo âm |
    | (a) + (b) | 630 / **720** / 1.040 | 340 | Cả hai điểm yếu trên |
    | (a) + (c) | 760 / **860** / 1.300 | 420 | Như (a); MKGformer và CMR chỉ chạy config gốc |
    | (a) + (b) + (c) | 490 / **550** / 780 | 310 | Như (a) + (b) + (c) |
    | (a) + (c) + (d) | khoảng **520** | khoảng 90 | Như (a) + (c); MoMoK thiếu ô VRD / VRD-Trans |
    | (a) + (b) + (c) + (d) | khoảng **300** | khoảng 65 | Như trên |

    (c) gồm: dùng lần tune seed 42 của cấu hình được chọn làm seed 42 chính thức (test một lần trên checkpoint đã lưu, bớt 1/3 số lần chạy chính thức); MKGformer và CMR chỉ chạy config gốc như mốc tham chiếu (so trực tiếp với số công bố trên đúng dataset gốc), không tune; cache ảnh đã giải mã cho hai mô hình đọc ảnh thô (thay đổi loại "nạp dữ liệu"). Điểm yếu: MKGformer / CMR không được tune trên VRD.
    (d) Không chạy MoMoK trên Spatial-VRD và VRD-Trans, ghi lý do: config gốc cần khoảng 52–55 giờ mỗi lần, code không chạy tiếp được khi bị ngắt và không được sửa.
    (e) Phương án khác cho MoMoK: viết lại phần dựng ma trận nhãn của `ConvECorpus.get_batch` (vòng lặp Python + numpy trên CPU) thành phép tính trên GPU cho ra cùng tensor. Đây là thay đổi loại "nạp dữ liệu", không đụng kiến trúc; phải kiểm bằng test rằng tensor nhãn giống hệt từng phần tử. Có thể đưa MoMoK VRD về mức chạy được, nhưng chưa đo được lợi bao nhiêu.
  - Rủi ro chung: không baseline nào chạy tiếp được khi bị ngắt (không được sửa code), nên mọi lần chạy phải dưới 12 giờ.
  - **Đo tách một bước train MoMoK (25/11/2026, Molab; lặp lại đúng vòng lặp của `train.py`, 30 batch, trung vị):**

    | Dataset | `get_batch` (CPU) | Chép lên GPU | Model + estimator | Phần nạp nhãn | Nhãn dựng trên GPU | Giây / epoch: hiện tại → nhãn trên GPU |
    |---|---|---|---|---|---|---|
    | FB15k-237-IMG | 0,093 s | 0,012 s | 0,041 s | 72% | 0,0024 s | 21,4 → 6,4 |
    | Spatial-VRD | 0,579 s | 0,068 s | 0,107 s | 86% | 0,0038 s | 92,8 → 13,6 |

    Tensor nhãn dựng trên GPU **giống hệt từng phần tử** (`torch.equal`) với tensor của `get_batch` trên cả 60 batch. Với cách này, 2000 epoch (cộng 20 lần đánh giá) còn khoảng 3,7 giờ (FB15k-237-IMG), 8,1 giờ (Spatial-VRD), 8,5 giờ (VRD-Trans), 3,3 giờ (FB15K-237-ind): mọi ô chạy được trong 12 giờ ở đúng config gốc.
  - **Quyết định (25/11/2026, người dùng duyệt):**
    - CMR: **đóng băng ViT** theo mục 5.1.3 của bài báo, bằng hàm `_freeze_module` có sẵn trong code nhưng không được gọi; ghi trong PROVENANCE. Kiểm chứng bằng lần tái lập trên FB15K-237-ind (MRR 0,371, ngưỡng lệch 1 điểm). Không giảm batch.
    - MoMoK: **(e)**, dựng ma trận nhãn trên GPU (thay đổi loại "nạp dữ liệu", kèm test so từng phần tử với `get_batch` gốc); giữ đủ các ô, không cần (d).
    - Ngân sách: **(a) + (c1) + (c2)**, không dùng (b), không cần cache ảnh (c3) vì MKGformer và CMR bị nghẽn ở GPU. Thêm (f): đánh giá valid theo lô trong `ValidSelector` (code của mình; kết quả phải giống hệt, kiểm bằng `tests/test_valid_selector.py`).
      - **Bỏ (f) (03/12/2026).** Smoke NativE trên Molab (RTX PRO 6000 Blackwell, CUDA 13): chấm valid lô 16 khác lô 1 ở 78 / 5.330 hạng của MKG-Y (lệch tối đa 1,5 bậc; MRR 0,00479931 so với 0,00479937). Nguyên nhân: các lớp `nn.Linear` chiếu đặc trưng ảnh / text làm tròn float32 khác nhau khi số dòng khác nhau (n so với 16n dòng; lệch tới 1,8e-6), nên điểm số lệch ở chữ số cuối và các ứng viên gần bằng điểm đổi thứ tự. RTX 3050 cục bộ không bị. Đo trên Molab: một lần chấm valid MKG-Y mất 17,7 giây ở lô 1 và 18,2 giây ở lô 16, tức chấm theo lô không nhanh hơn (mỗi câu vẫn phải chiếu đặc trưng của mọi entity). Vì vậy NativE / SNAG chấm valid từng câu (`-valid_batch` mặc định 1; `native_ties` của reuse-check cũng vậy). Kiểm tra lô 1 so với lô 16 trong smoke được thay bằng: chấm valid lại checkpoint đã lưu (lô 1) phải ra đúng MRR valid tốt nhất trong bản ghi. Không lần chạy thật nào đã dùng lô 16.
    - Tổng (giữa, với ngân sách epoch đoán trước cho MoMoK 2000 → 1000): khoảng **600 giờ GPU** (500–1.035), không lần chạy nào vượt 12 giờ. Ngân sách epoch thật chốt sau một lần chạy config gốc cho mỗi (baseline, dataset).
  - Việc tiếp theo: đưa MoMoK và CMR vào `baselines/` (cách đưa vào: hỏi trước), áp các thay đổi ngoài kiến trúc ở P3.6 / P3.7, chạy tái lập (CMR trên FB15K-237-ind, MoMoK trên MKG-Y bằng đặc trưng gốc), rồi chạy config gốc để chốt ngân sách epoch.
  - **Ngân sách epoch của MoMoK (chốt 27/11/2026, từ đường valid của các lần chạy config gốc ở P3.6, trước mọi lần tune):**
    - **Luật**, áp như nhau cho mọi dataset của MoMoK. Ngân sách B là giá trị nhỏ nhất trong thang 500 / 1000 / 2000 / 4000 / 8000 sao cho B ≥ 1,5 × E. E là epoch đầu tiên mà valid MRR của lần chạy config gốc cách valid MRR lớn nhất của nó không quá 0,002 (cỡ nhiễu giữa các lần chạy lại, P2.8).
      - Chỉ áp được khi lần chạy config gốc đã hội tụ, tức epoch tốt nhất không nằm trong 10% cuối.
      - Hệ số 1,5 chừa chỗ cho các cấu hình tune đạt đỉnh muộn hơn (chẳng hạn lr nhỏ hơn).
      - Mọi lần tune vẫn theo luật hội tụ chung: epoch tốt nhất trong 10% cuối thì chạy lại với ngân sách gấp đôi, một lần.
    - **Vì sao cắt được:** lr của MoMoK không đổi theo epoch (`ExponentialLR` với gamma 1,0; `lr_reduce_freq` khai báo nhưng không dùng). Vì vậy lần chạy B epoch đúng là B epoch đầu của lần chạy 2000 epoch. Cắt chỉ bỏ phần đuôi, checkpoint vẫn chọn theo valid.
    - **FB15k-237-IMG:**
      - Valid MRR mỗi 100 epoch: 0,078 / 0,272 / 0,339 / 0,358 / 0,362 / **0,3631** (epoch 600) / 0,362 / 0,362 / 0,360 / 0,359, rồi giảm dần còn 0,356 ở epoch 2000.
      - E = 500 (0,3620 ≥ 0,3611), nên **B = 1000**.
      - Ở B = 1000, chính lần chạy này vẫn chọn epoch 600 (test MRR 0,3579 như cũ). Mỗi lần chạy mất khoảng 1,7 giờ GPU thay vì 3,5.
    - **MKG-Y:**
      - Valid MRR dưới 0,04 suốt 1.000 epoch đầu, bật lên ở epoch 1.100–1.300 (0,12 → 0,32), rồi tăng chậm khoảng +0,001 mỗi 100 epoch tới epoch 2000 (0,3492).
      - Với đặc trưng gốc của tác giả (lần 2) cũng y như vậy, nên đây không phải do đặc trưng của mình.
      - Chưa hội tụ ở 2000, nên không cắt được. Kiểm tra bằng một lần 4000 epoch (lần 5 ở P3.6, khoảng 70 phút, vì MKG-Y chỉ khoảng 1 giây/epoch), rồi áp luật trên: B = 4000 nếu E ≤ 2.666, ngược lại B = 8000.
      - **Lần 5 (03/12/2026):** valid MRR mỗi 100 epoch từ 1100: 0,121 / 0,286 / 0,325 / 0,338 / 0,342 / 0,345 / 0,346 /
        0,347 / 0,3482 (1900) / **0,3492** (2000), rồi giảm dần tới 0,337 ở 4000. Epoch tốt nhất 2000 / 4000 nên đã hội tụ.
        E = 1900 (0,3482 ≥ 0,3472), nên **B = 4000**. (Valid trước epoch 1100 mất khỏi log, P3.6; không đổi E vì đường valid
        tăng đều tới 2000.)
    - **Spatial-VRD-Trans:** lần 6 ở P3.6 xong (03/12/2026): epoch tốt nhất 1300 / 2000, tức đã hội tụ. Valid từ 1400:
      0,3420 / 0,3419 / 0,3423 / 0,3412 / 0,3394 / 0,3393 / 0,3379 (2000). **Chưa tính được E:** valid của epoch 100–1200 mất
      khỏi log (P3.6). Từ epoch tốt nhất 1300 chỉ biết E ≤ 1300, nên B là 500, 1000 hoặc 2000 (B = 1000 khi E ≤ 666). Hai
      cách: chạy lại 1300 epoch đầu với log không đệm (khoảng 5 giờ) để có đường valid, hoặc giữ B = 2000 như config gốc
      (không cắt; mỗi lần tune khoảng 8 giờ thay vì khoảng 4 giờ). **Đã quyết 03/12/2026 (người dùng duyệt): chạy lại**,
      lần 7 ở P3.6 (`Spatial-VRD-Trans_control_author-config_seed42_ep1300`: cùng lệnh, seed 42, 1300 epoch, log không đệm;
      khoảng 5 giờ). Luật đọc đặt trước khi chạy: áp luật ngân sách ở trên cho đường valid của chính lần 7 (epoch 100–1300).
      Lần 6 đã cho thấy sau epoch 1300 valid không vượt 0,3423, nên đường tới 1300 là đủ (lr không đổi theo epoch, nên lần 7
      đúng là 1300 epoch đầu của lần 6, chỉ khác phần ngẫu nhiên của GPU). Số test của lần 7 không dùng cho việc gì.
    - **FB15K-237-ind, Spatial-VRD** (ô inductive: 1 seed, config gốc, không tune): chạy đúng 2000 epoch như config gốc, không cắt.
  - **Luật ngân sách epoch áp cho cả ba baseline (đặt 03/12/2026, trước mọi lần tune; thiết kế mục 5.3 của `docs/superpowers/specs/2026-12-03-baseline-tune-design.md`):** luật B ở trên (B nhỏ nhất trong {500, 1000, 2000, 4000, 8000} với B ≥ 1,5 × E) dùng cho NativE và SNAG như MoMoK, một B cho mọi kịch bản của cùng (baseline, bộ dữ liệu). SNAG giữ dừng sớm 10 lần đánh giá của tác giả, B là trần epoch. Khoảng đánh giá valid: NativE mỗi 50 epoch, SNAG và MoMoK mỗi 100. Lần config gốc phải hội tụ (epoch tốt nhất ngoài 10% cuối) mới áp luật; SNAG chạm trần mà epoch tốt nhất nằm trong 10% cuối thì B = trần đã chạy, ghi là cận dưới. **B của từng cặp được ghi ở đây và thêm vào `BUDGETS` trong `scripts/baseline_tune.py` trong cùng một commit, trước mọi lần chạy `base` của cặp đó.**
    - **B đã biết:** NativE FB15k-237-IMG **500** (Control: valid MRR 0,3400 đã đạt ở epoch 150 (số epoch đã xong; log cũ đánh số từ 0 nên ghi 149), và giá trị tốt nhất 0,3400 ở epoch 500 (log: 499) bằng đúng nó, nên E = 150, lần đánh giá đầu tiên cách valid tốt nhất không quá 0,002; B ≥ 1,5 × 150 = 225, nên B = 500; best 499, +D mean best 249; hai lần chạy cũ tái dùng nếu tính lại nửa hạng không đổi thứ tự hay epoch chọn); MoMoK FB15k-237-IMG **1000**, MKG-Y **4000** (các mục trên).
      - **MoMoK Spatial-VRD-Trans 2000 (04/12/2026).** Lần 7 xong. Valid mỗi 100 epoch từ epoch 700: 0,2196 / 0,3171 /
        0,3252 / 0,3346 / 0,3388 / 0,3419 (1200) / 0,3423 (1300). Trước epoch 700, valid dưới 0,002. Valid tốt nhất 0,3423
        ở epoch 1300, nên ngưỡng E là 0,3403. Epoch 1100 có 0,3388, dưới ngưỡng; epoch 1200 có 0,3419, đạt. Vậy **E = 1200**,
        B ≥ 1800, và **B = 2000**: giữ nguyên số epoch của config gốc, không cắt được. Lần 7 là bản lặp đúng 1300 epoch đầu
        của lần 6, chỉ khác phần ngẫu nhiên của GPU: valid ở epoch 1300 là 0,3423 ở cả hai lần. Hội tụ xét trên đường
        2000 epoch của lần 6: tốt nhất 1300 ≤ 1800. Mỗi lần tune mất khoảng 8,5 giờ. Lần 6 được dùng lại làm điểm config
        gốc ở B = 2000 (mục 5.8 của thiết kế: tốt nhất 1300 ≤ B). Bản ghi ghép valid epoch 100–1300 của lần 7 với
        1400–2000 của lần 6 (trường `sources`). Lựa chọn chỉ dùng valid tốt nhất của chính lần 6 (0,3423 ở epoch 1300).
      - **SNAG MKG-Y 2000 (04/12/2026).** Lần config gốc: trần 8000, dừng sớm ở epoch 2400, chạy 26 phút. Valid tốt nhất
        0,37372 ở epoch 1400, nên ngưỡng E là 0,37172. Epoch 1100 có 0,37174, vừa đạt. Vậy **E = 1100**, B ≥ 1650, và
        **B = 2000**. Lần này được dùng lại làm điểm config gốc (tốt nhất 1400 ≤ B).
      - **SNAG FB15k-237-IMG 2000 (04/12/2026).** Lần config gốc: trần 4000, dừng sớm ở epoch 2500, chạy 5,6 giờ. Valid
        tốt nhất 0,33459 ở epoch 1500, nên ngưỡng E là 0,33259. Epoch 600 có 0,33124, dưới ngưỡng; epoch 700 có 0,33266,
        đạt. Vậy **E = 700**, B ≥ 1050, và **B = 2000**. Lần này được dùng lại làm điểm config gốc (tốt nhất 1500 ≤ B).
      - **NativE MKG-Y 500 (05/12/2026).** Lần config gốc: 1000 epoch, 0,65 giờ. Valid tốt nhất 0,36639 ở epoch 850, nên
        ngưỡng E là 0,36439. Epoch 100 có 0,36397, dưới ngưỡng; epoch 150 có 0,36531, đạt. Vậy **E = 150**, B ≥ 225, và
        **B = 500**. Từ epoch 150 đường valid gần như phẳng (0,3637–0,3664). Epoch tốt nhất 850 > B nên lần này **không**
        dùng lại được; `base` chạy lại điểm config gốc ở 500 epoch.
      - **NativE VRD-Trans 1000 (05/12/2026).** Lần config gốc: 1000 epoch, 4,3 giờ. Valid tốt nhất 0,37679 ở epoch 500, nên
        ngưỡng E là 0,37479. Epoch 400 có 0,37408, dưới ngưỡng; epoch 450 có 0,37669, đạt. Vậy **E = 450**, B ≥ 675, và
        **B = 1000**. Lần này được dùng lại làm điểm config gốc của Control (tốt nhất 500 ≤ B).
    - **SNAG VRD-Trans: chỉ chạy config gốc, không tune (người dùng quyết 13/12/2026).** Lần config gốc (Control, seed 42): trần
      8000, dừng sớm ở epoch 6900, chạy 11,4 giờ. Valid tốt nhất 0,37586 ở epoch 5900, ngưỡng E là 0,37386; không epoch nào
      trước đó đạt (gần nhất epoch 5500: 0,37329), nên **E = 5900**, B ≥ 8850, vượt mốc lớn nhất 8000: luật không cho B nào.
      - Quyết định: cả Control và +D mean dùng config gốc (lr 1e-4 / margin 12, trần 8000 epoch, dừng sớm 10 lần valid), 3 seed
        (42, 43, 44), không `edge`, không `converge`. Lần `author` có sẵn là seed 42 của Control.
      - Lý do: mỗi điểm lưới mất 11–13 giờ, tune đủ hai ô khoảng 16 lần. Quyết khi mới có valid của Control, **chưa có số +D
        mean nào**.
      - Hệ quả, phải ghi trong bài: trong ba baseline được tune, đây là cặp duy nhất không tune. Δdepth vẫn so cùng cấu hình, nhưng MRR của SNAG ở bộ này có
        thể thấp hơn mức tune được, nên không dùng để nói mô hình nào mạnh hơn. `cell.json` ghi `"tuned": false`.
      - Trong code: `AUTHOR_ONLY` (`scripts/baseline_tune.py`), không có trong `BUDGETS`. Thứ tự mode: `base` (+D mean seed 42;
        Control đã có) → `test` → `formal`.
      - Chạy đủ 8000 epoch khoảng 13,3 giờ, quá phiên 12 giờ của Molab, nên SNAG có thêm `-resume` (`mmkgc/config/ResumeState.py`,
        `baselines/PROVENANCE.md`): lưu trạng thái sau mỗi lần valid (khoảng 10 phút) lên repo riêng `callmezuy/snag-resume`.
        Kiểm bằng `scripts/check_snag_resume.py`: trên máy cá nhân (RTX 3050, MKG-Y, 8 epoch),
        lần bị kill giữa chừng rồi chạy tiếp giống từng bit với lần chạy liền, cả valid lẫn trọng số. Chưa kiểm trên Molab.
    - **Chạy thưa trên Molab (người dùng duyệt 19/12/2026).** Điều khoản của Molab cấm dùng notebook cho việc chạy nền không
      tương tác, và nói GPU không dành làm máy tính toán đa dụng. Để giảm rủi ro mất tài khoản, từ 20/12 mỗi tài khoản chỉ một
      sandbox chạy, mỗi sandbox tối đa một phiên mỗi ngày, hết việc thì dừng. Lịch và trần ở
      `docs/molab-baseline-tune-split.md` mục 6b.
      - Còn chạy trên Molab (lúc quyết, 19/12 tối, 19 / 19 ô baseline và E3 Feature-TransE FB15k-237-IMG, FB15K-237-ind đã
        xong): E12 FB15k-237-IMG `rgb_only` E3 (B2), Feature-TransE MKG-Y (A2; 1 seed, trần 2 phiên) và MKGformer
        FB15k-237-IMG seed 42 (A2; bản giới hạn P3.4, trần 1 phiên).
      - Tạm dừng trên Molab: Feature-TransE Spatial-VG (P3.1) và E13 `grid25_stats`. Chạy nếu có GPU khác; không có thì ghi
        vào phần giới hạn của bài.
    - **Tiến độ tune (19/12/2026 khoảng 23:00 giờ Việt Nam, từ bản ghi trên HF `<baseline>-tune/` và `<baseline>-e3/`; số
      tạm trừ các ô đã chọn xong):**

      | Ô | Đã xong | Cấu hình chọn / tốt nhất tới giờ (valid MRR, epoch tốt nhất / số epoch) | Việc còn lại |
      |---|---|---|---|
      | SNAG MKG-Y Control | **xong** (lưới + điểm biên + `test`) | **chọn** config gốc lr 1e-4 / margin 12: 0,3737, 1400 / 2000 | không (MKG-Y không có `formal`) |
      | SNAG MKG-Y +D mean | **xong** | **chọn** lr 3e-4 / margin 12: 0,3669, 800 / 2000 | không |
      | SNAG FB15k-237-IMG Control | **xong** (`formal` seed 43, 44) | **chọn** config gốc lr 1e-4 / margin 12: 0,3346, 1500 | không |
      | SNAG FB15k-237-IMG +D mean | **xong** (`edge` margin 6: 0,3190; `formal` seed 43, 44) | **chọn** config gốc lr 1e-4 / margin 12: 0,3359, 1800 / 2000 | không |
      | MoMoK FB15k-237-IMG Control | **xong** (`formal` seed 43, 44) | **chọn** lần chạy lại 2000 epoch lr 1,5e-4 / mu 1e-3: 0,3646, 1200 / 2000 | không |
      | MoMoK FB15k-237-IMG +D mean | **xong** (`formal` seed 43, 44) | **chọn** lr 1,5e-3 / mu 1e-4: 0,3638, 700 / 1000 | không |
      | MoMoK MKG-Y Control | **xong** (`edge` 2 lần, `converge` 8000 epoch không hơn, `test`) | **chọn** lr 1,5e-4 / mu 1e-5: 0,3516, 3700 / 4000 | không |
      | MoMoK MKG-Y +D mean | **xong** (`converge` 8000 epoch không hơn, `test`) | **chọn** lr 1,5e-4 / mu 1e-4: 0,3525, 3700 / 4000 | không |
      | NativE FB15k-237-IMG Control | **xong** (`formal` seed 43, 44) | **chọn** lần chạy lại 1000 epoch lr 3e-5 / margin 8: 0,3534, 900 / 1000 | không |
      | NativE FB15k-237-IMG +D mean | **xong** (`formal` seed 43, 44) | **chọn** lần chạy lại 1000 epoch lr 3e-5 / margin 8: 0,3526, 900 / 1000 | không |
      | NativE MKG-Y Control | **xong** (`edge` lr 1e-5: 0,3611, margin 2: 0,3532; `test`) | **chọn** lr 3e-5 / margin 4: 0,3713, 350 / 500 (config gốc 1000 epoch: 0,3664) | không (MKG-Y không có `formal`) |
      | NativE MKG-Y +D mean | **xong** (`edge` lr 1e-5: 0,3616, margin 2: 0,3537; `test`) | **chọn** lr 3e-5 / margin 4: 0,3715, 350 / 500 | không |
      | NativE VRD-Trans Control | `base` 5 / 5, `edge` (lr 1e-5 / margin 8: 0,3781; lr 3e-5 / margin 16: 0,3904), `converge`, `test`, `formal` seed 43, 44 | **chọn** lần chạy lại 2000 epoch lr 3e-5 / margin 8: 0,4219, 1900 / 2000 (1000 epoch: 0,4137; config gốc 0,3768) | **xong** (valid seed 43 / 44: 0,4203 / 0,4202) |
      | NativE VRD-Trans +D mean, +Dstat | `base` 6 / 6 + `edge` (lr 1e-5: 0,3780, chạy hai lần trên hai sandbox; margin 16: 0,3934) + `converge` + `test`, `base` 6 / 6 + `edge` (lr 1e-5: 0,3813; margin 16: 0,3959) + `converge` + `test` + `formal` | +D mean **chọn** lần chạy lại 2000 epoch lr 3e-5 / margin 8: 0,4251, 1900 / 2000 (1000 epoch: 0,4136; Control 0,4219 / 0,4137); +Dstat **chọn** lần chạy lại 2000 epoch lr 3e-5 / margin 8: 0,4179, 1800 / 2000 (1000 epoch: 0,4071) | +D mean: **xong** (`formal` seed 43 / 44: valid 0,4175 / 0,4241); +Dstat: **xong** |
      | MoMoK VRD-Trans Control | `base` 5 / 5, `edge` (lr 5e-5 / mu 1e-4: 0,0013, epoch tốt nhất 2000 / 2000; lr 1,5e-4 / mu 1e-5: 0,3908, 2000 / 2000), `converge`, `test`, `formal` seed 43, 44 | **chọn** lần chạy lại 4000 epoch lr 1,5e-4 / mu 1e-4: 0,3993, 2200 / 4000 (2000 epoch: 0,3969; lr 1,5e-4 / mu 1e-3: 0,2886; lr 5e-4 / mu 1e-3, lr 1,5e-3 / mu 1e-4 và lr 1,5e-3 / mu 1e-3 không học được: 0,0013, 0,0001, 0,0000; config gốc 0,3423) | **xong** (seed 43 / 44: valid 0,3981 / 0,3942, cùng epoch tốt nhất 2200 / 4000, 15,8 giờ mỗi seed) |
      | MoMoK VRD-Trans +D mean | `base` 6 / 6, `edge` 3 / 3, `converge`, `test`, `formal` seed 43, 44 | **chọn** lần chạy lại 4000 epoch lr 1,5e-4 / mu 1e-5: 0,3898, 2200 / 4000; `edge` lr 1,5e-4 / mu 1e-6: 0,3840; `edge` lr 1,5e-4 / mu 1e-5: 0,3895, 1900 / 2000 (cao nhất lưới, hơn mu 1e-4 0,0002); `edge` lr 5e-5 / mu 1e-4: 0,0012; lr 1,5e-4 / mu 1e-4: 0,3893, 2000 / 2000 (Control cùng điểm 0,3969); lr 1,5e-4 / mu 1e-3: 0,2563; lr 5e-4 / mu 1e-4: 0,3503 (Control 0,3423); lr 5e-4 / mu 1e-3: 0,3261; lr 1,5e-3 / mu 1e-4 và mu 1e-3 không học được: 0,0003, 0,0000 | **xong** (`formal` seed 43 xong 01:58 ngày 19/12, seed 44 xong 20:07 ngày 19/12) |
      | SNAG VRD-Trans Control, +D mean | Control **xong** (`author` seed 42, `test`, `formal` seed 43, 44); +D mean **xong** (`base`, `test`, `formal` seed 43, 44) | config gốc lr 1e-4 / margin 12 (không tune). Valid Control seed 42 / 43 / 44: 0,3759 / 0,3990 / 0,3776 (epoch tốt nhất 5900 / 6700 / 4900, đều dừng sớm); +D mean seed 42 / 43 / 44: 0,4041 / 0,3996 / 0,3920 (7800 / 7900 / 7900 trên 8000, không dừng sớm) | không |

      - **Test của các ô đã chọn (số đọc từ file hạng, trung bình hạng đầu và đuôi; số chính thức sẽ qua `e3_summary`):**
        MoMoK FB15k-237-IMG Control seed 42 / 43 / 44: 0,3602 / 0,3588 / 0,3587 (trung bình 0,3592); +D mean 0,3586 / 0,3550 /
        0,3565 (trung bình 0,3567; chênh −0,0025). MoMoK MKG-Y (1 seed): Control 0,3766, +D mean 0,3790 (+0,0024).
        NativE FB15k-237-IMG Control seed 42 / 43 / 44: 0,3455 / 0,3469 / 0,3472 (trung bình 0,3465); +D mean seed 42 / 43 / 44:
        0,3459 / 0,3465 / 0,3467 (trung bình 0,3464; chênh −0,0001). SNAG FB15k-237-IMG +D mean seed 42 / 43 / 44: 0,3302 / 0,3299 / 0,3314 (trung bình 0,3305; Control
        0,3298, chênh +0,0007).
        NativE MKG-Y (1 seed): Control 0,3975, +D mean 0,3965 (−0,0010). NativE VRD-Trans seed 42: Control 0,4087,
        +D mean 0,4106 (+0,0019). MoMoK VRD-Trans Control seed 42 / 43 / 44: 0,3963 / 0,3919 / 0,3916 (trung bình 0,3933). NativE VRD-Trans +Dstat seed 42 / 43 / 44: 0,4056 / 0,4035 / 0,4029 (trung bình 0,4040). SNAG VRD-Trans (config gốc, không tune) Control seed 42 / 43 / 44: 0,3648 / 0,3873 / 0,3696 (trung bình 0,3739); +D mean seed 42 / 43: 0,3924 / 0,3878. NativE VRD-Trans +D mean seed 42 / 43 / 44: 0,4106 / 0,4044 / 0,4100 (trung bình 0,4083; Control seed 42 / 43 / 44: 0,4087 / 0,4075 / 0,4079, trung bình 0,4080). SNAG VRD-Trans +D mean seed 44: 0,3814 (trung bình 3 seed 0,3872). MoMoK VRD-Trans +D mean seed 42 / 43 / 44: 0,3874 / 0,3723 / 0,3884 (trung bình 0,3827; Control 0,3933, chênh −0,0106). SNAG FB15k-237-IMG Control seed 42 / 43 / 44: 0,3292 / 0,3302 / 0,3301 (trung bình 0,3298).
      - **SNAG MKG-Y, test (1 seed, seed 42; số đọc từ file hạng, trung bình hạng đầu và đuôi):** Control 0,3981, +D mean
        0,3900, chênh **−0,0081**. Chưa đọc theo luật E3 (mức nhiễu P2.8 khoảng 0,001–0,003); đọc khi có đủ các ô.
      - MoMoK MKG-Y lr 1,5e-3 / mu 1e-3 không học được ở cả hai kịch bản (valid 0,0335 Control, 0,0142 +D mean). Điểm tốt
        nhất của cả hai ô MoMoK MKG-Y có epoch tốt nhất 3700 / 4000, tức trong 10% cuối, nên `converge` sẽ chạy lại ở 8000
        epoch (khoảng 2,2 giờ mỗi ô).
      - Valid seed 42, cùng điểm lưới, +D mean so với Control: NativE FB15k-237-IMG lệch −0,0005 đến +0,0013 (4 điểm);
        MoMoK MKG-Y lr 1,5e-4 / mu 1e-4 +0,0012. Chỉ là valid, chưa phải số đọc theo luật.
      - MoMoK FB15k-237-IMG Control: hai điểm đầu gần như bằng nhau (lr 1,5e-4 / mu 1e-3 0,36369, lr 5e-4 / mu 1e-3
        0,36365, cách 0,00004). Lựa chọn cuối sau điểm biên và lần chạy lại vẫn có thể đổi.
      - NativE FB15k-237-IMG Control: margin 8 hơn margin 4 ở lr 3e-5 và 1e-4; lr 3e-4 kém nhất ở cả hai margin. Điểm tốt
        nhất có epoch tốt nhất 500 / 500 nên `edge` (margin 16, lr 1e-5) và `converge` (1000 epoch) sẽ chạy.
      - Đêm 04–05/12 (khoảng 01:00–14:00 giờ Việt Nam) không sandbox nào đưa kết quả mới lên HF; từ khoảng 14:00 tất cả
        chạy lại. 06/12: MoMoK xong `base` lúc 02:52, tới 20:15 chưa chạy `edge`; B1 không có kết quả mới 05:52–18:33 rồi chạy
        tiếp; B2 chạy NativE VRD-Trans `base` trước, lần `author` SNAG VRD-Trans chưa có. 07/12 lúc 12:20: MoMoK xong `edge`
        lúc 07:38, chờ bấm tiếp; B1 (xong SNAG FB15k-237-IMG Control lúc 22:38 ngày 06/12) và B2 (lần cuối 22:43 ngày 06/12)
        không có kết quả mới khoảng 13,5 giờ; B1 và B2 chạy tiếp từ khoảng 11:00.
        08/12 lúc 14:50: B1 không có kết quả mới từ 02:59 (SNAG FB15k-237-IMG +D mean chưa có lần nào); B2 lần cuối 07:56
        (lần kế lẽ ra xong khoảng 12:15). Khoảng 15:10: MoMoK xong cả FB15k-237-IMG và MKG-Y (4 ô); A1 sang MoMoK VRD-Trans
        Control.
        09/12 lúc 14:30: A2 chọn xong NativE FB15k-237-IMG cả hai ô lúc 00:26 (test seed 42), chưa có `formal` nào; A1 lần cuối
        23:06 ngày 08/12 (lần MoMoK VRD-Trans kế lẽ ra xong khoảng 07:00); B2 lần cuối 05:10 (lần kế lẽ ra xong khoảng
        09:30); B1 lần cuối 07:43, chạy bình thường. Khoảng 22:30: cả 4 sandbox chạy lại (A1 lần cuối 19:06, B2 19:46, B1
        20:08, A2 22:23). 10/12 lúc 16:00: A1 lần cuối 15:45, A2 14:43, B1 11:12 (chọn xong SNAG FB15k-237-IMG +D mean), B2
        08:58 (lần kế lẽ ra xong khoảng 13:20). 11/12 lúc 08:00: B1 xong SNAG FB15k-237-IMG +D mean lúc 21:34 ngày 10/12;
        `edge` NativE VRD-Trans Control chạy song song với
        +Dstat, có lẽ trên B1 (lần cuối 07:52); B2 tiếp +Dstat (lần cuối 05:14); A1 lần cuối 00:12; A2 02:47. 17:00: A2 xong
        NativE FB15k-237-IMG +D mean lúc 15:52 (còn NativE MKG-Y theo `docs/molab-baseline-tune-split.md`); A1 lần cuối 15:52,
        các lần NativE VRD-Trans 09:34 (+Dstat) và 16:51 (+D mean `edge`); `converge` Control chưa có.
        12/12 lúc 00:30: A2 xong NativE MKG-Y (hai ô) lúc 00:30, tới bể chung; A1 xong `edge` MoMoK VRD-Trans lúc 00:26, sang
        `converge` 4000 epoch; NativE VRD-Trans: hai sandbox cùng chạy `edge` lr 1e-5 của +D mean (xong 16:51 và 19:02, valid
        khớp tới 5 chữ số), lần cuối 21:10; `converge` Control vẫn chưa có. 16:30: MoMoK VRD-Trans Control `converge` ở epoch
        khoảng 3900 / 4000, valid tốt nhất 0,3993 ở epoch 2200 (hơn bản 2000 epoch 0,3969).
        13/12 lúc 02:15: hai lần MoMoK đang chạy (A1, A2) lưu trạng thái lần cuối lúc 00:47, trong khi bình thường khoảng 24
        phút lưu một lần; NativE lần cuối 02:06; +Dstat `converge` chưa có (sau đó cả hai chạy lại, lưu lúc 02:39 và 02:41).
        13/12 lúc 14:40: hai lần MoMoK lưu trạng thái lần cuối lúc 13:15 (A2, lr 1,5e-3 / mu 1e-4) và 13:19 (A1, `formal`
        seed 44), khoảng 12 giờ sau lần bấm lại, tức hết phiên. 14:38 có người chạy `test` MoMoK VRD-Trans Control lần nữa:
        `cell.json` ghi lại, cùng lựa chọn. NativE: +Dstat `converge` xong 10:38, sau đó không có kết quả NativE nào; kết
        quả gần nhất của B1 là `test` +D mean lúc 02:06.
        14/12 lúc 20:40: xong MoMoK VRD-Trans Control (`formal` seed 44, 07:56) và NativE VRD-Trans +Dstat (`formal` seed 44,
        19:17). MoMoK VRD-Trans +D mean xong lưới 6 / 6 (02:36), `edge` lr 5e-5 / mu 1e-4 lưu trạng thái lần cuối 09:38 rồi
        dừng. SNAG VRD-Trans: Control `test` 22:15 ngày 13/12; +D mean `base` chạy từ 10:30 với `-resume`, lưu đều mỗi khoảng
        10 phút lên `snag-resume` (chưa phải chạy tiếp lần nào). NativE Control, +D mean `formal`: vẫn chưa có lần nào.
        15/12 lúc 19:15: SNAG VRD-Trans +D mean `base` xong 02:39 (chạy tiếp một lần ở epoch 7100, `resumed_at` trong bản ghi),
        `test` 10:49. Lưu ý khi đọc: +D mean seed 42 chạy đủ 8000 epoch, epoch tốt nhất 7800 (10% cuối), còn Control seed 42
        dừng sớm ở 6900 với 0,3759; Control seed 43 đã có 0,3990 ở epoch 6700, nên phần lớn chênh +0,028 của seed 42 có thể là
        dao động giữa các seed; chỉ đọc khi đủ 3 seed. Ô không tune nên không áp luật hội tụ (ghi trong bài: +D mean chưa hội
        tụ ở trần 8000). Control `formal` seed 43 dừng ở epoch 7100 lúc 08:48 (hết phiên), +D mean seed 43 đang chạy. MoMoK
        +D mean: `edge` lr 5e-5 / mu 1e-4 xong 01:45 (0,0012); `edge` lr 1,5e-4 / mu 1e-5 lưu lần cuối 08:13 rồi dừng. NativE
        +D mean `formal` seed 43 xong 09:58; Control `formal` vẫn chưa có lần nào.
        16/12 lúc 06:40: xong SNAG VRD-Trans Control (`formal` seed 43 lúc 20:22 ngày 15/12, chạy tiếp hai lần ở epoch 5800 và
        7100; seed 44 lúc 06:18) và NativE VRD-Trans +D mean (`formal` seed 44 lúc 23:17 ngày 15/12). SNAG +D mean seed 43 xong
        01:59 (chạy tiếp ở epoch 1100); seed 44 bắt đầu 01:59, lưu lần cuối 02:20 ở epoch 200 rồi dừng. MoMoK +D mean `edge` lr
        1,5e-4 / mu 1e-5 xong 20:49 ngày 15/12 và thành điểm chọn; `converge` 4000 epoch đang chạy. NativE Control `formal`: vẫn chưa có.
        17/12 lúc 21:20: xong NativE VRD-Trans Control (`formal` seed 43, 44) và SNAG VRD-Trans +D mean (seed 44 lúc 00:48,
        chạy tiếp ở epoch 200 và 7200). **Chạy trùng:** NativE Control seed 43 và 44 mỗi seed chạy trên hai sandbox (đẩy lên
        15:45 và 18:22 ngày 16/12; 03:51 và 08:03 ngày 17/12), lần sau ghi đè lần trước, tốn khoảng 17 giờ GPU. MoMoK +D mean:
        `converge` xong 01:47, `edge` thêm lr 1,5e-4 / mu 1e-6 xong 21:13 (0,3840, không đổi lựa chọn); còn `test`, `formal`.
        E12 FB15k-237-IMG `rgb_only` đang tune (7 lần từ 13:14).
        18/12 lúc 24:00: MoMoK VRD-Trans +D mean `test` xong 21:27 ngày 17/12, `formal` seed 43 lưu trạng thái lần cuối 11:59
        rồi dừng. E12 FB15k-237-IMG `rgb_only` tune xong (chọn lr 3e-4 / dropout 0,1, valid 0,2686), chưa có lần E3 nào.
        Feature-TransE (ô 9, 17/12 từ 22:11): FB15K-237-ind tune xong cả hai biến thể; FB15k-237-IMG `no_depth` xong, `depth`
        còn điểm biên lr 1e-2 / dropout 0,3 và lr 3e-3 / dropout 0,5. Cả bốn sandbox không có kết quả mới từ khoảng 09:00–12:00.
        19/12 lúc 23:00: **đủ 19 / 19 ô baseline**: MoMoK VRD-Trans +D mean `formal` seed 43 xong 01:58, seed 44 xong 20:07.
        Feature-TransE xong E3 3 seed ở FB15k-237-IMG (`depth` có đủ hai điểm biên; xong 05:54) và FB15K-237-ind (xong 03:15).
        E12 FB15k-237-IMG `rgb_only` chưa có lần E3 nào. Từ 20/12 chạy thưa (mục "Chạy thưa trên Molab" ở trên).
        20/12 lúc 18:06: **Feature-TransE MKG-Y xong** (ô 9 xong cả ba bộ). Tune 8 cấu hình mỗi biến thể (lưới 6 + 2 điểm biên,
        mỗi lần khoảng 19 phút cho 1000 epoch). `no_depth` chọn lr 1e-3 / dropout 0,3 (valid 0,3402, epoch 850 / 1000; điểm biên
        lr 3e-3: 0,3400, dropout 0,5: 0,3352). `depth` chọn lr 1e-3 / dropout 0,3 chạy lại 2000 epoch theo luật hội tụ (valid
        0,3391, epoch 1650 / 2000; 1000 epoch: 0,3353). E3 seed 42 (`e3_summary`, test): `no_depth` 0,3593, `depth` 0,3530,
        Δ **−0,0063** [−0,0120; −0,0007], phán quyết **có (âm)**: thêm depth làm Feature-TransE kém đi trên MKG-Y (1 seed, chỉ
        báo). Nhóm 'cả hai đầu có ảnh' (2.496 bộ ba): −0,0048, không rõ. GeometryMMKG ở MKG-Y: w/o Depth 0,3980, depth map 0,3952.
      - NativE VRD-Trans Control: lr 3e-5 / margin 8 cao hơn config gốc 0,037 trên valid, epoch tốt nhất 1000 / 1000 (sẽ có
        `edge` và `converge`). Trên FB15k-237-IMG, margin 8 cũng hơn margin 4.
      - Thời gian đo trên Molab, mỗi lần ở B: MoMoK FB15k-237-IMG 1,7 giờ; NativE FB15k-237-IMG 4,0 giờ (chấm valid
        từng câu); lần config gốc SNAG FB15k-237-IMG 5,6 giờ (dừng sớm ở epoch 2500). Khớp bảng giờ dưới.
    - **Thứ tự chạy trên Molab:** `smoke` → `reuse-check` (chỉ NativE FB15k-237-IMG) → `author` → ghi B → `base` → `edge` → `converge` → `test` → `formal` (chi tiết trong `CONTRIBUTING.md`). Mỗi lần chạy ước lượng vượt khoảng 11 giờ thì báo trước, không cắt lặng lẽ.
    - **Bảng giờ GPU còn lại (tính lại 05/12/2026 từ B đã ghi, thời gian đo trên Molab và các lần đã có trên HF; thay bảng
      04/12/2026 (390–810 giờ) và bảng ước lượng 03/12/2026 theo thiết kế mục 5.10 (345–545 giờ)):**
      - Mỗi ô tính: số lần `base` còn lại + điểm biên + chạy lại theo luật hội tụ + `formal` (chỉ FB15k-237-IMG và VRD-Trans). Không tính `test` (chỉ chấm).
      - **Thấp:** 1 điểm biên, không chạy lại, `formal` 2 lần ở B. **Cao:** 2 điểm biên, chạy lại một lần ở 2B, `formal` 2 lần ở 2B.

      | Baseline | Bộ dữ liệu | B | Giờ mỗi lần ở B | Số ô | Giờ còn lại |
      |---|---|---|---|---|---|
      | MoMoK | FB15k-237-IMG | 1000 | 1,7 (đo) | 2 | 10–27 |
      | MoMoK | MKG-Y | 4000 | 1,1 (đo) | 2 | 8–14 |
      | MoMoK | VRD-Trans | 2000 | khoảng 8,5 (lần 6) | 2 | 145–230 |
      | NativE | FB15k-237-IMG | 500 | 4,0 (đo) | 2 | 48–88 |
      | NativE | MKG-Y | 500 | khoảng 0,33 (lần config gốc: 0,65 giờ / 1000 epoch) | 2 | 5–7 |
      | NativE | VRD-Trans | 1000 | 4,3 (đo, lần config gốc) | 3 | 112–176 |
      | SNAG | FB15k-237-IMG | 2000 | 4,0–4,5 (lần config gốc: 8 giây/epoch tính cả valid) | 2 | 68–122 |
      | SNAG | MKG-Y | 2000 | 0,4 (đo) | 2 | xong |
      | SNAG | VRD-Trans | 8000 (config gốc, không tune; 13/12/2026) | 11,4 (đo, dừng ở epoch 6900); 13,3 nếu đủ 8000 | 2 | 57–67 (5 lần) |
      | **Tổng** | | | | 19 | **khoảng 420–800** |

      - So với bảng 04/12: khoảng 40 giờ đã chạy xong, nhưng NativE VRD-Trans tăng từ 44–135 lên 112–176, vì lần config gốc
        đo được 4,3 giờ mỗi 1000 epoch (ước lượng cũ 3,3 giờ) và B = 1000.
      - Hai phần lớn nhất: MoMoK VRD-Trans (khoảng 30–35% tổng) và NativE VRD-Trans (khoảng 22–27%). Chia theo sandbox:
        `docs/molab-baseline-tune-split.md` mục 7.
      - SNAG VRD-Trans cập nhật 13/12/2026 (các dòng khác và dòng tổng vẫn là số ngày 05/12/2026).
  - **CMR: không chốt ngân sách epoch (27/11/2026).** Giữ config gốc (tối đa 50 epoch, dừng sớm sau 3 epoch valid không tăng), vì:
    - Cả hai lần chạy ở P3.7 dừng sớm xa mốc 50 (FB15K-237-ind: epoch tốt nhất 28, dừng sau 32; Spatial-VRD: 27, dừng sau 31), tức đã hội tụ.
    - lr giảm tuyến tính theo tổng số bước của 50 epoch (`get_linear_schedule_with_warmup`, `num_training_steps = epochs × số bước`), nên đổi số epoch là đổi lịch lr, không còn là config gốc.
    - CMR chỉ chạy config gốc, không tune; hai lần chạy ở P3.7 là kết quả cuối.
  - **Đổi cách cấp depth (28/11/2026, mục 3.2):** bỏ +D concat của NativE và SNAG ở mọi ô, tiết kiệm khoảng 115–310 giờ GPU (ước
    lượng: NativE khoảng 35 giờ trên FB15k + MKG-Y và khoảng 13 giờ trên VRD-Trans; SNAG khoảng 45–170 giờ và 23–94 giờ; cộng phần
    ô inductive). Thêm +Dstat: NativE trên VRD-Trans khoảng 13 giờ. Bảng kế
    hoạch phía trên chưa tính lại theo thay đổi này; tổng mới khoảng 300–500 giờ (tính với con số cũ 7–9 giờ cho
    Feature-TransE trên MMSG; cộng thêm khoảng 16–18 giờ theo mục kế tiếp, vì khoảng 25 giờ mới thay 7–9 giờ).
  - **Feature-TransE trên MMSG (chốt 28/11/2026): khoảng 25 giờ GPU cho cả ba biến thể** (`no_depth`, `depth`, `depth_stats_only`;
    thay con số 7–9 giờ trước đây, vốn chỉ tính `depth_stats_only`). Ước lượng theo 0,13 giờ mỗi lần ở hai bộ VRD, 0,6 giờ ở VG,
    khoảng 8 lần tune mỗi biến thể; chưa có `total_sec` thật trên MMSG (số đo duy nhất: 7,6 giây/epoch trên FB15k-237-IMG). Thứ tự chạy:
    (1) Spatial-VRD-Trans, tune 3 biến thể rồi chính thức 3 seed, khoảng 4,3 giờ; (2) Spatial-VRD, như trên, khoảng 4,3 giờ;
    (3) Spatial-VG, tune 3 biến thể rồi chính thức 1 seed, khoảng 16 giờ; (4) MMKG, cùng đợt P4.1, khoảng 20 giờ trở lên. Sau lần tune
    đầu trên VRD-Trans, tính lại bảng từ `total_sec` thật và ghi vào đây. Chưa chạy.

Ưu tiên theo thứ tự:

- [ ] **P4.1** FB15k-237-IMG: GeometryMMKG + ablation; NativE; SNAG; MoMoK; MKGformer; Feature-TransE. MKG-Y: GeometryMMKG (full, w/o Depth); NativE; SNAG; MoMoK; Feature-TransE.
- [ ] **P4.1b** FB15K-237-ind: GeometryMMKG (full, w/o Depth); CMR nguyên bản; NativE/SNAG/MoMoK nguyên bản (1 seed); Feature-TransE.
- [ ] **P4.2** VRD-Trans: GeometryMMKG (full, w/o Depth); NativE 3 kịch bản (Control / +D mean / +Dstat; +D concat bỏ 28/11/2026); SNAG; MoMoK; Feature-TransE (thêm `depth_stats_only`). MKGformer không chạy ở đây (bản giới hạn P3.4, 19/12/2026).
- [ ] **P4.3** VRD inductive: GeometryMMKG + ablation; NativE/SNAG/MoMoK nguyên bản (1 seed); CMR nguyên bản; Feature-TransE.
- [ ] **P4.4** VG inductive: GeometryMMKG (full, w/o Depth); Feature-TransE. Baseline transductive không chạy. Theo dõi RAM/VRAM ở lần eval đầu tiên.
- [ ] **P4.5** Chạy 3 seed cho các cấu hình chính.
- [ ] **P4.6** Đẩy checkpoint và file rank lên HF sau mỗi lần chạy (storage của Molab có thể không bền), vào dataset repo private `callmezuy/geometry-mmkg-results` (`<model>/<dataset>/`). Molab không có ô secret: notebook nhận token qua ô nhập dạng mật khẩu. Đã có trong `native.py` và `native-db15k-sanity.py`.

### P5. Phân tích

- [x] **P5.1** Nhóm quan hệ (xong 29/11/2026, thiết kế E6 mục 5.1–5.2): giữ 4 nhóm GEOMETRIC / POSSESSIVE / SEMANTIC /
  MISC của `relation_category.tsv` (phân loại của dự án theo định nghĩa Neural Motifs; `near` thuộc GEOMETRIC, `has` / `with`
  thuộc POSSESSIVE), cộng hai nhóm con của GEOMETRIC: **BOX2D** (`left of`, `right of`, `above`, `under`, `over`,
  `taller than`, `larger than`, `underneath`: nhãn chỉ so vị trí / kích thước hai box) và **DEPTH-ORDER** (`behind`,
  `in front of`). MISC chỉ báo số, không phán quyết.

  | Bộ (test) | GEOMETRIC | POSSESSIVE | SEMANTIC | MISC | BOX2D | DEPTH-ORDER |
  |---|---|---|---|---|---|---|
  | Spatial-VRD | 15.104 | 5.414 | 963 | 5 | 4.266 | 2.618 |
  | Spatial-VRD-Trans | 15.079 | 5.326 | 974 | 4 | 4.328 | 2.582 |
  | Spatial-VG | 68.367 | 53.086 | 15.890 | 641 | 5.022 | 6.395 |
- [ ] **P5.2** Bảng Δdepth trên ma trận 2×2 cho từng mô hình. Phần GeometryMMKG: xem E3 (P6.0); phần baseline sau E5.
- [ ] **P5.3** Δdepth theo 4 nhóm quan hệ và hai nhóm con. Phần GeometryMMKG: xong (E6, P6.0); phần baseline sau E5 (khi đó
  thêm phần đọc rank baseline vào `scripts/e6_summary.py`).
- **P5.4** ~~Phân bố trọng số gate theo dataset và nhóm quan hệ.~~ **Bỏ (29/11/2026):** mô hình chính trên MMSG
  (`depth_stats_only`) không có gate, E3 không có ô `gate`, C6 cho thấy gate không hơn trọng số cố định, và log gate cần
  train lại.
- [ ] **P5.5** So sánh baseline nguyên bản trên VRD-Trans với chính nó (nguyên bản) trên VRD inductive: cùng mô hình, cùng code, chỉ khác chế độ split, để định lượng mức sụt do inductive.

### P6. Viết bài

- [ ] **P6.0 Kế hoạch bài báo (duyệt 25/11/2026; sửa 29/11/2026 theo góp ý người hướng dẫn, người dùng duyệt).**
  - **Tên tạm:** *Does depth help multimodal knowledge graph completion? A controlled study across knowledge graphs and
    scene graphs.*
  - **Câu chuyện chính:** depth (ước lượng đơn mắt) có giúp hoàn thiện đồ thị tri thức đa phương thức không? Bài trả lời
    bằng cách đặt MMKG (thực thể độc lập) và MMSG (các vật trong cùng một ảnh) vào cùng một giao thức và đo Δdepth trong
    cùng mô hình trên nhiều họ mô hình. Bài là bài trả lời câu hỏi đó, không phải bài giới thiệu mô hình.
  - **Góp ý người hướng dẫn (28–29/11/2026):**
    1. Story đang rối: người đọc chỉ muốn biết depth giúp hay không. Inductive / transductive, cách gộp, xử lý thiếu ảnh
       đưa xuống ablation.
    2. Rủi ro bị reject lớn nhất: nếu lợi ích chỉ là hiệu độ sâu giữa hai vật, hình học thuần tuý hoặc 3D detection cũng
       cho được, nên chưa chứng minh được depth có giá trị riêng.
    3. Khử mơ hồ: depth có giúp các quan hệ nằm sát ranh giới quyết định không.
    4. Motivation: vì sao depth (không phải image, text), vì sao so KG với scene graph.
    5. "Mô hình ID fail vì inductive" chưa thuyết phục: cần cơ chế (lý thuyết hoặc thí nghiệm) và ví dụ trực quan (luôn
       fail hay cái được cái không).
    6. Seed thêm không bắt buộc; giữ 3 seed ở các ô chính.
    7. Bài phân tích phải đi từ một quan sát và đào sâu đến cùng; phân tích lệch trọng tâm, thiếu, hoặc một claim sai là
       đủ bị loại, dù kết quả tốt đến đâu. Mô hình không hơn đối thủ, nên giá trị của bài nằm ở độ sâu và độ chắc của phân
       tích.
  - **Góp ý người hướng dẫn (05/12/2026, sau khi đọc báo cáo tiến độ):**
    1. Kết quả trên scene graph tốt, nhưng phải tách phần đóng góp: bao nhiêu % kết quả đến từ RGB, bao nhiêu % từ depth.
    2. Lỗ hổng: depth có vẻ giúp khi hai vật cùng độ sâu (E10), không phải nhờ quan hệ 3D giữa hai vật. Thứ tự theo độ sâu
       (`depth_stats`) giúp còn vector depth thì không; còn thông tin 3D khác như intrinsics, extrinsics thì sao?
    3. Trên FB15k-237-IMG text giúp còn RGB và depth không (E7), mà depth lấy từ RGB: dễ bị hỏi depth có quan trọng không
       hay chỉ làm phức tạp thêm.
    Trả lời bằng E12 (ý 1, 3) và E13 (ý 2), duyệt 05/12/2026.
  - **Góp ý của thầy thứ hai (19/12/2026, sau khi đọc báo cáo tiến độ 04/12/2026):**
    1. Kết quả nhiều số nhưng nhóm mới **biết** depth giúp hay không, chưa **hiểu vì sao**; phải hiểu vì sao depth không
       giúp MMKG thì mới tìm được cách giải quyết.
    2. Đặt giả thuyết rồi kiểm từng giả thuyết.
    3. Ví dụ: depth sinh ra từ RGB nên DINO(RGB) và DINO(depth) thường mang cùng thông tin; DINO chỉ được train trên ảnh
       RGB, dùng cho ảnh depth là sai miền.
    4. Kiểm lại cách chuẩn hoá: depth vốn là tương đối, nhưng khi đi vào h thì thành tuyệt đối.
    5. Thử cách biểu diễn khác TransE: TransE khó mô hình quan hệ phi tuyến giữa depth và quan hệ trong scene graph.
    Trả lời bằng E14 (ý 1–3), giải thích từ code (ý 4) và E15 (ý 5); thiết kế
    `docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md`, duyệt 19/12/2026.
  - **Chuỗi phân tích chính (sửa 29/11/2026):** mỗi mắt xích chặn câu phản biện tự nhiên nhất của mắt xích trước.
    1. **Quan sát:** depth chỉ giúp khi các thực thể có chung một không gian nhìn (MMSG), không giúp MMKG (C2, Δdepth trên
       6 bộ, E3).
    2. **Thành phần nào:** độ sâu tương đối giữa hai vật trong cùng ảnh, không phải đặc trưng của ảnh depth (C3, 2 × 2, E3;
       E2b: cần thang chung của ảnh).
    3. **Có phải chỉ là hình học 2D:** box 2D gán tay một mình hơn `depth_stats` (+0,018 / +0,016) và `depth_stats` được
       tính trên chính các box đó, nên đây là mắt xích yếu nhất. Trả lời bằng C4 và E6 (quan hệ trước / sau, nơi box 2D
       không quyết định được). **E6 (29/11/2026) cho "không" ở quan hệ trước / sau. E10 (01/12/2026) "chưa nhất quán"**
       (VRD và VG "có", VRD-Trans "chưa rõ"), nên theo luật đặt trước không viết cơ chế "hai vật ở cùng chỗ" như kết luận.
       **Cách viết mắt xích 3 (duyệt 01/12/2026):** depth không giúp thứ tự trước / sau; có dấu hiệu depth giúp nhiều hơn
       khi hai vật gần cùng độ sâu (rõ trên 2 / 3 bộ, còn yếu tố độ khó), chưa đủ để khẳng định cơ chế. Câu chuyện nghiêng về
       bài kết quả phần lớn âm hoặc bài benchmark (xem "Phương án nếu depth hầu như không có ích").
       **E11 (02/12/2026, DAV2):** phép thử T3 với DAV2 "có" trên Spatial-VRD (+0,0060, cả 3 seed dương) nhưng "chưa rõ" trên
       Spatial-VRD-Trans (+0,0074, seed 42 âm). Luật đặt trước cần "có" trên cả hai bộ để viết kết quả dương, nên không viết
       "DAV2 giúp thứ tự trước / sau". **Cách viết (duyệt 02/12/2026):** chưa đủ bằng chứng rằng DAV2 giúp thứ tự trước /
       sau; trên Spatial-VRD có, trên Spatial-VRD-Trans chưa rõ. (Script in nhánh "không giúp với cả hai mô hình depth"; câu
       đó nói quá vì Spatial-VRD "có", nên đổi cách diễn đạt, không đổi phán quyết.)
    4. **Giúp ở đâu, giúp thế nào:** khử mơ hồ (E9), theo nhóm và từng quan hệ (E6), ví dụ cụ thể. **E9 (01/12/2026):
       depth không khử được mơ hồ, còn làm quyết định quan hệ mơ hồ kém đi** (VRD-Trans "có, âm"; VRD "chưa rõ"); ở
       quyết định đã chắc hai mô hình bằng nhau. Cùng E6 (không giúp trước / sau) và E10 ("cùng chỗ" chưa nhất quán):
       lợi ích của depth trên scene graph là nhỏ và chủ yếu giúp nhận ra vật thuộc ảnh nào, không phải hiểu quan hệ không
       gian. Đây là kết luận chính; E11 (DAV2, 02/12/2026) không đổi nó: đổi mô hình depth thì phần lợi vẫn như cũ.
    5. **Đặt cạnh image và text:** ablation modality (E7), để thấy độ lớn của depth so với hai modality kia. **E7 Spatial-VRD
       (02/12/2026):** depth đóng góp ít hơn text và ít hơn RGB (xem dòng E7). **FB15k-237-IMG (03/12/2026):** depth
       đóng góp ít hơn text, ngang RGB (cả hai gần 0), và không thêm gì kể cả khi không có RGB.
    6. **Giới hạn:** depth đơn mắt, box gán tay là oracle, 1 seed trên MKG-Y / VG.
    - Phần hỗ trợ / phụ lục: inductive / transductive (hiệu ứng depth như nhau ở cả hai: +0,008 VRD, +0,012 VRD-Trans),
      cách gộp (C6), xử lý thiếu ảnh, thước đo trong ảnh (C5), lý do mô hình ID fail (C1, đặt ở phần thiết lập để giải thích
      vì sao dùng mô hình dựa trên đặc trưng).
    - **Motivation:** mô hình MMKG dùng ảnh như ngoại hình 2D, trong khi ảnh chứa cấu trúc 3D mà depth đơn mắt nay ước
      lượng rẻ; vai trò của image và text đã được nhiều bài đo, depth thì chưa; KG và scene graph khác nhau đúng ở biến cần
      kiểm soát (thực thể có chung không gian nhìn hay không), và hiệu độ sâu chỉ có nghĩa khi có chung không gian nhìn.
    - **Cách trả lời ý "3D detector cũng cho được độ sâu":** bài khẳng định về thông tin vị trí 3D (thứ tự gần / xa), không
      về đặc trưng ảnh depth. Nguồn depth khác cho kết quả tương tự thì củng cố khẳng định đó. **E11 (02/12/2026, 3 seed,
      test):** DAV2 thay ZipDepth cho phần lợi như nhau trên cả hai bộ VRD (`dav2_stats` − `depth_stats_only` "bằng":
      +0,0014 / −0,0011), nên phần lợi của depth không phụ thuộc mô hình depth.
  - **Khẳng định và bằng chứng:**

    | # | Khẳng định | Bằng chứng | Trạng thái (28/11) |
    |---|---|---|---|
    | C1 | Mô hình MMKG có embedding theo ID thất bại trên MMSG inductive vì là mô hình transductive, không phải vì thiếu depth; mô hình dựa trên đặc trưng chạy được ở cả 4 ô | Baseline và mô hình đề xuất trên cả 4 ô; cặp VRD / VRD-Trans; cơ chế và ví dụ trực quan (E8) | Một phần (NativE: VRD MRR 0,0051, MR 20.449, H@1 = 0). Cơ chế (đối chiếu code NativE 29/11): thực thể = trộn attention của embedding ID (500 chiều, khởi tạo ngẫu nhiên), ảnh và text; mẫu âm lấy trên toàn bộ thực thể; thực thể không có triplet train thì ID không bao giờ được kéo về đúng chỗ, và lúc train mô hình đi đường tắt qua ID. **E8 (01/12/2026):** ví dụ trực quan trên MKG-Y "có" (MoMoK ngang GeometryMMKG khi mọi thực thể đã thấy, rơi xuống mức ngẫu nhiên khi có thực thể mới; D = +0,199); NativE đặt 98 % attention vào ID, thay ID của thực thể mới tăng MRR gấp 7 (chẩn đoán). Giả thuyết "xếp ngẫu nhiên trong nhóm mới" bị bác bỏ (đáp án vẫn đứng trên khoảng 79 % ứng viên mới; tín hiệu còn nhưng quá yếu). Lưu ý: CMR không dùng ID mà trên VRD cũng chỉ 0,153, nên không viết "inductive là đủ để giải thích"; viết "mô hình ID chắc chắn fail, mô hình dựa trên đặc trưng có thể chạy được" |
    | C2 | Depth không giúp MMKG | Δdepth trên 3 bộ MMKG trong mức nhiễu, trên ít nhất 2 họ mô hình | **E3 (test): đúng với GeometryMMKG theo luật đặt trước**: `fixed` − `no_depth` "bằng" trên cả 3 bộ (+0,0011 / +0,0003 / −0,0028; MKG-Y 1 seed); **Các họ khác (E5 và P3.1, 21/12/2026):** NativE, SNAG, MoMoK (+D mean) và Feature-TransE (+D) không "có" (dương) và không "chưa rõ" ở bộ MMKG nào, nên C2 có 5 họ mô hình; "có (âm)" ở SNAG MKG-Y (−0,0081), Feature-TransE MKG-Y (−0,0063) và FB15K-237-ind (−0,0082). NativE, SNAG, MoMoK chỉ đo trên FB15k-237-IMG và MKG-Y. **Khi bỏ text (E12, luật 6.2, 21/12/2026):** FB15k-237-IMG `fixed_no_text` − `rgb_only` +0,0027 "bằng", củng cố C2. **Với DAV2 (E11 `fixed_dav2`, 3 seed, 04/12/2026): `fixed_dav2` − `no_depth` +0,0011 "bằng", tức C2 đứng được với hai mô hình depth trên FB15k-237-IMG.** **Với số hạng cặp phi tuyến (E16, 25/12/2026):** "chưa nhất quán" theo luật đặt trước: so với cùng số hạng cặp trên 17 số ngẫu nhiên, số độ sâu cả ảnh "bằng" trên FB15k-237-IMG (+0,0007) nhưng "có" trên MKG-Y (+0,0059, 1 seed), vector depth PCA-17 "có (âm)" (−0,0048) / "chưa rõ" (+0,0046); không ô E16 nào vượt `no_depth`, và cái "có" trên MKG-Y là do số ngẫu nhiên làm mô hình kém đi (−0,0083 so với `no_depth`), nên C2 giữ, ghi kèm kết quả này. Hai điều bài phải ghi: (1) đối chứng che ảnh **không sạch** trên FB15k-237-IMG và FB15K-237-ind (Δ_mask +0,0215 / +0,0109; sạch trên MKG-Y), tức hai biến thể đã khác nhau ở phần không thuộc ảnh, nên Δdepth ≈ 0 trên test đầy đủ phải đọc so với Δ_mask; (2) nhóm "một" âm nhưng "chưa rõ" (−0,005 / −0,009, các seed không cùng dấu). Chỉ đo qua vector depth, vốn vô dụng cả trên MMSG; E2b (3 seed) cuối cùng **chưa nhất quán** giữa hai bộ VRD (VRD "cần thang chung", VRD-Trans "một phần"; nhánh "không cần thang chung" bị loại ở cả hai), nên luận điểm "depth chỉ giúp khi có thang chung trong cảnh" vẫn là lập luận, không phải thí nghiệm trên MMKG |
    | C3 | Trên MMSG, phần lợi của depth đến từ số độ sâu theo vùng (hiệu độ sâu đầu − đuôi), không đến từ đặc trưng ảnh depth | Bảng 2 × 2 `depth_map_only` / `depth_stats_only` (P2.10), thước đo phụ (E1) | **E3 (3 seed, test): đúng theo luật đặt trước** trên cả hai bộ VRD: phần lợi của `depth_stats` "có" ở cả hai cặp (+0,0082 / +0,0052 trên VRD, +0,0124 / +0,0143 trên VRD-Trans), vector depth "bằng" ở cả hai cặp (|Δ̄| ≤ 0,0022). Spatial-VG (1 seed) cùng hướng: `depth_stats_only` − `no_depth` +0,0084 "có", vector depth thêm +0,0009 "bằng". Số phụ: vector depth vẫn tăng MRR trong ảnh trên VRD (+0,008) nhưng chỉ 0 đến +0,003 trên VRD-Trans, và làm giảm đoán quan hệ (−0,02 đến −0,05), nên viết "không giúp ở MRR chính". Hình học box 2D (gán tay) mạnh hơn: `box` − `depth_stats_only` +0,018 / +0,016, nên viết "`depth_stats` là đường depth duy nhất có ích, nhưng nhỏ hơn hình học 2D". E2b: phần lợi của `depth_stats` cần thang chung của ảnh (`depth_stats_only` − `boxnorm` +0,0068 "có" trên cả hai bộ), tức cái có ích là độ sâu tương đối giữa các vật cùng cảnh. **E6 theo nhóm (29/11/2026):** `depth_stats_only` − `no_depth` "có" ở GEOMETRIC và POSSESSIVE trên cả ba bộ, lớn nhất ở POSSESSIVE (+0,014 / +0,021 / +0,010); trên DEPTH-ORDER chỉ VG "có" (+0,005, 1 seed), VRD "bằng", VRD-Trans "chưa rõ". **E10 (01/12/2026):** giả thuyết "depth là tín hiệu hai vật ở cùng chỗ" "chưa nhất quán" (VRD, VG "có"; VRD-Trans "chưa rõ"), nên không viết như cơ chế. **E11 (02/12/2026, DAV2, 3 seed, test):** `dav2_stats` − `no_depth` "có" trên cả hai bộ VRD (+0,0096 / +0,0113), `dav2_stats` − `depth_stats_only` "bằng" (+0,0014 / −0,0011): câu "số độ sâu theo vùng giúp scene graph" đứng được với hai mô hình depth, và phần lợi không phụ thuộc mô hình depth **Feature-TransE (03/12/2026, 3 seed, test):** +Dstat − Control "có" trên Spatial-VRD (+0,0110) nhưng "bằng" trên VRD-Trans (+0,0026), vector depth "bằng" / "chưa rõ" (−0,0020 / +0,0074): theo luật đặt trước C3 không bị bác bỏ nhưng không mở rộng sang Feature-TransE (P3.1). **NativE (E5, 21/12/2026, 3 seed, test):** +Dstat − Control −0,0040 "có (âm)" trên VRD-Trans, nên theo luật đặt trước (mục 3.2 điểm 4) **C3 chỉ khẳng định cho GeometryMMKG** |
    | C4 | Depth có thêm gì ngoài hình học box 2D không | Đối chứng bằng box (E2) | **E3 (3 seed, test): có, nhỏ**: `box_grid9` − `box` +0,0060 (VRD) / +0,0113 (VRD-Trans), "có" trên cả hai bộ. Trên VRD-Trans gần như toàn bộ qua `image_first` (+0,019; trong ảnh 0,000), như E2; trên VRD chia đôi (`image_first` +0,004, trong ảnh +0,006). Đoán quan hệ giảm (−0,011 / −0,025). Tức phần depth thêm vào box chủ yếu giúp nhận ra vật thuộc ảnh nào, chỉ một phần nhỏ là hiểu quan hệ trong ảnh. **E6 (29/11/2026): phần depth thêm vào box không nằm ở quan hệ trước / sau** (T3: VRD "bằng" −0,0026, VRD-Trans "chưa rõ" +0,0062 → "chưa nhất quán giữa hai bộ"; T4: phần thêm dồn vào chỗ khác, VRD "có, âm" −0,0098). Phần thêm lớn nhất ở POSSESSIVE (+0,0155 / +0,0164, "có" trên cả hai bộ). Mắt xích 3 của chuỗi phân tích phải viết lại (xem dòng E6). **E10 (01/12/2026):** phần depth thêm vào box có lớn hơn ở cặp gần cùng độ sâu không: VRD "có", VRD-Trans "chưa rõ". **E11 (02/12/2026, DAV2):** C4 đứng được với DAV2: `dav2_box_grid9` − `box` "có" trên cả hai bộ (+0,0106 / +0,0105); DAV2 so với ZipDepth khi đã có box (chỉ báo): +0,0046 "có" / −0,0008 "bằng". Trước / sau với DAV2 (T3): VRD "có" +0,0060, VRD-Trans "chưa rõ" +0,0074 → chưa đủ bằng chứng rằng DAV2 giúp thứ tự trước / sau (cách viết duyệt 02/12/2026, xem mắt xích 3). **E15 (23/12/2026):** khi cả hai có phần chấm cặp phi tuyến, box hơn depth trên mọi thước đo (`depth_stats_mlp` − `box_mlp` −0,043 / −0,038 không chính vật, "có (âm)"), kể cả đoán quan hệ |
    | C5 | MMSG khác MMKG về cấu trúc, và xếp hạng trên toàn bộ thực thể lẫn việc tìm đúng ảnh | Bảng cấu trúc đồ thị; thước đo trong cùng ảnh và đoán quan hệ (E1) | Có bảng cấu trúc và E1 (1 seed, valid): chỉ 26 % (VRD) / 39 % (VRD-Trans) truy vấn có đáp án đứng trên mọi thực thể ảnh khác; MRR trong ảnh 0,45–0,50 so với MRR chính 0,26–0,36 |
    | C6 | Cách gộp RGB với depth không quan trọng; gate không hơn trọng số cố định | Ablation concat / mean / fixed / gate | Có (1 seed) |

  - **Cấu trúc đồ thị (25/11/2026, tính trên cả ba split):**

    | | FB15k-237-IMG | Spatial-VRD |
    |---|---|---|
    | Bộ ba / thực thể có bộ ba | 310.116 / 14.541 | 107.016 / 83.485 (thêm khoảng 10.300 box không có bộ ba, chỉ là ứng viên) |
    | Bậc trung bình | 42,7 | 2,6 |
    | Thành phần liên thông | 6 (lớn nhất 14.529) | 11.375 (lớn nhất 29, trung vị 5) |

    MMSG chỉ cùng định dạng và giao thức với MMKG, không cùng cấu trúc: mỗi thành phần nằm gọn trong một ảnh, không có cạnh
    nào nối hai ảnh. Không viết "MMSG có cấu trúc tương đồng MMKG".
  - **Đóng góp:** (1) giao thức có kiểm soát 2 × 2 (loại đồ thị × inductive / transductive), cùng đặc trưng, cùng đánh giá;
    (2) ba bộ MMSG (Spatial-VRD, Spatial-VRD-Trans, Spatial-VG) làm bộ chẩn đoán, đã phát hành, kèm mô tả cấu trúc và thước
    đo bổ sung; (3) kết quả phân tích C1–C6, kể cả kết quả âm. Không viết "đầu tiên" khi chưa tìm tài liệu có hệ thống; dùng
    "theo hiểu biết của chúng tôi".
  - **Dàn bài (sửa 29/11/2026, theo chuỗi phân tích chính):**
    1. Giới thiệu: câu hỏi depth có giúp không, motivation (ở trên).
    2. Tổng quan: MMKG completion transductive và inductive (CMR, BLP); scene graph completion (RLSV, Wan et al., IJCAI
       2018: thực thể là loại vật, ứng viên trong cùng ảnh, có toạ độ box tương đối); SGG có depth (Sharifzadeh, ADVRD);
       KG có thực thể thị giác (ImageGraph, Oñoro-Rubio et al.).
    3. Benchmark và giao thức: KG và scene graph, cách dựng MMSG, bảng cấu trúc, thước đo. Vì sao dùng mô hình dựa trên
       đặc trưng (C1, ngắn, kèm cơ chế E8).
    4. Mô hình: mô hình dựa trên đặc trưng và các biến thể, baseline, cách thêm depth ở tầng dữ liệu.
    5. Kết quả theo chuỗi phân tích: depth trên KG và scene graph (C2) → thành phần nào (C3) → so với hình học 2D (C4, E6
       trước / sau) → khử mơ hồ (E9) → đặt cạnh image và text (E7).
    6. Phân tích theo nhóm quan hệ (GEOMETRIC / POSSESSIVE / SEMANTIC / MISC, BOX2D, DEPTH-ORDER) và theo từng quan hệ.
    7. Giới hạn: depth đơn mắt; box gán tay là oracle; không làm 2 × 2 trên VG; luật hội tụ chỉ chạy lại một lần.
    - Phụ lục / ablation: inductive / transductive (VRD / VRD-Trans), cách gộp (C6), xử lý thiếu ảnh, thước đo trong ảnh
      (C5), đối chứng che ảnh trên MMKG.
  - **Thí nghiệm cần thêm:**
    - **E1. Thước đo phụ trên MMSG:** xếp hạng chỉ trong cùng ảnh (id ảnh lấy từ tên thực thể, ví dụ `5073960523_0`) và
      đoán quan hệ (h, ?, t) trên 52 quan hệ. Thiết kế (duyệt 25/11/2026):
      `docs/superpowers/specs/2026-11-25-e1-mmsg-aux-metrics-design.md`. Không có checkpoint để dùng lại (lần `--tune`
      không lưu), nên **chạy lại 8 cấu hình 2 × 2 đã chọn bằng `--tune`, chỉ valid** (cách A: việc chọn mô hình chính
      không nhìn test). Code: `evaluate_link_prediction(entity_image=...)`, `train.py` tự bật trên hai bộ VRD; ô
      notebook "E1" (`geometry-e1/<dataset>/...`); bảng `scripts/e1_summary.py` (kèm độ lệch MRR so với P2.10).
      - **Kết quả (xong 26/11/2026; valid, seed 42, epoch tốt nhất theo MRR chính).** Cả 8 lần chạy lặp lại đúng MRR valid
        và epoch tốt nhất của P2.10 (lệch 0,0000); `n_negative_gap` = 0 ở mọi lần.

        | | `no_depth` | `depth_map_only` | `depth_stats_only` | `fixed` |
        |---|---|---|---|---|
        | **Spatial-VRD** MRR chính | 0,2560 | 0,2566 | 0,2670 | 0,2650 |
        | MRR trong ảnh / H@1 | 0,4484 / 0,242 | 0,4581 / 0,255 | 0,4555 / 0,251 | 0,4670 / 0,265 |
        | `image_first` | 0,261 | 0,258 | 0,270 | 0,263 |
        | Đoán quan hệ MRR / H@1 | 0,5082 / 0,368 | 0,4735 / 0,340 | 0,5140 / 0,381 | 0,4816 / 0,355 |
        | **VRD-Trans** MRR chính | 0,3503 | 0,3464 | 0,3636 | 0,3611 |
        | MRR trong ảnh / H@1 | 0,4924 / 0,287 | 0,4922 / 0,286 | 0,5003 / 0,295 | 0,5009 / 0,296 |
        | `image_first` | 0,386 | 0,380 | 0,406 | 0,398 |
        | Đoán quan hệ MRR / H@1 | 0,4648 / 0,299 | 0,4609 / 0,308 | 0,4606 / 0,295 | 0,4448 / 0,290 |

        Trung bình 19,0 (VRD) / 17,8 (VRD-Trans) ứng viên mỗi truy vấn trong ảnh; MRR ngẫu nhiên 0,204 / 0,214.
      - **Đọc kết quả:**
        - Xếp hạng toàn cục chủ yếu đo việc tìm đúng ảnh: chỉ 26 % / 39 % truy vấn không có thực thể ảnh khác nào vượt
          đáp án; MRR trong ảnh gấp 1,7 (VRD) / 1,4 (VRD-Trans) lần MRR chính (C5).
        - `depth_stats` giúp ở cả hai cách đo: trong ảnh +0,007 / +0,009 (VRD), +0,008 / +0,009 (VRD-Trans), nhỏ hơn ở
          MRR chính (+0,008 đến +0,015). Phần chênh đến từ việc tìm đúng ảnh: `image_first` tăng +0,005 đến +0,020.
        - Vector depth: trong ảnh +0,010 / +0,012 trên VRD nhưng làm `image_first` giảm nhẹ (−0,003 / −0,007), nên ở MRR
          chính hai phần triệt tiêu; trên VRD-Trans ≈ 0 trong ảnh. Chưa nhất quán giữa hai bộ, 1 seed: chờ E3.
        - Đoán quan hệ: vector depth làm giảm (−0,035 / −0,032 trên VRD, −0,004 / −0,016 trên VRD-Trans); `depth_stats`
          +0,006 / +0,008 trên VRD, −0,004 / −0,016 trên VRD-Trans. Mô hình được huấn luyện và chọn theo xếp hạng thực
          thể, không theo đoán quan hệ, nên đây chỉ là số phụ.
        - Thực thể đã biết vượt đáp án ở 56–63 % truy vấn (mọi biến thể): f(h) + r nằm quá gần f(h), điểm yếu của hàm
          điểm kiểu TransE khi mỗi box là một thực thể. Bỏ nó khỏi ứng viên, MRR trong ảnh tăng khoảng 0,09. Đưa vào phần
          thảo luận; giao thức không đổi.
        - Chọn mô hình chính: E1 chưa tách được `fixed` và `depth_stats_only` (`fixed` hơn trong ảnh trên VRD;
          `depth_stats_only` hơn ở MRR chính và đoán quan hệ, và đơn giản hơn). Chờ E2.
    - **E2. Đối chứng bằng box:** `box_stats_only` và box + `depth_stats`, cùng cơ chế với `depth_stats_only` (cộng
      W_b b, khởi tạo 0, cùng chuẩn hoá); b = hình học box chuẩn hoá theo ảnh, lấy từ `sg_*_annotations.json`. Tune đủ trên
      Spatial-VRD và VRD-Trans. Thiết kế chi tiết duyệt riêng trước khi code.
      - **Thiết kế (duyệt 26/11/2026):** `docs/superpowers/specs/2026-11-26-e2-box-control-design.md`. Tầng dữ liệu: biến
        thể `depth_stats_only` có sẵn nhận `--depth-stats <bảng>:box` hoặc `:box_grid9`, mô hình không đổi (cùng lớp
        tuyến tính khởi tạo 0, chuẩn hoá, mặt nạ, depth dropout 0,3). `box` = 9 số mỗi thực thể (x1, y1, x2, y2, w, h, tâm
        x, tâm y, log diện tích, chia kích thước ảnh, cắt box như `extract_features.py`); `box_grid9` = box ghép grid9 của
        dữ liệu (18 số). Bảng dựng bằng `scripts/box_geometry.py` từ annotation Spatial-VRD (VRD-Trans cùng tên thực thể);
        ảnh `9210906893` ghi sai kích thước trong annotation (500 × 374, file thật 683 × 1024), sửa theo file ảnh. Bản dựng
        ở máy: 93.807 / 93.809 thực thể có box (2 box nằm ngoài ảnh), tổng cột ghi trong `EXPECTED` của script; bản dựng
        trên Molab phải khớp. Ô notebook "E2" tune đủ như P2.10 vào `geometry-e2/<dataset>/<nhánh>/depth_stats_only/`;
        bảng `scripts/e2_summary.py` (so với `no_depth` và `depth_stats_only` của E1). Cách đọc kết quả đặt trước ở mục 6
        của thiết kế.
      - **Kết quả (xong 26/11/2026; valid, seed 42, code `d8e426f`).** 30 lần chạy (VRD: `box` 8, `box_grid9` 7;
        VRD-Trans: 7, 8), tất cả `--tune`, không đọc test; bảng box trên Molab có 93.807 thực thể có box như bản dựng ở
        máy. Cả 4 nhánh hội tụ, không còn điểm biên; `box_grid9` trên VRD-Trans nhân đôi ngân sách (epoch tốt nhất 170 /
        200).

        | | `no_depth` | `depth_stats_only` (grid9) | `box` | `box_grid9` |
        |---|---|---|---|---|
        | **Spatial-VRD** cấu hình | 3e-4 / 0 | 1e-4 / 0 | 1e-4 / 0 | 3e-4 / 0 |
        | MRR chính | 0,2560 | 0,2670 | 0,2853 | 0,2905 |
        | MRR trong ảnh / H@1 | 0,4484 / 0,242 | 0,4555 / 0,251 | 0,4761 / 0,269 | 0,4788 / 0,273 |
        | `image_first` | 0,261 | 0,270 | 0,290 | 0,296 |
        | Đoán quan hệ MRR / H@1 | 0,5082 / 0,368 | 0,5140 / 0,381 | 0,5093 / 0,383 | 0,4926 / 0,362 |
        | **VRD-Trans** cấu hình | 1e-3 / 0 | 3e-4 / 0, 200 ep | 3e-4 / 0 | 3e-4 / 0, 200 ep |
        | MRR chính | 0,3503 | 0,3636 | 0,3789 | 0,3894 |
        | MRR trong ảnh / H@1 | 0,4924 / 0,287 | 0,5003 / 0,295 | 0,5275 / 0,329 | 0,5241 / 0,324 |
        | `image_first` | 0,386 | 0,406 | 0,408 | 0,430 |
        | Đoán quan hệ MRR / H@1 | 0,4648 / 0,299 | 0,4606 / 0,295 | 0,4709 / 0,330 | 0,4456 / 0,301 |

      - **Đọc kết quả (theo mục 6 của thiết kế):**
        - `box` − `depth_stats_only`: +0,018 (VRD) / +0,015 (VRD-Trans) ở MRR chính, +0,021 / +0,027 trong ảnh. Hình học
          2D mạnh hơn grid9 ở mọi thước đo trừ đoán quan hệ trên VRD (−0,005).
        - `box_grid9` − `box`: +0,005 / +0,010, vượt ngưỡng 0,003 trên cả hai bộ → luật thứ hai: depth thêm thông tin ngoài
          box, **C4 = có, nhỏ**. Trên VRD mức tăng sát ngưỡng, kết luận cuối chờ E3.
        - Phần thêm đó nằm ở `image_first` (+0,006 / +0,022), không ở xếp hạng trong ảnh (+0,003 / −0,003), và đoán quan hệ
          giảm (−0,017 / −0,025): grid9 giúp tìm đúng ảnh hơn là hiểu quan hệ trong ảnh (C5).
        - Giới hạn (mục 7 của thiết kế): box là box gán tay, và nhiều quan hệ VRD (left of, above, …) được gán từ chính vị
          trí box, nên mức tăng của box có thể một phần là học lại luật gán nhãn. E6 tách nhóm GEOMETRIC để đo phần này.
          **E6 (29/11/2026):** giới hạn này yếu đi: box giúp mạnh cả ngoài BOX2D (+0,018 trên cả hai bộ), và mức tăng
          không dồn vào BOX2D (xem dòng E6).
      - **Quyết định (26/11/2026, người dùng duyệt):**
        - **Không đưa box vào mô hình chính** (giữ nguyên tắc 19/11/2026). `box` và `box_grid9` là dòng tham chiếu "box gán
          tay (oracle)" trong bảng MMSG, chạy cùng E3. Lý do: nhãn quan hệ sinh từ box; box gán tay chính xác còn depth là
          ước lượng; box chỉ có ở 3/6 bộ và baseline không nhận box; đổi mô hình chính sau khi xem valid làm yếu lập luận
          "đóng băng trước khi tune".
        - **Mô hình chính trên MMSG: `depth_stats_only`** (MRR chính cao hơn `fixed` trên cả hai bộ ở P2.10 / E1, đoán quan
          hệ tốt hơn, đơn giản hơn; E2 cho thấy phần depth có ích nằm ở grid9). Trên MMKG không có `depth_stats` (P2.9),
          nên biến thể có depth ở đó vẫn là `fixed` (vector depth).
    - **E2b. Lợi ích của `depth_stats` có cần thang độ sâu chung không** (cho C2 / C3). Trên MMKG chỉ thử được vector
      depth, mà vector depth vô dụng ngay trên MMSG, nên C2 rỗng có thể chỉ do cách biểu diễn. E2b giữ grid9, chỉ đổi khung
      chuẩn hoá depth từ ảnh sang **từng box** (mỗi vật một thang riêng, như thực thể MMKG), chạy `depth_stats_only` như E2
      trên hai bộ VRD, chỉ valid.
      - **Thiết kế (duyệt 26/11/2026):** `docs/superpowers/specs/2026-11-26-e2b-shared-scale-design.md`; cách đọc kết quả
        đặt trước ở mục 6 (ngưỡng 0,003; `boxnorm` − `no_depth` ≤ 0,003 → cần thang chung; `depth_stats_only` − `boxnorm`
        ≤ 0,003 → không cần, C2 phải viết lại).
      - **Bảng (dựng ở máy 26/11/2026, `scripts/depth_stats_boxnorm.py`):** cùng lượt ZipDepth tính lại grid9 theo ảnh,
        khớp `ent_depth_stats.pt` của dữ liệu tuyệt đối (sai lệch 0) ở cả hai bộ. 93.807 box, 9 box có depth hằng (9 số 0),
        2 box ngoài ảnh. sha256 `depth_stats_boxnorm.pt`: VRD `894bc531…5c990`, VRD-Trans `94caf01b…564bc` (đủ trong
        hằng `E2B_SHA256` của notebook). Kiểm tra nhanh trên bộ ba train: tỉ lệ vật đầu gần hơn vật đuôi (trung bình 9
        số) với "in front of" 0,710 theo ảnh → 0,512 theo box, "behind" 0,292 → 0,439, "under" 0,827 → 0,543: thông tin
        gần / xa giữa hai vật gần như mất, đúng như thiết kế.
      - Ô notebook "E2b" tải bảng từ `geometry-e2b/<dataset>/`, kiểm sha256, tune vào
        `geometry-e2b/<dataset>/boxnorm/depth_stats_only/`; bảng `scripts/e2_summary.py --e2b` (thêm dòng `boxnorm`, hai
        dòng hiệu và phần lợi giữ lại).
      - **Kết quả (xong 27/11/2026; valid, seed 42, code `0c04e45`).** 16 lần chạy (VRD 7, VRD-Trans 9), tất cả
        `--tune`, không đọc test, không lần nào bị ngắt; mọi lần dùng đúng bảng `depth_stats_boxnorm.pt` (9 số, 93.807
        thực thể có số liệu). VRD hội tụ (epoch tốt nhất 20 / 100). VRD-Trans nhân đôi ngân sách và vẫn tốt nhất ở epoch
        cuối (200 / 200), giống `depth_stats_only` trên bộ này; luật chỉ chạy lại một lần, nên ghi vào giới hạn (`boxnorm`
        có thể bị đánh giá thấp một chút).

        | | `no_depth` | `depth_stats_only` (theo ảnh) | `boxnorm` (theo box) |
        |---|---|---|---|
        | **Spatial-VRD** cấu hình | 3e-4 / 0 | 1e-4 / 0 | 3e-4 / 0 |
        | MRR chính | 0,2560 | 0,2670 | 0,2579 |
        | MRR trong ảnh / H@1 | 0,4484 / 0,242 | 0,4555 / 0,251 | 0,4512 / 0,245 |
        | `image_first` | 0,261 | 0,270 | 0,262 |
        | Đoán quan hệ MRR / H@1 | 0,5082 / 0,368 | 0,5140 / 0,381 | 0,5159 / 0,384 |
        | **VRD-Trans** cấu hình | 1e-3 / 0 | 3e-4 / 0, 200 ep | 3e-4 / 0, 200 ep |
        | MRR chính | 0,3503 | 0,3636 | 0,3550 |
        | MRR trong ảnh / H@1 | 0,4924 / 0,287 | 0,5003 / 0,295 | 0,4920 / 0,284 |
        | `image_first` | 0,386 | 0,406 | 0,400 |
        | Đoán quan hệ MRR / H@1 | 0,4648 / 0,299 | 0,4606 / 0,295 | 0,4735 / 0,308 |

      - **Đọc kết quả (theo mục 6 của thiết kế):**
        - `boxnorm` − `no_depth`: +0,0019 (VRD, trong ngưỡng 0,003) / +0,0047 (VRD-Trans, trên ngưỡng).
          `depth_stats_only` − `boxnorm`: +0,0090 / +0,0086, trên ngưỡng ở cả hai bộ. Phần lợi giữ lại 0,18 / 0,35.
        - VRD rơi vào nhánh "cần thang chung", VRD-Trans vào nhánh "một phần" → **hai bộ chưa nhất quán, chờ E3**. Nhánh
          "không cần thang chung" bị loại trên cả hai bộ. Viết C2 là "nghiêng về luận điểm thang chung", chưa phải "đã
          chứng minh".
        - Trong ảnh: lợi ích của grid9 gần như mất hết (+0,003 / −0,001 so với `no_depth`, thay vì +0,007 / +0,008), nên
          so gần / xa giữa các vật cùng cảnh cần thang chung (C3). Phần VRD-Trans còn giữ nằm ở `image_first` (+0,014):
          hình dạng depth bên trong box vẫn giúp một chút việc tìm đúng ảnh.
        - Đoán quan hệ: `boxnorm` cao nhất trong ba ô (+0,008 / +0,009 so với `no_depth`). Số phụ, như E1.
        - Giới hạn: chuẩn hoá theo box xoá cùng lúc mức sâu trung bình của box và độ tương phản của nó; E2b không tách hai
          phần này, cả hai đều thuộc thang chung.
    - **E3. Chạy chính thức 3 seed trên test:** `no_depth` và `fixed` trên 3 bộ MMKG; trên MMSG `no_depth` và
      `depth_stats_only` (mô hình chính, quyết định ở E2); bảng 2 × 2 (`depth_map_only`, `fixed`), hai nhánh box
      (`box`, `box_grid9`, cấu hình chọn ở E2) và `boxnorm` (cấu hình chọn ở E2b; luật mục 6 của thiết kế E2b áp lại trên
      trung bình 3 seed) trên 2 bộ VRD.
      - **Thiết kế (duyệt 27/11/2026, từng điểm):** `docs/superpowers/specs/2026-11-27-e3-official-runs-design.md`.
        59 lần chạy (MKG-Y, Spatial-VG 1 seed); Spatial-VG thêm `depth_stats_only` (tune đủ trước, như P2.10) và giữ
        `fixed`. Mỗi ô dùng cấu hình `tune_summary.choose` chọn và đúng ngân sách epoch của lần được chọn; seed 43, 44
        không chạy lại theo luật hội tụ. Cận dưới: VRD-Trans `depth_stats_only`, `fixed`, `boxnorm` (epoch tốt nhất
        200 / 200 sau khi nhân đôi).
      - **Seed 42 phải lặp lại lần tune trước khi đọc test:** `train.py --expect-valid MRR:EPOCH`: cùng epoch tốt
        nhất, MRR valid lệch ≤ 0,0005; lệch thì ghi checkpoint và metric valid, không đánh giá test, ô dừng.
      - Code: `scripts/e3_cells.py` (danh sách ô, cấu hình, `e3_cell.json`), ô notebook "E3" (kết quả ở
        `geometry-e3/<dataset>/<ô>/`), `scripts/e3_summary.py` (bảng, kiểm định, luật đọc), `scripts/e3_mask_eval.py`
        (đối chứng che ảnh, mục 4.10).
      - **Luật đọc (đặt trước, ngưỡng 0,003, chỉ MRR test chính):** "có" khi Δ̄ > 0,003, cả 3 seed cùng dấu và khoảng
        tin cậy bootstrap 95 % loại 0 ở cả 3 seed; "bằng" khi |Δ̄| ≤ 0,003; còn lại "chưa rõ" (1 seed: |Δ| > 0,003 và
        khoảng tin cậy loại 0). C2: `fixed` − `no_depth` "bằng" trên cả 3 bộ MMKG. C3: phần lợi của `depth_stats` "có"
        ở cả hai cặp trên cả hai bộ VRD, vector depth không "có" ở cặp nào. C4: `box_grid9` − `box` "có" cả hai bộ →
        có; "bằng" cả hai → không; còn lại chưa nhất quán. E2b: luật mục 6 của thiết kế E2b trên Δ̄; hai bộ vẫn khác
        nhau thì kết luận cuối "chưa nhất quán". Nhóm theo ảnh (MMKG): không phán quyết nhóm dưới 500 bộ ba.
      - **Kết quả (xong 28/11/2026; test; code `0aba30a` cho hai bộ VRD, `31d7f51` cho MMKG và Spatial-VG).** Đủ 59
        lần chạy. Seed 42 của mọi ô lặp lại đúng lần tune (MRR valid lệch 0,0000, cùng epoch tốt nhất). Bảng từ
        `scripts/e3_summary.py` trên bản sao `geometry-e3/` tải từ HF. Đối chứng che ảnh chạy trên GPU laptop (cùng code
        `31d7f51`, dữ liệu v0 đã so khớp từng file), không trên Molab: đánh giá lại không che trên laptop cho MRR test trùng
        số chính thức đến 6 chữ số (vài hạng lệch 1–2 do điểm gần bằng nhau giữa hai GPU); ghi trong phụ lục.
        - **MMSG, MRR test (trung bình 3 seed; Spatial-VG 1 seed; \* = cận dưới, epoch tốt nhất 200 / 200):**

          | | `no_depth` | `depth_map_only` | `depth_stats_only` | `fixed` | `box` | `box_grid9` | `boxnorm` |
          |---|---|---|---|---|---|---|---|
          | **Spatial-VRD** MRR chính | 0,2646 | 0,2654 | 0,2728 | 0,2706 | 0,2906 | 0,2966 | 0,2660 |
          | MRR trong ảnh | 0,4547 | 0,4625 | 0,4577 | 0,4657 | 0,4796 | 0,4851 | 0,4541 |
          | `image_first` | 0,273 | 0,269 | 0,284 | 0,273 | 0,299 | 0,303 | 0,274 |
          | Đoán quan hệ MRR | 0,5026 | 0,4666 | 0,5055 | 0,4561 | 0,5024 | 0,4912 | 0,5057 |
          | **VRD-Trans** MRR chính | 0,3504 | 0,3492 | 0,3627\* | 0,3635\* | 0,3787 | 0,3900 | 0,3560\* |
          | MRR trong ảnh | 0,4919 | 0,4935 | 0,4990 | 0,5021 | 0,5238 | 0,5239 | 0,4925 |
          | `image_first` | 0,387 | 0,383 | 0,406 | 0,404 | 0,413 | 0,432 | 0,401 |
          | Đoán quan hệ MRR | 0,4759 | 0,4455 | 0,4584 | 0,4361 | 0,4666 | 0,4416 | 0,4726 |
          | **Spatial-VG** MRR chính | 0,3287 | — | 0,3371 | 0,3380 | — | — | — |

        - **MMSG, các cặp (Δ̄ MRR test chính, phán quyết theo mục 6.1 của thiết kế):**

          | Cặp | Spatial-VRD | VRD-Trans | Spatial-VG (1 seed) |
          |---|---|---|---|
          | `depth_stats_only` − `no_depth` (mô hình chính) | +0,0082 có | +0,0124 có | +0,0084 có |
          | `fixed` − `depth_map_only` (C3) | +0,0052 có | +0,0143 có | — |
          | `depth_map_only` − `no_depth` (C3) | +0,0008 bằng | −0,0011 bằng | — |
          | `fixed` − `depth_stats_only` (C3) | −0,0022 bằng | +0,0008 bằng | +0,0009 bằng |
          | `box_grid9` − `box` (C4) | +0,0060 có | +0,0113 có | — |
          | `box` − `depth_stats_only` | +0,0178 có | +0,0160 có | — |
          | `boxnorm` − `no_depth` (E2b) | +0,0014 bằng | +0,0056 có | — |
          | `depth_stats_only` − `boxnorm` (E2b) | +0,0068 có | +0,0068 có | — |

          Spatial-VG thêm `fixed` − `no_depth` +0,0093 "có".

        - **MMKG (`fixed` − `no_depth`; MKG-Y 1 seed):**

          | | FB15k-237-IMG | FB15K-237-ind | MKG-Y |
          |---|---|---|---|
          | MRR `no_depth` / `fixed` | 0,3250 / 0,3261 | 0,2373 / 0,2376 | 0,3980 / 0,3952 |
          | Δdepth, test đầy đủ | +0,0011 bằng | +0,0003 bằng | −0,0028 bằng |
          | Nhóm "cả hai" (số bộ ba) | +0,0015 bằng (19.205) | +0,0009 bằng (49.338) | −0,0029 bằng (2.496) |
          | Nhóm "một" | −0,0050 chưa rõ (1.247) | −0,0087 chưa rõ (3.494) | −0,0010 (165, không phán quyết) |
          | Nhóm "không" | 14 bộ ba, không phán quyết | 38, không phán quyết | 2, không phán quyết |
          | Che toàn bộ ảnh: MRR `no_depth` / `fixed` | 0,2381 / 0,2595 | 0,2178 / 0,2287 | 0,2139 / 0,2146 |
          | Δ_mask | +0,0215 có → không sạch | +0,0109 có → không sạch | +0,0006 bằng → sạch |

        - **Đọc kết quả (theo mục 6.2–6.4 của thiết kế):**
          - **C2 đúng với GeometryMMKG:** "bằng" trên cả 3 bộ MMKG; các họ khác: xem E5.
          - **Δdepth trên MMSG "có" trên cả 3 bộ:** +0,008 đến +0,012, cùng cỡ số valid ở P2.10 / E1. VG (1 seed) chỉ
            là bằng chứng phụ: khoảng tin cậy chỉ tính dao động giữa các bộ ba, không tính dao động giữa seed.
          - **C3 đúng:** `depth_stats` "có" ở cả 4 cặp, vector depth "bằng" ở cả 4 cặp; VG cùng hướng.
          - **C4 = có, nhỏ** (+0,006 / +0,011); "sát ngưỡng" của E2 trên VRD không còn (cả 3 seed có khoảng tin cậy loại
            0).
          - **E2b cuối cùng "chưa nhất quán"**, không chạy thêm: VRD "cần thang chung" (phần lợi giữ lại 0,17), VRD-Trans
            "một phần" (0,45). Nhánh "không cần thang chung" bị loại ở cả hai bộ.
          - **Đối chứng che ảnh không sạch trên FB15k-237-IMG và FB15K-237-ind:** khi mọi thực thể dùng `v_miss`,
            `fixed` vẫn hơn `no_depth` +0,02 / +0,01, tức hai biến thể học phần không thuộc ảnh (text, quan hệ) khác nhau.
            Δdepth ≈ 0 trên test đầy đủ vì thế không có nghĩa "hai mô hình như nhau trừ depth"; bài ghi rõ, và không trừ
            thẳng hai số (che ảnh là đầu vào lệch phân phối lúc train). MKG-Y sạch.
          - Nhóm "một" trên hai bộ FB âm nhưng các seed không cùng dấu → "chưa rõ", báo nguyên trạng.
          - Cận dưới (VRD-Trans `depth_stats_only`, `fixed`, `boxnorm`): cặp chỉ có vế trước là cận dưới (đều "có") chỉ
            lớn thêm; `box` − `depth_stats_only` có thể nhỏ đi nhưng còn +0,016, xa ngưỡng; hai cặp mà cả hai bên là cận dưới
            (`fixed` − `depth_stats_only`, `depth_stats_only` − `boxnorm`) không rõ hướng. Ghi vào giới hạn.
    - **E4. Kiểm định:** gộp vào E3 (`scripts/e3_summary.py`): bootstrap ghép cặp theo truy vấn trong từng seed (10.000
      lần), t-test ghép cặp giữa seed (chỉ báo, 2 bậc tự do).
    - **E5. Baseline** theo P3 / P4, có bản +D. Không cấp box cho baseline (box chỉ là đối chứng, E2). Cấp `depth_stats` ở
      tầng dữ liệu: **đã quyết 28/11/2026** (mục 3.2): +D chỉ còn +D mean; +Dstat cho NativE trên VRD-Trans và Feature-TransE
      `depth_stats_only` trên Spatial-VRD, VRD-Trans, Spatial-VG. **Tiến độ (03/12/2026):** Feature-TransE Spatial-VRD và
      VRD-Trans xong (+Dstat − Control "có" / "bằng", vector depth "bằng" / "chưa rõ": C3 không bị bác bỏ, không mở rộng sang
      Feature-TransE; P3.1), Spatial-VG chưa; MoMoK đã có lần chạy config
      gốc trên FB15k-237-IMG, MKG-Y, VRD-Trans (P3.6); NativE, SNAG, MKGformer chưa tune. **Máy tune cho NativE, SNAG, MoMoK:
      code xong 03/12/2026, chưa chạy trên Molab** (P3.3, P3.6; B và bảng giờ ở P4.0). **Luật đọc +D mean − Control** (cho C2, đặt trước
      mọi lần tune, duyệt 03/12/2026): mục 3.2 điểm 5; `scripts/e5_summary.py`.
      **Kết quả NativE, SNAG, MoMoK (đọc 21/12/2026 bằng `e5_summary.py`, test; đủ 19 / 19 ô):**

      | Baseline | Bộ | Cặp | Δ MRR trung bình | Δ từng seed 42 / 43 / 44 [khoảng tin cậy 95 %] | Phán quyết |
      |---|---|---|---|---|---|
      | NativE | FB15k-237-IMG | +D mean − Control | −0,0001 | +0,0004 [−0,0009; +0,0016] / −0,0004 [−0,0018; +0,0010] / −0,0004 [−0,0018; +0,0010] | **bằng** |
      | NativE | MKG-Y (1 seed) | +D mean − Control | −0,0010 | −0,0010 [−0,0023; +0,0003] | **bằng** |
      | NativE | Spatial-VRD-Trans | +D mean − Control | +0,0003 | +0,0019 [+0,0008; +0,0030] / −0,0031 [−0,0043; −0,0018] / +0,0021 [+0,0009; +0,0033] | **bằng** (chỉ báo) |
      | NativE | Spatial-VRD-Trans | +Dstat − Control | −0,0040 | −0,0030 [−0,0046; −0,0015] / −0,0040 [−0,0054; −0,0026] / −0,0050 [−0,0066; −0,0034] | **có (âm)** |
      | SNAG | FB15k-237-IMG | +D mean − Control | +0,0007 | +0,0010 [−0,0008; +0,0027] / −0,0002 [−0,0020; +0,0016] / +0,0013 [−0,0004; +0,0031] | **bằng** |
      | SNAG | MKG-Y (1 seed) | +D mean − Control | −0,0081 | −0,0081 [−0,0115; −0,0046] | **có (âm)** |
      | SNAG (không tune) | Spatial-VRD-Trans | +D mean − Control | +0,0133 | +0,0276 [+0,0248; +0,0304] / +0,0005 [−0,0016; +0,0026] / +0,0118 [+0,0097; +0,0139] | **chưa rõ** (chỉ báo) |
      | MoMoK | FB15k-237-IMG | +D mean − Control | −0,0025 | −0,0016 [−0,0032; +0,0000] / −0,0038 [−0,0055; −0,0020] / −0,0021 [−0,0038; −0,0005] | **bằng** |
      | MoMoK | MKG-Y (1 seed) | +D mean − Control | +0,0023 | +0,0023 [−0,0003; +0,0049] | **bằng** |
      | MoMoK | Spatial-VRD-Trans | +D mean − Control | −0,0106 | −0,0088 [−0,0105; −0,0072] / −0,0197 [−0,0214; −0,0179] / −0,0033 [−0,0047; −0,0018] | **có (âm)** (chỉ báo) |

      - **C2 có thêm cả ba họ** (mục 3.2 điểm 5): không bộ MMKG nào "có" (dương) hay "chưa rõ". Ghi riêng: +D mean làm SNAG
        kém đi trên MKG-Y.
      - **C3 chỉ cho GeometryMMKG** (mục 3.2 điểm 4): NativE +Dstat "có (âm)".
      - Lưu ý khi đọc: NativE VRD-Trans Control và +D mean có epoch tốt nhất trong 10 % cuối ở 2 / 3 và 3 / 3 seed dù đã nhân
        đôi ngân sách, +Dstat ở 1 / 3 seed, nên số của Control và +D mean là cận dưới. SNAG VRD-Trans dùng config gốc, +D mean
        chưa hội tụ (cả 3 seed từ epoch 7800 / 8000), nên không dựa vào cặp này.
      - Còn lại của E5: Feature-TransE Spatial-VG (tạm dừng); phân tích theo nhóm quan hệ cho baseline (P5.3).
    - **E6. Phân tích theo nhóm quan hệ** (P5), chỉ đọc lại file rank E3, chạy trên laptop. Thiết kế (duyệt 29/11/2026):
      `docs/superpowers/specs/2026-11-28-e6-relation-groups-design.md`.
      - Nhóm: 4 nhóm của `relation_category.tsv`, nhóm con BOX2D (nhãn chỉ so vị trí / kích thước hai box) và DEPTH-ORDER
        (`behind`, `in front of`; test 2.618 VRD / 2.582 VRD-Trans / 6.395 VG).
      - Câu hỏi box (6.2): mức tăng của `box` so với `depth_stats_only` có dồn vào BOX2D (học lại luật gán nhãn) không.
      - **Câu hỏi trước / sau (6.4, thêm 29/11/2026 theo góp ý 2):** T1 / T2 = depth (chưa có box) trên DEPTH-ORDER và có
        dồn vào đó không; **T3 / T4 = khi đã có box, depth còn thêm gì ở trước / sau không** (câu trả lời chính, luật viết
        bài đặt trước).
      - Code: `scripts/e6_summary.py`, `tests/test_e6_summary.py` (29/11/2026; mọi file test qua). Đầu vào: bản sao
        `geometry-e3/Spatial-*/` (file rank và metrics, không checkpoint). Script tự kiểm: số phụ tính lại từ file aux khớp
        metrics E3 (≤ 1e-6), tổng phần đóng góp các nhóm khớp Δ toàn test (≤ 1e-9).
      - Hiện trạng trước khi tính (mục 5.8 của thiết kế): chưa ai xem số theo nhóm của các ô E3.
      - **Kết quả (xong 29/11/2026, test, 3 seed; VG 1 seed), luật đặt trước:**
        - **Câu hỏi box: dòng 2 trên cả hai bộ** → "mức tăng của box không dồn vào BOX2D; giới hạn của E2 yếu đi". `box` −
          `depth_stats_only` ngoài BOX2D +0,0184 / +0,0183 "có"; D (BOX2D − phần còn lại) VRD "chưa rõ" (−0,0031),
          VRD-Trans "có, âm" (−0,0115).
        - **Câu hỏi trước / sau khi đã có box (T3 / T4): "chưa nhất quán giữa hai bộ".** VRD dòng 3 (T3 "bằng" −0,0026; T4
          "có, âm" −0,0098): ở quan hệ trước / sau, depth không thêm gì vào box 2D. VRD-Trans dòng 5 (T3 "chưa rõ" +0,0062,
          một seed có khoảng tin cậy chứa 0; T4 "chưa rõ" −0,0058). MRR trong ảnh trên DEPTH-ORDER gần như không đổi
          (+0,0006 / +0,0004).
        - **Trước / sau khi chưa có box (T1 / T2):** VRD "bằng" (+0,0022), VRD-Trans "chưa rõ" (+0,0065), VG "có" (+0,0052,
          1 seed). Trên cả ba bộ phần lợi ở DEPTH-ORDER nhỏ hơn phần còn lại (D −0,0069 / −0,0067 / −0,0034).
        - `box` − `depth_stats_only` ngay trên DEPTH-ORDER: VRD "có" (+0,0078), VRD-Trans "bằng" (+0,0006).
        - **Đọc:** dữ liệu không ủng hộ "depth giúp thứ tự trước / sau, nơi hình học 2D không đủ". Mắt xích 3 của chuỗi phân
          tích phải viết lại.
      - **Quan sát khám phá (tìm ra sau khi xem số, không phải kết quả đặt trước; không viết như kết quả đã kiểm):** phần
        lợi của depth tập trung ở quan hệ tiếp xúc / gắn vào nhau, không ở quan hệ thứ tự. Δ `depth_stats_only` − `no_depth`
        theo quan hệ (VRD / VRD-Trans / VG): `has` +0,014 / +0,025 / +0,012, `wearing` +0,013 / +0,022 / +0,015, `on`
        +0,013 / +0,021 / +0,009, `holding` +0,013 / +0,012 / +0,009; so với `near` +0,002 / +0,002 / −0,001, `behind`
        +0,001 / +0,008 / +0,006, `in front of` +0,003 / +0,004 / +0,003. Phần lợi theo nhóm phần lớn đi qua `image_first`
        (POSSESSIVE: +0,018 / +0,025), không qua xếp hạng trong ảnh. Giả thuyết: hai vật chạm nhau có gần cùng độ sâu, nên
        depth là tín hiệu "hai vật ở cùng chỗ", không phải tín hiệu gần / xa; nhãn `behind` / `in front of` của VRD có thể
        mơ hồ (theo người xem hay theo hướng của vật). Kiểm bằng E10.
    - **E7. Ablation modality** (thêm 29/11/2026, theo góp ý 4). Thiết kế (duyệt 29/11/2026):
      `docs/superpowers/specs/2026-11-29-e7-modality-ablation-design.md`.
      - Bỏ từng modality khỏi mô hình chính (thay bằng vector 0, kiến trúc giữ nguyên) và thêm dòng chỉ text làm mức sàn;
        5 biến thể mới (`text_only`, `depth_stats_no_rgb`, `depth_stats_no_text`, `fixed_no_rgb`, `fixed_no_text`).
      - FB15k-237-IMG và Spatial-VRD, tune như P2.10, 3 seed như E3; khoảng 28–32 giờ GPU (Molab), chạy song song với các
        phân tích trên laptop.
      - Đổi quy tắc bằng điểm của GeometryMMKG sang nửa hạng (mục 4 điểm 4), vì text của Spatial-VRD chỉ có 36.666 vector
        khác nhau trên 93.809 thực thể; kiểm lại 12 checkpoint E3 theo quy tắc mới.
      - **Code (01/12/2026, chưa commit):** quy tắc nửa hạng trong `core/models/evaluation.py` (nhóm theo đầu vào mô hình
        dùng, `tie_inputs`; ghi chú trong thiết kế mục 5.3), 5 biến thể (`drop_modalities`), ô E7 trong `e3_cells.E7_CELLS`
        và ô Tune của notebook, `scripts/e7_tie_recheck.py`, `scripts/e7_summary.py`, test.
      - **Kiểm lại E3 theo quy tắc mới (mục 5.4, 01/12/2026, laptop):** 12 / 12 checkpoint đạt (|Δ MRR| ≤ 2,7e-7, ngưỡng
        0,0005). FB15k-237-IMG: không thực thể nào dùng chung đầu vào; Spatial-VRD: 4 thực thể dùng chung đầu vào (box
        trùng), 0 truy vấn bằng điểm. Số E3 trong kế hoạch giữ nguyên. File `ranks_*_test_tiehalf.csv` đã lên `geometry-e3/`.
      - **Chạy trên Molab (người dùng bấm):** ô Tune với FB15k-237-IMG và Spatial-VRD (mặc định đã chọn 3 biến thể E7 của
        bộ; biến thể cũ đã có kết quả thì bỏ qua), lưới gốc rồi Mở rộng biên; sau đó ô E3 (các ô E7 nằm trong danh sách ô).
      - **Kết quả Spatial-VRD (02/12/2026, 3 seed, test, quy tắc nửa hạng cho mọi dòng; `e7_summary.py`):**

        | Ô | MRR (nửa hạng) | MRR (chặt) | Truy vấn bằng điểm |
        |---|---|---|---|
        | Mô hình chính `depth_stats_only` | 0,2728 ± 0,0002 | 0,2728 | 0 |
        | Bỏ depth `no_depth` | 0,2646 ± 0,0004 | 0,2646 | 0 |
        | Bỏ RGB `depth_stats_no_rgb` | 0,0132 ± 0,0002 | 0,0132 | 0 |
        | Bỏ text `depth_stats_no_text` | 0,2371 ± 0,0009 | 0,2371 | 0 |
        | Chỉ text `text_only` | 0,0061 ± 0,0002 | 0,0143 | 56,5 % |

        Đóng góp (mô hình chính trừ bản bỏ một modality, đều "có"): text +0,0357, RGB +0,2596, depth +0,0082. Depth so với
        text (`no_depth` − `depth_stats_no_text`) +0,0275 "có", depth so với RGB +0,2515 "có". **Đọc theo luật đặt trước:
        depth đóng góp ít hơn text và ít hơn RGB.** Depth khi không có RGB (`depth_stats_no_rgb` − `text_only`) +0,0071
        "có" theo nửa hạng nhưng "bằng" theo quy tắc chặt (text một mình bằng điểm ở 56,5 % truy vấn, vì text VRD gần như
        chỉ là tên lớp), nên câu "depth mang thông tin RGB không mang" chỉ ghi ở phụ lục, kèm cả hai số. Bỏ RGB làm mô hình
        sụp (0,013): RGB là thứ cho biết vật thuộc ảnh nào.
      - **FB15k-237-IMG:** tune xong 02/12/2026 (`fixed_no_rgb` lr 1e-3 / dropout 0 / 200 epoch, valid 0,3285;
        `fixed_no_text` lr 3e-4 / 0,1 / 400 epoch, valid 0,2703, epoch tốt nhất 380 / 400 ngay cả sau khi nhân đôi, luật hội
        tụ chỉ áp dụng một lần nên ghi chú khi báo; `text_only` lr 1e-3 / 0 / 400 epoch, valid 0,3250).
      - **Kết quả FB15k-237-IMG (03/12/2026, 3 seed, test, quy tắc nửa hạng cho mọi dòng; `e7_summary.py`):**

        | Ô | MRR (nửa hạng) | MRR (chặt) | Truy vấn bằng điểm |
        |---|---|---|---|
        | Mô hình chính `fixed` | 0,3261 ± 0,0017 | 0,3261 | 0 |
        | Bỏ depth `no_depth` | 0,3250 ± 0,0004 | 0,3250 | 0 |
        | Bỏ RGB `fixed_no_rgb` | 0,3255 ± 0,0014 | 0,3255 | 0 |
        | Bỏ text `fixed_no_text` | 0,2664 ± 0,0006 | 0,2785 | 3,1 % |
        | Chỉ text `text_only` | 0,3226 ± 0,0003 | 0,3228 | 0,2 % |

        Đóng góp: text +0,0597 "có", RGB +0,0006 "bằng", depth +0,0011 "bằng". Depth so với text (`no_depth` −
        `fixed_no_text`) +0,0586 "có"; depth so với RGB −0,0005 "bằng"; depth khi không có RGB (`fixed_no_rgb` −
        `text_only`) +0,0030 "bằng" (sát ngưỡng; seed 44 khoảng tin cậy chứa 0). Cả phần thị giác (`fixed` − `text_only`,
        chỉ báo) +0,0036. **Đọc theo luật đặt trước: depth đóng góp ít hơn text; depth và RGB ngang nhau (cả hai gần 0);
        depth không thêm gì kể cả khi không có RGB.** Bỏ text có 3,1 % truy vấn bằng điểm (trên ngưỡng 1 %); số theo quy
        tắc chặt ghi kèm, không phán quyết nào đổi. Trên FB15k-237-IMG gần như toàn bộ thông tin đến từ text.
    - **E8. Cơ chế mô hình ID fail** (thêm 29/11/2026, theo góp ý 5; chỉ đánh giá lại, không train):
      - MKG-Y chia test theo cả hai thực thể đã thấy (2.275 bộ ba) / có thực thể mới (388), trên MoMoK v0 control seed 42 và
        GeometryMMKG E3. Dùng MKG-Y vì FB15k-237-IMG chỉ có 28 bộ ba test có thực thể mới, còn FB15K-237-ind không có bộ
        ba nào cả hai đã thấy.
      - Checkpoint NativE Spatial-VRD (HF `geometry-mmkg-results/native/Spatial-VRD/`, dữ liệu v0, 770 MB): (a) vector ID
        của thực thể mới so với lúc khởi tạo; (b) trọng số attention dành cho phần ID (theo quan hệ, vì có `rel_gate`);
        (c) thay ID của thực thể mới bằng vector trung bình khi đánh giá (chỉ chẩn đoán, không đổi kết quả baseline).
      - Bổ sung nếu còn GPU: NativE hoặc MoMoK trên FB15K-237-ind, so với FB15k-237-IMG.
      - Thiết kế (duyệt 01/12/2026): `docs/superpowers/specs/2026-12-01-e8-id-models-design.md`. E8a theo từng truy vấn
        (thực thể đã biết thấy / mới × đáp án thấy / mới), phép thử chính D = (MoMoK − GeometryMMKG ở nhóm toàn thực thể
        đã thấy) − (cùng hiệu ở nhóm có thực thể mới), cả hai lần chạy MoMoK phải cùng hướng. E8b: kiểm tính điểm Python
        khớp rank C++ trước, rồi (a)–(d).
      - Code: `scripts/e8_mkgy_seen.py`, `scripts/e8_native_probe.py` (+ test); kết quả `experiment_results/e8a_mkgy.*`,
        `experiment_results/e8b_native.*`.
      - **E8a (xong 01/12/2026), luật đặt trước: "có" → dùng làm ví dụ trực quan.** MRR theo ô (đã biết / đáp án):

        | Ô | Truy vấn | MoMoK | SNAG (đặc trưng gốc, chỉ báo) | GeometryMMKG `fixed` | Ngẫu nhiên |
        |---|---|---|---|---|---|
        | thấy / thấy | 4.550 | 0,441 | 0,450 | 0,430 | 0,0007 |
        | thấy / mới | 352 | 0,0003 | 0,0001 | 0,185 | 0,0007 |
        | mới / thấy | 352 | 0,0002 | 0,089 | 0,216 | 0,0007 |
        | mới / mới | 72 | 0,016 | 0,0002 | 0,089 | 0,0007 |

        D = +0,199 [+0,175, +0,225] "có" (so với `no_depth`: +0,185 "có"). Mô hình ID ngang GeometryMMKG khi mọi thực thể đã
        thấy, nhưng rơi xuống ngang hoặc dưới mức ngẫu nhiên khi có thực thể mới. **Hai lần chạy MoMoK là một checkpoint:**
        lần 4000 epoch có valid tốt nhất ở epoch 2000 (0,3492), cùng seed nên chọn đúng checkpoint của lần 2000 epoch (file
        rank giống hệt từng byte); điều kiện "hai lần cùng hướng" thoả nhưng chỉ tính là một lần chạy. (Phụ cho P4.0: MoMoK
        MKG-Y đạt đỉnh ở epoch 2000, tức E ≤ 2.666 → B = 4000.)
      - **E8b (xong 01/12/2026), checkpoint NativE Spatial-VRD control seed 42.**
        - (0) **Luật sửa sau khi thấy số của phép kiểm (người dùng duyệt 01/12/2026), trước khi tính (a)–(d):** luật cũ
          (≥ 99,9 % hạng trùng) không đạt: 97,87 % trùng, 915 / 42.972 hạng lệch đúng 1 hoặc 2, đều ở rất sâu (trung vị
          30.539, nhỏ nhất 215), |Δ MRR| 1,4e-9 (gần bằng điểm do dấu phẩy động). Luật mới: mọi hạng lệch ≤ 2, mọi hạng C++
          ≤ 100 trùng, |Δ MRR| ≤ 1e-4 → đạt.
        - (a) cos(khởi tạo, cuối) trung vị: thực thể mới 0,70, đã thấy 0,14 (dựng lại khởi tạo được, vì 0,70 ≫ 0); cả hai
          đều đổi độ lớn nhiều (‖cuối − khởi tạo‖ / ‖khởi tạo‖ ≈ 4,5). Luật "không được học" (≥ 0,9) không đạt → chỉ báo số:
          ID của thực thể mới bị cập nhật (khi làm mẫu âm) nhưng vẫn giữ phần lớn hướng ngẫu nhiên lúc khởi tạo.
        - (b) **Attention đặt 98 % vào phần ID** (đã thấy 0,982 / ảnh 0,003 / text 0,015; mới 0,980 / 0,003 / 0,017): mô hình
          gần như bỏ qua đặc trưng ảnh và text. Chỉ báo, nhưng là bằng chứng rõ nhất cho đường tắt qua ID.
        - (c) Luật "tách nhóm mới, ngẫu nhiên trong nhóm" **không đạt** → viết đúng hình dạng: đáp án đứng trên 78 % ứng
          viên đã thấy (tỉ lệ đã thấy đứng trên đáp án 0,224) và trên khoảng 79 % ứng viên mới (hạng phần trăm trong nhóm mới
          trung bình 0,208, trung vị 0,110; KS so với phân bố đều D = 0,44). Tức NativE không xếp ngẫu nhiên: nó còn chút tín
          hiệu, nhưng quá yếu (MRR 0,005, H@1 = 0). Giả thuyết "ngẫu nhiên trong nhóm mới" (tin nhắn gửi người hướng dẫn
          29/11) bị bác bỏ; phải sửa lại với người hướng dẫn.
        - (d) Thay ID của thực thể mới lúc test (chẩn đoán): trung bình ID đã thấy → MRR 0,0051 → 0,0353 (+0,030 [+0,029,
          +0,032], "phần ID ngẫu nhiên là một nguyên nhân"), MR 20.449 → 5.999; vector 0 cho cùng mức (0,0352). Dù vậy vẫn
          rất xa GeometryMMKG (0,26), khớp (b): đường đặc trưng không được huấn luyện để mang thông tin.
        - **Câu viết cho C1:** mô hình ID học gần như toàn bộ qua bảng ID (98 % attention), nên với thực thể chưa thấy, phần
          quan trọng nhất là vector gần như ngẫu nhiên; bỏ nhiễu đó tăng MRR gấp 7 nhưng vẫn thấp vì đường đặc trưng gần như
          không được dùng.
    - **E9. Khử mơ hồ** (thêm 29/11/2026, theo góp ý 3; chỉ đánh giá lại checkpoint E3 hai bộ VRD):
      - Chia truy vấn (h, ?, t) theo khoảng cách điểm giữa quan hệ đúng và quan hệ sai cao nhất của `no_depth`; so tỉ lệ
        đúng của mô hình có depth theo từng nhóm; ma trận nhầm lẫn các cặp dễ nhầm (`behind` / `in front of`, `on` /
        `above`).
      - Dùng khoảng cách điểm, không dùng xác suất (điểm TransE không phải xác suất). Có thể ra kết quả âm (E1: đoán quan
        hệ hầu như không được depth giúp).
      - Thiết kế (duyệt 01/12/2026): `docs/superpowers/specs/2026-12-01-e9-disambiguation-design.md`. Độ mơ hồ không dùng nhãn
        (hiệu điểm top-1 − top-2 của `no_depth`); chia nhóm bằng một seed, đo bằng hai seed còn lại (tránh hồi quy về
        trung bình), xoay vòng ba seed; phép thử chính D = Δ(mơ hồ) − Δ(chắc).
      - Code: `scripts/e9_disambiguation.py`, `tests/test_e9_disambiguation.py`; kết quả `experiment_results/e9_summary.*`.
        Kiểm (0): hạng quan hệ tính lại lệch tối đa 1 so với file aux E3 ở mọi checkpoint; bảng box dựng lại trên máy khớp
        digest trong `e3_cell.json`.
      - **Kết quả (xong 01/12/2026, người dùng duyệt), luật đặt trước: "depth làm quyết định mơ hồ kém đi"** (có một bộ
        "có, âm").

        | Cặp | Bộ | D trung bình (ba vòng) | Δ nhóm mơ hồ | Phán quyết D / Δ mơ hồ |
        |---|---|---|---|---|
        | `depth_stats_only` − `no_depth` | Spatial-VRD | +0,0037 (−0,0053 / +0,0108 / +0,0057) | +0,0047 | chưa rõ / chưa rõ |
        | | VRD-Trans | −0,0298 | −0,0339 | có, âm / có, âm |
        | `box_grid9` − `box` | Spatial-VRD | −0,0226 | −0,0246 | có, âm / có, âm |
        | | VRD-Trans | −0,0412 | −0,0465 | có, âm / có, âm |

        - Ở nhóm chắc, đúng@1 hai mô hình bằng nhau (VRD 0,621 / 0,621; VRD-Trans 0,507 / 0,508); phần thua dồn vào nhóm mơ
          hồ (VRD-Trans đúng@1 0,16 có depth so với 0,23 không depth).
        - Chỉ báo: depth giảm nhẹ nhầm `behind` → `in front of` (0,199 → 0,176 VRD; 0,184 → 0,156 VRD-Trans) nhưng tăng nhầm
          `above` → `on` trên VRD-Trans (0,67 → 0,77).
        - Mô hình được train và chọn theo xếp hạng thực thể, không theo đoán quan hệ: thêm depth giúp xếp hạng thực thể nhưng
          đổi cách các vector quan hệ xếp với nhau, và cái giá rơi vào các quyết định quan hệ vốn mơ hồ.
    - **E10. Phép thử cơ chế "hai vật ở cùng chỗ"** (thêm 29/11/2026, người dùng duyệt; kiểm quan sát khám phá của E6).
      Thiết kế: `docs/superpowers/specs/2026-11-29-e10-co-location-design.md` (duyệt 30/11/2026). Phép thử chính: trong cùng một quan hệ, bộ ba có độ chênh độ sâu nhỏ có được depth giúp nhiều hơn không (độ dốc theo hạng độ chênh, hiệu ứng cố định theo quan hệ, 3 seed).
      - Code: `scripts/e10_summary.py`, `tests/test_e10_summary.py`; kết quả `experiment_results/e10_summary.{md,json}`.
        Độ chênh = trung bình |s_h − s_t| trên 9 ô của `ent_depth_stats.pt`; ảnh của box VG lấy từ `VG-SGG.h5`.
      - **Kết quả (xong 01/12/2026, test; người dùng duyệt), luật đặt trước: "chưa nhất quán; báo từng bộ, không viết cơ
        chế".**

        | Bộ | β (`depth_stats_only` − `no_depth`) theo seed [95 % CI] | Phán quyết | Δ MRR theo độ chênh thấp / giữa / cao |
        |---|---|---|---|
        | Spatial-VRD | −0,0134 [−0,0193, −0,0073] / −0,0129 [−0,0191, −0,0068] / −0,0138 [−0,0198, −0,0077] | có | +0,0117 / +0,0103 / +0,0037 |
        | Spatial-VRD-Trans | −0,0057 [−0,0138, +0,0023] / −0,0100 [−0,0180, −0,0020] / −0,0124 [−0,0204, −0,0043] | chưa rõ | +0,0125 / +0,0191 / +0,0076 |
        | Spatial-VG (1 seed) | −0,0146 [−0,0171, −0,0121] | có | +0,0098 / +0,0143 / +0,0012 |

        - VRD-Trans "chưa rõ" chỉ vì seed 42 có khoảng tin cậy chạm 0; luật không có ngoại lệ.
        - Khi đã có box (`box_grid9` − `box`): VRD "có", VRD-Trans "chưa rõ"; không đổi kết luận chính.
        - **Yếu tố gây nhiễu (ghi trong bài):** chính `no_depth` cũng làm tốt hơn ở cặp có độ chênh nhỏ (độ dốc RR theo
          hạng độ chênh −0,21 / −0,15 / −0,31), tức cặp gần cùng độ sâu vốn dễ hơn; một phần của β < 0 có thể do độ khó.
        - **Chỉ báo (M1, M3):** cặp thật gần cùng độ sâu hơn cặp ngẫu nhiên (trung vị độ chênh 0,09 so với 0,13 cùng ảnh và
          0,17 khác ảnh; khoảng 65 % cặp thật nhỏ hơn cặp ngẫu nhiên cùng ảnh; giống nhau trên ba bộ). Quan hệ có độ chênh
          nhỏ nhất là `carrying`, `covering`, `in`, `wearing`, `has`; lớn nhất là `above`, `over`, `under`, `in front of`.
          Spearman giữa độ chênh theo quan hệ và Δ của E6: −0,63 [−0,89, −0,09] (VRD), −0,45 [−0,80, +0,12] (VRD-Trans);
          chỉ 15 quan hệ, Δ theo quan hệ đã được xem.
        - Không chạy thêm phép thử để cứu giả thuyết (mọi phép thử mới là khám phá). Nếu muốn tách độ khó: phân tích ghi rõ
          là khám phá, không thay kết luận đặt trước.
    - **E11. ZipDepth so với Depth Anything V2** (thêm 01/12/2026, người dùng duyệt, gồm cả phần KG). Thiết kế:
      `docs/superpowers/specs/2026-12-01-e11-depth-estimator-design.md`. Chỉ đổi bản đồ depth; ô mới `dav2_stats`,
      `dav2_box_grid9` (hai bộ VRD), `fixed_dav2` (FB15k-237-IMG); tune như P2.10, 3 seed như E3; bảng DAV2 ở repo kết quả
      private (v0 không đổi). Trả lời: phần lợi trên scene graph có phụ thuộc mô hình depth không, C4 và trước / sau (E6
      T1–T4) với DAV2, C2 với DAV2. Khoảng 13–16 giờ GPU.
      - **Code (01/12/2026, chưa commit):** `depth_stats.py --model dav2` (kiểm hồi quy ZipDepth: giống hệt từng bit bảng v0),
        `box_geometry.py --grid9`, `extract_features.py kg --depth-model dav2` (chỉ depth), `train.py --depth-emb`, ô E11 trong
        `e3_cells.E11_CELLS`, ô "E11" (tune) và ô E3 của notebook, cặp và luật đọc E11 trong `e3_summary` / `e6_summary`, test.
      - Bảng DAV2 hai bộ VRD đã dựng (tương quan từng ô với ZipDepth 0,47); vector depth DAV2 của FB15k-237-IMG trích xong trên
        laptop 02/12 (ảnh chỉ có trên máy): 14.292 thực thể có ảnh, mặt nạ khớp v0, cosine trung bình với vector ZipDepth
        cùng thực thể 0,57. Cả ba bảng đã lên `geometry-e11/<dataset>/`.
      - **Kết quả hai bộ VRD (02/12/2026, 3 seed, test; `e3_summary.py`, `e6_summary.py`).** Seed 42 khớp lần tune ở cả 4 ô.

        | Ô | Spatial-VRD MRR | Spatial-VRD-Trans MRR |
        |---|---|---|
        | `dav2_stats` | 0,2742 ± 0,0004 | 0,3617 ± 0,0005 |
        | `dav2_box_grid9` | 0,3012 ± 0,0008 | 0,3892 ± 0,0011 |

        | Cặp | Spatial-VRD | Spatial-VRD-Trans | Đọc (luật đặt trước, thiết kế mục 6) |
        |---|---|---|---|
        | `dav2_stats` − `no_depth` | +0,0096 "có" | +0,0113 "có" | Depth giúp scene graph với cả hai mô hình depth |
        | `dav2_stats` − `depth_stats_only` | +0,0014 "bằng" | −0,0011 "bằng" | **Phần lợi của depth không phụ thuộc mô hình depth** |
        | `dav2_box_grid9` − `box` (C4) | +0,0106 "có" | +0,0105 "có" | **C4 đứng được với DAV2** |
        | `dav2_box_grid9` − `box_grid9` (chỉ báo) | +0,0046 "có" | −0,0008 "bằng" | — |
        | T3 DAV2: depth ngoài box ở DEPTH-ORDER | +0,0060 "có" | +0,0074 "chưa rõ" | Không đủ cho kết quả dương (cần "có" cả hai bộ) |
        | T4 DAV2 | −0,0053 "chưa rõ" | −0,0035 "chưa rõ" | — |
        | T1 / T2 DAV2 (không có box) | "chưa rõ" / "bằng" | "chưa rõ" / "chưa rõ" | — |

        Trên VRD-Trans, 2 seed của mỗi ô DAV2 có epoch tốt nhất trong 10 % cuối. Ở đó `depth_stats_only` là cận dưới (epoch
        tốt nhất muộn cả sau khi nhân đôi), nên nếu ZipDepth train lâu hơn thì hiệu DAV2 − ZipDepth chỉ có thể âm hơn;
        không đổi câu "không phụ thuộc mô hình depth" theo hướng có lợi cho DAV2. Cách viết câu
        trước / sau (duyệt 02/12/2026): chưa đủ bằng chứng rằng DAV2 giúp thứ tự trước / sau; trên Spatial-VRD có, trên
        Spatial-VRD-Trans chưa rõ (xem mắt xích 3).
      - **FB15k-237-IMG (`fixed_dav2`, câu 4):** tune xong 03/12/2026 (8 cấu hình, code `d4ca450`): chọn lr 1e-3 /
        dropout 0,1, valid 0,3316 ở epoch 140 / 200, hội tụ, không cần điểm biên (bản ZipDepth `fixed`: 0,3302).
        **Kết quả (04/12/2026, 3 seed, test; `e3_summary.py`):** seed 42 khớp lần tune (valid +0,0000, epoch tốt nhất 140).
        `fixed_dav2` 0,3261 ± 0,0014 (`fixed` ZipDepth 0,3261 ± 0,0017, `no_depth` 0,3250 ± 0,0004).
        `fixed_dav2` − `no_depth` **+0,0011 "bằng"** (theo seed +0,0023 / +0,0012 / −0,0002). Theo luật mục 6.4 của thiết
        kế: **C2 đứng được với hai mô hình depth** trên FB15k-237-IMG. Vẫn ghi kèm giới hạn của E3: đối chứng che ảnh trên
        bộ này không sạch (Δ_mask +0,0215), nên "bằng" trên test đầy đủ phải đọc so với Δ_mask.
    - **E12. Phần đóng góp của từng modality** (thêm 05/12/2026 theo góp ý ý 1 và 3, người dùng duyệt). Thiết kế:
      `docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md`. Giá trị Shapley của text, RGB, depth trên Spatial-VRD
      (MRR chính, MRR trong ảnh, MRR đoán quan hệ; theo truy vấn, bootstrap), cần hai ô mới `rgb_only`, `depth_alone_stats`
      (3 seed). FB15k-237-IMG: chỉ ô `rgb_only` (3 seed) cho cặp `fixed_no_text` − `rgb_only`, không tính Shapley. MKG-Y:
      `text_only` (1 seed) cho câu "mô hình có dùng ảnh trên MMKG không"; FB15K-237-ind `text_only` chỉ khi cả FB15k-237-IMG
      và MKG-Y đều không "có" (điều kiện đặt trước). Khoảng 12–15 giờ GPU (thêm khoảng 5 giờ nếu chạy FB15K-237-ind).
      Trạng thái (05/12/2026): biến thể `rgb_only`, `depth_alone_stats` và ô E12 đã có code và test, chạy được trên
      Molab (ô tune của notebook). `scripts/e12_summary.py` (Shapley theo truy vấn, v(∅) tính thẳng, cặp và luật đọc
      6.2 / 6.3) và phần hạng phụ luật nửa hạng của `e7_tie_recheck.py` đã có code và test. Trước khi đọc: chạy
      `e7_tie_recheck.py` trên ô E3 `depth_stats_only`, `no_depth` của Spatial-VRD và `fixed`, `no_depth` của MKG-Y.
      **Kết quả (06/12/2026, test, luật nửa hạng, `experiment_results/e12_summary.md`):** ô Spatial-VRD `rgb_only`,
      `depth_alone_stats` (3 seed) và MKG-Y `text_only` (1 seed) xong trên Molab.
      - Spatial-VRD, phần đóng góp (Shapley, trung bình 3 seed): MRR chính T 8,1 % / R 89,7 % / D 2,2 % (phần lớn MRR chính
        là việc tìm đúng ảnh); **MRR trong ảnh T 32,2 % / R 44,3 % / D 23,4 %, φ_D / φ_R = 0,53 [0,52; 0,54]**; MRR đoán
        quan hệ T 11,4 % / R 87,7 % / D 0,9 % (φ_D / φ_R = 0,010 [0,009; 0,012]; một seed φ_D ≈ 0). Luật 6.1: cả ba thước
        đo "depth đóng góp ít hơn RGB"; trong ảnh, depth bằng khoảng một nửa RGB. Tương tác T-R trong ảnh −0,078 (text
        và RGB chồng thông tin), chỉ báo.
      - MKG-Y `no_depth` − `text_only` +0,0155 [+0,0089; +0,0221] "có" (1 seed), Δdepth E3 (luật nửa hạng) −0,0028 "bằng";
        FB15k-237-IMG `no_depth` − `text_only` +0,0024 "bằng". Luật 6.3: **C2 giữ nguyên câu** ("depth không thêm gì cho
        MMKG, kể cả trên bộ mà ảnh có ích", nhờ MKG-Y), nên **không chạy FB15K-237-ind `text_only`**.
      - **FB15k-237-IMG `rgb_only` (3 seed; đọc 21/12/2026, test, luật nửa hạng):** `fixed_no_text` − `rgb_only` +0,0027 ± 0,0011
        (+0,0030 [+0,0012; +0,0049] / +0,0015 [−0,0004; +0,0033] / +0,0036 [+0,0018; +0,0055]) "bằng", sát ngưỡng 0,003. Luật
        6.2: **depth không thêm gì kể cả khi mô hình buộc phải dựa vào ảnh; củng cố C2.** E12 đã đọc xong.
    - **E13. Thông tin 3D và độ mịn của số độ sâu** (thêm 05/12/2026 theo góp ý ý 2, người dùng duyệt; cùng thiết kế).
      UniDepthV2 (depth theo mét, intrinsics) và GeoCalib (hướng trọng lực) trên Spatial-VRD; bảng `m_grid9`, `geo3d_cam`,
      `geo3d_grav`; lưới n × n (n = 1–5) để trả lời "9 số đã đủ chưa". Probe trên valid trước; KGC chỉ khi qua cổng đặt trước
      (front ≥ +0,02 hoặc rel52 ≥ +0,005, cả 3 seed dương). Không chạy Spatial-VG. Mô hình chính giữ 9 số dù kết quả ra sao.
      Trạng thái (06/12/2026): bảng độ mịn Spatial-VRD (n = 1–5, `depth_stats.py --cells`) đã dựng trên laptop. ZipDepth
      `grid9` trùng từng bit `ent_depth_stats.pt`; DAV2 lệch bảng E11 tối đa 1,1·10⁻³ (nhiễu fp16, ngưỡng 2·10⁻³ người dùng
      duyệt). **Probe độ mịn (06/12/2026, valid, 3 seed, `experiment_results/e13_granularity_summary.md`):** cổng 7.3
      **qua, sát ngưỡng**, nhờ rel52: ZipDepth 25 số − 9 số +0,0055 (ngưỡng +0,005; từng seed +0,0100 / +0,0036 / +0,0031);
      front không qua (−0,0033, 9 số tốt nhất). Đường cong rel52 không đơn điệu (9 số 0,5974 < 4 số 0,5997), nên phần
      lợi nhỏ và cần KGC xác nhận. DAV2 (chỉ báo): front tăng đều tới 0,8315 ở 16 số (ZipDepth 0,8042 ở 9 số). Theo
      luật: chạy KGC 7.4 `depth_stats_only` 25 số − 9 số trên Spatial-VRD và VRD-Trans (cùng thực thể và mặt nạ, dùng
      chung bảng). Ô `grid25_stats` (tune `geometry-e13/<bộ>/grid25_stats/`, rồi E3; cặp `grid25_stats` −
      `depth_stats_only` đọc trong `e3_summary.py`) đã có code; người dùng xếp cuối hàng chờ Molab (06/12/2026) vì chỉ là
      phân tích độ nhạy.
      **Bảng 3D (07/12/2026, laptop, `scripts/geo3d_stats.py`, code ce7cbea):** UniDepthV2 ViT-L + GeoCalib trên 4.999 ảnh,
      93.807 thực thể (khớp mặt nạ ảnh), khoảng 5 giờ; 94 % ảnh chụp gần thẳng (up_y < −0,9), trung vị |roll| 1°, pitch
      −3°; tỉ lệ tiêu cự GeoCalib / UniDepthV2 trung vị 1,04 (P10–P90 0,65–1,46). **Probe 3D (valid, 3 seed,
      `experiment_results/e13_geo3d_summary.md`): cổng 7.1 không qua.** `text+rgb+box+geo3d_grav` − `text+rgb+box+grid9`:
      front −0,0020 (từng seed −0,0068 / +0,0010 / 0,0000), rel52 +0,0021 (ngưỡng +0,005). Các bước chỉ báo đều nhỏ (|Δ|
      ≤ 0,003 trên front và rel52); không có box thì `geo3d_grav` còn kém 9 số tương đối (front −0,0124). Theo luật: **dừng
      E13 3D ở probe**, viết "thông tin 3D ước lượng (intrinsics và hướng trọng lực) không thêm gì ngoài box 2D và độ sâu
      tương đối, ở mức probe"; không chạy KGC 7.2. Hai dòng `text+rgb` và `text+rgb+z9` trùng số của probe độ mịn (cùng
      seed, cùng cặp), nên hai lần probe so được với nhau.
    - **E14. Vì sao depth không giúp MMKG** (thêm 19/12/2026 theo góp ý của thầy thứ hai, người dùng duyệt; thiết kế
      `docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md`, luật đọc ở mục 8 đặt trước khi chạy).
      - **H1 (depth trùng thông tin với RGB), probe quan hệ trên laptop (3 seed, `experiment_results/e14/`):**
        FB15k-237-IMG xếp ô (a): vector depth có thông tin quan hệ (depth − hằng +0,847) nhưng `text+rgb+depth` −
        `text+rgb` −0,0039 "không thêm"; R² ridge RGB → depth 0,596 (RGB → text 0,200). MKG-Y chưa xếp được:
        `text+rgb+depth` − `text+rgb` −0,047 "chưa rõ" (cả 3 seed âm, luật không có mức âm), R² 0,498; probe trên MKG-Y
        nhiễu (16,7 nghìn cặp).
      - **H2 (DINO sai miền), 17 số độ sâu của cả ảnh không qua DINO (`ent_img_dstat`):** FB15k-237-IMG
        `text+rgb+dstat` − `text+rgb` −0,0001 "không thêm"; MKG-Y "chưa rõ" (−0,0075; từng seed −0,066 / −0,016 /
        +0,059). Cổng 8.2 không qua ở cả hai bộ, không chạy KGC `img_dstat`: không có bằng chứng cho H2.
      - **Ý 4 (chuẩn hoá):** trả lời từ code và số E13 có sẵn (spec mục 4, `tests/test_e14_normalisation.py`), không chạy
        mới.
      - **H3 (MMKG không có khung cảnh chung), KGC `crop_stats` = 9 số độ sâu tính trên từng box như một ảnh riêng
        (tune + E3 3 seed trên Molab, đọc 22/12/2026):** `crop_stats` − `no_depth` −0,0011 / +0,0025 "bằng",
        `depth_stats_only` − `crop_stats` +0,0093 / +0,0099 "có" (Spatial-VRD / VRD-Trans). Luật 8.3: **khung cảnh chung
        là điều kiện cần**; thứ tự grid9 ≥ boxnorm ≥ ảnh cắt đúng. Củng cố C3.
    - **E15. Vì sao phần chấm depth phi tuyến tăng mạnh trên scene graph (H4)** (cùng thiết kế, mục 7, 8.4 và 14).
      - Biến thể `depth_stats_mlp` = `depth_stats_only` + w_r·φ([z_h, z_t, z_h − z_t]), w_r khởi tạo 0. E3 3 seed: 0,3381 /
        0,4471, hơn `depth_stats_only` +0,0653 / +0,0843 "có" (luật 8.4). Mức tăng đều ở mọi nhóm quan hệ (E6).
      - **Kiểm trên checkpoint (spec 14.2):** danh sách ứng viên có cả vật đã biết của truy vấn. Ở các ô tuyến tính vật đó
        vượt đáp án trong ảnh ở 57–64 % truy vấn, ở `depth_stats_mlp` chỉ 9 % / 2 %: phần chấm cặp học "không phải chính
        nó".
      - **Đối chứng (spec 14.3–14.5, 14.8; đọc 23/12/2026):** ô `box_mlp` (cùng phần chấm cặp trên box gán tay, E3 3 seed:
        0,3813 / 0,4853) và đánh giá lại 6 ô không có chính vật. Luật 14.5, đặt trước khi có số `box_mlp`:
        (1) trong ảnh depth phi tuyến **không** giúp chọn đúng vật (+0,0043 "có" / −0,0004 "bằng");
        (2) phần tăng nằm ở việc đẩy đáp án lên trên ứng viên ở ảnh khác (+0,063 / +0,080), phần việc chỉ có khi xếp
        hạng trên toàn bộ thực thể;
        (3) đoán quan hệ tăng thật (+0,045 / +0,074) nhưng **box mang nhiều hơn**;
        (4) phần chấm cặp giúp box chọn đúng vật trong ảnh (+0,046 / +0,032): **phần lợi thuộc về dạng hàm chấm điểm,
        không riêng depth**;
        (5) **mô hình chính không đổi** (`depth_stats_only`).
      - **Cách viết:** TransE cộng tuyến tính không có số hạng chấm độ hợp nhau của cặp đầu–đuôi; thêm số hạng đó thì hình
        học nào của cặp cũng được lợi, box nhiều hơn depth. Câu "dạng tuyến tính làm phí depth" không viết vào bài.
        `box_mlp` là dòng tham chiếu (box gán tay), như `box`. Phát hiện phụ: TransE trên scene graph để chính vật đang
        hỏi vượt đáp án ở khoảng 60 % truy vấn trong ảnh; ảnh hưởng mọi ô gần như nhau nên không đảo các so sánh cũ.
      - Còn: viết lại chuỗi phân tích theo spec 8.5 (chờ người dùng duyệt); đổi TransE sang RotatE / ComplEx để sau.
    - **E16. C2 có còn đúng khi bộ chấm điểm có số hạng cặp phi tuyến** (thêm 23/12/2026, người dùng duyệt; thiết kế
      `docs/superpowers/specs/2026-12-23-e16-c2-pair-scorer-design.md`, luật đọc ở mục 6 đặt trước khi chạy, kết quả mục 10).
      - Ba ô cùng biến thể `depth_stats_mlp`, chỉ khác bảng 17 số: `dstat_mlp` (số độ sâu cả ảnh của E14), `dpca_mlp` (vector
        depth nén PCA-17), `rand_mlp` (17 số ngẫu nhiên cố định, đối chứng). Tune lưới rút gọn (luật điểm biên giữ, mở rộng ở
        mọi ô), E3: FB15k-237-IMG 3 seed, MKG-Y 1 seed (đọc 25/12/2026).
      - P1 `dstat_mlp` − `rand_mlp`: +0,0007 "bằng" (FB15k-237-IMG) / +0,0059 "có" (MKG-Y). P2 `dpca_mlp` − `rand_mlp`:
        −0,0048 "có (âm)" / +0,0046 "chưa rõ". **Luật 3: "chưa nhất quán", C2 giữ, ghi kèm.**
      - Chỉ báo: `rand_mlp` − `no_depth` −0,0011 "bằng" / −0,0083 "có (âm)"; `dstat_mlp` − `no_depth` −0,0004 / −0,0024
        "bằng"; `dpca_mlp` − `fixed` −0,0071 "có (âm)" / −0,0010 "bằng". Không ô E16 nào vượt `no_depth`; cái "có" trên MKG-Y
        là số ngẫu nhiên làm mô hình kém đi, không phải depth thêm thông tin (1 seed; trên valid ba ô gần như bằng nhau).
      - **Cách viết:** "thêm số hạng cặp phi tuyến, depth vẫn không đưa MMKG lên trên `no_depth`". C2 không thu hẹp thành
        "chỉ với bộ chấm tuyến tính"; mắt xích 2 của chuỗi phân tích giữ nguyên, kèm câu này.
  - **Cắt bỏ:** MoMoK trên hai bộ VRD (khoảng 52 giờ mỗi lần); 2 × 2 và đối chứng box trên Spatial-VG; gate chỉ là
    ablation, không phải đóng góp; phần LLM và việc gộp MMKG với MMSG chỉ ở mục hướng phát triển; P5.4 (trọng số gate).
  - **Thứ tự:** E1 → E2 → chọn mô hình chính → E3 + E4 → (E5 đọc xong 21/12 cho NativE, SNAG, MoMoK) → E6 (xong 29/11) → E10 (xong 01/12) → E8 (xong 01/12) →
    E9 (xong 01/12) (laptop; duyệt 29/11/2026), E7 (xong 03/12) và E11 (xong 04/12) trên Molab song song (E11 duyệt 01/12/2026) → E12, E13 (duyệt 05/12/2026; ô E12 đứng đầu bể chung Molab) → viết bài. Mỗi phần: thiết kế, luật đọc đặt trước, người dùng
    duyệt, rồi mới code.
  - **Phương án nếu depth hầu như không có ích (29/11/2026):** bài vẫn viết được như bài phân tích có kết quả phần lớn âm,
    hoặc bài benchmark (ba bộ MMSG, giao thức, C1 / C5 không phụ thuộc depth). Điều kiện: phần âm khó bác bỏ (tune riêng,
    3 seed, nhiều cách đưa depth vào, nhiều họ mô hình, **hơn một mô hình depth**) và có cơ chế giải thích (E10).
  - **Quyết định còn mở:** không còn (phép so ZipDepth / DAV2 đã chốt là E11, 01/12/2026). (Mô hình chính đã chọn ở E2: `depth_stats_only` trên MMSG; box không vào mô hình chính
    và không cấp cho baseline; cách cấp depth cho baseline chốt 28/11/2026 ở mục 3.2.)
- [ ] **P6.1** Experimental Setup: hai chế độ (transductive / inductive), giao thức ở mục 4, thống kê split (tỉ lệ thực thể chưa thấy, bậc thực thể, số thực thể trong `entity2id` không xuất hiện trong triplet).
- [ ] **P6.2** Implementation Details: `type_constrain=False` là **thiết lập gốc của tác giả NativE**; chunked `cdist` và offload để trong phụ lục.
- [ ] **P6.3** Discussion: Concept (MMKG) vs Instance (MMSG); vai trò của biểu diễn dựa trên đặc trưng cho KG lai.
- [ ] **P6.4** Đoạn định vị so với Scene Graph Generation (MOTIFS, VCTree...).

---

## 6. Các tuyên bố được và không được phép

| ✅ Được nói (nếu dữ liệu ủng hộ) | ❌ Không được nói |
|---|---|
| Depth cải thiện MMSG (Δdepth > 0) ở cả transductive và inductive | Mô hình MMKG truyền thống thất bại trên MMSG vì thiếu Depth |
| Depth gần như trung tính với MMKG (C2) | Kết luận từ chênh lệch nhỏ của 1 seed, không có khoảng tin cậy |
| Trên MMSG, cái có ích là độ sâu tương đối giữa các vật cùng ảnh, không phải đặc trưng ảnh depth (C3) | "Depth giúp scene graph" chung chung, khi chưa đặt cạnh hình học box 2D (C4, E6) |
| Mô hình có embedding theo ID chắc chắn fail khi thực thể chưa thấy, kèm cơ chế (C1, E8) | "Inductive là đủ để giải thích" (CMR không dùng ID mà vẫn thấp trên VRD) |
| Kết quả âm và giới hạn, viết thẳng | Gate thích nghi hay "fusion depth thích nghi phù hợp cho KG lai" là đóng góp (gate thua, C6) |
| | Chunking/offload là đóng góp khoa học; đánh giá "hoàn toàn công bằng" khi các mô hình chưa theo cùng giao thức mục 4 |

---

## 7. Rủi ro và phương án

| Rủi ro | Phương án |
|---|---|
| Δdepth trên VRD-Trans ≈ 0 (Depth chỉ giúp khi inductive) | Vẫn là kết quả có giá trị: Depth đóng vai trò đặc trưng định danh cho thực thể mới. Điều chỉnh lại luận điểm RQ1 |
| Gating không tốt hơn trọng số cố định | Chuyển trọng tâm RQ2 sang gate theo quan hệ (P2.2) |
| BBox tốt bằng Depth (**đã xảy ra**: box 2D hơn `depth_stats` +0,018 / +0,016, E3) | Báo cáo trung thực; tính bổ sung đã đo (C4: depth thêm vào box +0,006 / +0,011); E6 kiểm phần thêm đó có nằm ở quan hệ trước / sau không. Nếu không, viết lại mắt xích 3 của chuỗi phân tích (P6.0) |
| Không đủ GPU cho 3 seed | Ưu tiên 3 seed cho FB15k-237-IMG và VRD; FB15K-237-ind nếu còn GPU; MKG-Y và VG chạy 1 seed; bỏ hẳn baseline mức 2 |
| Ảnh Bing của FB15k-237 nhiễu, Δdepth ≈ 0 vì ảnh xấu chứ không vì loại đồ thị | Phân tích vật lý / trừu tượng (mục 4, điểm 10); MKG-Y làm bộ thứ hai; kiểm tra chất lượng đặc trưng bằng `scripts/feature_quality.py` |
| Không tái lập được số CMR trên FB15K-237-ind (MRR 0,371) | Báo số tự chạy cạnh số paper và ghi rõ sai lệch; Δdepth vẫn so trong cùng giao thức nên không bị ảnh hưởng |
| MoMoK chưa có sẵn trong máy, tích hợp tốn thời gian hơn dự kiến | Ưu tiên NativE và SNAG (đã có hạ tầng); MoMoK làm sau P4.1 lượt đầu |
| Nhóm SEMANTIC trong VRD quá nhỏ | Gộp thêm VG; báo khoảng tin cậy bootstrap |
