# Baseline +Dstat: Feature-TransE `depth_stats_only` và NativE +Dstat — thiết kế

Ngày: 28/11/2026. Thuộc RESEARCH_PLAN mục 3.2 (quyết định 28/11 "Cách cấp depth cho baseline"), P3.1, P4.0, P6.0
(C3). Trạng thái: chờ duyệt. Các điểm ở mục 5 và luật đọc ở mục 6 đã được người dùng chốt từng điểm trong phiên
28/11/2026. Bàn giao: `docs/superpowers/handoffs/2026-11-28-baseline-dstat-handoff.md`.

## 1. Mục đích

E3 cho thấy trên MMSG, ở GeometryMMKG, 9 số độ sâu theo vùng (`depth_stats`) giúp (`depth_stats_only` − `no_depth`
"có" trên cả ba bộ, +0,008 đến +0,012), còn vector depth thì không (mọi cặp vector "bằng"). Đây là C3. Việc này kiểm
C3 trên họ mô hình khác bằng cách cấp cùng 9 số cho baseline, chỉ đổi đầu vào, không đổi kiến trúc:

- **Feature-TransE** (baseline của dự án, `core/models/`): biến thể mới `depth_stats_only` = `[text; RGB; 9 số]`, tune
  và chạy chính thức trên test theo đúng giao thức của GeometryMMKG (P2.10, E3).
- **NativE** (baseline gốc, `baselines/`): kịch bản +Dstat trên Spatial-VRD-Trans ở tầng dữ liệu (ô ảnh = RGB nối 9
  số). Lần này chỉ dựng bảng và kịch bản; chạy khi NativE có máy tune (phiên khác).

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- Feature-TransE nhận biến thể `depth_stats_only`; chạy trên MMKG thì báo lỗi rõ ràng.
- Notebook `notebooks/geometry.py` tune được Feature-TransE (lưới gốc, mở rộng biên, luật hội tụ) và chạy chính thức
  Feature-TransE trên test (cổng seed 42), qua cùng máy của GeometryMMKG có thêm tham số "mô hình".
- `scripts/e3_summary.py` tổng hợp và phán quyết cho Feature-TransE theo luật E3, kèm luật đọc ở mục 6.
- `notebooks/native.py`: thêm kịch bản `dstat` (chỉ Spatial-VRD-Trans), xoá `dconcat`.
- Cập nhật RESEARCH_PLAN (mục 8).

**Không làm (không tự thêm)**
- Không chạy ô "vector depth, không 9 số" (`depth_map_only`) cho Feature-TransE (quyết định 28/11; người dùng chốt lại
  trong phiên này).
- Không làm máy tune cho NativE, SNAG, MoMoK; không chạy NativE `dstat` trong việc này.
- Không +Dstat cho SNAG, MoMoK, ô inductive của baseline có embedding ID, MKGformer, CMR (mục 3.2 điểm 3).
- Không đối chứng che ảnh (`e3_mask_eval.py`) cho Feature-TransE: mô hình không đọc mặt nạ.
- Không đổi kiến trúc Feature-TransE (nối đầu vào → Linear → ReLU → Dropout → Linear → chuẩn hoá L2 → TransE L1), lưới
  tune, luật biên / hội tụ, cách chọn checkpoint, ngân sách epoch, dữ liệu v0.
- P5.1, E6 (phiên khác).

**Phải tránh**
- Đổi bất cứ tên file, thư mục, lệnh `train.py` hay nội dung `e3_cell.json` nào của GeometryMMKG. Mọi đường đi của
  GeometryMMKG khi để mặc định phải giữ nguyên từng ký tự (có test, mục 7).
- Ghi đè trên HF: `geometry-tune/`, `geometry-e1/`, `geometry-e2/`, `geometry-e2b/`, `geometry-e3/`, `native/`.
- Đánh giá test trước khi seed 42 qua cổng. Dùng test để chọn bất cứ thứ gì. Đổi luật đọc sau khi thấy số test.
- Sửa `baselines/` hay kiến trúc baseline; tạo một phiên bản dữ liệu mới ngoài v0.
- Đụng file của session MoMoK (`notebooks/momok.py`, `scripts/momok_molab_run.sh`, đoạn MoMoK trong RESEARCH_PLAN).

## 3. Ràng buộc

Code, comment, commit message tiếng Anh; trả lời người dùng tiếng Việt. TDD: test viết trước, thấy fail rồi mới code;
chạy cả bộ `pytest` trước khi báo xong. Lần chạy dài trên Molab do người dùng bấm trên giao diện; code gửi qua pair
execute phải là ASCII; không in HF token. Chỉ commit / push / upload khi người dùng bảo, liệt kê thay đổi trước. Không
đưa thông tin cá nhân hay đường dẫn máy vào file upload.

## 4. Cách tiếp cận (người dùng chọn A)

- **A (chọn): thêm tham số "mô hình" vào máy sẵn có.** Ô Tune, ô bảng tune, ô E3, ô bảng E3 của `geometry.py`,
  `scripts/e3_cells.py` và `scripts/e3_summary.py` nhận `model` ∈ {`geometry`, `feature_transe`}, mặc định `geometry`.
  Một bản logic duy nhất cho luật biên / hội tụ, cổng seed 42 và phán quyết, nên Feature-TransE được đọc bằng đúng luật
  E3. Rủi ro là đụng code đã cho ra kết quả E3; chặn bằng test "GeometryMMKG giữ nguyên từng ký tự".
- B (bỏ): ô riêng cho Feature-TransE trong `geometry.py` và module trợ giúp riêng. Không đụng GeometryMMKG, nhưng chép
  khoảng 200 dòng logic tune / cổng / phán quyết; hai bản sẽ lệch nhau và "theo luật E3" thành theo một bản chép.
- C (bỏ): notebook riêng `notebooks/feature_transe.py`. Như B, chép thêm phần setup (tải dữ liệu, HF, chạy tiếp khi bị
  ngắt); bàn giao ghi đặt trong `geometry.py`.

Phía NativE chỉ có một cách hợp lý (mục 5.5).

## 5. Thiết kế

### 5.1 Feature-TransE `depth_stats_only` (mô hình và `train.py`)

**Biến thể** (tên trong code; tên trong bài ở mục 5.6):

| Biến thể | Đầu vào | Có ở |
|---|---|---|
| `no_depth` | `[text; RGB]` | mọi bộ |
| `depth` | `[text; RGB; depth]`, trên MMSG thêm 9 số (`--depth-stats auto`, quyết định 25/11) | mọi bộ |
| `depth_stats_only` (mới) | `[text; RGB; 9 số]` | chỉ 3 bộ MMSG |

**`core/models/feature_transe.py`**
- Bỏ điều kiện chặn `depth_stats_dim and not use_depth` trong `__init__`; giữ lỗi khi `depth_stats_dim < 0`. Số chiều
  lớp đầu vẫn là `(3 if use_depth else 2) * feature_dim + depth_stats_dim`; `forward_fusion` không đổi (nối `geo` vào
  sau `[text; RGB]`).
- Thêm một dòng vào phần provenance của docstring (28/11/2026: số độ sâu được nhận cả khi không có vector depth, cho
  biến thể `depth_stats_only`; với `depth_stats_dim = 0` hay `use_depth = True` mô hình giữ nguyên từng tham số).
- Số tham số (lớp đầu `2 × 768 + 9 → 768`): trên FB15k-237-IMG (237 quan hệ) `no_depth` 1.953.024, `depth`
  2.542.848 (giữ nguyên như cũ); một mô hình `use_depth=False, depth_stats_dim=9` có 1.953.024 + 9 × 768 = 1.959.936.

**`scripts/train.py`**
- `FT_VARIANTS` thêm `depth_stats_only` (`use_depth = False`). Cách mã hoá (dict hai trường, hay một tập riêng các biến
  thể cần số độ sâu như `VARIANT_DEPTH_STATS` của GeometryMMKG) để người viết code chọn.
- `parse_args`: `no_depth` vẫn bị ép `--depth-stats none`; `depth` và `depth_stats_only` giữ `--depth-stats` như người
  dùng truyền (mặc định `auto`).
- `main`: sau `resolve_depth_stats`, nếu biến thể là `depth_stats_only` mà không có số độ sâu (bộ MMKG với `auto`, hoặc
  `--depth-stats none`) thì `SystemExit` với thông điệp rõ ràng, giống thông điệp của GeometryMMKG
  (`variant depth_stats_only needs depth statistics; <dataset> has none ...`). Không được lặng lẽ chạy thành `no_depth`.
- `check_constant_fill` của `depth_stats_only` chỉ kiểm `rgb` (vì `use_depth = False`). Số độ sâu của thực thể thiếu ảnh
  = 0 do `load_depth_stats` (quy tắc thiếu ảnh 1).
- Tên: tag là `dstat` (như `depth`), stem `feature-transe_<ds>_depth_stats_only_dstat[_<cfg>]_seed<s>`, thư mục tune
  `results/feature-transe-tune/<ds>/depth_stats_only/<cfg>/`. Cập nhật docstring đầu file và `help` của `--variant`.

### 5.2 Tune Feature-TransE trong `notebooks/geometry.py`

- **Ô chọn mô hình mới** (`GeometryMMKG` / `Feature-TransE`, mặc định GeometryMMKG), đặt trước ô Tune. Chỉ ô Tune, ô
  bảng tune, ô E3, ô bảng E3 đọc nó. Các ô khác (train thủ công, E1, E2, E2b) vẫn là GeometryMMKG; chú thích của ô chọn
  ghi rõ điều này.
- **Danh sách biến thể khi chọn Feature-TransE:** MMSG `no_depth`, `depth`, `depth_stats_only`; MMKG `no_depth`,
  `depth`. Mặc định chọn hết. Lưới gốc như GeometryMMKG (lr {1e-4, 3e-4, 1e-3} × dropout {0,1; 0,3}); "Mở rộng biên" =
  luật biên + luật hội tụ của `tune_summary.py`, lặp tối đa 6 vòng như hiện tại.
- **Tên và lệnh:** tiền tố `feature-transe`, thư mục HF `feature-transe-tune/<ds>/<biến thể>/<cfg>/`, thư mục máy
  `results/feature-transe-tune/...`, lệnh `train.py` thêm `--model feature_transe`. Tag tên file không gõ tay: lấy từ
  `train.options_tag` trên đúng danh sách tham số sẽ chạy (cách của `e3_cells.predicted_options_tag`). Với
  Feature-TransE tag là `base` (`no_depth` mọi bộ, `depth` trên MMKG) hoặc `dstat`; tag `base` không có trong stem
  (`train.py` bỏ nó), nên stem phải dựng đúng quy tắc của `train.py`.
- **Phần dựng tên / lệnh phải test được ngoài notebook:** đưa vào một hàm Python trong `scripts/` (ví dụ
  `tune_point(model, dataset, data_dir, variant, lr, dropout, out, epochs=None) -> (stem, train_args, hf_subdir)`), để
  test khẳng định (a) với `geometry` hàm trả đúng stem, lệnh và thư mục mà ô Tune hiện đang dựng, từng ký tự; (b) với
  `feature_transe` stem trùng tên `train.py` thực sự ghi. Đặt ở module nào để người viết code chọn.
- **Ô bảng tune** đọc `<tiền tố>-tune/<ds>/` theo mô hình đã chọn; `tune_summary.py` không đổi (không gắn với mô hình).
- *(Quyết định của người viết thiết kế)* Ô chọn mô hình là một ô riêng; ô giao diện Tune phụ thuộc nó và dựng lại danh
  sách biến thể theo mô hình (một giao diện Tune, không thêm giao diện thứ hai). Lần chạy chỉ bắt đầu khi bấm nút, nên
  đổi mô hình không khởi động lần chạy nào. Ô Tune của GeometryMMKG cũng gọi hàm dựng tên / lệnh mới thay cho chuỗi gõ
  tay (`_tag = "inorm-ddrop0.3-tproj" ...`, `geometry_...`). Chuỗi ra giống hệt, và test (a) khẳng định điều đó, nên
  không còn hai cách dựng tên song song.

### 5.3 Chạy chính thức Feature-TransE trên test (`e3_cells.py`, ô E3)

**Các ô và seed (chốt điểm 2):**

| Bộ | Ô Feature-TransE | Seed |
|---|---|---|
| Spatial-VRD, Spatial-VRD-Trans | `no_depth`, `depth`, `depth_stats_only` | 42, 43, 44 |
| Spatial-VG | `no_depth`, `depth`, `depth_stats_only` | 42 |
| FB15k-237-IMG, FB15K-237-ind | `no_depth`, `depth` | 42, 43, 44 |
| MKG-Y | `no_depth`, `depth` | 42 |

Code làm cho cả 6 bộ; đợt chạy này chỉ MMSG (mục 5.7).

**`scripts/e3_cells.py`** nhận `model` (mặc định `geometry`, mọi hành vi hiện tại không đổi):
- `CELLS` / `SEEDS` theo mô hình (bảng trên cho Feature-TransE; không có ô bảng box / boxnorm). `SEEDS` như E3.
- `source_dir`: `feature-transe-tune/<ds>`; thư mục kết quả `feature-transe-e3/<ds>/<ô>/`.
- `stem`: tiền tố theo mô hình, bỏ tag khi tag là `base` (đúng quy tắc của `train.py`).
- `train_args`: thêm `--model feature_transe` cho Feature-TransE; lệnh của GeometryMMKG không đổi. Không truyền
  `--depth-stats` cho ô nào của Feature-TransE (để `auto`, như lần tune). `predicted_options_tag` nhận đúng danh sách
  của `train_args`, nên có `--model` và đoán đúng tag Feature-TransE (`base` / `dstat`).
- `cell_record`: thêm khoá `"model": "feature_transe"` **chỉ cho Feature-TransE**. Bản ghi GeometryMMKG không có khoá
  mới, nếu không `check_cell_record` sẽ báo khác với các `e3_cell.json` đã có trên HF.
- Cổng seed 42 như E3: `--expect-valid <MRR>:<epoch>` lấy từ lần `choose` chọn; seed 43, 44 chỉ chạy khi seed 42 đã có
  test; ô lệch thì dừng ô đó. Chạy đúng ngân sách epoch của lần được chọn; seed 43, 44 không chạy lại theo luật hội tụ.

**Ô E3 trong notebook** đọc ô chọn mô hình: tải `<tiền tố>-tune/` và `<tiền tố>-e3/` của dataset, dùng `CELLS` /
`SEEDS` của mô hình, phần bảng box / boxnorm chỉ cho GeometryMMKG. Mọi thứ còn lại giữ nguyên.

### 5.4 Tổng hợp (`e3_summary.py`)

- `summarize(..., model="geometry")` và cờ CLI `--model`, đọc `<tiền tố>-e3/`. `load_cell` kiểm stem theo mô hình.
  *(Quyết định của người viết thiết kế)* `--model` là nguồn chính; mô hình trong `e3_cell.json` (không có khoá `model` =
  `geometry`) phải trùng, nếu không thì `ValueError` (ví dụ chạy `--model geometry` trên `feature-transe-e3/`). Ô không
  có bản ghi thì dùng `--model`.
- Cặp của Feature-TransE:
  - MMKG: `depth` − `no_depth` (+D). Chỉ báo phán quyết, không có dòng kết luận (C2 là của GeometryMMKG).
  - Spatial-VRD, Spatial-VRD-Trans, Spatial-VG: `depth_stats_only` − `no_depth` (+Dstat − Control, mục 3.2 điểm 4),
    `depth` − `depth_stats_only` (vector depth khi đã có 9 số), `depth` − `no_depth` (+D+Dstat − Control, chỉ báo).
- Bảng nhóm theo ảnh trên MMKG dùng cặp `depth` − `no_depth` thay cho `fixed` − `no_depth`. Không có phần che ảnh.
- Dòng kết luận của Feature-TransE theo luật mục 6 (hàm mới, cùng kiểu với `read_c3`); không có C2, C4, E2b (với
  Feature-TransE, `_claims` không in dòng nào cho MMKG).
- GeometryMMKG: bảng, cặp và kết luận giữ nguyên từng dòng.

### 5.5 NativE +Dstat (`notebooks/native.py`, chốt điểm 3 và 4)

- **Kịch bản:** `control` (`ent_rgb_emb.pt`, 768), `dmean` (`ent_rgb_depth_mean_emb.pt`, 768), `dstat` (bảng mới, 777,
  **chỉ khi dataset là Spatial-VRD-Trans**). **Xoá `dconcat`** khỏi bảng đầu notebook, `SCENARIOS`, phần kiểm vector
  hằng và ô metric. Các lần `dconcat` đã chạy truy lại qua commit code của lần chạy và git history.
- **Dựng bảng trong notebook trên Molab, không đưa lên HF:**
  - Tải thêm `ent_depth_stats.pt` khi dataset là Spatial-VRD-Trans (`train2id.txt` đã có).
  - `z, info = load_depth_stats(<ent_depth_stats.pt>, N, ent_img_mask, load_triples(DATA_DIR, "train"))` của
    `core/data_engineering/fast_dataset.py` (cả hai hàm như `train.py` gọi; không tự đọc `train2id.txt`, vốn theo thứ tự
    OpenKE `h t r`, vì sai thứ cột sẽ đổi tập thực thể tham chiếu và sha256; cùng hàm, cùng chuẩn hoá với Feature-TransE và GeometryMMKG: trung bình /
    độ lệch chuẩn trên thực thể train có ảnh, thực thể không có số nhận 0); bảng = `cat([ent_rgb_emb, z], dim=1)`,
    float32, lưu `DATA_DIR/ent_rgb_dstat_emb.pt` và symlink vào ô ảnh như các kịch bản khác.
  - Kiểm (người dùng chọn cách b, 28/11/2026; chính xác ở đầu vào, có dung sai ở đầu ra):
    - **sha256 chính xác của hai đầu vào** `ent_rgb_emb.pt` và `ent_depth_stats.pt` (byte tensor float32), bằng hằng số
      ghi sẵn trong notebook, tính trên laptop từ `data/Spatial-VRD-Trans` v0. Hai file tải nguyên từ HF v0 nên byte
      phải giống hệt.
    - Kích thước `[N, 777]`, hữu hạn; 768 cột đầu giống hệt `ent_rgb_emb.pt` (`torch.equal`); dòng thiếu ảnh =
      `[fill_rgb; 0 × 9]` (như phần kiểm vector hằng hiện có).
    - 9 trung bình, 9 độ lệch chuẩn dùng để chuẩn hoá (tính lại từ bảng `ent_depth_stats.pt` và tập thực thể tham chiếu
      như `load_depth_stats`), `n_with_stats` và `n_train_ref` khớp giá trị ghi sẵn từ laptop: hai số đếm chính xác, các
      số thực trong dung sai tương đối nhỏ (khoảng 1e-6; người viết code chọn giá trị và ghi lý do).
    - **sha256 của bảng ra không dùng để chặn**: mean / std tính bằng float32 trên CPU có thể lệch ở bit cuối giữa laptop
      và Molab (số luồng, đường SIMD, bản torch). Nó chỉ được ghi vào `dstat_table.json`.
    - *(Quyết định của người viết thiết kế)* Kiểm không qua thì chỉ tắt kịch bản `dstat` (báo lý do trong notebook);
      `control` và `dmean` vẫn chạy được, như ô E3 bỏ riêng ô có bảng hỏng.
  - Ghi `dstat_table.json` (sha256, kích thước, `info` của `load_depth_stats` với `path` rút về tên file) vào thư mục
    kết quả `native/Spatial-VRD-Trans/` để truy lại. *(Quyết định của người viết thiết kế)* File này được đẩy lên HF
    cùng lần chạy `dstat` đầu tiên (mẫu đẩy của kịch bản `dstat` gồm nó), không đẩy lúc setup. Việc này không chạy NativE,
    nên không tải gì lên HF. Đây là file mới trong `native/`, không ghi đè file nào.
  - Phần dựng bảng và tính sha256 nằm trong một hàm ở `scripts/` (test được trên dữ liệu nhỏ); notebook chỉ gọi.
- Stem: `native_<ds>_dstat_seed<s>`, như các kịch bản khác. Không chạy trong việc này.

### 5.6 Tên trong bài (chốt điểm 1)

- Trong code: `no_depth`, `depth`, `depth_stats_only`; không đổi tên `depth`.
- Trong bài: không gọi `depth` là `fixed`. Bảng Feature-TransE xếp 2 × 2 theo đầu vào (hàng: có / không vector depth;
  cột: có / không 9 số); ô "vector depth, không 9 số" để trống. Dòng chú thích: Feature-TransE nối đặc trưng rồi đưa
  qua MLP, không có bước gộp; ô có cả hai nhận cùng đầu vào với `fixed` nhưng không cùng cơ chế.

### 5.7 Thứ tự chạy và giờ GPU (chốt điểm 5)

Chưa có `total_sec` thật của Feature-TransE trên MMSG (số đo duy nhất: 7,6 giây/epoch trên FB15k-237-IMG, 25/11).
Ước lượng theo bàn giao (0,13 giờ mỗi lần ở hai bộ VRD, 0,6 giờ ở VG), khoảng 8 lần tune mỗi biến thể:

| Thứ tự | Việc | Số lần | Ước lượng |
|---|---|---|---|
| 1 | Spatial-VRD-Trans: tune 3 biến thể, rồi chính thức 3 seed | ~24 + 9 | ~4,3 giờ |
| 2 | Spatial-VRD: như trên | ~24 + 9 | ~4,3 giờ |
| 3 | Spatial-VG: tune 3 biến thể, chính thức 1 seed | ~24 + 3 | ~16 giờ |
| sau | MMKG, cùng đợt P4.1 | | ~20 giờ trở lên |

Tổng MMSG khoảng 25 giờ (con số 7–9 giờ trước đây chỉ tính `depth_stats_only`; `no_depth` và `depth` của
Feature-TransE cũng chưa được tune theo giao thức). Sau lần tune đầu trên VRD-Trans, tính lại bảng từ `total_sec` thật
và ghi vào P4.0. NativE `dstat` chờ máy tune của NativE.

## 6. Luật đọc (đặt trước, người dùng duyệt 28/11/2026, trước mọi lần chạy)

Phán quyết từng cặp trên từng bộ theo luật E3 (`e3_summary.verdict`: ngưỡng 0,003, mọi seed cùng dấu, khoảng tin cậy
bootstrap của từng seed không chứa 0; 1 seed: |Δ| > 0,003 và khoảng tin cậy không chứa 0). Kết luận chỉ xét **Spatial-VRD
và Spatial-VRD-Trans** (3 seed); Spatial-VG (1 seed) chỉ báo phán quyết, như `read_c3` của GeometryMMKG.

**+Dstat − Control (`depth_stats_only` − `no_depth`), mục 3.2 điểm 4 nói rõ thêm:**
- Hai bộ đều "có" → C3 có thêm Feature-TransE.
- Có bộ nào "có (âm)" → 9 số làm Feature-TransE kém đi; bài ghi C3 chỉ cho GeometryMMKG, báo nguyên trạng.
- Còn lại ("bằng", "không rõ", một bộ "có" một bộ không) → không bác bỏ C3, báo nguyên trạng (lý do khả dĩ: cách cấp ở
  tầng dữ liệu, 9 số cạnh 768 chiều).

**Vector depth khi đã có 9 số (`depth` − `depth_stats_only`), thêm mới:**
- Hai bộ đều "có" → bài ghi vector depth giúp Feature-TransE; vế "vector depth không giúp" của C3 không mở rộng sang họ
  này.
- Còn lại → vế đó không bị bác bỏ.

**NativE +Dstat** (khi chạy, phiên khác): cùng luật cho cặp `dstat` − `control`, chỉ trên Spatial-VRD-Trans, nên một bộ
"có" là đủ cho nhánh "có".

## 7. Test (viết trước, thấy fail rồi mới code)

- `tests/test_feature_transe.py`:
  - `FeatureTransE(…, use_depth=False, depth_stats_dim=9)` dựng được, `uses_depth_stats`, số tham số đúng công thức
    (1.959.936 với 237 quan hệ, 768 chiều); `no_depth` và `depth` không có số độ sâu giữ đúng 1.953.024 / 2.542.848.
  - `forward_fusion` của bản này đọc `geo` (đổi `geo` thì đổi đầu ra), bỏ qua depth (đổi depth không đổi đầu ra), từ
    chối `geo` thiếu / sai kích thước; `depth_stats_dim < 0` vẫn bị từ chối. Thay test "no_depth must not take depth
    statistics" cho đúng hành vi mới.
  - CLI: `--variant depth_stats_only` được nhận; `depth_stats` giữ `auto`.
  - Chạy trọn trên bộ nhỏ tên scene graph: stem `feature-transe_Spatial-VRD_depth_stats_only_dstat_seed42`,
    `model_kwargs` có `use_depth False`, `depth_stats_dim 9`.
  - Trên bộ nhỏ tên MMKG (hoặc `--depth-stats none`): `SystemExit` với thông điệp nêu thiếu số độ sâu.
- `tests/test_train_cli.py`: lựa chọn `--variant` thêm `depth_stats_only`; GeometryMMKG không đổi.
- Hàm dựng tên / lệnh tune (mục 5.2): với `geometry` ra đúng chuỗi ô Tune hiện tại; với `feature_transe` stem trùng tên
  `train.py` ghi (gồm trường hợp tag `base`).
- `tests/test_e3_cells.py`: mặc định `geometry` cho ra đúng `CELLS`, stem, `train_args`, `source_dir`, `cell_record`
  (không có khoá `model`) như trước; với `feature_transe`: ô / seed theo bảng 5.3, `--model feature_transe` trong lệnh,
  stem bỏ tag `base`, `cell_record` có `model`.
- `tests/test_e3_summary.py`: GeometryMMKG không đổi; Feature-TransE: cặp và nhóm ảnh đúng, mọi nhánh của luật mục 6
  (hai bộ "có"; một bộ "có (âm)"; "bằng" / "không rõ" / lẫn; cặp vector "có" hai bộ / không).
- Hàm dựng bảng NativE (mục 5.5) trên dữ liệu nhỏ: `[N, k + 9]`, cột đầu giống hệt RGB, 9 cột cuối bằng
  `load_depth_stats`, dòng thiếu ảnh = `[fill_rgb; 0]`. Phần kiểm: qua khi đầu vào và các số tham chiếu khớp; trượt khi
  sha256 một đầu vào sai, khi một số đếm sai, khi một trung bình / độ lệch chuẩn lệch quá dung sai; lệch nhỏ hơn dung
  sai (cỡ một ulp) vẫn qua.
- Cả bộ `pytest` xanh trước khi báo xong.

## 8. Ghi vào RESEARCH_PLAN (sau khi code xong, trước khi chạy)

- Mục 3.2 điểm 4: luật đọc mục 6 (phạm vi bộ, các nhánh, cặp vector).
- P3.1: biến thể `depth_stats_only` đã có trong code; Feature-TransE đã vào notebook tune và E3 (bỏ dòng "Còn làm"); tên
  trong bài (mục 5.6).
- P3 bảng tên (dòng 7): Feature-TransE / +D / +D+Dstat / +Dstat.
- P3.0d: `native.py` có `control` / `dmean` / `dstat` (`dstat` chỉ Spatial-VRD-Trans); `dconcat` đã xoá.
- P4.0: Feature-TransE trên MMSG khoảng 25 giờ cho cả ba biến thể (thay 7–9 giờ); thứ tự chạy mục 5.7.
- Không đụng đoạn MoMoK.

## 9. Để lại cho người viết code

- Cách mã hoá biến thể trong `FT_VARIANTS` (mục 5.1).
- Module chứa hàm dựng tên / lệnh tune (mục 5.2) và hàm dựng bảng NativE (mục 5.5); tên hàm.
- Giao diện ô chọn mô hình (dropdown hay radio), câu chữ chú thích trong notebook.
- Tên khoá, thứ tự cột trong bảng tổng hợp của Feature-TransE, miễn đủ thông tin như bảng E3.
