# Tune baseline NativE, SNAG, MoMoK (tiêu chí 5) — thiết kế

Ngày: 03/12/2026. Thuộc RESEARCH_PLAN mục 3.2, P3 (tiêu chí 2, 3, 5, 6), P3.0a, P3.3, P3.6, P4.0, P6.0 (E5, C2).
Trạng thái: **người dùng duyệt 03/12/2026** (cả các quyết định ở mục 10 và luật đọc ở mục 6). Trục tune do người dùng
chọn trong phiên 03/12/2026: **lr × margin** cho NativE và SNAG, **lr × `mu`** cho MoMoK (mục 4).

## 1. Mục đích

Δdepth của baseline (E5) chỉ đáng tin khi baseline được tune công bằng như GeometryMMKG: cùng số cấu hình, cùng luật
mở rộng biên và luật hội tụ, chọn trên valid, test đúng một lần, xuất phát từ config gốc của tác giả (tiêu chí 5).
Hiện chưa baseline nào được tune: mới có các lần chạy config gốc (NativE FB15k-237-IMG, MoMoK FB15k-237-IMG / MKG-Y /
VRD-Trans) và các lần kiểm tra tái lập. Thiết kế này lấp phần còn thiếu để tune và chạy chính thức ba baseline có
Δdepth: NativE, SNAG, MoMoK.

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- Lưới, thang mở rộng biên và luật chọn cấu hình cho từng baseline (mục 5.2, 5.4).
- Ngân sách epoch cho mọi cặp (baseline, bộ dữ liệu), theo cùng một luật, chốt từ lần chạy config gốc trên v0 trước khi
  tune (mục 5.3); chạy các lần config gốc còn thiếu.
- Test đúng một lần cho mỗi lần chạy được dùng (mục 5.5); chạy chính thức seed 43 / 44 (mục 5.6).
- Cùng luật bằng điểm nửa hạng cho NativE và SNAG, và chấm valid theo lô (quyết định (f) ngày 25/11/2026) (mục 5.7).
- Máy chạy trên Molab: notebook cho từng baseline, có mục Tune và mục Chính thức, bỏ qua lần chạy đã có trên HF (mục 5.9).
- Tổng hợp và phán quyết theo luật đọc đặt trước (mục 6).

**Không làm (không tự thêm)**
- Không tune MKGformer, CMR (chỉ chạy config gốc, quyết định (c2) ngày 25/11/2026), Feature-TransE (đã có máy tune chung
  với GeometryMMKG).
- Không tune ở ô inductive (FB15K-237-ind, Spatial-VRD): baseline có embedding ID chạy config gốc, 1 seed (P3). Các lần
  chạy đó không thuộc thiết kế này; notebook làm ở đây chỉ cần không cản việc thêm chúng sau.
- Không thêm kịch bản: NativE = Control / +D mean / +Dstat (chỉ VRD-Trans); SNAG, MoMoK = Control / +D mean (mục 3.2).
  Không chạy lại +D concat.
- Không tune trên Spatial-VG (baseline transductive không chạy VG).
- Không thêm chạy tiếp khi bị ngắt cho NativE và SNAG; mọi lần chạy phải vừa một phiên Molab (12 giờ, mục 5.3).

**Phải tránh**
- Sửa kiến trúc baseline (P3): mọi thay đổi chỉ thuộc loại được phép (nạp dữ liệu, giao thức đánh giá, chọn checkpoint,
  seed, cờ có sẵn), ghi vào `baselines/PROVENANCE.md` và diff.
- Để test ảnh hưởng tới bất kỳ lựa chọn nào (cấu hình, epoch, checkpoint, ngân sách).
- Đổi đường đi mặc định của GeometryMMKG, Feature-TransE, hay các lần chạy cũ của baseline (kết quả cũ phải tính lại ra
  đúng số).

## 3. Hiện trạng (đọc code và kết quả ngày 03/12/2026)

- **Tham số dùng được, không sửa code:** NativE `run_adv_wgan_gp.py`: `-learning_rate`, `-margin`, `-dim`, `-neg_num`,
  `-mu`, `-lrg`, `-adv_temp` (không có dropout). SNAG `run_mmkgc.py`: thêm `-noise_ratio`, `-mask_ratio`. MoMoK
  `train.py`: `--lr`, `--mu`, `--weight_decay`, `--dim`, `--batch_size`; **`--dropout` được khai báo nhưng mô hình không
  dùng** (`RelMoE` gắn cứng dropout 0,2), nên không tune được dropout.
- **lr không đổi theo epoch ở cả ba:** NativE và SNAG dùng Adam không có lịch lr (`lr_decay` chỉ áp cho Adagrad), MoMoK
  `ExponentialLR` với gamma 1,0. Vì vậy một lần chạy B epoch đúng là B epoch đầu của lần chạy dài hơn cùng seed (trừ phần
  ngẫu nhiên của GPU), và luật ngân sách epoch của MoMoK áp được cho cả ba.
- **Config gốc:** NativE `run_mkgy.sh`: dim 250, margin 4, batch 1024, neg 128, lr 1e-4, lrg 1e-4, mu 1e-4, 1000 epoch.
  SNAG `run_base.sh` với lệnh MKG-Y của tác giả: dim 128, margin 12, batch 1024, neg 32, lr 1e-4, noise 0,2, mask 0,7,
  1 lớp, 2 head, 8000 epoch, dừng sớm sau 10 lần đánh giá không tăng (script không truyền `-lrg`, nên lrg = mặc định
  1e-3). MoMoK README MKG-Y: lr 5e-4, mu 1e-4, dim 300, 2000 epoch, batch 1024.
- **Lần chạy config gốc trên v0 đã có:**

  | Baseline, bộ | Đánh giá valid | Valid tốt nhất | E (cách đỉnh ≤ 0,002) | B theo luật |
  |---|---|---|---|---|
  | NativE FB15k-237-IMG Control | mỗi 50 epoch | 0,3400 ở epoch 499 (0,3400 cả ở 149) | 149 | **500** |
  | NativE FB15k-237-IMG +D mean | mỗi 50 | epoch 249 | (không dùng: B lấy từ Control) | — |
  | MoMoK FB15k-237-IMG Control | mỗi 100 | 0,3631 ở 600 | 500 | **1000** (đã chốt 27/11) |
  | MoMoK MKG-Y Control (lần 5, 4000 epoch) | mỗi 100 | 0,3492 ở 2000 | 1900 | **4000** (03/12) |
  | MoMoK VRD-Trans Control | mỗi 100 | 0,3423 ở 1300 | chờ lần 7 | chờ lần 7 |

  Thiếu: NativE MKG-Y và VRD-Trans; SNAG cả ba bộ. Tham khảo: SNAG MKG-Y với đặc trưng của tác giả, `select_on=valid`
  (03/12/2026): valid tốt nhất 0,3661 ở epoch 1699, dừng sớm ở 2699, E = 1199; test MRR 0,3885 (bài báo 0,395).
- **Luật bằng điểm:** `ValidSelector.py` (code của mình, giống hệt nhau trong NativE và SNAG) và rank test C++ vẫn chỉ
  đếm ứng viên điểm cao hơn. MoMoK đã dùng nửa hạng (`get_protocol_metrics`).
- **Chấm valid:** `ValidSelector.evaluate` gọi `model.predict` cho từng bộ ba (mỗi lần valid 59–186 giây).
- **Test trong lần chạy:** cả ba script chấm test ngay cuối mỗi lần chạy.
- **Notebook:** `notebooks/native.py` chạy một cấu hình nhập tay cho từng kịch bản; `notebooks/momok.py` chạy một hàng
  đợi cố định trong `scripts/momok_molab_run.sh`; SNAG chỉ có notebook tái lập MKG-Y. Máy tune của GeometryMMKG
  (`scripts/model_runs.py`, `scripts/tune_summary.py`) gắn với `train.py` và trục lr × dropout.
- **Checkpoint:** NativE lưu cả bảng đặc trưng đóng băng (FB15k-237-IMG 125 MB, Spatial-VRD 770 MB mỗi file).

## 4. Các cách đã xét

**Trục tune thứ hai** (cùng lr, 6 cấu hình = 3 lr × 2 giá trị như GeometryMMKG):
1. lr × margin cho NativE và SNAG, lr × dropout cho MoMoK. Margin là siêu tham số chính của họ RotatE, hai tác giả đặt
   rất khác nhau (4 và 12). **Người dùng chọn cách này (03/12/2026).** Khi đọc code thấy MoMoK không dùng `--dropout`
   (mục 3), người dùng chọn **lr × `mu`** cho MoMoK: lệnh README của tác giả đặt riêng đúng lr, mu và dim, tức tác giả coi
   mu là siêu tham số chỉnh theo dataset. (Phương án thay thế `weight_decay` bị loại: tác giả không dùng, và trên bảng
   embedding lớn dễ kéo về 0.)
2. lr × "núm chống học thuộc" riêng của mỗi mô hình (tỉ lệ che của SNAG, dropout của MoMoK; NativE không có, vẫn phải
   dùng margin). Gần tinh thần lr × dropout của GeometryMMKG hơn nhưng không đồng nhất, và MoMoK không có dropout dùng được.
3. Chỉ lr, 6 giá trị. Đồng nhất nhưng không có trục thứ hai như GeometryMMKG.

**Máy chạy** (đề xuất của người viết):
- (a) Mỗi notebook tự viết lưới và luật: lặp code, dễ lệch luật giữa các baseline.
- (b) **Một module chung** giữ lưới, thang, ngân sách, luật chọn / biên / hội tụ, cách đặt tên và chỗ lưu; mỗi baseline
  giữ notebook riêng (như hiện nay: `native.py`, `momok.py`, thêm `snag.py`) gọi module đó. **Chọn cách này:** một chỗ cho
  luật, notebook vẫn theo cách cài đặt riêng của từng baseline.
- (c) Một notebook chung cho cả ba: phải gộp ba cách cài đặt môi trường (lib C++ của NativE / SNAG, clone MoMoK) vào một
  chỗ, rối và khó chạy lại một baseline.

## 5. Thiết kế

### 5.1. Ô tune

Mỗi ô = (baseline, bộ dữ liệu, kịch bản), tune riêng (như "tune riêng từng biến thể" của GeometryMMKG):

| Baseline | FB15k-237-IMG | MKG-Y | Spatial-VRD-Trans | Số ô |
|---|---|---|---|---|
| NativE | Control, +D mean | Control, +D mean | Control, +D mean, +Dstat | 7 |
| SNAG | Control, +D mean | Control, +D mean | Control, +D mean | 6 |
| MoMoK | Control, +D mean | Control, +D mean | Control, +D mean | 6 |

Seed 42 cho mọi lần tune. Tên kịch bản trong file: `control`, `dmean`, `dstat` (như `notebooks/native.py`).

### 5.2. Lưới và thang

| Baseline | Trục 1: lr (lưới gốc; thang) | Trục 2 (lưới gốc; thang) | Cố định = config gốc |
|---|---|---|---|
| NativE | {3e-5, 1e-4, 3e-4}; thang {3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3} | margin {4, 8}; thang {1, 2, 4, 8, 16, 32} | dim 250, batch 1024, neg 128, mu 1e-4, adv_temp mặc định |
| SNAG | {3e-5, 1e-4, 3e-4}; thang như NativE | margin {12, 24}; thang {3, 6, 12, 24, 48, 96} | lệnh MKG-Y của tác giả (mục 3), dừng sớm 10 lần đánh giá |
| MoMoK | {1,5e-4, 5e-4, 1,5e-3}; thang {1,5e-5, 5e-5, 1,5e-4, 5e-4, 1,5e-3, 5e-3, 1,5e-2} | mu {1e-4, 1e-3}; thang {1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1} | dim 300, batch 1024, các tham số khác của README |

- Lưới gốc luôn chứa config gốc (lr và giá trị trục 2 của tác giả). Thang lr của NativE / SNAG là thang của GeometryMMKG
  nới thêm một bậc dưới; thang lr của MoMoK là cùng nhịp ×3 / ×3,33 quanh 5e-4 (5e-4 không nằm trên thang chung).
- Giá trị thứ hai của trục 2 là một bậc phía trên giá trị của tác giả; chiều ngược lại do luật mở rộng biên lo (mục 5.4).
  Thang mỗi hướng đủ 2 bậc ngoài lưới gốc.
- SNAG trên FB15k-237-IMG và VRD-Trans dùng lệnh MKG-Y của tác giả với `-use_pool 0` (tên không chứa "MKG", P3.0d).
  MoMoK dùng tên dataset nhánh `FB15K-237` như hiện nay (`prepare_momok_data.py`).

### 5.3. Ngân sách epoch

- **Luật (của MoMoK, 27/11/2026, áp cho cả ba):** B = giá trị nhỏ nhất trong {500, 1000, 2000, 4000, 8000} sao cho
  B ≥ 1,5 × E, với E là lần đánh giá đầu tiên mà valid MRR của lần chạy config gốc (Control, seed 42, v0) cách valid tốt
  nhất của nó không quá 0,002. Chỉ áp khi lần chạy đó đã hội tụ (epoch tốt nhất ngoài 10% cuối, hoặc đã dừng sớm). Một
  B cho mọi kịch bản của cùng (baseline, bộ dữ liệu).
- **SNAG giữ dừng sớm của tác giả** (10 lần đánh giá valid không tăng, mỗi 100 epoch): B là trần epoch, lần chạy có thể
  dừng trước.
- **Khoảng đánh giá valid:** NativE mỗi 50 epoch (như các lần đã chạy), SNAG và MoMoK mỗi 100 (nhịp của tác giả).
- **Lần chạy config gốc còn thiếu (chạy trước mọi lần tune):** NativE MKG-Y và VRD-Trans (1000 epoch); SNAG FB15k-237-IMG,
  MKG-Y, VRD-Trans; MoMoK VRD-Trans (lần 7, đã xếp hàng). Các lần này cũng là điểm lưới config gốc của ô Control (mục
  5.8), nên chạy bằng cờ bỏ test và lưu checkpoint như lần tune (mục 5.5).
- **Trần của lần config gốc SNAG:** 8000 của tác giả nếu ước lượng (giây/epoch đo được sau khi có chấm valid theo lô,
  cộng thời gian valid) vừa khoảng 11 giờ; không thì giá trị lớn nhất trong thang vừa (FB15k-237-IMG khoảng 7,6
  giây/epoch nên 8000 epoch khoảng 17 giờ, dự kiến trần 4000). Tới trần mà chưa dừng sớm: nếu epoch tốt nhất ngoài 10% cuối
  thì vẫn áp luật B như thường; nếu nằm trong 10% cuối thì B = trần đã chạy, ghi là cận dưới (SNAG không chạy tiếp được).
- B của từng cặp ghi vào RESEARCH_PLAN P4.0 trước lần tune đầu tiên của cặp đó.
- **Giới hạn phiên:** lần chạy nào ước lượng vượt khoảng 11 giờ thì báo trước khi chạy (không lặng lẽ cắt).

### 5.4. Chọn cấu hình, mở rộng biên, hội tụ

Như GeometryMMKG (P2.10, quyết định 20/11/2026), áp cho từng ô:
- **Chọn:** valid MRR cao nhất (nửa hạng). Bằng nhau thì lấy lr nhỏ hơn, rồi trục 2 nhỏ hơn.
- **Mở rộng biên:** cấu hình chọn nằm ở biên của khoảng đã thử theo một trục thì thêm điểm một bậc ra ngoài theo trục đó
  (trục kia giữ giá trị đã chọn), lặp tới khi nằm bên trong, tối đa 2 bậc ngoài lưới gốc mỗi hướng. Margin và mu không có
  biên tự nhiên trong thang.
- **Hội tụ:** epoch tốt nhất của cấu hình chọn nằm trong 10% cuối của B (và, với SNAG, chưa dừng sớm) thì chạy lại cấu
  hình đó với 2B, một lần; chọn trên mọi lần chạy. Lần chạy lại mang hậu tố `-ep<epochs>` như GeometryMMKG.
- Mọi điểm thêm chỉ nhìn valid.

### 5.5. Test đúng một lần

- **Lần tune không chấm test.** Thêm cờ (loại "giao thức đánh giá") để bỏ phần chấm test cuối lần chạy, và lưu
  checkpoint của epoch valid tốt nhất. Checkpoint chỉ giữ tham số học được (bảng đặc trưng đóng băng dựng lại từ dữ liệu
  khi nạp), để file nhỏ.
- **Seed 42 chính thức = lần tune của cấu hình được chọn** (quyết định (c1), 25/11/2026): khi lựa chọn của ô đã cuối
  cùng (sau mở rộng biên và hội tụ), nạp checkpoint đó, chấm test một lần, ghi rank. Thêm cờ chỉ-chấm-test (nạp checkpoint,
  không train).
- Checkpoint của các cấu hình không được chọn xoá hẳn khỏi HF sau khi lựa chọn của ô là cuối cùng (như `cmr_hf.prune`),
  để không chạm giới hạn lưu trữ private.

### 5.6. Chạy chính thức

- Seed 43 và 44 trên FB15k-237-IMG và VRD-Trans, cấu hình đã chọn, số epoch = số epoch của lần tune được chọn (B, hoặc 2B
  nếu đã chạy lại theo luật hội tụ), như E3. MKG-Y chỉ seed 42 (mục 4.8 của plan).
- Lần chạy chính thức chọn checkpoint theo valid và chấm test một lần ở cuối (không cần cờ bỏ test).

### 5.7. Luật bằng điểm và chấm valid theo lô

- **Nửa hạng cho NativE và SNAG:** `ValidSelector` tính rank = 1 + số ứng viên điểm tốt hơn + ½ số ứng viên bằng điểm
  (như mục "Luật bằng điểm" ở P3). Rank test cũng tính bằng chính bộ chấm Python này trên `test2id.txt` từ trọng số đã
  chọn; rank C++ giữ làm số đối chiếu (điểm liên tục nên phải trùng tới khoảng 1e-4 MRR; lệch hơn thì dừng và báo).
- **Chấm theo lô (f):** `ValidSelector` chấm nhiều câu hỏi trong một lần gọi `model.predict`. Rank phải giống hệt bản
  chấm từng câu (có test). Nếu lệch do số thực ở mức bằng điểm thì báo, không tự nới.
- Các lần chạy cũ được tái dùng (mục 5.8) phải có rank tính lại theo nửa hạng, hoặc chứng minh 0 bằng điểm.

### 5.8. Tái dùng lần chạy đã có

Một lần chạy cũ được tính là điểm lưới (config gốc) của ô nếu: cùng dữ liệu v0, cùng lệnh trừ số epoch, seed 42, và
epoch valid tốt nhất ≤ B (lr không đổi nên checkpoint chọn trong B epoch đầu là cùng một checkpoint). Khi đó:
- NativE FB15k-237-IMG Control (best 499) và +D mean (best 249), B = 500: tái dùng. Valid đã tính theo luật cũ: tính lại
  từ checkpoint trên HF theo nửa hạng (valid và test); nếu thứ tự hay epoch chọn đổi thì không tái dùng.
- MoMoK FB15k-237-IMG Control (lần 3, best 600 ≤ 1000) và MKG-Y Control (lần 5, best 2000 ≤ 4000): tái dùng; đã có rank
  test nửa hạng. Không có checkpoint, nên nếu ô chọn config gốc thì rank test sẵn có là seed 42 chính thức.
- Các lần này đã chấm test một lần ngay khi chạy (code cũ). Số test của chúng không được dùng cho lựa chọn nào; ghi rõ.

### 5.9. Code và notebook

- **Module chung** (tên do người làm chọn, ví dụ `scripts/baseline_tune.py`): lưới, thang, ngân sách B theo (baseline,
  bộ), luật chọn / biên / hội tụ, tên cấu hình (`lr<lr>-m<margin>` hoặc `lr<lr>-mu<mu>`), danh sách lần chạy còn thiếu
  so với HF. Dùng lại logic của `tune_summary.py` nếu tổng quát hoá được sang trục bất kỳ mà không đổi đầu ra của
  GeometryMMKG; nếu không, viết riêng.
- **Bản ghi mỗi lần chạy:** một file JSON (đường valid theo epoch, epoch tốt nhất, cấu hình, lệnh, commit, thời gian,
  có / không chấm test), để module tổng hợp đọc như nhau cho cả ba baseline.
- **Notebook:** `notebooks/native.py` thêm mục Tune và mục Chính thức; `notebooks/snag.py` mới (dữ liệu v0 qua
  `prepare_snag_data.py`, cài lib C++ như notebook tái lập); `notebooks/momok.py` + `scripts/momok_molab_run.sh` nhận hàng
  đợi tune / chính thức sinh từ module. Mỗi notebook: chọn bộ, kịch bản, chế độ (config gốc / lưới gốc / mở rộng biên /
  chính thức); bỏ qua lần chạy đã có trên HF; chạy ở nền như notebook hiện có (không chạy dài trong cell); đặt
  `PYTHONUNBUFFERED=1`.
- **Chỗ lưu trên HF** (`geometry-mmkg-results`): `<baseline>-tune/<bộ>/<kịch bản>/<cấu hình>/` (bản ghi JSON, log,
  checkpoint) và `<baseline>-e3/<bộ>/<kịch bản>/` (bản ghi ô như `e3_cell.json`, rank và metric test từng seed). Thư mục
  cũ `native/`, `momok/`, `snag/` giữ nguyên.
- **Baseline:** thay đổi trong `baselines/NativE`, `baselines/SNAG` (code vendored) và `baselines/patches/MoMoK.diff`;
  bảng thay đổi trong `baselines/PROVENANCE.md`.

### 5.10. Thời gian GPU (ước lượng, giờ)

Mỗi ô khoảng 8 lần tune (6 lưới gốc + khoảng 2 điểm biên), chưa tính chạy lại theo luật hội tụ. Thời gian mỗi lần lấy
từ số đo ở P4.0; B chưa biết thì lấy khoảng.

| Baseline | Config gốc còn thiếu | Tune | Chính thức (seed 43, 44) | Tổng |
|---|---|---|---|---|
| NativE | khoảng 4 | 100–145 | 25–35 | 130–185 |
| SNAG | khoảng 10–20 | 60–110 | 13–26 | 85–155 |
| MoMoK | 5 (lần 7) | 100–160 | 23–38 | 130–205 |
| **Tổng** | | | | **345–545 (khoảng 30–45 phiên Molab)** |

Tính lại sau khi có B thật và ghi vào P4.0.

### 5.11. Thứ tự

1. Code (mục 5.5, 5.7, 5.9) và test (mục 7).
2. Lần chạy config gốc còn thiếu; chốt B, ghi P4.0.
3. MKG-Y trước cho cả ba baseline (rẻ, kiểm máy chạy), rồi VRD-Trans, rồi FB15k-237-IMG.
4. Mỗi ô: lưới gốc → mở rộng biên → hội tụ → chấm test seed 42 → seed 43 / 44.
5. Tổng hợp, phán quyết (mục 6), ghi RESEARCH_PLAN.

## 6. Luật đọc (đặt trước mọi lần tune; người dùng duyệt 03/12/2026)

Phán quyết từng cặp trên từng bộ theo luật E3 (`e3_summary.verdict`: ngưỡng 0,003, mọi seed cùng dấu, khoảng tin cậy
bootstrap từng seed không chứa 0; 1 seed: |Δ| > 0,003 và khoảng tin cậy không chứa 0).

- **+D mean − Control trên MMKG (C2, "trên ít nhất 2 họ mô hình"):** với mỗi baseline, xét FB15k-237-IMG (3 seed) và
  MKG-Y (1 seed).
  - Có bộ "có" (dương) → depth giúp baseline đó trên bộ ấy; C2 viết lại cho đúng phạm vi, báo nguyên trạng.
  - Không bộ nào "có" (dương) và không bộ nào "chưa rõ" (tức mỗi bộ "bằng" hoặc "có (âm)") → C2 có thêm họ mô hình này;
    bộ "có (âm)" ghi riêng (depth làm baseline kém đi).
  - Còn lại (có bộ "chưa rõ", không bộ nào "có" dương) → không bác bỏ C2, báo nguyên trạng.
- **+D mean − Control trên VRD-Trans:** chỉ báo (C3 nói vector depth không giúp; lấy trung bình RGB với depth có thể làm
  loãng, ghi giới hạn như mục 3.2).
- **NativE +Dstat − Control trên VRD-Trans:** luật đã đặt ở mục 3.2 điểm 4, giữ nguyên.
- So sánh giữa các baseline, hay giữa baseline với GeometryMMKG, chỉ báo, không phán quyết.

## 7. Kiểm tra

- `ValidSelector`: nửa hạng (ca có bằng điểm dựng tay); chấm theo lô cho rank giống hệt chấm từng câu; rank test Python
  trùng rank C++ trên một mô hình nhỏ khi không có bằng điểm.
- Cờ bỏ test / chỉ-chấm-test của từng baseline: lần tune không tạo file test; nạp checkpoint rồi chấm cho đúng số của lần
  chạy liền (trên dữ liệu nhỏ, CPU nếu được).
- Checkpoint chỉ-tham-số-học-được nạp lại cho đúng điểm như mô hình gốc.
- Module chung: lưới gốc chứa config gốc; luật biên và hội tụ trên ca dựng tay (như test của `tune_summary.py`); luật B
  ra đúng các giá trị đã biết (NativE FB 500, MoMoK FB 1000, MoMoK MKG-Y 4000).
- Đường đi cũ: lệnh mặc định của các notebook / script cũ cho đúng lệnh như trước.
- `tests/test_momok_patch.py` vẫn qua.

## 8. Cập nhật RESEARCH_PLAN

P3 tiêu chí 3, 5, 6 (trạng thái), P3.0b (SNAG `select_on=valid` xong), P3.3 / P3.6 (máy tune), P4.0 (luật B áp cho
cả ba, B từng cặp, bảng giờ mới), mục 3.2 (luật đọc +D mean nếu được duyệt), E5.

## 9. Để lại cho người làm

Tên module và cờ; cách gói nhiều câu hỏi trong một lần `predict` (miễn rank giống hệt); cách lưu chỉ tham số học được;
cách sinh hàng đợi MoMoK từ module; bố cục giao diện notebook; script tổng hợp mục 6 (mở rộng `e3_summary.py` với
`--model` cho ba baseline, hay script riêng đọc `<baseline>-e3/`), miễn dùng đúng `e3_summary.verdict` và bootstrap ghép
cặp theo truy vấn như E3.

## 10. Các quyết định của người viết (người dùng duyệt 03/12/2026)

1. Lưới gốc trục 2 = {giá trị tác giả, một bậc trên}; thang margin nhân đôi, thang mu ×10, thang lr MoMoK quanh 5e-4.
2. Một B cho mọi kịch bản của cùng (baseline, bộ), lấy từ Control (như MoMoK).
3. SNAG giữ dừng sớm 10 lần đánh giá; lần config gốc SNAG dùng trần 8000 của tác giả nếu vừa một phiên, không thì trần
   nhỏ hơn trong thang (dự kiến 4000 trên FB15k-237-IMG).
4. Lần tune không chấm test, lưu checkpoint chỉ tham số học được; xoá checkpoint không được chọn.
5. Tái dùng lần chạy cũ khi epoch tốt nhất ≤ B (NativE FB15k Control / +D mean, MoMoK FB15k / MKG-Y Control).
6. Rank test của NativE / SNAG tính bằng bộ chấm Python nửa hạng, C++ chỉ để đối chiếu.
7. Luật đọc ở mục 6 (đặc biệt nhánh C2).
8. Máy chạy: module chung + notebook riêng mỗi baseline.
