# Hướng dẫn cho collaborator

Đọc file này trước khi sửa code. Mục tiêu: nắm được repo trong khoảng 30 phút, và không làm hỏng tính so sánh giữa các mô hình.

## 1. Đọc theo thứ tự

| # | File | Để biết |
|---|---|---|
| 1 | [RESEARCH_PLAN.md](RESEARCH_PLAN.md) | Câu hỏi nghiên cứu, thiết kế 2×2 (MMKG/MMSG × transductive/inductive), giao thức đánh giá (mục 4), danh sách task P0–P6 và trạng thái. **Đây là tài liệu chính**; task nào xong thì đánh dấu `[x]` ở đây. |
| 2 | [data/README.md](data/README.md) | Sáu bộ dữ liệu v0, repo HF, lệnh dựng lại dữ liệu và đặc trưng. |
| 3 | Code chính | `core/models/end_to_end.py` → `core/fusion/geometry_guided_fusion.py` → `core/models/evaluation.py` → `scripts/compute_metrics.py` |
| 4 | Baseline (khi cần) | [baselines/PROVENANCE.md](baselines/PROVENANCE.md) (mã gốc và mọi thay đổi), `notebooks/native.py`, `scripts/prepare_snag_data.py`, `scripts/patch_mkgformer.py` |

`experiment_results/` hiện chỉ có thống kê dữ liệu; chưa có kết quả thí nghiệm nào.

## 2. Bản đồ repo

```
core/
  data_engineering/fast_dataset.py   FastMMSGDataset (đặc trưng .pt), get_all_true_triplets
  features/encoders.py               encoder Text / RGB / Depth train end-to-end (không dùng để trích đặc trưng)
  fusion/geometry_guided_fusion.py   gate RGB–Depth + cross-attention với Text
  models/end_to_end.py               GeometryMMKGModel
  models/kg_reasoning.py             TransE scorer, JointLoss
  models/evaluation.py               đánh giá chung (head + tail, filtered), save_ranks
  reproducibility.py                 set_seed, seed_worker
notebooks/                           Marimo notebook chạy trên Molab (tải dữ liệu từ HF, tag v0)
  native.py                          NativE: Control / +D mean / +D concat trên 5 dataset
  native-db15k-sanity.py             tái lập số paper NativE trên DB15K (P3.0b)
  extract-vg-features.py             trích đặc trưng Spatial-VG
scripts/
  train.py                           train GeometryMMKG local (Spatial-VRD)
  compute_metrics.py                 NGUỒN DUY NHẤT của số liệu báo cáo
  build_fb15k237_img.py, build_fb15k237_ind.py, build_mkgy.py                 dựng dữ liệu MMKG
  build_vrd_relation_review.py, clean_splits.py, make_transductive_split.py   dựng dữ liệu scene graph
  extract_features.py, feature_quality.py                                    đặc trưng và kiểm tra chất lượng
  prepare_snag_data.py               dữ liệu cho SNAG (tầng dữ liệu, kể cả missing.json)
  patch_mkgformer.py                 patch submodule MKGformer lúc chạy
baselines/
  NativE/, SNAG/                     mã gốc của tác giả + thay đổi được phép (baselines/PROVENANCE.md, patches/)
  MKGformer/                         git submodule (upstream zjunlp), KHÔNG sửa trực tiếp
tests/                               test_evaluation.py, test_valid_selector.py
data/                                gitignored, trừ data/README.md (tải từ HF)
ZipDepth/                            mô hình ước lượng depth dùng để trích đặc trưng depth
```

## 3. Bắt đầu

```bash
git clone --recurse-submodules https://github.com/callmezuy/Geometry-MMKG.git
cd Geometry-MMKG
pip install -r requirements.txt
python tests/test_evaluation.py && python tests/test_valid_selector.py
```

Dữ liệu: notebook tự tải về bằng `snapshot_download`. Để chạy local, tải repo HF vào `data/<tên>/` (bảng trong `data/README.md`). Muốn số liệu tái lập được thì ghim `revision="v0"`.

Notebook trên Molab tải code từ GitHub `main`, nên **code chỉ có tác dụng trên Molab sau khi đã push**.

## 4. Quy tắc bắt buộc (giữ tính so sánh)

Mọi mô hình (GeometryMMKG, NativE, SNAG, MKGformer, baseline mới) phải theo đúng các quy tắc sau:

1. **Đánh giá:** filtered link prediction, xếp hạng **cả head lẫn tail** trên **toàn bộ** entity, `type_constrain=False`. Luật bằng điểm (quyết định 27/11/2026; mô hình nào đã áp thì xem `RESEARCH_PLAN.md` P3 "Luật bằng điểm": NativE / SNAG trong code từ 03/12/2026, MoMoK và CMR đã áp, GeometryMMKG và MKGformer chưa): rank = 1 + số ứng viên điểm *tốt hơn* + ½ số ứng viên *bằng điểm* (đáp án đúng khác đã lọc, không tính). Filter set gồm train ∪ valid ∪ test.
2. **Chọn checkpoint theo MRR trên valid; test chỉ chạy đúng một lần.** NativE/SNAG: `-select_on valid` (mặc định). `-select_on original` chỉ dùng khi kiểm tra lại số của paper gốc (P3.0b).
3. **Số liệu báo cáo chỉ lấy từ `scripts/compute_metrics.py`** chạy trên file rank CSV (`h_id,r_id,t_id,rank_head,rank_tail`), không lấy số in trong log.
   - GeometryMMKG: `save_ranks()` (notebook đã có sẵn).
   - NativE/SNAG: `-rank_file=<path>`.
   - MKGformer: biến môi trường `MKG_RANK_FILE` (sau `patch_mkgformer.py`).
   ```bash
   python scripts/compute_metrics.py --data data/Spatial-VRD \
       --ranks full=ranks_full.csv nodepth=ranks_nodepth.csv --reference nodepth --by-relation
   ```
4. **Δdepth** = (có depth) − (không depth) **trong cùng một mô hình và cùng thiết lập**, báo kèm khoảng tin cậy bootstrap (`--reference`). Không so depth giữa các mô hình khác nhau.
5. **Seed:** 42 cho mọi lần chạy (`core.reproducibility.set_seed`); cấu hình chính chạy 3 seed.
6. **Baseline giữ đúng kiến trúc gốc, không sửa code kiến trúc** (lớp, pooling, fusion, expert, hàm score, khởi tạo embedding, kể cả số chiều gắn cứng). Chỉ được sửa ngoài kiến trúc: nạp dữ liệu, đánh giá và ghi rank, chọn checkpoint theo valid, seed, lỗi tương thích thư viện; mỗi thay đổi ghi diff vào phụ lục. Depth và thực thể thiếu ảnh chỉ xử lý ở tầng dữ liệu. Chi tiết: `RESEARCH_PLAN.md` P3.0.
7. **Tên baseline:** `SNAG` (gốc) / `SNAG+D(mean)`, `SNAG+D(concat)` (depth trung bình hoặc nối với RGB rồi đưa vào ô ảnh, kiến trúc giữ nguyên). NativE, MoMoK đặt tên tương tự. Không có bản feature-only.

## 5. Bẫy thường gặp

- **Thứ tự cột khác nhau:** `train.txt` là `h \t r \t t`, còn `train2id.txt` (OpenKE) là `h \t t \t r`. Dòng đầu của cả hai là số dòng.
- **VRD/VG là inductive:** 100% entity ở valid/test không có trong train (chia theo ảnh). Các mô hình học embedding theo ID (NativE, SNAG, MoMoK) chạy nguyên bản: entity chưa thấy giữ embedding ID ngẫu nhiên, chỉ phần đặc trưng mang thông tin, nên số thấp là đúng bản chất. Không viết bản feature-only (sửa kiến trúc). Không chạy các mô hình này trên Spatial-VG.
- **Spatial-VG lấy từ VG150-curated `no_part_whole`**, không phải VG150 chuẩn; có 1,44M entity, mỗi file `.pt` khoảng 4,4 GB, cần nạp bằng `torch.load(..., mmap=True)`.
- **SNAG trên dữ liệu của mình:** chuẩn bị bằng `scripts/prepare_snag_data.py`. Tên dataset không chứa `MKG` thì truyền `-use_pool 0`. Tên chứa `MKG` (ví dụ `MKG-Y-v0`) thì code gốc đọc `missing.json`; script đã tạo khoá cho tên đó từ mặt nạ ảnh của mình, cùng định dạng với file của tác giả. Không sửa code để bỏ qua.
- **`baselines/MKGformer` là submodule:** thay đổi chỉ qua `scripts/patch_mkgformer.py`. Không commit con trỏ submodule bị "dirty".
- **PyTorch ≥ 2.6:** khi `torch.load` file chứa object pickle, cần thêm `weights_only=False`.
- **Marimo:** tên biến không được trùng giữa các cell; biến cục bộ trong cell đặt tên bắt đầu bằng `_`.

## 6. Quy ước làm việc

- Dùng **đường dẫn tương đối** trong mọi script.
- **Không ghi đè dữ liệu gốc:** script làm sạch ghi ra `--dst` khác `--src`. Dữ liệu thay đổi thì đẩy lên HF kèm tag phiên bản mới, rồi cập nhật `data/README.md`.
- Sửa code đánh giá hoặc baseline thì phải chạy lại hai file test. Thêm baseline mới thì phải ghi file rank theo đúng định dạng ở mục 4.
- Trước khi push: liệt kê thay đổi trong commit để người khác review. Commit message ghi rõ task (P1.x, P3.x…), và cập nhật trạng thái trong `RESEARCH_PLAN.md`.

## 7. Chạy baseline Feature-TransE +Dstat trên Molab

Việc cần chạy: Feature-TransE trên **Spatial-VRD-Trans** và **Spatial-VRD**, mỗi bộ 3 biến thể. Mỗi biến thể tune trên valid, rồi chạy chính thức trên test với 3 seed, đúng giao thức của mô hình chính. Mọi thao tác làm bằng nút bấm trong notebook `notebooks/geometry.py`, không cần sửa code. Thiết kế: [docs/superpowers/specs/2026-11-28-baseline-dstat-design.md](docs/superpowers/specs/2026-11-28-baseline-dstat-design.md).

| Biến thể | Đầu vào |
|---|---|
| `no_depth` | text + RGB (Control) |
| `depth` | text + RGB + vector depth + 9 số thống kê depth |
| `depth_stats_only` | text + RGB + 9 số thống kê depth, không có vector depth (+Dstat) |

Kết quả tự đẩy lên repo HF `callmezuy/geometry-mmkg-results`:
- phần tune vào `feature-transe-tune/<dataset>/`;
- phần chạy chính thức vào `feature-transe-e3/<dataset>/`.

Hai thư mục này tách khỏi kết quả của mô hình chính (`geometry-*`), nên chạy song song với người khác không ghi đè lên nhau.

### 7.1 Chuẩn bị

1. Mở `notebooks/geometry.py` trên Molab, **bằng phiên notebook của riêng bạn**. Một notebook chỉ chạy một ô tại một thời điểm, nên dùng chung phiên với người đang chạy mô hình chính thì hai bên phải chờ nhau. Chọn máy có GPU.
2. Ô đầu tiên tự clone (hoặc `git pull`) repo từ GitHub `main`. Dòng in ra `Geometry-MMKG code at commit ...` phải là commit `30dc60a` hoặc mới hơn.
3. Ô **"HF token (quyền write)"**: dán token có quyền write vào `callmezuy/geometry-mmkg-results` (xin chủ repo), rồi nhấn **Enter**. Token chỉ nằm trong bộ nhớ kernel, không ghi vào file. Không gửi token qua chat công khai, không dán vào code.
4. Ô **"Đẩy trạng thái dở dang lên HF tối đa mỗi N phút"**: giữ mặc định 10.
5. **Dataset** = `Spatial-VRD-Trans` (làm bộ này trước). Đợi ô dữ liệu tải xong; bảng kích thước in ra phải có `ent_depth_stats.pt`.
6. **Mô hình** = **Feature-TransE**. Tiêu đề ô Tune và ô E3 phải đổi thành "mô hình **Feature-TransE**". Thiếu bước này là chạy nhầm GeometryMMKG.

### 7.2 Tune (chỉ valid, seed 42)

1. Ô **Tune**: "Biến thể tune" tự chọn đủ 3 biến thể. Giữ nguyên LR `1e-4,3e-4,1e-3` và dropout `0.1,0.3`.
2. Chế độ **"Lưới gốc"** → bấm **▶ Chạy tune (P2.10)**. Notebook chạy 3 biến thể × 6 điểm = 18 lần.
3. Xong thì đổi chế độ sang **"Mở rộng biên"** → bấm lại. Notebook tự thêm điểm ở biên lưới, hoặc chạy lại với gấp đôi số epoch theo luật hội tụ, lặp tới khi in ra `0 point(s)` / "Không còn điểm nào cần chạy."
4. Bị ngắt giữa chừng (hết phiên, mất kết nối) thì chỉ cần bấm lại đúng nút đó. Điểm đã có kết quả trên HF được bỏ qua; lần chạy dở thì tải trạng thái về và chạy tiếp.

### 7.3 Chạy chính thức (test, 3 seed)

1. Ô **E3**: "Ô" tự chọn `no_depth`, `depth`, `depth_stats_only`; "Seed" là 42, 43, 44. Giữ nguyên, bấm **▶ Chạy E3**.
2. Seed 42 chạy trước và phải lặp lại đúng lần tune: cùng epoch tốt nhất, MRR valid lệch không quá 0,0005. Đạt thì mới đánh giá test, rồi mới chạy seed 43, 44.
3. Gặp **"chưa tune xong, bỏ qua"** thì quay lại 7.2 bước 3 (Mở rộng biên) cho tới khi hết điểm.
4. Gặp báo **lệch** ở seed 42 thì ô đó dừng. Đừng sửa gì, chụp lại thông báo và gửi cho chủ repo.
5. Bị ngắt thì bấm lại; seed đã có kết quả test được bỏ qua.

### 7.4 Thứ tự và thời gian

| Thứ tự | Việc | Số lần chạy | Ước lượng |
|---|---|---|---|
| 1 | Spatial-VRD-Trans: tune (7.2) rồi chính thức (7.3) | khoảng 24 + 9 | khoảng 4,3 giờ |
| 2 | Spatial-VRD: đổi Dataset, làm lại 7.2 và 7.3 | khoảng 24 + 9 | khoảng 4,3 giờ |

Ước lượng dựa trên khoảng 8 phút mỗi lần ở hai bộ VRD; Feature-TransE chưa có số đo thật trên scene graph. Spatial-VG (khoảng 16 giờ) và các bộ MMKG **chưa** chạy đợt này.

### 7.5 Không làm

- Không sửa lưới LR / dropout, số epoch hay seed. Mọi số này đã chốt trước khi chạy, để tune công bằng giữa các mô hình.
- Không bấm các nút train, E1, E2, E2b, E11. Các ô đó luôn chạy GeometryMMKG.
- Không xoá hay đổi tên file trên repo HF.

Xong mỗi bộ, báo lại cho chủ repo. Bảng và phán quyết (luật đọc ở mục 6 của spec) do chủ repo chạy.

## 8. Baseline tune trên Molab (NativE, SNAG, MoMoK)

Máy tune của ba baseline (thiết kế: `docs/superpowers/specs/2026-12-03-baseline-tune-design.md`; luật và ngân sách: `RESEARCH_PLAN.md` P3.3, P3.6, P4.0). Mỗi baseline có notebook riêng trên Molab: `notebooks/native.py`, `notebooks/snag.py`, `notebooks/momok.py` (mục Tune). Các notebook chạy `scripts/baseline_molab_run.py <native|snag|momok> --datasets ... --scenarios ... --mode <chế độ>` ở nền, nên không chạy dài trong cell. Kết quả chỉ ghi vào `<baseline>-tune/`, `<baseline>-e3/`, `<baseline>-smoke/` trên repo HF `callmezuy/geometry-mmkg-results`. Bị ngắt thì chạy lại đúng lệnh đó: lần chạy đã có kết quả trên HF được bỏ qua; lần đang dở của MoMoK và SNAG chạy tiếp từ lần valid cuối đã lưu (repo riêng `callmezuy/momok-resume`, `callmezuy/snag-resume`), của NativE chạy lại từ đầu.

Thứ tự chế độ (mỗi bước xong rồi mới sang bước sau):

1. `smoke`: kiểm máy trên MKG-Y Control, cho từng baseline.
2. `reuse-check` (chỉ NativE, FB15k-237-IMG Control và +D mean; có trong ô chọn chế độ của `notebooks/native.py`): tính lại hạng nửa của hai lần chạy cũ; không có bằng điểm thì tái dùng, có thì chế độ `base` chạy điểm config gốc với B epoch (B của FB15k-237-IMG đã biết).
3. `author`: các lần config gốc còn thiếu (NativE MKG-Y và VRD-Trans; SNAG cả ba bộ; MoMoK VRD-Trans là lần 7, đang chạy riêng). Chế độ này không chạy gì khi cặp (baseline, bộ) đã có B trong `BUDGETS`, hoặc khi đã có bản ghi config gốc seed 42 của ô (bất kể số epoch).
4. **Ghi B**: B của cặp (baseline, bộ) vào `BUDGETS` trong `scripts/baseline_tune.py` **và** vào RESEARCH_PLAN P4.0, **trong cùng một commit, trước mọi lần chạy `base` của cặp đó**.
5. `base` (lưới gốc) → `edge` (mở rộng biên) → `converge` (chạy lại với 2B nếu epoch tốt nhất nằm trong 10% cuối) → `test` (chấm test một lần cho cấu hình được chọn, seed 42; ghi `cell.json`) → `formal` (seed 43, 44 trên FB15k-237-IMG và VRD-Trans).

Máy tự giữ thứ tự này cho từng ô và từ chối (một dòng `FAIL ... refused` trong `progress.txt`, ô đó bị bỏ qua, không chạy gì): `edge` / `converge` / `test` / `formal` khi còn lần `base` chưa xong; `test` khi còn lần `edge` / `converge` chưa xong; `formal` khi chưa có `cell.json` của ô trên HF; `base` / `edge` / `converge` khi `cell.json` đã có (lựa chọn đã chốt). Lựa chọn cuối chỉ xét các điểm lưới với B epoch (lần config gốc tái dùng được tính là điểm config gốc với B) và lần chạy lại 2B của cấu hình chọn khi luật hội tụ áp cho nó; một lần config gốc dài 2B chỉ được tính là lần chạy lại đó khi cấu hình chọn chính là config gốc và luật hội tụ áp. Mọi dòng từ chối, các dòng `DRY` của `--dry-run`, và dòng cuối `ALLDONE` / `STOPPED` đều nằm trong `progress.txt`; ô tiến độ của notebook còn hiện mấy dòng cuối của `run_<baseline>.out` (lỗi tham số, traceback).

**SNAG `author`:** bắt buộc nhập số epoch (ô "Epoch" của notebook; để 0 thì máy từ chối, không tự hiểu là 8000). Chọn từ giây/epoch đo được ghi ở RESEARCH_PLAN P4.0, cộng thời gian chấm valid: 8000 nếu tổng dưới 11 giờ, không thì giá trị lớn nhất trong {500, 1000, 2000, 4000} vừa dưới 11 giờ. Ước lượng của `--dry-run` chỉ dùng bản ghi `author` / `tune` trong `<baseline>-tune/` (không dùng lần `smoke`: 2 epoch, chấm valid mỗi epoch); chưa có bản ghi nào thì ghi "unknown". Lần chạy nào ước lượng vượt khoảng 11 giờ thì báo trước, không cắt lặng lẽ.

**SNAG Spatial-VRD-Trans không tune** (quyết 13/12/2026, RESEARCH_PLAN P4.0): chỉ config gốc, trần 8000 epoch, 3 seed (`AUTHOR_ONLY` trong `scripts/baseline_tune.py`). Chạy `base` → `test` → `formal`; `edge` và `converge` không có gì để chạy. Trước lần đầu trên một loại GPU mới, chạy `scripts/check_snag_resume.py` (vài phút) để chắc việc chạy tiếp không đổi kết quả.

**Kiểm `smoke`:**
- Mọi baseline: trong `<baseline>-smoke/` có đủ bản ghi JSON, checkpoint và file rank. **MoMoK chỉ kiểm bước này**: nó đã dùng luật nửa hạng trong `get_protocol_metrics`, không có rank C++ và không có cờ `-valid_only`, nên hai kiểm tra dưới không áp dụng.
- Chỉ NativE / SNAG: log có dòng `Rank check` và không có `mismatch` (rank C++ và rank Python lệch quá 1e-4 MRR thì script thoát với mã 4 và hàng đợi dừng; không tự nới ngưỡng).
- Chỉ NativE / SNAG: chế độ `smoke` tự kiểm checkpoint đã lưu: sau lần chạy 2 epoch, máy chấm valid lại một lần trên checkpoint đó bằng `-valid_only` (từng câu, `-valid_batch 1`, như mọi lần chạy), đưa file `valid_b1_*.json` lên `<baseline>-smoke/`. MRR khác MRR valid tốt nhất trong bản ghi thì `progress.txt` có dòng `FAIL smoke: saved checkpoint valid differs (...)`: báo lại, không tiếp tục. (Chấm valid theo lô đã bỏ 03/12/2026: trên GPU Molab nó không giống hệt từng câu và không nhanh hơn; RESEARCH_PLAN P4.0.)

Không sửa lưới, thang, B hay seed trong notebook. Xong mỗi ô, báo lại cho chủ repo; bảng và phán quyết (luật đọc: `RESEARCH_PLAN.md` mục 3.2 điểm 5) do chủ repo chạy.
