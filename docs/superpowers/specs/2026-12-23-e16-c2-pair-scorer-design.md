# E16: C2 có còn đúng khi bộ chấm điểm có số hạng cặp phi tuyến — thiết kế

Ngày: 23/12/2026. Thuộc RESEARCH_PLAN P6.0, sau E15 (`docs/superpowers/specs/2026-12-19-e14-e15-why-depth-design.md` mục
14). Trạng thái: **người dùng duyệt 23/12/2026** (ba câu ở mục 9 chốt theo đề xuất). Luật đọc ở mục 6 đặt trước khi chạy.

## 1. Mục đích

E15 cho thấy dạng hàm chấm điểm quyết định nhiều: thêm số hạng cặp phi tuyến w_r·φ([z_h, z_t, z_h − z_t]) vào TransE làm MRR
trên scene graph tăng mạnh, với cả depth lẫn box. C2 ("depth không giúp MMKG") đến nay chỉ đo với TransE cộng tuyến tính (và 4
họ baseline, đều không có số hạng cặp trên đặc trưng depth). Phản biện tự nhiên: "depth không giúp MMKG chỉ vì TransE tuyến
tính không dùng được nó". Đây cũng là ý 5 của thầy thứ hai (19/12/2026), áp vào MMKG.

E16 trả lời: **trên MMKG, khi bộ chấm điểm có số hạng cặp phi tuyến, depth có thêm gì không so với cùng số hạng cặp trên số
không mang thông tin depth?**

## 2. Không làm, phải tránh

- Không đổi mô hình chính, không sửa kiến trúc ngoài biến thể `depth_stats_mlp` đã có (E15, `core/models/depth_pair.py`).
- Không so `X_mlp` với `no_depth` rồi gán phần chênh cho depth: E15 cho thấy số hạng cặp tự nó đã đem lại phần lợi không
  thuộc depth (quy tắc "không phải chính nó", nhận ra vật cùng ảnh). Mọi phán quyết về depth so với ô đối chứng có **cùng**
  số hạng cặp và cùng số chiều.
- Không dùng test để chọn gì; tune trên valid như P2.10, seed 42 phải lặp lại lần tune (`--expect-valid`).
- Không chạy trên scene graph (đã có E15) và không chạy FB15K-237-ind (xem mục 9, câu 3).

## 3. Ô thí nghiệm

Cả ba ô dùng biến thể `depth_stats_mlp` (= `no_depth` + kênh tuyến tính W_s z + số hạng cặp trên z), chỉ khác bảng z, cùng 17
cột. z được chuẩn hoá như mọi bảng depth stats (`load_depth_stats`: trung bình / độ lệch của thực thể train có ảnh; thực thể
không ảnh nhận 0).

| Ô | z (17 số mỗi thực thể) | Vai trò |
|---|---|---|
| `dstat_mlp` | `ent_img_dstat.pt` của E14 H2: lưới 3 × 3 trung bình độ sâu của cả ảnh + tỉ lệ điểm ảnh trong 8 khoảng độ sâu (ZipDepth, trung bình qua các ảnh của thực thể) | Depth dạng số, giống `depth_stats` của scene graph |
| `dpca_mlp` | 17 thành phần PCA của vector depth (DINOv2 trên bản đồ depth, `ent_depth_emb.pt`), PCA fit trên thực thể train có ảnh | Chính vector depth mà C2 đang dùng, nén về cùng số chiều |
| `rand_mlp` (đối chứng) | 17 số ngẫu nhiên N(0, 1) cố định cho mỗi thực thể (seed cố định), cùng mặt nạ thiếu ảnh | Cùng số hạng cặp, cùng số chiều, không có thông tin depth hay ảnh |

Vì sao đối chứng là số ngẫu nhiên: trên MMKG transductive, 17 số liên tục riêng cho từng thực thể đã đủ làm "nhãn" của thực
thể; số hạng cặp có thể học thuộc cặp nhờ nhãn đó mà không cần depth. Số ngẫu nhiên cho đúng khả năng ấy, không kèm thông tin,
nên `dstat_mlp` − `rand_mlp` chỉ còn phần do nội dung depth.

Bộ dữ liệu: FB15k-237-IMG (3 seed, như E3) và MKG-Y (1 seed, như E3). Ô tham chiếu có sẵn từ E3: `no_depth`, `fixed`.

## 4. Tune và chạy

- Tune mỗi ô riêng trên valid, vào `geometry-e16/<bộ>/<ô>/` (cùng máy tune P2.10 / E15, ngân sách epoch như P2.10: FB 200,
  MKG-Y 1000 với valid mỗi 50).
- Lưới rút gọn (mục 9, câu 1): lr {3e-4, 1e-3} × dropout {0, 0,1}, luật điểm biên của P2.10 giữ nguyên.
- E3: cấu hình chọn, seed 42 kiểm lặp lại lần tune, rồi seed 43, 44 (FB); MKG-Y 1 seed. Kết quả vào `geometry-e3/<bộ>/<ô>/`
  như mọi ô E3.

## 5. Bảng mới

`scripts/e16_tables.py` (laptop, không cần GPU nặng):
- `rand17.pt` [n, 17]: `torch.Generator().manual_seed(0)`, N(0, 1); thực thể không ảnh vẫn có số nhưng bị mặt nạ thành 0.
- `dpca17.pt` [n, 17]: PCA trên hàng `ent_depth_emb.pt` của thực thể train có ảnh; chiếu mọi thực thể; ghi phần phương sai giữ
  lại.
- `ent_img_dstat.pt`: bảng của E14 (sha256 FB `39668723…`), chưa lên HF; tải lên cùng hai bảng mới.
- Mỗi bảng kèm JSON (code commit, sha256, nguồn, phương sai PCA). Lên HF `geometry-e16/<bộ>/` trước khi chạy; notebook kiểm
  sha256 trước khi train.
- Dựng ở máy 23/12/2026: PCA-17 giữ 0,588 phương sai trên FB15k-237-IMG (14.257 thực thể train có ảnh) và 0,521 trên MKG-Y
  (13.885). sha256 ghi trong `e16_tables.json` và trong `E16_SHA256` của notebook.

## 6. Luật đọc (đặt trước khi chạy)

Phán quyết bằng `e3_summary.verdict` (bootstrap theo bộ ba trong từng seed, ngưỡng 0,003; MKG-Y theo luật 1 seed). Hai cặp
chính, trên cả hai bộ:
- P1 = `dstat_mlp` − `rand_mlp`
- P2 = `dpca_mlp` − `rand_mlp`

1. **C2 đứng được khi có số hạng cặp:** P1 và P2 đều không "có" (dương) ở bộ nào. Viết: "depth không giúp MMKG kể cả khi bộ
   chấm điểm có số hạng cặp phi tuyến".
2. **C2 phải viết lại:** P1 hoặc P2 "có" ở cả hai bộ. Viết: "depth giúp MMKG khi có số hạng cặp"; C2 thu hẹp thành "depth
   không giúp MMKG với bộ chấm điểm tuyến tính", và mắt xích 2 của chuỗi phân tích phải sửa.
3. **Còn lại** (một cặp "có" ở đúng một bộ, hoặc "chưa rõ"): "chưa nhất quán"; C2 giữ nhưng ghi kèm kết quả này.
4. **Chỉ báo:** `rand_mlp` − `no_depth` (phần lợi của riêng số hạng cặp trên MMKG), `dstat_mlp` − `no_depth`, `dpca_mlp` −
   `fixed`, |pair| trung bình trong log, phần phương sai PCA giữ lại.

Cách code đọc ba luật (`e3_summary.read_e16`, ghi rõ 23/12/2026 trước khi chạy): luật 1 cần cả bốn phán quyết (P1, P2 × hai
bộ) là "bằng" hoặc "có (âm)"; luật 2 cần **cùng một cặp** "có" ở cả hai bộ; mọi trường hợp khác (một "có" ở một bộ, P1 "có"
ở bộ này còn P2 "có" ở bộ kia, hoặc có "chưa rõ") là luật 3.

## 7. Code (test viết trước; xong 23/12/2026, `tests/test_e16.py`)

- `scripts/e16_tables.py` + test: số ngẫu nhiên lặp lại theo seed; PCA khớp `torch.pca_lowrank` / SVD trên dữ liệu nhỏ; số
  hàng đúng n; thực thể không ảnh không ảnh hưởng PCA.
- `scripts/e3_cells.py`: `E16_CELLS` (FB15k-237-IMG, MKG-Y: `dstat_mlp`, `dpca_mlp`, `rand_mlp`), biến thể
  `depth_stats_mlp`, bảng `geometry-e16/<bộ>/<file>.pt`, thư mục tune `geometry-e16/<bộ>/<ô>/`.
- `scripts/e3_summary.py`: cặp P1, P2 và các cặp chỉ báo; hàm đọc luật 6.
- Notebook: ô "▶ Chạy tune E16" (tải và kiểm bảng, rồi `tune_depth_stats_arm`), ô E3 nhận bảng E16.
- `train.py` không đổi (đã nhận `--depth-stats PATH` trên MMKG).

## 8. Ước lượng GPU (đo từ log E3)

Một lần FB15k-237-IMG 200 epoch khoảng 43 phút với TransE tuyến tính, MKG-Y 1000 epoch khoảng 19 phút; số hạng cặp làm chậm
khoảng 1,5 lần (Spatial-VRD: 12 so với 8 phút). Tức khoảng 65 phút / lần FB, 30 phút / lần MKG-Y.

| Phương án lưới | Số lần mỗi ô (tune) | Tổng 3 ô × 2 bộ, kể cả E3 |
|---|---|---|
| Đầy đủ như P2.10 (lr {1e-4, 3e-4, 1e-3} × dropout {0, 0,1, 0,3} và điểm biên) | khoảng 8–10 | khoảng 40–45 giờ |
| Rút gọn (lr {3e-4, 1e-3} × dropout {0, 0,1}, luật điểm biên giữ) | khoảng 4–6 | khoảng 22–28 giờ |

Với lịch chạy thưa (mỗi tài khoản một phiên mỗi ngày), phương án rút gọn mất khoảng 2–3 ngày.

## 9. Quyết định (người dùng chốt 23/12/2026, cả ba theo đề xuất)

1. **Lưới tune: rút gọn.** Ở E15 cả bốn lần chọn (hai ô × hai bộ VRD) đều là lr 1e-3 / dropout
   0, nằm trong lưới rút gọn; luật điểm biên vẫn mở rộng nếu điểm tốt nhất nằm ở biên. Bài ghi rõ lưới nhỏ hơn P2.10.
2. **Giữ cả `dstat_mlp` lẫn `dpca_mlp`.** `dstat_mlp` giống phần depth giúp được trên scene graph;
   `dpca_mlp` là vector depth mà C2 đang dùng. Nếu cần bớt thì bỏ `dstat_mlp` (E14: 17 số kém DINO(depth) trên probe).
3. **FB15K-237-ind: không chạy.** Bộ này cùng loại với FB15k-237-IMG (MMKG) và E3 ở đó đã "bằng"; thêm khoảng 10 giờ mà không
   đổi luật.
