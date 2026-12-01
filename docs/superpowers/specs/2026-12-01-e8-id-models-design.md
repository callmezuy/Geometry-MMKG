# E8: vì sao mô hình có embedding theo ID thất bại với thực thể chưa thấy — thiết kế

Ngày: 01/12/2026. Thuộc RESEARCH_PLAN P6.0 (C1, dòng E8; góp ý 5 của người hướng dẫn). Trạng thái: đã duyệt (01/12/2026).

## 1. Mục đích

Người hướng dẫn: câu "mô hình ID fail vì bài toán inductive" chưa thuyết phục; cần cơ chế (lý thuyết hoặc thí nghiệm) và ví
dụ trực quan (luôn fail, hay cái được cái không). E8 trả lời bằng hai phần, chỉ đánh giá lại kết quả và checkpoint đã có,
không train:
- **E8a (ví dụ trực quan):** trên MKG-Y, cùng một mô hình, cùng một tập test, so truy vấn chỉ gồm thực thể đã thấy với truy
  vấn có thực thể mới. Mô hình ID (MoMoK) đặt cạnh GeometryMMKG (không có ID) để biết phần sụt là do ID, không phải do nhóm
  truy vấn đó vốn khó hơn.
- **E8b (cơ chế):** trên checkpoint NativE của Spatial-VRD: vector ID của thực thể mới có được học không; attention đặt bao
  nhiêu trọng số vào phần ID; mô hình có tách "nhóm thực thể mới" rồi xếp ngẫu nhiên trong nhóm không; thay ID của thực thể
  mới thì kết quả đổi ra sao.

## 2. Mục tiêu, không làm, phải tránh

**Mục tiêu**
- `scripts/e8_mkgy_seen.py` (E8a) và `scripts/e8_native_probe.py` (E8b), test, đầu ra `experiment_results/e8_*.{md,json}`.
- Luật đọc đặt trước (mục 6); ghi vào RESEARCH_PLAN khi người dùng duyệt kết quả.

**Không làm**
- Không train. Không sửa code baseline (quy tắc P3): E8b đọc checkpoint bằng code NativE gốc và tự tính điểm bằng Python;
  can thiệp (mục 5.2 d) chỉ là phép chẩn đoán lúc đánh giá, không thay kết quả baseline trong bảng chính.
- Không chạy mô hình ID trên FB15K-237-ind (cần GPU; để sau, ngoài E8).
- Không upload lên HF ngoài việc tải checkpoint / rank file về máy.

**Phải tránh**
- Đổi định nghĩa nhóm, ngưỡng, luật đọc sau khi thấy số.
- Viết kết quả can thiệp như kết quả của baseline.

## 3. Ràng buộc

Code, comment, commit tiếng Anh. Commit / push khi người dùng bảo. TDD; chạy mọi file test trước khi báo xong. Laptop
(RTX 3050 4 GB, RAM 15,7 GB): checkpoint NativE 770 MB, tính điểm theo khúc.

## 4. Cách tiếp cận

- **E8a — A (chọn): phân tích theo từng truy vấn, không theo bộ ba.** Mỗi bộ ba cho hai truy vấn (đoán đuôi: thực thể đã
  biết là h, đáp án là t; đoán đầu: ngược lại). Mỗi truy vấn rơi vào một trong bốn ô (đã biết: thấy / mới) × (đáp án:
  thấy / mới). Tách được hai cơ chế: ID của thực thể đã biết là nhiễu (truy vấn sai chỗ) và ID của đáp án là nhiễu (đáp án
  nằm sai chỗ). B (bỏ): chia theo bộ ba như bảng T4 (cả hai thấy / một mới / cả hai mới), trộn hai cơ chế.
- **E8b — A (chọn): tự tính điểm bằng Python từ checkpoint** (cùng `_calc` của `AdvRelRotatE`), kiểm khớp file rank C++ đã
  có, rồi mới đo và can thiệp. Thư viện C++ của NativE không có sẵn trên Windows; tính bằng Python cũng cho phép tách hạng
  theo nhóm ứng viên.

## 5. Thiết kế

### 5.1 E8a: MKG-Y, đã thấy / mới

- "Mới" = thực thể không xuất hiện trong bộ ba train của MKG-Y v0 (bảng T4: test có 2.275 bộ ba cả hai đầu đã thấy, 128 chỉ
  đầu mới, 224 chỉ đuôi mới, 36 cả hai mới).
- **Mô hình:**
  - MoMoK v0 control seed 42, hai lần chạy config tác giả có sẵn trên HF (`momok/MKG-Y/MKG-Y_control_author-config_seed42`,
    2000 epoch, và `..._ep4000`). Lần nào là số chính do luật P4.0 quyết; E8a báo cả hai, kết luận cần cả hai cùng hướng.
  - GeometryMMKG E3 MKG-Y: `fixed` (mô hình chính trên MMKG), báo thêm `no_depth`. 1 seed (như E3).
  - Chỉ báo (không phán quyết): SNAG MKG-Y với đặc trưng gốc của tác giả (`snag/MKG-Y-sanity/`), cùng split và cùng id.
- Mọi file rank phải cùng tập bộ ba test (kiểm, khác thì lỗi). Hạng x,5 (quy tắc chia đôi của MoMoK.diff) đọc như số thực.
- **Đo:** MRR mỗi ô và mỗi mô hình, số truy vấn mỗi ô; MRR ngẫu nhiên của mỗi ô (kỳ vọng 1/hạng khi đáp án đứng ngẫu nhiên
  trong các ứng viên sau filter) để so.
- **Phép thử chính:** nhóm "thấy" = truy vấn ở ô (thấy, thấy); nhóm "mới" = ba ô còn lại. d = RR_MoMoK − RR_Geo theo
  truy vấn; **D = mean(d | thấy) − mean(d | mới)**, tức MoMoK mất nhiều hơn GeometryMMKG bao nhiêu khi có thực thể mới.
  Khoảng tin cậy: bootstrap phân tầng như E6 mục 6.3 (`e6_summary.diff_bootstrap`, con thứ nhất của `spawn(2)` cho nhóm
  "thấy").
- Báo thêm D riêng cho từng ô "mới" (đáp án mới; đã biết mới; cả hai mới), chỉ báo (các ô nhỏ: khoảng 250–450 truy vấn).

### 5.2 E8b: checkpoint NativE Spatial-VRD

Đầu vào: `geometry-mmkg-results/native/Spatial-VRD/native_Spatial-VRD_control_seed42.ckpt` (dữ liệu v0, 76.959 bộ ba
train) và rank file C++ cùng thư mục; code NativE trong `baselines/NativE` để dựng mô hình. Thực thể "mới" = không có
trong bộ ba train (33.909 trên 93.809; toàn bộ thực thể valid / test).

- **(0) Kiểm tính điểm:** tính lại hạng filtered của test bằng Python (biểu diễn chung = attention của ID, ảnh, text như
  `get_joint_embeddings`; điểm RotatE như `_calc`; quy tắc bằng điểm "cao hơn hẳn" như OpenKE). Phải khớp rank file C++:
  mọi hạng lệch ≤ 2, mọi hạng C++ ≤ 100 trùng tuyệt đối, MRR lệch ≤ 1e-4. Không khớp thì dừng E8b.
  - **Sửa 01/12/2026 (người dùng duyệt), sau khi thấy số của phép kiểm này, trước khi tính (a)–(d):** luật cũ đòi ≥ 99,9 %
    hạng trùng tuyệt đối. Lần chạy đầu: 97,87 % trùng; 915 / 42.972 hạng lệch, mỗi hạng lệch đúng 1 hoặc 2, hạng C++ của
    chúng có trung vị 30.539 và nhỏ nhất 215 (không hạng nào trong top 10), |Δ MRR| 1,4e-9. Đây là gần bằng điểm do sai số
    dấu phẩy động khi khoảng 94 nghìn ứng viên đứng xa đáp án; P1.4 chỉ kiểm được MRR nên ngưỡng cũ không lường trước
    được. Phép kiểm này chỉ là cổng kiểm code, không phải kết quả khoa học.
- **(a) ID của thực thể mới có được học không:**
  - Dựng lại vector khởi tạo: `torch.manual_seed(42)` rồi dựng `AdvRelRotatE` trên CPU đúng thứ tự của
    `run_adv_wgan_gp.py` (đặc trưng ảnh / text từ checkpoint). Phép đo tự kiểm: nếu dựng đúng, tương quan giữa vector khởi
    tạo và vector cuối của một thực thể không bao giờ được cập nhật sẽ gần 1.
  - Báo cho thực thể đã thấy / mới: tương quan cosine giữa vector khởi tạo và vector cuối, |cuối − khởi tạo| / |khởi tạo|.
  - Nếu tương quan của cả hai nhóm đều gần 0 (dựng lại không khớp), bỏ phép đo này và chỉ báo phân bố: độ lệch chuẩn theo
    chiều của vector ID so với phân bố đều lúc khởi tạo (a²/3).
- **(b) Trọng số attention:** với mỗi quan hệ (nhiệt độ attention phụ thuộc quan hệ qua `rel_gate`), trọng số trung bình
  đặt vào ID / ảnh / text cho thực thể đã thấy và thực thể mới; tổng hợp có trọng số theo số bộ ba test của quan hệ.
- **(c) "Tách nhóm mới, ngẫu nhiên trong nhóm":** với mỗi truy vấn test, đếm riêng số ứng viên đã thấy và số ứng viên mới
  đứng trên đáp án (sau filter). Báo: tỉ lệ ứng viên đã thấy đứng trên đáp án (mức ngẫu nhiên 0,5), hạng phần trăm của đáp
  án trong nhóm mới (mức ngẫu nhiên 0,5; báo phân bố và độ lệch so với phân bố đều bằng kiểm định Kolmogorov–Smirnov).
- **(d) Can thiệp lúc đánh giá (chỉ chẩn đoán):** đánh giá lại test sau khi thay vector ID của mọi thực thể mới bằng (d1)
  trung bình ID của thực thể đã thấy, (d2) vector 0. Báo MRR, MR, H@1/10 so với gốc, kèm bootstrap ghép cặp theo truy vấn
  (`e3_summary.bootstrap`).

## 6. Cách đọc kết quả (đặt trước khi tính)

### 6.1 E8a

- Phán quyết của D theo `e3_summary.verdict` một seed: "có" khi D > 0,003 và khoảng tin cậy loại 0; "bằng" khi |D| ≤ 0,003;
  còn lại "chưa rõ" (và "có, âm" nếu ngược).
- Viết trong bài:
  - D "có" ở cả hai lần chạy MoMoK → "cùng một mô hình ID, cùng một tập test: truy vấn có thực thể mới sụt mạnh hơn hẳn so với
    mô hình không có ID" (ví dụ "cái được cái không").
  - Khác → báo nguyên trạng; không dùng MKG-Y làm ví dụ trực quan.
- Chỉ báo: MRR từng ô so với mức ngẫu nhiên của ô.

### 6.2 E8b

- (0) không đạt (luật đã sửa ở 5.2) → dừng, không viết gì từ E8b.
- (a) Viết "ID của thực thể mới gần như không được học" khi tương quan khởi tạo–cuối của thực thể mới ≥ 0,9 và của thực
  thể đã thấy thấp hơn rõ (≤ 0,5). Khác → báo số, không viết câu này.
- (c) Viết "mô hình tách được nhóm thực thể mới nhưng xếp gần như ngẫu nhiên trong nhóm" khi: tỉ lệ ứng viên đã thấy đứng
  trên đáp án ≤ 0,2 (rõ dưới 0,5), và trung bình hạng phần trăm trong nhóm mới trong khoảng 0,45–0,55. Khác → báo số và viết
  đúng hình dạng quan sát được (ví dụ: đáp án lẫn trong cả thực thể đã thấy).
- (d) Viết "phần ID ngẫu nhiên là một nguyên nhân" khi MRR sau (d1) tăng so với gốc > 0,003 và khoảng tin cậy loại 0; "phần
  ID không phải nguyên nhân chính" khi |Δ| ≤ 0,003; còn lại báo nguyên trạng. Luôn ghi: đây là đầu vào lệch phân phối, chỉ
  để chẩn đoán.
- (b) chỉ báo.

## 7. Ước lượng

E8a: chỉ đọc vài file rank, vài giây. E8b: tải 770 MB; tính điểm 21.486 × 2 truy vấn × 93.809 ứng viên cho bản gốc và hai
can thiệp, theo khúc trên GPU 4 GB: ước chừng 10–30 phút mỗi lần đánh giá; tổng dưới 2 giờ trên laptop.

## 8. Ghi vào RESEARCH_PLAN (khi người dùng duyệt kết quả)

P6.0: C1 (cột trạng thái), dòng E8 (kết quả, phán quyết), dàn bài mục 3 (cơ chế và ví dụ).

## 9. Test (viết trước code)

1. Ô của truy vấn: đúng với bộ ba giả có thực thể đã thấy / mới ở từng đầu; đoán đầu và đoán đuôi đổi vai đúng.
2. D và bootstrap: dữ liệu giả không khác nhóm → khoảng tin cậy chứa 0; khác nhóm → loại 0; dùng đúng `diff_bootstrap`.
3. Kiểm cùng tập bộ ba giữa các file rank; hạng x,5 đọc đúng.
4. Tính điểm NativE bằng Python: với mô hình nhỏ giả (vài thực thể, dim nhỏ) khớp brute-force của `_calc`; filter và quy
   tắc "cao hơn hẳn" đúng.
5. (c) đếm ứng viên đã thấy / mới đứng trên đáp án đúng trên ví dụ tay; hạng phần trăm trong nhóm mới đúng.
6. (d) thay ID chỉ ở thực thể mới; thực thể đã thấy không đổi.
7. Luật đọc 6.1, 6.2 với số giả.

## 10. Để người viết code tự quyết

Tên hàm, cách chia khúc, định dạng bảng; cách nạp checkpoint NativE (trực tiếp `state_dict` hay qua lớp của NativE) miễn
(0) đạt.
