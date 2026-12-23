# Chia việc tune baseline trên Molab: 4 sandbox

Lập 03/12/2026, cho code máy tune ở `main` từ commit `1173548` trở đi. Cách dùng notebook, thứ tự chế độ và luật: `CONTRIBUTING.md` mục 8. File này chỉ nói **sandbox nào chạy ô nào, và lúc nào**.

Một **ô** là bộ ba (baseline, bộ dữ liệu, kịch bản), ví dụ (SNAG, FB15k-237-IMG, dmean). Có 19 ô:
- NativE 7 ô: FB15k-237-IMG và MKG-Y có control, dmean; VRD-Trans có control, dmean, dstat.
- SNAG 6 ô: ba bộ, mỗi bộ có control, dmean.
- MoMoK 6 ô: ba bộ, mỗi bộ có control, dmean.

## 1. Bốn sandbox

| Sandbox | Tài khoản | Notebook |
|---|---|---|
| A1 | A (chủ repo) | `notebooks/momok.py` |
| A2 | A | `notebooks/native.py` |
| B1 | B (bạn cùng chạy) | `notebooks/snag.py` |
| B2 | B | `notebooks/native.py`, sau đó `notebooks/snag.py` |

Mỗi sandbox chỉ chạy **một máy tune một lúc**. Không chạy hai baseline song song trong cùng sandbox: hai tiến trình chia nhau một GPU nên không nhanh hơn (đã đo với NativE, P4.0).

## 2. Ba luật để hai tài khoản không chạy trùng

1. **Mỗi ô chỉ thuộc một sandbox.** Không bấm ▶ cho ô của sandbox khác, ở bất kỳ chế độ nào. Hai nơi cùng chạy một ô thì công bị tốn đôi, và cả hai cùng ghi đè lên một file trên HF.
2. **Muốn lấy ô trong bể chung (mục 6) thì nhắn trước.** Nhắn cho người kia rồi điền tên sandbox vào bảng mục 6, sau đó mới bấm ▶. Ai nhắn trước thì được ô đó.
3. **Sandbox bị khởi động lại thì chạy tiếp như sau.** Mở lại notebook, chọn đúng ô và chế độ cũ, bấm ▶.
   - Các lần đã có kết quả trên HF được bỏ qua.
   - MoMoK và SNAG chạy tiếp từ trạng thái đã lưu trên HF (SNAG từ 13/12/2026). Mỗi lần SNAG VRD-Trans có thể dài hơn một
     phiên 12 giờ, nên bị ngắt một lần là bình thường: mở lại và bấm ▶.
   - NativE chạy lại lần đang dở từ đầu.
   - Có thể chạy tiếp ở sandbox khác, miễn là sandbox cũ đã dừng hẳn.

## 3. Chuẩn bị (mỗi sandbox làm một lần)

- **Mở notebook.** Cell clone tự `git pull`, nên sandbox luôn có code mới nhất của `main`. **Mở lại notebook mỗi khi chủ repo báo "đã ghi B".**
- **HF token có quyền write.**
  - Tài khoản B dùng một token *fine-grained* do chủ repo tạo. Token này chỉ có quyền write vào ba repo `callmezuy/geometry-mmkg-results`, `callmezuy/momok-resume` và `callmezuy/snag-resume` (MoMoK và SNAG lưu trạng thái chạy dở vào hai repo sau; `snag-resume` thêm 13/12/2026, chủ repo phải tạo repo và thêm quyền trước khi tài khoản B chạy SNAG).
  - Chủ repo gửi token riêng cho bạn cùng chạy.
  - Không dùng token toàn quyền. Không dán token vào repo hay vào notebook đã lưu.

## 4. Giai đoạn 0: khởi động (khoảng 1 ngày)

Smoke của một baseline phải đạt (các điều kiện ở `CONTRIBUTING.md` mục 8, "Kiểm `smoke`") trước khi bất kỳ sandbox nào chạy baseline đó.

| Sandbox | Việc, theo thứ tự | Giờ GPU (ước lượng) |
|---|---|---|
| A1 | MoMoK `smoke` (MKG-Y, control) → lần 7 MoMoK (VRD-Trans 1300 epoch, phần chạy lần ở `notebooks/momok.py`; bỏ qua nếu đã chạy) → sang giai đoạn 1 ngay, vì B của MoMoK FB15k-237-IMG và MKG-Y đã có | 5–6 |
| A2 | NativE `smoke` (MKG-Y, control) → **báo B2** → `reuse-check` (FB15k-237-IMG, control + dmean) → sang giai đoạn 1 ngay, vì B = 500 đã có | dưới 1 |
| B1 | SNAG `smoke` (MKG-Y, control) → **báo B2** → SNAG `author` MKG-Y (ô Epoch = 8000) → SNAG `author` FB15k-237-IMG (Epoch = 4000) | khoảng 9 |
| B2 | chờ A2 báo smoke NativE đạt → NativE `author` MKG-Y + VRD-Trans (control, Epoch = 0) → chờ B1 báo smoke SNAG đạt → SNAG `author` VRD-Trans (Epoch = 8000) | khoảng 13 |

**Số epoch cho SNAG `author`** theo luật ở `CONTRIBUTING.md` mục 8: 8000 nếu dưới 11 giờ, không thì mốc lớn nhất trong {500, 1000, 2000, 4000} còn dưới 11 giờ. Thời gian lấy từ P4.0, đã tính chấm valid từng câu, đúng cách mọi lần chạy chấm valid (chấm theo lô đã bỏ 03/12/2026, P4.0).
- **FB15k-237-IMG:**
  - 8000 epoch × 7 giây ≈ 15,6 giờ, quá 11 giờ.
  - 4000 epoch × 7 giây + 40 lần valid × 59 giây ≈ 8,4 giờ, nên chọn **4000**.
- **VRD-Trans:** 8000 × 2,3 giây + 80 lần valid × 186 giây ≈ 9,2 giờ, nên chọn **8000**.
- **MKG-Y:** lần đo trọn chỉ mất 0,33 giờ, nên chọn **8000**.

**Ghi B.** Mỗi khi một lần `author` xong (hoặc lần 7 MoMoK xong), báo chủ repo.
- Chủ repo tính B theo luật P4.0 rồi ghi vào `BUDGETS` và P4.0 trong cùng một commit, sau đó push.
- Sandbox nào chạy `base` của cặp (baseline, bộ dữ liệu) đó thì mở lại notebook trước khi bấm.
- Nếu bấm `base` khi cặp chưa có B, máy báo `no epoch budget ...: run mode author first` và không chạy gì.

Sáu cặp chờ B:
- NativE: MKG-Y, VRD-Trans.
- SNAG: FB15k-237-IMG, MKG-Y, VRD-Trans.
- MoMoK: VRD-Trans (chờ lần 7).

## 5. Giai đoạn 1: tune và chạy chính thức

Mỗi sandbox chạy hết các ô của mình theo đúng thứ tự `base` → `edge` → `converge` → `test` → `formal`.
- Một lần bấm có thể gồm nhiều ô: chọn nhiều bộ dữ liệu × nhiều kịch bản.
- Chỉ sang chế độ sau khi `progress.txt` có dòng `ALLDONE`.
- Gặp `STOPPED` hoặc `FAIL` thì báo chủ repo, không bấm tiếp.
- `formal` (seed 43, 44) chỉ có ở FB15k-237-IMG và VRD-Trans. Ô MKG-Y dừng ở `test`.
- Xong mỗi ô (có `cell.json`, và xong `formal` nếu ô có bước này) thì báo chủ repo.

| Sandbox | Ô cố định (theo thứ tự) | Bắt đầu | Giờ GPU còn lại (ước lượng 04/12/2026) |
|---|---|---|---|
| A1 | MoMoK FB15k-237-IMG + MKG-Y × control, dmean (bấm chung) → MoMoK VRD-Trans control | sau lần 7; ô VRD-Trans sau khi có B | 100–170 |
| A2 | NativE FB15k-237-IMG × control, dmean → NativE MKG-Y × control, dmean | sau `reuse-check`; MKG-Y sau khi có B | 65–115 |
| B1 | SNAG MKG-Y × control, dmean → SNAG FB15k-237-IMG × control, dmean | sau khi có B | 75–130 |
| B2 | NativE VRD-Trans × control, dmean, dstat | sau khi có B | 55–150 (cả các lần `author`) |

**Chia lại NativE VRD-Trans (12/12/2026, người dùng duyệt).** Ngày 11/12 hai sandbox cùng chạy `edge` lr 1e-5 của dmean
(tốn khoảng 4,3 giờ), nên từ nay mỗi kịch bản chỉ thuộc một sandbox:

| Sandbox | Kịch bản NativE VRD-Trans | Việc còn (12/12/2026) |
|---|---|---|
| B1 | control, rồi dmean | control `converge` (2000 epoch) → dmean `converge` (2000 epoch) → `test` và `formal` của hai ô |
| B2 | dstat | `edge` (lr 1e-5 / margin 8, lr 3e-5 / margin 16) → `converge` → `test` → `formal` |

Mỗi lần 1000 epoch khoảng 4,3 giờ, 2000 epoch khoảng 8,7 giờ. Trước khi bấm ▶ một kịch bản, kiểm tra sandbox kia không chạy
kịch bản đó (dòng cuối `progress.txt`).

## 6. Bể chung

Sandbox nào xong phần cố định trước thì lấy ô ở đây, theo luật 2. Thường B2 và A2 xong trước. Lấy theo thứ tự trong bảng.

Ô E12 / E13 (thiết kế: `docs/superpowers/specs/2026-12-05-e12-e13-advisor-design.md`) chạy bằng notebook `geometry.py`, không phải notebook tune baseline. Chỉ lấy khi chủ repo báo code đã xong và đã kiểm. Ô E12 ngắn và trả lời góp ý người hướng dẫn, nên đứng đầu bể; ô E12 FB15k-237-IMG đứng sau các ô baseline FB15k-237-IMG để không tranh cùng bộ dữ liệu.

| Thứ tự | Ô | Giờ GPU (ước lượng) | Sandbox nhận |
|---|---|---|---|
| 1 | E12 Spatial-VRD: `rgb_only`, `depth_alone_stats` (tune + 3 seed) | 3–5 | xong 06/12/2026 |
| 2 | E12 MKG-Y: `text_only` (tune + 1 seed) | 2–3 | xong 06/12/2026 |
| 3 | MoMoK VRD-Trans dmean (ô baseline dài nhất, mỗi lần khoảng 8,5 giờ) | 75–120 | xong 19/12/2026 (A2, rồi `test` và `formal` ở B1) |
| 4 | SNAG VRD-Trans control: config gốc, không tune (quyết 13/12/2026). Seed 42 đã có; còn `test` → `formal` (seed 43, 44) | 23–27 | xong 16/12/2026 |
| 5 | SNAG VRD-Trans dmean: config gốc, không tune. `base` (một lần, seed 42) → `test` → `formal` | 34–40 | xong 17/12/2026 |
| 6 | E12 FB15k-237-IMG: `rgb_only` (tune + 3 seed); sau khi các ô baseline FB15k-237-IMG xong | khoảng 7 | B2 (17/12/2026): tune xong, E3 ngày 20/12 (mục 6b) |
| 7 | ~~E12 FB15K-237-ind: `text_only`~~ không chạy: điều kiện mục 6.3 không xảy ra (MKG-Y `no_depth` − `text_only` "có", 06/12/2026) | 0 | |
| 8 | ~~E13 KGC 3D (`box_geo3d`, `geo3d`)~~ không chạy: probe 3D không qua cổng 7.1 (07/12/2026) | 0 | |
| 9 | Feature-TransE MMKG: FB15k-237-IMG (3 seed), MKG-Y (1 seed), FB15K-237-ind (3 seed); `no_depth`, `depth`. Notebook `geometry.py`, chọn mô hình Feature-TransE ở ô Tune rồi ô E3 (thêm 11/12/2026, người dùng duyệt: họ mô hình cùng đặc trưng với GeometryMMKG cho C2) | khoảng 20 | xong 20/12/2026 (FB15k-237-IMG A1, FB15K-237-ind A2 ngày 19/12; MKG-Y A2 ngày 20/12) |
| 10 | MKGformer config gốc, **chỉ FB15k-237-IMG, seed 42** (bản giới hạn, người dùng duyệt 19/12/2026; không chạy VRD-Trans, MKG-Y). Mốc tham chiếu, không tune, không có bản +D. Notebook `notebooks/mkgformer.py` (21/12/2026; môi trường riêng transformers 4.19 + Lightning 1.9.5). Chạy thử trước (chế độ "Chạy thử", khoảng 10–15 phút), rồi một phiên chạy thật | 6–7 | xong 23/12/2026 (3 phiên do lỗi môi trường; kết quả ở RESEARCH_PLAN P3.4) |
| 11 | Feature-TransE Spatial-VG: tune 3 biến thể + 1 seed (chỉ báo, không vào kết luận) | khoảng 16 | tạm dừng trên Molab (19/12/2026, mục 6b) |
| 12 | E13 độ mịn: `grid25_stats` trên Spatial-VRD và VRD-Trans (ô "▶ Chạy tune E13", rồi ô `grid25_stats` ở phần E3). Cổng probe 7.3 đã qua sát ngưỡng ngày 06/12/2026; chỉ là phân tích độ nhạy, nên đứng cuối (người dùng duyệt 06/12/2026) | 4–8 | tạm dừng trên Molab (19/12/2026, mục 6b) |

## 6b. Chạy thưa (từ 19/12/2026, người dùng duyệt)

Để giảm mức dùng GPU trên Molab, từ 19/12/2026 chạy theo bốn luật:

1. **Từ 20/12, mỗi tài khoản chỉ một sandbox chạy.** Tài khoản A: A2. Tài khoản B: B2. A1 và B1 nghỉ.
2. **Mỗi sandbox tối đa một phiên mỗi ngày.** Hết phiên (12 giờ) thì để sang ngày hôm sau mới mở lại, không mở lại ngay.
3. **Hết việc thì dừng phiên ngay**, không để chạy cho đủ 12 giờ.
4. **Không lấy việc mới ngoài bảng dưới.** Ô 11 và ô 12 ở mục 6 tạm dừng trên Molab.

Tình hình lúc lập lịch (19/12/2026 khoảng 23:00, từ HF): MoMoK VRD-Trans dmean xong `formal` (seed 44 xong 20:07), nên đủ
19 / 19 ô baseline. Feature-TransE FB15k-237-IMG và FB15K-237-ind xong E3 (sáng 19/12). E12 FB15k-237-IMG `rgb_only`
chưa có lần E3 nào.

| Ngày | Tài khoản A | Tài khoản B |
|---|---|---|
| 20/12 | A2: **Feature-TransE MKG-Y** (ô 9): tune `no_depth`, `depth`, rồi E3 seed 42. **Xong 18:06 ngày 20/12** | B2: E12 FB15k-237-IMG `rgb_only` E3 (3 seed, khoảng 2–3 giờ). Xong thì tài khoản B dừng hẳn |
| 21/12 | A2: **MKGformer** (ô 10) khi chủ repo báo notebook đã kiểm | nghỉ |
| 22/12 | A2: MKGformer nếu chưa chạy | nghỉ |

**Trần cho hai việc thêm:**
- **Feature-TransE MKG-Y:** tối đa 2 phiên. Ước gọn trong 1 phiên (MKG-Y nhỏ hơn FB15k-237-IMG nhiều); phiên đầu cho số đo thật.
- **MKGformer:** chỉ FB15k-237-IMG, config gốc, seed 42. Tối đa một lần chạy thử vài phút và **một phiên** chạy thật (ước 6–7
  giờ: pretrain 15 epoch, rồi 12 epoch × khoảng 26 phút). Nếu lần chạy thử ước quá 11 giờ, hoặc môi trường không chạy được
  trên GPU của Molab, thì bỏ và dùng số trong paper.

Sau khi ba việc trên xong (dự kiến khoảng 22/12), Molab dừng hẳn.

## 7. Ước lượng tổng

Tính lại 05/12/2026 từ B đã ghi, thời gian đo trên Molab và các lần đã có trên HF. Chi tiết từng (baseline, bộ dữ liệu) và cách tính thấp / cao: bảng giờ GPU ở P4.0.

| Phần | Giờ GPU còn lại |
|---|---|
| A1 (MoMoK cố định) | 85–150 |
| A2 (NativE cố định) | 55–95 |
| B1 (SNAG cố định; MKG-Y đã xong) | 70–120 |
| B2 (lần `author` SNAG VRD-Trans + NativE VRD-Trans) | 115–185 |
| Bể chung: ô baseline | 95–245 |
| Bể chung: E12 (không tính FB15K-237-ind) | 12–15 |
| Bể chung: E13 KGC 3D, E12 FB15K-237-ind (cả hai không chạy) | 0 |
| Bể chung: E13 độ mịn (`grid25_stats`) | 4–8 |
| **Tổng** | **khoảng 430–825** |
| Thêm 11/12/2026: Feature-TransE MMKG và Spatial-VG, MKGformer (bể chung, ô 9–11) | 43–46 |

- Chia đều cho 4 sandbox: khoảng 100–200 giờ mỗi sandbox. Chạy liên tục thì mất 4–8,5 ngày; tính cả lần khởi động lại và lúc chờ bấm chế độ kế tiếp thì khoảng 1,5–2,5 tuần.
- Khoảng rộng nhất là SNAG VRD-Trans (13/12/2026: còn 57–67 giờ, chỉ chạy config gốc) và MoMoK VRD-Trans (mỗi lần 8,5 giờ, có chạy lại theo luật hội tụ hay không).
- B2 giờ nặng nhất (NativE VRD-Trans 4,3 giờ mỗi lần), A2 nhẹ nhất: A2 xong phần cố định thì lấy MoMoK VRD-Trans dmean ở bể chung.
- Khi có đủ B, chủ repo tính lại bằng `--dry-run` rồi chia lại bể chung nếu cần.
