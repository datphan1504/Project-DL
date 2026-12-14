# Phase 2A — Nguồn gốc của dịch chuyển trong lớp NORMAL

Không huấn luyện lại mạng nào. Đơn vị suy luận là filename-derived group.

Tái tạo:

```bash
python scripts/fold_matched_score_shift.py
python scripts/jpeg_encoding_audit.py --verify-frozen
python scripts/extract_nuisance_features.py
python scripts/nuisance_domain_screen.py
python scripts/nuisance_matching.py
python scripts/nuisance_domain_models.py
python scripts/paired_shortcut_reliance.py
```

## Tóm tắt

Ảnh `NORMAL` trong tập train được lưu ở **JPEG quality 95,5**; mọi nhóm còn lại —
kể cả `NORMAL` trong tập test — ở **quality 75,0**. Xác nhận trực tiếp từ bảng
lượng tử hóa trong header JPEG, không phải suy ra từ dung lượng file.

Chênh lệch này nhìn thấy được trong pixel, tách hai lớp trong development gần
như hoàn hảo, và biến mất hoàn toàn ở benchmark. Một cơ chế duy nhất giải thích
mọi quan sát của dự án.

## Bước 0 — Đo lại shift bằng cùng một scoring function

Phép đo ở [`prior_shift_report.md`](prior_shift_report.md) đặt OOF single-model
cạnh benchmark ensemble. Đo lại bằng chính mô hình fold *k* trên cả hai phía
(`notebooks/results_v4/results_fold_matched_score_shift.csv`):

| Cấu hình | KS NORMAL (trung vị, 5 fold) | KS PNEUMONIA | Tỉ số KS | Tỉ số W₁ |
|---|---|---|---:|---:|
| letterbox+nhẹ | 0,673 [0,622–0,692] | 0,118 | **5,7×** | 13,9× |
| stretch+nhẹ | 0,604 [0,586–0,653] | 0,073 | **8,3×** | 19,3× |
| letterbox+mạnh | 0,661 [0,594–0,689] | 0,096 | **6,9×** | 10,9× |
| stretch+mạnh | 0,571 [0,473–0,597] | 0,083 | **6,9×** | 9,0× |

Bất đối xứng giữ nguyên, ổn định qua clip `1e-4` đến `1e-8`. Không phải hiệu ứng
đo lường.

## Tầng 1 — Đặc trưng nào phân biệt NORMAL nguồn với NORMAL đích

41 feature thuộc 3 họ đăng ký trước (`geometry`, `photometry`, `quality`), trích
trên ảnh gốc trước resize (`notebooks/results_v4/results_normal_domain_shift.csv`):

| Feature | NORMAL dev→ben | PNEUMONIA dev→ben | Lớp trong dev | Lớp trong ben |
|---|---:|---:|---:|---:|
| **file_size_per_pixel** | **0,998** | 0,528 | **0,999** | **0,505** |
| **noise_estimate** | **0,990** | 0,541 | **0,985** | 0,598 |
| file_size_bytes | 0,946 | 0,502 | 0,998 | 0,892 |
| laplacian_variance | 0,808 | 0,596 | 0,504 | 0,850 |
| aspect | 0,704 | 0,506 | 0,882 | 0,700 |

Trong development, dung lượng trên mỗi pixel tách `NORMAL` khỏi `PNEUMONIA` ở
**AUC 0,999**. Ở benchmark, **0,505** — đúng bằng ngẫu nhiên. Chỉ 5/41 feature
qua cổng sàng lọc (`|SMD| >= 0.5` hoặc `AUC >= 0.70`, kèm Holm `p < 0.05`); họ
`photometry` không có feature nào qua cổng.

## Kiểm chứng ở cấp header JPEG

Dung lượng trên mỗi pixel chưa tự chứng minh chất lượng nén khác nhau vì còn phụ
thuộc entropy nội dung và độ sắc nét. Bảng lượng tử hóa thì khác: nó là thiết
lập của bộ mã hóa nằm trong file header (`notebooks/results_v4/jpeg_encoding_audit.csv`):

| Thư mục | n | Quality ước lượng | p25–p75 | qtable phổ biến nhất |
|---|---:|---:|---|---|
| **train/NORMAL** | 1.341 | **95,5** | 95,5–95,5 | `bc79aa8c5699` (96,9%) |
| train/PNEUMONIA | 3.875 | 75,0 | 75,0–75,0 | `5fe3e571bb5a` (89,3%) |
| val/NORMAL | 8 | 91,8 | 89,2–92,8 | `8150a566ea61` (37,5%) |
| val/PNEUMONIA | 8 | 75,0 | 75,0–75,0 | `5fe3e571bb5a` (100,0%) |
| test/NORMAL | 234 | 75,0 | 75,0–75,0 | `5fe3e571bb5a` (100,0%) |
| test/PNEUMONIA | 390 | 75,0 | 75,0–75,0 | `5fe3e571bb5a` (90,3%) |

`train/PNEUMONIA` và `test/NORMAL` dùng **bảng lượng tử hóa giống hệt nhau**
(`5fe3e571bb5a`, tổng 64 hệ số = 1.858). `train/NORMAL` dùng bảng riêng
(`bc79aa8c5699`, tổng 64 hệ số = 330, mịn hơn 5,6 lần).

| Miền | Tỉ lệ ảnh dùng qtable dùng chung giữa hai lớp | Tỉ lệ ảnh qtable xác định riêng một lớp |
|---|---:|---:|
| development (`train` + `val`) | **3,4%** | **96,6%** |
| benchmark (`test`) | **93,9%** | **6,1%** |

Trong tập development, **96,6%** ảnh mang bảng lượng tử hóa chỉ xuất hiện ở một
lớp duy nhất. Tín hiệu này nhìn thấy trực tiếp trong pixel: tương quan Spearman
giữa `file_size_per_pixel` và `noise_estimate` đạt **+0,941**.

## Tầng 2 — Liên hệ với score và lỗi trong riêng benchmark NORMAL

Từ `notebooks/results_v4/results_nuisance_error_association.csv`:

| Feature | \|rho\| TB | Cliff's delta TB | Số cấu hình p<0,05 |
|---|---:|---:|---:|
| file_size_bytes | 0,493 | −0,566 | **4/4** |
| aspect | 0,485 | +0,558 | 4/4 |
| laplacian_variance | 0,333 | +0,459 | 4/4 |
| noise_estimate | 0,247 | +0,357 | 4/4 |
| file_size_per_pixel | 0,177 | +0,257 | 3/4 |

## Tầng 3 — Đối sánh ghép cặp theo biến nhiễu (`nuisance_matching`)

Ghép cặp 1–1 giữa `NORMAL` nguồn và `NORMAL` đích trong caliper `0.2 SD`, không
dùng điểm số mô hình (`notebooks/results_v4/results_nuisance_matching.csv`):

| Feature | SMD trước | Cặp ghép được | Tỉ lệ | Khả thi |
|---|---:|---:|---:|---|
| file_size_per_pixel | −6,01 | 3 | **1,3%** | Không |
| noise_estimate | −2,29 | 3 | **1,3%** | Không |
| propensity đa biến | +5,50 | **0** | **0,0%** | Không |
| file_size_bytes | −1,80 | 67 | 29,8% | Có (giảm 46,7–55,7% W₁, p=0,0000) |
| aspect | +0,82 | 173 | 76,9% | Có (chỉ giảm 13,2–16,8% W₁) |
| laplacian_variance | −0,77 | 102 | 45,3% | Có (làm khoảng cách tệ hơn −18% đến −24%) |

Hai đặc trưng nén mạnh nhất và propensity đa biến **không có vùng chồng lấn
chung** (`0` cặp ghép trên propensity đa biến). Cùng với kết quả can thiệp nén
lại JPEG Q85 / hạ độ phân giải 128px tại
[`data/data04_preprocessing.md`](data/data04_preprocessing.md), việc nén lại
trên ảnh đã mất thông tin lượng tử hóa thô từ trước không thể khôi phục thông
tin tần số cao đã mất, nên không xóa bỏ được hoàn toàn dấu vết thu nhận ảnh.

## Phase 2A.2 — Mô hình kiểm toán miền đa biến

Chỉ dùng 41 đặc trưng thu nhận, chia chéo 5-fold theo group
(`notebooks/results_v4/results_multivariable_domain_models.csv`):

| Lớp | Mô hình | AUC OOF | Theo từng fold |
|---|---|---:|---|
| **NORMAL** | logistic | **1,0000** | 1,000 × 5 |
| **NORMAL** | boosting | **0,9999** | 1,000 × 5 |
| PNEUMONIA | logistic | 0,6853 | 0,632–0,729 |
| PNEUMONIA | boosting | 0,7743 | 0,740–0,821 |

Dự đoán ca `NORMAL` nào ở benchmark trở thành false positive chỉ từ đặc trưng
thu nhận đạt AUC OOF **0,836–0,888** trên cả 4 cấu hình.

## Diễn giải phương pháp luận

- **Được phép khẳng định:** Khác biệt mã hóa JPEG giữa hai lớp trong tập
  development (`96,6%` bảng lượng tử hóa gắn riêng theo lớp) để lại dấu vết
  pixel mạnh, giải thích sự bão hòa validation nội bộ và cú sụp độ đặc hiệu tập
  trung ở lớp `NORMAL` của tập test.
- **Giới hạn:** Tương quan quan sát và phép ghép cặp không thay thế dữ liệu đa
  nguồn có nhãn cân bằng qua cùng quy trình thu nhận; không được dùng kết quả
  kiểm toán trên benchmark để tinh chỉnh ngược mô hình rồi tuyên bố benchmark là
  tập kiểm định độc lập mới.

## File sinh ra

```text
notebooks/results_v4/jpeg_encoding_audit.csv
notebooks/results_v4/results_fold_matched_score_shift.csv
notebooks/results_v4/results_normal_domain_shift.csv
notebooks/results_v4/results_nuisance_error_association.csv
notebooks/results_v4/results_nuisance_matching.csv
notebooks/results_v4/results_multivariable_domain_models.csv
notebooks/results_v4/results_paired_shortcut_reliance.csv
```
