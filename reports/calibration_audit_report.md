# Calibration Audit — Phân rã khoảng cách độ đặc hiệu & Hiệu chuẩn Pre-/Post-Ensemble

Không huấn luyện lại mạng nào. Toàn bộ phân tích chạy trên prediction OOF và
benchmark đã đóng băng ở mức **filename-derived group**.

Tái tạo:

```bash
python scripts/calibration_audit.py --verify-frozen
```

## Câu hỏi nghiên cứu

Phân rã phần độ đặc hiệu bị mất khi chuyển từ OOF sang benchmark thành ba thành
phần cần ba biện pháp xử lý khác nhau:

1. mất khả năng phân biệt dưới dịch chuyển miền;
2. điểm làm việc (operating point) không chuyển giao được từ nguồn sang đích;
3. xác suất dự đoán bị lệch thang hiệu chuẩn (miscalibration).

## Phép kiểm tra bất biến đơn điệu (`monotonic_invariance_check`)

Các bộ hiệu chuẩn tham số (`temperature`, `intercept`, `platt`, `beta`) đều đơn
điệu tăng nghiêm ngặt theo điểm số. Khi áp dụng **sau khi đã gộp ensemble**
(post-ensemble) rồi chọn lại ngưỡng trên cùng thứ hạng OOF dưới cùng ràng buộc
độ nhạy $\ge 97\%$, bất đẳng thức $f(p) \ge f(t) \iff p \ge t$ buộc mọi quyết
định phân loại giữ nguyên tuyệt đối.

`monotonic_invariance_check` đạt **100% (`True`)** trên cả 4 cấu hình Baseline
v4 lẫn mô hình **Ensemble cuối (`ResNet18 + DenseNet121`)** (ngưỡng khóa OOF gốc
`0.587268`, độ đặc hiệu `0.822222`, độ nhạy `0.995074` giữ nguyên không đổi qua
mọi bộ hiệu chuẩn đơn điệu).

## Kết quả 1 — Ở miền nguồn (OOF cross-fitted), hiệu chuẩn giảm mạnh ECE

Từ `notebooks/results_v4/results_calibration_metrics.csv` (fit trên 4 fold, đánh
giá trên fold còn lại):

| Cấu hình | ECE adaptive (raw) | ECE adaptive (Platt) | Brier (raw) | Brier (Platt) |
|---|---:|---:|---:|---:|
| letterbox+nhẹ | 0,0067 | **0,0013** | 0,0095 | 0,0087 |
| stretch+nhẹ | 0,0086 | **0,0020** | 0,0106 | 0,0101 |
| letterbox+mạnh | 0,0064 | **0,0020** | 0,0112 | 0,0114 |
| stretch+mạnh | 0,0232 | **0,0028** | 0,0206 | 0,0165 |

## Kết quả 2 — Ở miền đích (benchmark), calibrator học từ nguồn làm sai số tệ hơn

Khi áp lên benchmark (`notebooks/results_v4/results_pre_vs_post_ensemble_calibration.csv`
và hình [`../notebooks/results_v4/figures/reliability_oof_vs_benchmark.png`](../notebooks/results_v4/figures/reliability_oof_vs_benchmark.png)):

| Cấu hình | Brier raw | Brier intercept (pre) | ECE raw | ECE intercept (pre) |
|---|---:|---:|---:|---:|
| letterbox+nhẹ | 0,2028 | 0,2318 | 0,2348 | 0,2647 |
| stretch+nhẹ | 0,1489 | 0,1851 | 0,1847 | 0,2232 |
| letterbox+mạnh | 0,1943 | 0,2173 | 0,2364 | 0,2606 |
| stretch+mạnh | **0,0861** | 0,1391 | **0,1212** | 0,1870 |

Trên mô hình **Ensemble cuối (`ResNet18 + DenseNet121`)**, hiệu chuẩn hậu kiểm
học từ OOF cũng giữ nguyên Brier ở `0,0898` (`raw`) / `0,0903` (`temperature`),
trong khi `intercept` / `platt` / `beta` đẩy Brier lên `0,1404–0,1440` và ECE
adaptive từ `0,1266` lên `0,1846–0,1880`. Nguyên nhân: calibration intercept
trên benchmark âm sâu (`−2,07` đến `−3,30`) do dịch chuyển miền lớp `NORMAL`
(xem [`prior_shift_report.md`](prior_shift_report.md)), một độ lệch không hề tồn
tại trong OOF nên không một ánh xạ chỉ học từ miền nguồn nào ước lượng được.

## Kết quả 3 — Đối chiếu Pre-Ensemble vs Post-Ensemble & ổn định điểm làm việc

Từ `notebooks/results_v4/results_calibration_gap_decomposition.csv` và
`notebooks/results_v4/results_calibration_operating_points.csv`:

- **Post-ensemble (`Operating Point B` — chọn lại ngưỡng OOF sau hiệu chuẩn):**
  phục hồi độ đặc hiệu ở mức group của ensemble cuối đúng bằng **0,000** (bất
  biến toán học), còn ở mức gộp từ ảnh sang group của Baseline v4 dao động từ
  `−0,022` đến `0,000`.
- **Pre-ensemble (hiệu chuẩn từng fold trước khi lấy trung bình):** ở
  `stretch+mạnh`, `intercept` và `beta` nâng độ đặc hiệu từ `0,769` lên `0,809`
  (`+0,040`, KTC 95% `[+0,018; +0,067]`, độ nhạy giữ `0,995`), trong khi ở hai
  cấu hình `letterbox` thay đổi $\le 0$. Tuy nhiên AUC không tăng (`0,9779` →
  `0,9777`, tương quan hạng Spearman `0,9985`) và OOF single-model không cung
  cấp bất kỳ tín hiệu phía nguồn nào để chọn pre-ensemble mà không nhìn vào
  benchmark.
- **Operating Point C (ngưỡng cố định `0.5` sau hiệu chuẩn):** làm lệch độ nhạy
  và độ đặc hiệu tùy theo từng họ calibrator vì độ dốc và hệ số chặn OOF không
  phản ánh miền đích.

## Kết luận phương pháp luận

1. Miscalibration trên tập test là hệ quả của **dịch chuyển miền thu nhận ảnh
   lớp `NORMAL`**, không phải lỗi hiệu chuẩn nội tại của mô hình trên phân phối
   nguồn.
2. Không áp dụng hậu hiệu chuẩn học từ OOF lên mô hình cuối vì không cải thiện
   proper scoring rules ở miền đích và không có cổng chọn hợp lệ từ phía nguồn.
3. Không diễn giải xác suất đầu ra của mô hình như xác suất nguy cơ lâm sàng đã
   hiệu chuẩn nếu chưa có tập hiệu chuẩn độc lập từ bệnh viện đích.

## File sinh ra

```text
notebooks/results_v4/results_calibration_metrics.csv
notebooks/results_v4/results_calibration_operating_points.csv
notebooks/results_v4/results_calibration_gap_decomposition.csv
notebooks/results_v4/results_pre_vs_post_ensemble_calibration.csv
notebooks/results_v4/figures/reliability_oof_vs_benchmark.png
notebooks/results_v4/figures/score_distribution_oof_vs_benchmark.png
```
