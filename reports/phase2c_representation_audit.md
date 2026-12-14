# Phase 2C — Biểu diễn ẩn mã hóa gì, và dữ liệu có cho phép gỡ không

Không huấn luyện lại mạng nào. Probe tuyến tính chia chéo 5-fold theo group trên
encoder đóng băng.

Tái tạo:

```bash
python scripts/representation_audit.py --verify-frozen
python scripts/error_probe_checks.py --verify-frozen
```

## Kết quả 1 — Miền thu nhận được mã hóa ngay từ `layer1`, mạnh vượt trội ở NORMAL

ROC-AUC OOF của linear probe đọc miền thu nhận (`development` vs `benchmark`) từ
activation đã global-average-pooling
(`notebooks/results_v4/results_representation_probes.csv`):

| Tầng | B0 (`resnet18`): NORMAL | B0: PNEUMONIA | B1 (`stretch_manh`): NORMAL | B1: PNEUMONIA |
|---|---:|---:|---:|---:|
| `layer1` | **0,941** | 0,661 | **0,937** | 0,729 |
| `layer2` | **0,954** | 0,694 | **0,950** | 0,705 |
| `layer3` | **0,978** | 0,727 | **0,956** | 0,693 |
| `layer4` | **0,974** | 0,701 | **0,956** | 0,695 |
| `penultimate` | **0,974** | 0,701 | **0,956** | 0,695 |

Ngay từ `layer1`, biểu diễn ẩn đã phân biệt ảnh `NORMAL` đến từ development hay
benchmark ở **AUC 0,94** và tăng lên **0,96–0,98** từ `layer3`. Với `PNEUMONIA`,
AUC chỉ ở mức `0,66–0,73`: thông tin miền hiện diện ở cả hai lớp nhưng bất đối
xứng rất mạnh ở `NORMAL`, khớp hoàn toàn với chuỗi bằng chứng ở
[`phase2a_revised_report.md`](phase2a_revised_report.md).

## Kết quả 2 — Embedding tầng áp chót hồi quy mạnh lên đặc trưng thu nhận

Hệ số xác định $R^2$ OOF khi hồi quy Ridge từ `penultimate` embedding:

| Mục tiêu | B0 (`letterbox+nhẹ`) | B1 (`stretch+mạnh`) |
|---|---:|---:|
| `file_size_per_pixel` | **0,868** | **0,814** |
| `megapixels` gốc | **0,844** | **0,838** |
| `noise_estimate` | 0,661 | 0,613 |
| `laplacian_variance` | 0,363 | 0,285 |

## Kết quả 3 — Kiểm tra tính độc lập của phân hoạch hard-NORMAL

Probe tuyến tính phân tách FP với TN trong riêng benchmark `NORMAL` đạt AUC
**0,984** (B0) và **0,978** (B1). Để loại trừ khả năng probe chỉ dựng lại chính
đường biên tuyến tính của lớp `fc`, hai phép kiểm định độc lập trong
`scripts/error_probe_checks.py` chiếu bỏ hoàn toàn vector phân loại bệnh lý
$w_1 - w_0$ và dự đoán chéo lỗi giữa hai mô hình
(`notebooks/results_v4/results_error_probe_checks.csv`):

| Embedding của | Dự đoán lỗi của | AUC nguyên bản | AUC sau khi chiếu bỏ hướng bệnh |
|---|---|---:|---:|
| B0 | B0 (cùng mô hình) | 0,9842 | **0,9832** |
| B0 | B1 (chéo mô hình) | 0,9524 | **0,9532** |
| B1 | B0 (chéo mô hình) | 0,9438 | **0,9334** |
| B1 | B1 (cùng mô hình) | 0,9777 | **0,9710** |

Loại bỏ hướng phân loại tuyến tính gần như không làm giảm AUC, và embedding của
mô hình này dự đoán được lỗi của mô hình kia ở **0,93–0,95**.

## Kết quả 4 — Độ thẳng hàng hướng (Direction Alignment) & phân phối null hoán vị

Cosine giữa vector probe miền trong `NORMAL` và vector phân loại bệnh lý
$w_1 - w_0$, đối chiếu với 2.000 vector ngẫu nhiên đẳng hướng trong không gian
512 chiều (`notebooks/results_v4/results_direction_alignment.csv`,
`notebooks/results_v4/results_direction_alignment_null.csv`):

| Cấu hình | Cosine quan sát | Null trung bình | Null SD | p hai phía |
|---|---:|---:|---:|---:|
| B0 (`resnet18`) | +0,1098 | −0,0000 | 0,0451 | **0,0150** |
| B1 (`stretch_manh`) | +0,0634 | −0,0011 | 0,0444 | 0,1595 |

Hai hướng tuyến tính chỉ liên kết yếu (B1 không phân biệt được với ngẫu nhiên ở
$p = 0,16$).

## Kết quả 5 — Giới hạn nhận dạng do vi phạm điều kiện chồng lấn (Positivity)

| Phép đo chồng lấn theo vector đặc trưng nhiễu | Kết quả |
|---|---|
| Giữa hai **lớp** trong tập development | **0,4%** mẫu nằm trong vùng chung |
| Giữa hai **miền** trong riêng lớp `NORMAL` | **0,0%** — không có vùng chồng lấn |
| Khoảng cách trung vị giữa hai miền (`NORMAL`) | **13,53** đơn vị log-odds |

Dù hướng tuyến tính liên kết yếu, với **99,6%** dữ liệu development bị xác định
nhãn bởi riêng đặc trưng thu nhận, dữ liệu đơn nguồn này không thỏa điều kiện
positivity để huấn luyện adversarial deconfounding (GRL/DANN/GroupDRO) một cách
có thể kiểm chứng. Bước kiểm tra tiếp theo cho 52 ca FP khó cần đánh giá đọc
phim mù độc lập bởi chuyên gia lâm sàng (xem gói tiền đăng ký `APP-02`) thay vì
khẳng định nhân quả từ embedding.

## File sinh ra

```text
notebooks/results_v4/results_representation_probes.csv
notebooks/results_v4/results_direction_alignment.csv
notebooks/results_v4/results_error_probe_checks.csv
notebooks/results_v4/results_direction_alignment_null.csv
```
