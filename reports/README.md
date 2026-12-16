# Reports — Chuỗi Báo cáo Kiểm toán Dữ liệu, Thiên lệch & Hiệu chuẩn

Các báo cáo dưới đây ghi lại mạch điều tra khoa học theo từng giai đoạn nghiên
cứu (chạy trên prediction đã đóng băng, không huấn luyện lại mạng nào). Kết quả
ensemble RES-04 (`ResNet18 + DenseNet121`, ngưỡng khóa OOF `0.587268`) được trình
bày tại [`../docs/res04_ensemble_and_paired_tests.md`](../docs/res04_ensemble_and_paired_tests.md).
Mô hình đang phục vụ là bản huấn luyện lại (release v2, ngưỡng `0.502235`), xem
[`../docs/release_v2.md`](../docs/release_v2.md); Grad-CAM hậu kiểm của v2 nằm tại
[`../artifacts/final/explainability_v2/`](../artifacts/final/explainability_v2/).

## Thứ tự đọc (Milestone 3 — Audit & XAI)

1. [`prior_shift_report.md`](prior_shift_report.md) — **Phase 2A.0 (`XAI-02`)**:
   phân tích dịch chuyển tỉ lệ lớp (`P(Y)`) và bác bỏ giả định label shift
   thuần túy bằng khoảng cách có điều kiện theo lớp (`P(score | Y)`).
2. [`phase2a_revised_report.md`](phase2a_revised_report.md) — **Phase 2A (`XAI-01`)**:
   nguồn gốc dịch chuyển trong lớp `NORMAL` và bằng chứng định lượng đường tắt
   lượng tử hóa JPEG (`96.6%` ảnh development dùng bảng lượng tử hóa riêng theo
   lớp; không có Phase 2B riêng vì đã gộp trực tiếp vào chuỗi kiểm chứng).
3. [`phase2c_representation_audit.md`](phase2c_representation_audit.md) —
   **Phase 2C (`XAI-03`)**: thăm dò biểu diễn ẩn qua các tầng `layer1` đến
   `penultimate` bằng linear probes chia chéo theo group, đo liên kết hướng và
   chứng minh độ chồng lấn positivity chỉ đạt `0.4%`.
4. [`calibration_audit_report.md`](calibration_audit_report.md) —
   **Calibration Audit (`XAI-02`)**: phân rã độ sụt giảm độ đặc hiệu, kiểm tra
   bất biến đơn điệu khi chọn lại ngưỡng OOF và đối chiếu hiệu chuẩn pre- vs
   post-ensemble.

## Báo cáo kiểm toán tầng dữ liệu (Milestone 1–2)

- [`data/data01_dataset_audit.md`](data/data01_dataset_audit.md) — kiểm toán
  cấu trúc bộ dữ liệu gốc (`DATA-01`).
- [`data/data02_split_audit.md`](data/data02_split_audit.md) — đối chiếu
  Protocol A vs Protocol B (`DATA-02`).
- [`data/data04_preprocessing.md`](data/data04_preprocessing.md) — can thiệp
  cân bằng lớp, chuẩn hóa JPEG và độ phân giải (`DATA-04`).
