# Project-DL · Phân loại viêm phổi từ ảnh X-quang ngực

Project-DL nhận một ảnh X-quang ngực và dự đoán một trong hai nhãn của bộ dữ liệu, `NORMAL` (0) hoặc `PNEUMONIA` (1). Nhóm dùng chung manifest, cách chia dữ liệu và pipeline tiền xử lý để các kết quả có thể so sánh và tái lập. [Xem đặc tả 25 issues và tiêu chí nghiệm thu](Project-DL-Pipeline-25-Issues.md).

## Hiện đã có gì?

- [Manifest](artifacts/data/manifest.csv) ghi thông tin của **5.856 ảnh**. Mỗi dòng có ID ảnh, đường dẫn tương đối, nhãn, nhóm suy ra từ tên tệp và SHA-256.
- [Protocol A](artifacts/data/splits_protocol_a.csv) và [Protocol B](artifacts/data/splits_protocol_b.csv) chia **5.232 ảnh phát triển** thành 5 fold và giữ riêng **624 ảnh test gốc**. Đã kiểm tra cả 5 fold của Protocol B và không thấy nhóm hoặc SHA-256 trùng giữa train và validation.
- Baseline có hai split một lượt riêng ([holdout A](artifacts/data/holdout_protocol_a.csv) và [holdout B](artifacts/data/holdout_protocol_b.csv)). Holdout A có **239 nhóm** giao nhau giữa train và validation. Holdout B có **0 nhóm** giao nhau.
- [DataLoader](src/data/README.md) đã chạy thử trên ảnh thật với `stretch` và `letterbox`. CLI và notebook dùng cùng API. Validation, test và inference dùng chung phép tiền xử lý cố định.
- **#1 và #2** có [công cụ và hướng dẫn tải, dò, audit dữ liệu](docs/README.md), [báo cáo audit dữ liệu](reports/data/data01_dataset_audit.md) và [kết quả kiểm tra split từng fold](reports/data/data02_split_audit.md).
- **#4** có 5 chiến lược cân bằng lớp và các biến thể JPEG/độ phân giải. [Báo cáo kiểm tra trên dữ liệu thật](reports/data/data04_preprocessing.md)
- **#5** có [unit test tầng dữ liệu](tests/) dùng ảnh và manifest tổng hợp. [Xem lệnh chạy trên CPU](docs/data_pipeline.md#unit-test-tầng-dữ-liệu)

Bộ test tầng dữ liệu đã chạy trên CPU local và sẽ được chạy trên GitHub Actions khi workflow của nhóm sẵn sàng. Các thư mục chỉ có `.gitkeep` đang chờ triển khai.

## Chạy thử lần đầu

**1. Chuẩn bị dữ liệu.** Từ thư mục dự án, chạy `bash scripts/download_data.sh` để tải bộ **Chest X-Ray Images (Pneumonia)** vào `../chest_xray`. Nếu đã có ảnh, dùng thư mục chứa trực tiếp `train/`, `val/` và `test/`. [Hướng dẫn tải và mount](docs/README.md)

**2. Tạo môi trường Python 3.12.** Mở Terminal tại thư mục chứa README này rồi chạy:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 torchvision==0.21.0
```

Nếu đã có môi trường ở thư mục cha, có thể dùng `../.venv/bin/python` trong lệnh bên dưới.

**3. Kiểm tra một batch train và một batch validation.** Lệnh mặc định dùng Protocol B, fold 0.

```bash
.venv/bin/python -m src.data --data-root ../chest_xray --fold 0 --batch-size 32 --num-workers 0 --seed 42
```

Kết quả mong đợi là **4.168 ảnh train**, **1.064 ảnh validation** và tensor ảnh có shape `[32, 3, 224, 224]`. Nếu dữ liệu nằm ở vị trí khác, đổi giá trị `--data-root` thành đường dẫn tới thư mục chứa trực tiếp `train/`, `val/` và `test/`. [Xem thêm cách dùng trong notebook và cách tạo lại split](docs/data_pipeline.md).

## Đọc split để train và đánh giá

| Giao thức | Cách chia | Mục đích |
|---|---|---|
| **A** | Chia theo từng ảnh. Ảnh cùng nhóm có thể xuất hiện ở cả train và validation. | Đối chứng để đo ảnh hưởng của cách chia. |
| **B** | Giữ các ảnh cùng nhóm hoặc trùng SHA-256 trong cùng fold. Nhóm được suy ra từ tên tệp. | Giao thức chính cho các thí nghiệm. |

Ví dụ khi chạy **fold 0**, các dòng `partition=development` có `fold=0` là validation. Các dòng development ở fold 1–4 là train. Các dòng `partition=test` để trống cột `fold` và được dùng ở bước đánh giá cuối. Chọn checkpoint, cấu hình và ngưỡng trên dữ liệu phát triển trước khi mở test.

## Phân công và bàn giao

| Thành viên | Issues | Làm ở đâu | Bàn giao gì |
|---|---|---|---|
| **1 · Data & Splits** | #1–#5 | [`src/dataset.py`](src/dataset.py), [`src/data/`](src/data/), [`scripts/`](scripts/), [`configs/data/`](configs/data/), [`tests/`](tests/) | Manifest, split và API DataLoader cho Member 2–4. Lưu báo cáo ở [`reports/data/`](reports/data/). |
| **2 · Core & CI** | #6–#10 | [`src/models/`](src/models/), [`configs/baseline/`](configs/baseline/), [`tests/core/`](tests/core/), [`.github/workflows/`](.github/workflows/). Đặt CLI train/evaluate trong `src/`. | Cấu hình, checkpoint, log và dự đoán baseline ở [`artifacts/baseline/`](artifacts/baseline/) cho Member 3–4. |
| **3 · Research & Ensemble** | #11–#15 | [`src/evaluation/`](src/evaluation/), [`configs/experiments/`](configs/experiments/), [`notebooks/`](notebooks/) | Dự đoán out-of-fold, kết quả thí nghiệm, checkpoint và ngưỡng ensemble ở [`artifacts/research/`](artifacts/research/) cho Member 4–5. |
| **4 · Audit & XAI** | #16–#20 | [`src/audit/`](src/audit/), [`src/explainability/`](src/explainability/), [`tests/xai/`](tests/xai/) | API Grad-CAM, báo cáo kiểm toán và giới hạn ở [`reports/audit/`](reports/audit/) cho Member 3 và 5. |
| **5 · Provenance, Demo & Docs** | #21–#25 | [`app/`](app/), [`clinical_review_package/`](clinical_review_package/), [`reports/final/`](reports/final/), [`slides/`](slides/) | Bản kết quả đóng băng có checksum ở [`artifacts/final/`](artifacts/final/), demo, báo cáo, Model Card và slide cho cả nhóm. |

## Đưa thay đổi lên GitHub

Làm trên nhánh riêng theo nhóm việc, chẳng hạn `member1/data-pipeline`. Dùng `git status --short` để kiểm tra file trước khi commit. Commit mã nguồn, cấu hình, tài liệu, test nhỏ và các CSV manifest, holdout, 5-fold trong [`artifacts/data/`](artifacts/data/). Giữ ảnh gốc, `.venv/`, `__pycache__/`, checkpoint lớn và thông tin đăng nhập ngoài Git. Đặt workflow GitHub Actions tại `.github/workflows/` ở gốc repository Git.
