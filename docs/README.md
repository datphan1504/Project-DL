# Tài liệu dữ liệu Project-DL

## DATA-01 · Tải, dò và kiểm toán dữ liệu

Nhóm dùng bản **Chest X-Ray Images (Pneumonia) v2** từ Kaggle. Nếu đã có thư mục ảnh, có thể chuyển ngay sang bước audit. [Nguồn tải](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) · [Báo cáo nguồn và giấy phép](../reports/data/data01_dataset_audit.md)

Chạy từ thư mục chứa `src/` và `scripts/`. Lệnh tải cần Bash, curl và Python. Theo mặc định, ảnh được giải nén vào `../chest_xray`.

```bash
bash scripts/download_data.sh
```

Nếu đã tải ZIP, có thể giải nén trực tiếp và chọn thư mục chứa `chest_xray`.

```bash
bash scripts/download_data.sh --archive /path/to/chest-xray-pneumonia.zip --output-dir ../data
```

Script chỉ lấy ảnh trong sáu thư mục lớp thuộc cây chính, bỏ qua metadata macOS và cây ảnh lồng. Nếu đích đã tồn tại, script báo lỗi để tránh ghi đè.

### Dò thư mục và chạy audit

Với Python đã cài Pillow, truyền thư mục ảnh hoặc thư mục cha vào lệnh sau. Đổi `python` sang đường dẫn môi trường ảo đang dùng nếu cần.

```bash
python -m scripts.audit_dataset --root-dir ../chest_xray
```

- **Local:** nếu để `chest_xray` cạnh thư mục dự án, có thể bỏ cờ `--root-dir`.
- **Kaggle:** sao chép hoặc clone code vào runtime trước, sau đó chạy `python -m scripts.audit_dataset --root-dir /kaggle/input` từ thư mục dự án. Hàm dò theo cấu trúc `train/val/test`, dùng được với cả mount trực tiếp theo tên dataset và mount lồng theo tài khoản.
- **Google Colab:** mount Drive rồi truyền đường dẫn thư mục ảnh hoặc thư mục cha. Xem cell mẫu để chạy DataLoader. [Hướng dẫn Colab](data_pipeline.md#mount-dữ-liệu-trên-google-colab)

Nếu bỏ `--root-dir`, biến môi trường `CXR_DATA_ROOT` có thể chỉ định nơi tìm. Hàm `find_data_root()` chọn cấu trúc hợp lệ gần nhất trong mỗi vị trí tìm kiếm. Nếu có hai bộ dữ liệu cùng độ sâu, truyền đường dẫn cụ thể để chọn phiên bản.

Để xuất thử manifest mới, truyền `--manifest-out` với đường dẫn CSV chưa tồn tại.

```bash
audit_dir="$(mktemp -d)"
python -m scripts.audit_dataset --root-dir ../chest_xray --manifest-out "$audit_dir/manifest.csv"
cmp artifacts/data/manifest.csv "$audit_dir/manifest.csv"
```

### Kết luận audit

Đã parse thành công **5.856/5.856** tên tệp và xác nhận **0 lỗi giải mã JPEG**. So sánh tập train và test gốc bằng số `person<N>` cho **170** số giao nhau. Khi thêm subtype `bacteria` hoặc `virus` vào khóa viêm phổi và dùng khóa riêng cho ảnh bình thường, toàn bộ dữ liệu có **4.097 nhóm** và **0 nhóm giao nhau** giữa các split gốc. [Bảng audit đầy đủ](../reports/data/data01_dataset_audit.md)

## Dùng dữ liệu trong thí nghiệm

- [DATA-02 · Báo cáo kiểm tra Protocol A/B](../reports/data/data02_split_audit.md)
- [DATA-03 đến DATA-05 · DataLoader, cấu hình tiền xử lý và test](data_pipeline.md)
