# DATA — Data Engineering, Protocol Split & Dataset Audit

## [DATA-01] Thu thập dữ liệu, xử lý mount đa môi trường & kiểm toán cấu trúc Dataset — [#1](https://github.com/datphan1504/Project-DL/issues/1)

### Mô tả công việc

Xây dựng công cụ tải dữ liệu **Chest X-Ray Images (Pneumonia)** từ Kaggle và hàm tự động dò tìm thư mục gốc dataset an toàn trên Local, Google Colab và hai kiểu mount thực tế của Kaggle.

Viết script kiểm toán toàn bộ **5.856 file ảnh** để kiểm chứng nghi vấn rò rỉ 170 ID dạng `person<N>` giữa tập train và test gốc, kiểm chứng giả thuyết đây là hai dãy đếm độc lập giữa bacteria và virus.

### File / Module liên quan

- `scripts/download_data.sh`
- `find_data_root()` trong `src/dataset.py`
- `scripts/audit_dataset.py`
- Cập nhật mục kết luận audit tại `docs/README.md`.

### Acceptance Criteria

- [ ] `find_data_root()` tự động dò tìm theo thư mục mốc (`train/`, `val/`, `test/`), hỗ trợ cả hai kiểu đường dẫn mount trên Kaggle mà không hardcode.
- [ ] Loại bỏ khỏi quá trình thu thập và đếm ảnh thư mục rác `__MACOSX`, file resource-fork `._*.jpeg` và cây thư mục lồng `chest_xray/chest_xray/`, đảm bảo đếm đúng 5.856 ảnh thay vì 11.712.
- [ ] Chạy `python -m scripts.audit_dataset --root-dir <path>` và parse thành công 100% tên file (0 lỗi parse).
- [ ] Xuất bảng thống kê kiểm chứng khóa nhóm chuẩn `(subtype, person<N>)`, với kết quả kỳ vọng 4.097 nhóm bệnh nhân và 0 chồng lấn giữa các split gốc, giải quyết 170 trường hợp trùng số `person<N>` giả tạo.

### Quy chuẩn kỹ thuật & Pull Request

- Nhánh gợi ý: `feat/data-01-ingestion-and-audit`
- Tuân thủ PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy đầy đủ:

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```

---

## [DATA-02] Xây dựng bộ chia dữ liệu Protocol A (Image-level) & Protocol B (Patient-grouped) — [#2](https://github.com/datphan1504/Project-DL/issues/2)

### Phân công

- **Phụ trách:** Thành viên 1 (Data Engineering, Protocol Split & Dataset Audit)
- **Giai đoạn:** Milestone 1
- **Phụ thuộc:** [DATA-01](https://github.com/datphan1504/Project-DL/issues/1)

### Mô tả công việc

Tập `val/` gốc của dataset chỉ có 16 ảnh (8 ảnh mỗi lớp), không đủ độ tin cậy thống kê để chọn checkpoint. Xây dựng module gộp train + val gốc thành **development pool**, rồi chia lại thành train/val mới theo hai giao thức đối chứng, vẫn giữ nguyên `test/` gốc làm holdout:

- **Protocol A — `a_paper_compatible`:** Chia ở mức ảnh, tái hiện cách chia phổ biến trong các bài báo cũ để đo mức thổi phồng validation metric.
- **Protocol B — `b_patient_grouped` (mặc định):** Chia ở mức bệnh nhân theo group key `(subtype, person<N>)`.

### File / Module liên quan

- `src/splits.py`:
  - `parse_group_id()`
  - `build_manifest()`
  - `make_splits()`
  - `count_leaked_groups()`
  - `save_manifest()`

### Acceptance Criteria

- [ ] Cài đặt `parse_group_id()` tách đúng khóa `(subtype, person<N>)` cho ảnh `PNEUMONIA` và khóa riêng cho ảnh `NORMAL`.
- [ ] Protocol B đảm bảo `count_leaked_groups == 0` giữa train và val; toàn bộ ảnh của cùng một bệnh nhân nằm cùng một phía.
- [ ] Protocol A đo lường chính xác số lượng bệnh nhân xuất hiện ở cả train và val (kỳ vọng: 239 bệnh nhân).
- [ ] Hỗ trợ xuất manifest CSV chứa đầy đủ `path`, `class_id`/`label`, `group_id`, `split` để truy xuất nguồn gốc cho notebook 5-fold và CLI `src.train`.

### Quy chuẩn kỹ thuật & Pull Request

- Nhánh gợi ý: `feat/data-02-patient-grouped-splits`
- Tuân thủ PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy đầy đủ:

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```

---

## [DATA-03] Pipeline tiền xử lý ảnh, Augmentation & DataLoaders (Canonical & CLI) — [#3](https://github.com/datphan1504/Project-DL/issues/3)

### Phân công

- **Phụ trách:** Thành viên 1 (Data Engineering, Protocol Split & Dataset Audit)
- **Giai đoạn:** Milestone 1
- **Phụ thuộc:** [DATA-02](https://github.com/datphan1504/Project-DL/issues/2)

### Mô tả công việc

Thiết kế pipeline đọc và tiền xử lý ảnh X-quang nhất quán: luôn chuyển ảnh đầu vào về grayscale rồi nhân thành 3 kênh để tương thích với các backbone pretrained ImageNet, kể cả khi file nguồn lưu ở chế độ RGB.

Cài đặt các chế độ resize (`stretch`, `letterbox`), chính sách augmentation (`none`, `paper`, `advanced`) và bộ khởi tạo DataLoader cho cả pipeline nghiên cứu chuẩn lẫn pipeline CLI baseline.

### File / Module liên quan

- `src/dataset.py`
- `src/transforms.py`
- `src/data/cxr_dataset.py`
- `src/data/transforms.py`
- `src/data/build_loaders.py`
- `src/data/README.md`

### Acceptance Criteria

- [ ] Mọi ảnh đầu vào (1 kênh hoặc 3 kênh) đều đi qua bước chuẩn hóa grayscale đồng nhất rồi mới xuất tensor 3 kênh chuẩn hóa theo thống kê ImageNet.
- [ ] Cài đặt đầy đủ các chính sách augmentation y khoa an toàn, tránh lật dọc hoặc cắt mất vùng phổi quan trọng.
- [ ] Transform cho val và test hoàn toàn deterministic.
- [ ] Chạy thông suốt lệnh smoke-test CLI `python -m src.data.build_loaders --verify-paths ...` trên manifest đã chia.

### Quy chuẩn kỹ thuật & Pull Request

- Nhánh gợi ý: `feat/data-03-transforms-and-dataloaders`
- Tuân thủ PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy đầy đủ:

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```

---

## [DATA-04] Chiến lược xử lý mất cân bằng lớp & can thiệp chuẩn hóa JPEG / độ phân giải — [#4](https://github.com/datphan1504/Project-DL/issues/4)

### Phân công

- **Phụ trách:** Thành viên 1 (Data Engineering, Protocol Split & Dataset Audit)
- **Giai đoạn:** Milestone 2
- **Phụ thuộc:** [DATA-03](https://github.com/datphan1504/Project-DL/issues/3)

### Mô tả công việc

Lớp `PNEUMONIA` nhiều hơn `NORMAL` đáng kể trong tập huấn luyện. Xây dựng bộ công cụ xử lý lệch lớp đa chiến lược:

- `weighted_ce`
- `sampler`
- `focal`
- `effective_ce`
- `effective_focal`

Không sử dụng SMOTE trên pixel thô. Đồng thời, cài đặt các phép biến đổi can thiệp nén lại JPEG và hạ độ phân giải ảnh để phục vụ chuỗi thí nghiệm kiểm tra thao túng đặc trưng thu nhận ảnh (shortcut manipulation checks).

### File / Module liên quan

- `src/data/imbalance.py`
- `src/data/compression.py`
- `src/data/resolution.py`
- `scripts/resolution_pilot.py`
- `scripts/aspect_matched_eval.py`

### Acceptance Criteria

- [ ] Trọng số lớp (`compute_class_weights`, `EffectiveNumber`, `FocalLoss`) chỉ được ước lượng trên nhãn của tập train, tuyệt đối không đọc sang val hoặc test.
- [ ] Hỗ trợ cấu hình chọn một chiến lược cân bằng chính tại một thời điểm, tránh chồng `WeightedRandomSampler` và `weighted_ce` ngoài ý muốn.
- [ ] Các hàm nén lại JPEG ở mức quality cố định và chuẩn hóa độ phân giải/tỉ lệ khung hình chạy ổn định, sẵn sàng cho các script audit gọi lại.

### Quy chuẩn kỹ thuật & Pull Request

- Nhánh gợi ý: `feat/data-04-imbalance-and-compression`
- Tuân thủ PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy đầy đủ:

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```

---

## [DATA-05] Bộ Unit Tests toàn diện cho tầng Data, Splits, Imbalance & Compression — [#5](https://github.com/datphan1504/Project-DL/issues/5)

### Phân công

- **Phụ trách:** Thành viên 1 (Data Engineering, Protocol Split & Dataset Audit)
- **Giai đoạn:** Milestone 2
- **Phụ thuộc:** [DATA-02](https://github.com/datphan1504/Project-DL/issues/2), [DATA-03](https://github.com/datphan1504/Project-DL/issues/3), [DATA-04](https://github.com/datphan1504/Project-DL/issues/4)

### Mô tả công việc

Xây dựng bộ unit tests tự động sử dụng ảnh giả lập (synthetic images sinh trong `tmp_path` của pytest) để kiểm thử toàn bộ tầng dữ liệu, chia tập, cân bằng lớp và nén JPEG mà không cần tải bộ dataset thật 2 GB trên máy CI.

### File / Module liên quan

- `tests/test_splits.py`
- `tests/test_dataset.py`
- `tests/test_imbalance.py`
- `tests/test_compression.py`

### Acceptance Criteria

- [ ] `test_splits.py`: kiểm chứng `parse_group_id()`, đảm bảo 0 group bị rò rỉ dưới Protocol B, giữ nguyên tập test gốc và bắt lỗi khi dữ liệu đầu vào thiếu lớp/nhóm.
- [ ] `test_dataset.py`: kiểm thử `find_data_root()` lọc đúng `__MACOSX` và `._*`, kiểm tra shape `(B, 3, H, W)` và dtype của batch sinh từ DataLoader.
- [ ] `test_imbalance.py` và `test_compression.py`: kiểm tra giá trị toán học của class weights, backward gradient của `FocalLoss` và phép nén lại JPEG.
- [ ] Toàn bộ test chạy pass với `pytest` trong thời gian dưới 15 giây trên môi trường CPU không mạng.

### Quy chuẩn kỹ thuật & Pull Request

- Nhánh gợi ý: `test/data-05-data-layer-unit-tests`
- Tuân thủ PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy đầy đủ:

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```
