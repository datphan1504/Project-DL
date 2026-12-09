## Phân công

- **Phụ trách:** Thành viên 2 (Core Architecture, CLI Baseline & CI/Testing Infrastructure)
- **Giai đoạn:** Milestone 1
- **Phụ thuộc:** Không có

## Mô tả công việc

Thiết kế hệ thống cấu hình tập trung bằng Python `dataclass` nạp từ file YAML (không dùng mutable global state) và xây dựng bộ tiện ích cốt lõi cho huấn luyện: cố định seed ngẫu nhiên (`set_seed`), lưu/tải model checkpoint và cơ chế dừng sớm (`EarlyStopping`).

## File / Module liên quan

- `src/config.py`
- `src/utils.py`
- `configs/baseline.yaml`, `configs/protocol_a.yaml`, `configs/protocol_b.yaml`

## Acceptance Criteria

- [ ] `load_config()` đọc file YAML vào cấu trúc `Config` có đầy đủ type hints, báo lỗi tường minh khi file rỗng hoặc sai kiểu dữ liệu.
- [ ] Thiết lập sẵn 3 file cấu hình chuẩn: `baseline.yaml` (lịch sử), `protocol_a.yaml` (split theo ảnh) và `protocol_b.yaml` (split theo bệnh nhân - mặc định).
- [ ] `set_seed()` seed đồng bộ `random`, `numpy` và `torch` (CPU/CUDA).
- [ ] Cơ chế lưu checkpoint và `EarlyStopping` đảm bảo epoch đầu tiên luôn lưu được weights hợp lệ ngay cả khi validation F1 ban đầu bằng `0.0`.

---

### Quy chuẩn Kỹ thuật & Pull Request

- Nhánh gợi ý: `feat/core-01-config-and-utils`
- Tuân thủ chuẩn code PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy kiểm tra đầy đủ:
  ```bash
  black src/ tests/
  isort src/ tests/
  flake8 src/ tests/
  pytest tests/
  ```
