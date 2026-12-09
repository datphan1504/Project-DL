## Phân công

- **Phụ trách:** Thành viên 2 (Core Architecture, CLI Baseline & CI/Testing Infrastructure)
- **Giai đoạn:** Milestone 1
- **Phụ thuộc:** `[CORE-01]`

## Mô tả công việc

Xây dựng kiến trúc mở rộng mô hình theo mẫu Registry Pattern (`@register_model` decorator và hàm factory `build_model()`). Cài đặt mô hình CNN huấn luyện từ đầu (`SimpleCNN`) làm mẫu cơ sở và mô hình Transfer Learning `ResNet18` từ torchvision với tùy chọn nạp trọng số ImageNet và đóng băng backbone.

## File / Module liên quan

- `src/models/registry.py`
- `src/models/simple_cnn.py`
- `src/models/resnet18.py`
- `src/models/__init__.py`

## Acceptance Criteria

- [ ] `build_model()` khởi tạo đúng mô hình theo tên cấu hình (`resnet18`, `simple_cnn`), ném ngoại lệ rõ ràng kèm danh sách model hợp lệ nếu truyền sai tên.
- [ ] `ResNet18` hỗ trợ `pretrained=True/False`, `num_classes=2` và `freeze_backbone=True/False` (tắt gradient backbone, chỉ mở gradient ở đầu phân loại `fc`).
- [ ] Tất cả kiến trúc đăng ký được import đầy đủ trong `src/models/__init__.py` và chạy được forward pass với tensor `(B, 3, 224, 224)`.

---

### Quy chuẩn Kỹ thuật & Pull Request

- Nhánh gợi ý: `feat/core-02-model-registry-and-backbones`
- Tuân thủ chuẩn code PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy kiểm tra đầy đủ:
  ```bash
  black src/ tests/
  isort src/ tests/
  flake8 src/ tests/
  pytest tests/
  ```
