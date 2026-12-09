## Phân công

- **Phụ trách:** Thành viên 2 (Core Architecture, CLI Baseline & CI/Testing Infrastructure)
- **Giai đoạn:** Milestone 2
- **Phụ thuộc:** `[CORE-03]`, `[CORE-04]`

## Mô tả công việc

Viết bộ unit test kiểm thử tự động trên CPU cho toàn bộ tầng cấu hình, khởi tạo mô hình, hàm đánh giá metrics và vòng lặp huấn luyện end-to-end với dữ liệu giả lập kích thước nhỏ.

## File / Module liên quan

- `tests/test_train.py`
- `tests/test_evaluate.py`

## Acceptance Criteria

- [ ] `test_evaluate.py`: kiểm chứng độ chính xác toán học của Accuracy, Precision, Recall, F1, Confusion Matrix trên các kịch bản dự đoán hoàn hảo, dự đoán toàn 0/toàn 1 và DataLoader rỗng.
- [ ] `test_train.py`: kiểm thử `load_config` (hợp lệ & file rỗng), `build_model`, `EarlyStopping`, quá trình lưu checkpoint tốt nhất và chạy thử 1–2 epoch `run_training()` end-to-end không lỗi trên CPU.
- [ ] Đạt 100% pass trên pipeline GitHub Actions CI.

---

### Quy chuẩn Kỹ thuật & Pull Request

- Nhánh gợi ý: `test/core-05-train-and-eval-tests`
- Tuân thủ chuẩn code PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy kiểm tra đầy đủ:
  ```bash
  black src/ tests/
  isort src/ tests/
  flake8 src/ tests/
  pytest tests/
  ```
