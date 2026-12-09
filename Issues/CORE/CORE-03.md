## Phân công

- **Phụ trách:** Thành viên 2 (Core Architecture, CLI Baseline & CI/Testing Infrastructure)
- **Giai đoạn:** Milestone 2
- **Phụ thuộc:** `[CORE-01]`, `[CORE-02]`, `[DATA-02]`

## Mô tả công việc

Phát triển pipeline huấn luyện và đánh giá qua dòng lệnh (CLI) cho bài toán baseline single-holdout, kết nối trực tiếp `src/splits.py` với `src/data/build_loaders.py`. Hỗ trợ cấu hình optimizer (`adam`, `sgd`, `adamw`), learning rate scheduler, ghi log manifest truy xuất nguồn gốc, nạp lại checkpoint có validation F1 tốt nhất trước khi đánh giá tập test và hoàn thiện notebook chạy baseline trên Colab/Kaggle.

## File / Module liên quan

- `src/train.py`
- `src/evaluate.py`
- `notebooks/train_baseline.ipynb`

## Acceptance Criteria

- [ ] Chạy được trọn vẹn qua CLI:
      `python -m src.train --config configs/protocol_b.yaml --root-dir <path>` và `configs/protocol_a.yaml`, tự động xuất `<run>_manifest.csv` vào `outputs/logs/`.
- [ ] `src/evaluate.py` tính chính xác Accuracy, Precision, Recall, F1 (cho lớp dương `PNEUMONIA = 1`) và Confusion Matrix trên toàn bộ DataLoader; bắt lỗi an toàn nếu DataLoader rỗng.
- [ ] Sau khi kết thúc các epoch, vòng lặp train bắt buộc nạp lại đúng trọng số của epoch có validation F1 cao nhất rồi mới chạy đánh giá trên tập test.
- [ ] Notebook `notebooks/train_baseline.ipynb` hướng dẫn rõ quy trình clone repo và chạy so sánh baseline trên Kaggle/Colab.

---

### Quy chuẩn Kỹ thuật & Pull Request

- Nhánh gợi ý: `feat/core-03-cli-train-and-evaluate`
- Tuân thủ chuẩn code PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy kiểm tra đầy đủ:
  ```bash
  black src/ tests/
  isort src/ tests/
  flake8 src/ tests/
  pytest tests/
  ```
