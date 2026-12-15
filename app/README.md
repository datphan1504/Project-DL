# Ứng dụng demo và API

Tầng ứng dụng của ensemble cuối (ResNet18 v4 + DenseNet121 v5) với ngưỡng khóa OOF `0.587268`.

| File | Vai trò |
|---|---|
| `registry.py` | Đọc cấu hình đóng băng, kiểm tra SHA-256 của 10 checkpoint |
| `inference.py` | Tiền xử lý chuẩn, ensemble, gộp theo ca, Grad-CAM |
| `api.py`, `schemas.py` | REST API FastAPI (`/health`, `/model-info`, `/predict`, `/metrics`) |
| `streamlit_app.py` | Web demo |

## Cài đặt

```
pip install -r requirements.txt -r requirements-app.txt
```

## Chế độ suy luận

Biến `CXR_INFERENCE_MODE`:

- `auto` (mặc định): dùng `live_ensemble` khi có GPU và đủ 10 checkpoint, ngược lại `frozen_showcase`.
- `live_ensemble`: chạy 10 checkpoint (cả trên CPU). Đặt `CXR_MODEL_DIR` trỏ tới thư mục chứa file `.pth`.
- `frozen_showcase`: không nạp trọng số; chỉ trả kết quả đóng băng của 4 ca mẫu TN/FP/FN/TP trong `artifacts/final/explainability/showcase/`.

## Chạy Web demo

Standalone (gọi trực tiếp `app/inference.py`):

```
streamlit run app/streamlit_app.py
```

Full-stack (Web demo gọi API qua `API_URL`):

```
uvicorn app.api:app --port 8000
set API_URL=http://localhost:8000
streamlit run app/streamlit_app.py
```

Tài liệu API tự động: `http://localhost:8000/docs`.

## Giao diện

- Chọn nhanh 4 ca mẫu (chạy tức thì, không cần GPU) hoặc tải lên nhiều ảnh của cùng một ca.
- Thanh `p_group` với vạch ngưỡng khóa `0.587268`, xác suất theo nhánh ResNet18/DenseNet121, thời gian suy luận.
- Ảnh gốc và Grad-CAM đồng thuận có thanh trượt độ trong suốt (chỉ ở `live_ensemble`).
- Cảnh báo: nguyên mẫu nghiên cứu, **không** thay thế chẩn đoán lâm sàng; danh sách giới hạn nghiên cứu.

Ảnh tải lên chỉ được xử lý trong bộ nhớ, không ghi xuống ổ đĩa.
