# Ứng dụng demo và API

Tầng ứng dụng của ensemble cuối, [release v2](../docs/release_v2.md) (ResNet18 + DenseNet121 huấn luyện lại, RES-06), với ngưỡng khóa OOF `0.502235`.

| File | Vai trò |
|---|---|
| `registry.py` | Đọc cấu hình đóng băng, kiểm tra SHA-256 của 10 checkpoint |
| `inference.py` | Tiền xử lý chuẩn, ensemble, gộp theo ca, Grad-CAM |
| `api.py`, `schemas.py` | REST API FastAPI (`/health`, `/model-info`, `/predict`, `/metrics`) |
| `streamlit_app.py` | Web demo |
| `monitoring.py` | Cảnh báo drift đầu vào, nhật ký JSONL |

## Cài đặt

```
pip install -r requirements.txt -r requirements-app.txt
```

## Chế độ suy luận

Biến `CXR_INFERENCE_MODE`:

- `auto` (mặc định): dùng `live_ensemble` khi có GPU và đủ 10 checkpoint, ngược lại `frozen_showcase`.
- `live_ensemble`: chạy 10 checkpoint (cả trên CPU). Đặt 10 file `.pth` vào `models/` hoặc trỏ `CXR_MODEL_DIR` tới thư mục chứa chúng; file nào sai SHA-256 so với `frozen_input_manifest_v2.csv` đều bị từ chối.
- `frozen_showcase`: không nạp trọng số; chỉ trả kết quả đóng băng của 4 ca mẫu TN/FP/FN/TP trong `artifacts/final/explainability_v2/showcase/`.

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
- Thanh `p_group` với vạch ngưỡng khóa `0.502235`, xác suất theo nhánh ResNet18/DenseNet121, thời gian suy luận.
- Ảnh gốc và Grad-CAM đồng thuận có thanh trượt độ trong suốt (chỉ ở `live_ensemble`).
- Cảnh báo: nguyên mẫu nghiên cứu, **không** thay thế chẩn đoán lâm sàng; danh sách giới hạn nghiên cứu.

Ảnh tải lên chỉ được xử lý trong bộ nhớ, không ghi xuống ổ đĩa.

## Giám sát drift và nhật ký (`monitoring.py`)

- Mỗi ảnh được đo các đặc trưng thu nhận (từ `src/evaluation/nuisance_features.py`): kích thước, tỉ lệ khung, chất lượng nén JPEG, dung lượng/pixel, mức nhiễu, độ tương phản.
- So với khoảng `[p0.5, p99.5]` của 5.216 ảnh train trong `artifacts/final/monitoring/drift_reference.json`. Tạo lại bằng `python scripts/build_drift_reference.py --root-dir ../chest_xray`.
- Ra ngoài khoảng → `drift_warning: true` trong `/predict` (kèm `drift_flags` từng ảnh) và khung cảnh báo trên giao diện.
- Mỗi ảnh đã chấm ghi một dòng vào `outputs/logs/inference_telemetry.jsonl` (đổi bằng `CXR_TELEMETRY_LOG`): thời điểm, SHA-256, kích thước, chất lượng JPEG, xác suất, độ trễ, cờ drift. **Không** lưu ảnh, tên file hay mã ca. File này không được commit.
- Tab **Monitoring** trên Web demo đọc file nhật ký này.

## Docker và triển khai (APP-05)

| File | Vai trò |
|---|---|
| `Dockerfile` | Image CPU gọn, user `app` (uid 1000), `HEALTHCHECK` bằng `python -m app.healthcheck` |
| `docker/entrypoint.sh` | `CXR_SERVICE=api` chạy FastAPI, `CXR_SERVICE=web` chạy Streamlit; cổng lấy từ `PORT` |
| `docker-compose.yml` | Service `api` (:8000) và `web` (:8501, gọi API qua `API_URL`), dùng chung volume nhật ký |
| `.github/workflows/mlops.yml` | Lint + test app, build image, smoke test `/health`, deploy HF Spaces khi merge `main` |
| `scripts/deploy_hf_space.py` | Đóng gói và upload Space (`deploy/huggingface/README.md` là thẻ Space) |

```bash
docker compose up --build
# Chạy ensemble thật: chép 10 file .pth vào ./models rồi
CXR_INFERENCE_MODE=live_ensemble docker compose up
```

**Demo online (Streamlit Community Cloud, miễn phí).** Tại
`share.streamlit.io` chọn *Create app*: repo `datphan1504/Project-DL`, nhánh
`main`, file `app/streamlit_app.py`, Python 3.12. Cloud cài
`app/requirements.txt` (PyTorch CPU, cùng phiên bản với `requirements.txt`) và
tự cập nhật mỗi lần `main` thay đổi. Giới hạn người xem trong nhóm bằng
*Share → Only specific people can view this app*. App chạy chế độ
`frozen_showcase`.

Hugging Face Spaces (Docker, cần gói trả phí) vẫn được hỗ trợ: thêm secret
`HF_TOKEN` và variable `HF_SPACE`, workflow sẽ deploy khi merge `main`; thiếu
hai giá trị này thì bước deploy được bỏ qua.
