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
- **#11 (RES-01)** có [metric chọn checkpoint và khóa ngưỡng OOF](docs/selection.md): gộp xác suất theo group, Spec@97, HSAS@97, tie-breaking và artifact ngưỡng không ghi đè.

Bộ test chạy trên CPU. [GitHub Actions](.github/workflows/ci.yml) kiểm tra định dạng, lint và chạy pytest trên Linux và Windows mỗi khi có push hoặc pull request.

## Cấu hình huấn luyện

`src.config.load_config()` mặc định đọc `configs/protocol_b.yaml` (chia theo
nhóm bệnh nhân). Truyền `configs/protocol_a.yaml` để chia theo ảnh hoặc
`configs/baseline.yaml` để dùng split gốc của bộ dữ liệu. Ba preset dùng
đường dẫn dữ liệu tương đối với thư mục gốc của repo.

Dùng `from src.models import build_model` và `build_model(config.model)`
để tạo mô hình theo trường `model` trong YAML. Hai tên hợp lệ là
`simple_cnn` (mặc định) và `resnet18`. Cả hai trả về logits cho hai lớp.
Với ResNet18, truyền `pretrained=True` để nạp trọng số ImageNet-1K V1 từ
torchvision và `freeze_backbone=True` để chỉ tính gradient cho lớp `fc`.

Trong vòng lặp huấn luyện, gọi `set_seed(config.seed)` trước khi tạo mô hình
và DataLoader. Sau mỗi lượt validation, gọi `stop(val_f1, model)` với
`stop = EarlyStopping(config.patience, config.checkpoint_path)` và kết thúc
vòng lặp nếu kết quả là `True`. Dùng
`load_checkpoint(model, config.checkpoint_path)` để phục hồi trọng số tốt
nhất trước khi đánh giá. Ba tiện ích này nằm trong `src.utils`.

## Huấn luyện và đánh giá baseline

Chạy một lượt train/validation theo từng protocol từ thư mục gốc của repo.
Thay `../chest_xray` bằng đường dẫn tới dữ liệu trên máy.

```bash
python -m src.train --config configs/protocol_a.yaml --root-dir ../chest_xray
python -m src.train --config configs/protocol_b.yaml --root-dir ../chest_xray
python -m src.evaluate --config outputs/logs/<run>_config.yaml
```

YAML hỗ trợ `optimizer` là `adam`, `sgd` hoặc `adamw` và `scheduler` là
`none`, `step` hoặc `cosine`. Hai preset dùng holdout có sẵn. Truyền
`--manifest artifacts/data/manifest.csv` để tạo lại holdout theo protocol,
`seed` và `val_fraction` trong YAML.

Mỗi run ghi snapshot `<run>_manifest.csv`, cấu hình đã dùng, lịch sử epoch,
dự đoán từng ảnh test và tổng kết vào `outputs/logs/`. CLI đánh giá test
sau khi nạp lại checkpoint tốt nhất theo F1 validation của lớp PNEUMONIA.
Notebook so sánh A/B trên Colab hoặc Kaggle nằm trong
[notebooks/train_baseline.ipynb](notebooks/train_baseline.ipynb).

## Chạy thử lần đầu

**1. Chuẩn bị dữ liệu.** Từ thư mục dự án, chạy `bash scripts/download_data.sh` để tải bộ **Chest X-Ray Images (Pneumonia)** vào `../chest_xray`. Nếu đã có ảnh, dùng thư mục chứa trực tiếp `train/`, `val/` và `test/`. [Hướng dẫn tải và mount](docs/README.md)

**2. Tạo môi trường Python 3.12 hoặc 3.13.** Cài dependencies từ
[`requirements.txt`](requirements.txt) trong thư mục gốc của repo.

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
.\.venv\Scripts\Activate.ps1
```

Nếu máy có nhiều bản Python, truyền `-Python` kèm đường dẫn tới
`python.exe` mà bạn muốn dùng. Bạn cũng có thể gọi trực tiếp
`.\.venv\Scripts\python.exe` nếu không kích hoạt môi trường.

Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Trên Colab/Kaggle, notebook dùng PyTorch và torchvision của runtime rồi
cài dependencies từ [`requirements-notebook.txt`](requirements-notebook.txt).

**3. Kiểm tra một batch train và một batch validation.** Lệnh mặc định dùng Protocol B, fold 0.

```bash
python -m src.data --data-root ../chest_xray --fold 0 --batch-size 32 --num-workers 0 --seed 42
```

Kết quả mong đợi là **4.168 ảnh train**, **1.064 ảnh validation** và tensor ảnh có shape `[32, 3, 224, 224]`. Nếu dữ liệu nằm ở vị trí khác, đổi giá trị `--data-root` thành đường dẫn tới thư mục chứa trực tiếp `train/`, `val/` và `test/`. [Xem thêm cách dùng trong notebook và cách tạo lại split](docs/data_pipeline.md).

## Kiểm tra mã nguồn

Chạy trong môi trường đã tạo ở trên. Trên Windows, test giải nén cần
Git Bash hoặc MSYS2. Nếu `bash` trên PATH trỏ tới WSL, đặt biến `BASH`
thành đường dẫn đầy đủ của Bash cho Windows, ví dụ
`$env:BASH = 'C:\Program Files\Git\bin\bash.exe'` trong PowerShell.

```bash
python -m black --check src/ tests/
python -m isort --check-only src/ tests/
python -m flake8 src/ tests/
python -m pytest tests/
```

Giữ ảnh trong `data/raw/` hoặc `data/processed/`, và lưu khóa giải mù
trong thư mục `secrets/`. Các đường dẫn này, môi trường ảo và trọng số
được Git bỏ qua. Manifest CSV dùng chung tiếp tục nằm trong `artifacts/data/`.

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
| **4 · Audit & XAI** | #16–#20 | [`src/evaluation/`](src/evaluation/), [`src/explainability/`](src/explainability/), [`tests/`](tests/) | Kiểm toán đường tắt JPEG/biến nhiễu, hiệu chuẩn xác suất, probing tầng ẩn, Grad-CAM đồng thuận ở [`artifacts/final/explainability_v2/`](artifacts/final/explainability_v2/) (v1: [`explainability/`](artifacts/final/explainability/)) và chuỗi báo cáo ở [`reports/`](reports/) cho Member 3 và 5. |
| **5 · Provenance, Demo & Docs** | #21–#25 | [`app/`](app/), [`clinical_review_package/`](clinical_review_package/), [`reports/final/`](reports/final/), [`slides/`](slides/) | Bản kết quả đóng băng có checksum ở [`artifacts/final/`](artifacts/final/), demo, báo cáo, Model Card và slide cho cả nhóm. |

## Đưa thay đổi lên GitHub

Làm trên nhánh riêng theo nhóm việc, chẳng hạn `member1/data-pipeline`. Dùng `git status --short` để kiểm tra file trước khi commit. Commit mã nguồn, cấu hình, tài liệu, test nhỏ và các CSV manifest, holdout, 5-fold trong [`artifacts/data/`](artifacts/data/). Giữ ảnh gốc, `.venv/`, `__pycache__/`, checkpoint lớn và thông tin đăng nhập ngoài Git. Đặt workflow GitHub Actions tại `.github/workflows/` ở gốc repository Git.

## RES-02 · Research 5-fold

Pipeline nghiên cứu nằm trong [`src/research.py`](src/research.py), dùng manifest
DATA-03 và bộ chọn checkpoint/ngưỡng RES-01 của chính **Project-DL**. Bốn preset
là `b1`, `v5`, `c2`, `deit`; full mode chạy CUDA AMP, smoke không mở benchmark.
Xem [cách chạy Kaggle, artifacts và cổng C2](docs/research_pipeline.md).
Các CSV lịch sử nhập từ repository tham khảo có checksum nguồn riêng và không
được trình bày như kết quả huấn luyện mới trong Project-DL.

## RES-03 · Ablations và null studies

Thiết kế 2×2, Stage-B hard negatives và C3 frozen XRV verifier được triển khai
trong **Project-DL**. Xem [cách chạy và giới hạn bằng chứng](docs/res03_ablations_and_null_studies.md).
Chạy `python scripts/audit_res03.py` để xuất audit vào
`artifacts/research/res03/`; sinh notebook Stage-B bằng
`python scripts/make_notebook_stage_b.py`. C3 dùng manifest DATA-03 và OOF của
RES-02, giữ benchmark đóng. Bằng chứng lịch sử được nhập có checksum riêng.

## RES-04 · Ensemble và kiểm định ghép cặp

Ensemble ResNet18 + DenseNet121, ngưỡng OOF `0.587268`, cùng McNemar,
Bootstrap 95% và đường biên Oracle nằm trong
[hướng dẫn RES-04](docs/res04_ensemble_and_paired_tests.md).
Chạy `python scripts/two_model_ensemble.py --audit` để tái tính từ bằng chứng
lịch sử đã nhập và xuất vào `artifacts/research/res04/`. Module chung ở
`src/evaluation/ensemble.py`; nguồn và checksum tại
`artifacts/research/res04/reference_import.json`. Audit chạy độc lập trong
Project-DL; trạng thái strict vẫn ghi rõ thiếu OOF thành viên/checkpoint gốc.


## RES-05 · Notebook nghiên cứu hợp nhất

Chạy [`notebooks/chest_xray_research_complete.ipynb`](notebooks/chest_xray_research_complete.ipynb)
trong full checkout **Project-DL**. Biến `CXR_RUN_MODE` chọn `smoke`, `full`,
`reproduce` hoặc `auto`; xem [hướng dẫn và trạng thái kiểm chứng](docs/res05_unified_research_notebook.md).
Notebook gọi recipe B1/v5 của `src.research`, khóa ngưỡng ensemble trên pooled
OOF trước benchmark rồi xuất phân tích lỗi và Grad-CAM. Không phụ thuộc repo
tham khảo khi thực thi. Sinh lại bằng `python scripts/make_notebook_research_complete.py`.

## XAI-01..05 · Kiểm toán shortcut, hiệu chuẩn xác suất & Grad-CAM hậu kiểm

Chuỗi kiểm toán thiên lệch và giải thích hậu kiểm của Thành viên 4 làm rõ nguyên
nhân validation nội bộ bão hòa nhưng độ đặc hiệu sụt giảm trên tập test, tuân
thủ nguyên tắc không tối ưu ngược trên benchmark:

- **XAI-01 (Shortcut & JPEG Audit):** [`src/evaluation/nuisance_features.py`](src/evaluation/nuisance_features.py)
  và `scripts/jpeg_encoding_audit.py` chứng minh riêng bảng lượng tử hóa JPEG
  đã tách riêng nhãn lớp ở **96.6%** ảnh development (`train/NORMAL` ~95.5 so
  với `train/PNEUMONIA` và `test` ~75.0), với độ chồng lấn theo vector nhiễu chỉ
  **0.4%**.
- **XAI-02 (Prior Shift & Calibration):** [`src/evaluation/label_shift.py`](src/evaluation/label_shift.py)
  và [`src/evaluation/calibration.py`](src/evaluation/calibration.py) bác bỏ giả
  định label shift thuần túy (KS trong `NORMAL` cao gấp 5.7–8.3 lần `PNEUMONIA`)
  và kiểm chứng bất biến đơn điệu pre-/post-ensemble.
- **XAI-03 (Representation Probing):** `scripts/representation_audit.py` và
  `scripts/error_probe_checks.py` đo linear probe đọc miền thu nhận đạt ROC-AUC
  **0.94–0.98** ngay từ `layer1` kèm kiểm định hướng phân tách với phân phối
  null hoán vị.
- **XAI-04 (Multi-Architecture Grad-CAM):** [`src/explainability/grad_cam.py`](src/explainability/grad_cam.py)
  và `scripts/generate_ensemble_gradcam.py` quản lý hooks an toàn bằng
  `try...finally`, tổng hợp bản đồ nhiệt đồng thuận (trung vị & IQR 5 fold) cho
  `ResNet18` và `DenseNet121` tại [`artifacts/final/explainability_v2/`](artifacts/final/explainability_v2/)
  (release v2; bản v1 ở [`artifacts/final/explainability/`](artifacts/final/explainability/)).
- **XAI-05 (Unit Tests & Audit Reports):** bộ test CPU cho calibration, label
  shift, Grad-CAM và chuỗi báo cáo khoa học có thứ tự đọc tại [`reports/README.md`](reports/README.md).

## APP-01 · Đóng băng kết quả cuối và provenance SHA-256

**Bản đang dùng là [v2](docs/release_v2.md)** ([`artifacts/final/v2/`](artifacts/final/v2/)):
ensemble ResNet18 + DenseNet121 huấn luyện lại (RES-06) vì 10 checkpoint gốc của
v1 không còn. Ngưỡng khóa `0.5022352002561092`, benchmark **TN=186, FP=39,
FN=1, TP=202**, đủ 10 checkpoint (đặt trong `models/`, không commit) và
`--verify v2 --strict` đạt 44/44.

Bản v1 (lịch sử) nằm ở [`artifacts/final/v1/`](artifacts/final/v1/):
ngưỡng khóa `0.5872680097818375` tìm lại từ pooled OOF, phát lại benchmark đúng
**TN=185, FP=40, FN=1, TP=202**, 5 biểu đồ vẽ từ bảng gốc và
`release_manifest.csv` ghi SHA-256 cho từng artifact. Kiểm tra bằng
`python scripts/freeze_release.py --verify v1`; mọi thay đổi sau khi đóng băng
cần phiên bản mới. 10 checkpoint và OOF mức ảnh từng thành viên của v1
không có trong repository nên được ghi `missing` kèm hash kỳ vọng.
[Hướng dẫn, kết quả và giới hạn](docs/app01_freeze_and_provenance.md).

## APP-02..05 · API, Web demo, giám sát drift, Docker và CI/CD

Tầng ứng dụng nằm trong [`app/`](app/README.md): REST API FastAPI, Web demo
Streamlit, cảnh báo drift và nhật ký JSONL không chứa ảnh.

```bash
docker compose up --build        # API :8000 (/docs), Web :8501
```

Image CPU (`python:3.12-slim`, PyTorch CPU, user không phải root, có
`HEALTHCHECK`) không chứa checkpoint: mặc định phục vụ 4 ca mẫu đóng băng.
Workflow [`mlops.yml`](.github/workflows/mlops.yml) chạy lint và test app,
`docker build`, smoke test `/health` và `/predict`. Web demo online chạy
miễn phí trên Streamlit Community Cloud từ nhánh `main` với
`app/requirements.txt` (xem [`app/README.md`](app/README.md)).
