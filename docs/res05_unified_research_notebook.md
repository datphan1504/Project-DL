# RES-05 — Notebook nghiên cứu hợp nhất trong Project-DL

Nguồn chuẩn: `scripts/make_notebook_research_complete.py`. Sinh notebook bằng:

```bash
python scripts/make_notebook_research_complete.py
```

Mở `notebooks/chest_xray_research_complete.ipynb` từ full checkout **Project-DL**,
chọn Restart Kernel → Run All. Không cần chạy notebook legacy trước đó và không
cần repository tham khảo trên máy thực thi.

## Chế độ chạy

Đặt biến môi trường trước khi mở kernel hoặc sửa RUN_MODE ở cell cấu hình:

```powershell
$env:CXR_RUN_MODE = "smoke"
```

```bash
export CXR_RUN_MODE=smoke
```

| Mode | Hành vi |
|---|---|
| `smoke` | 2 backbone thật, fold 0, 1 epoch, random initialization, tập nhỏ; mặc định tạo ảnh nhiễu nên không cần Internet/dataset. Đi qua lưu/nạp checkpoint, OOF, khóa ngưỡng, benchmark kỹ thuật và Grad-CAM. |
| `full` | CUDA: huấn luyện mới ResNet18 B1 × 5 fold và DenseNet121 v5 × 5 fold; tải pretrained ImageNet, không resume weights cũ. |
| `reproduce` | Chỉ chạy nếu toàn bộ 10 checkpoint, 10 OOF CSV, 2 benchmark CSV và config khớp SHA-256 trong frozen manifest; tái tính threshold và assert TP=202/FN=1/TN=185/FP=40. |
| `auto` | Bundle đầy đủ và đúng hash → reproduce; còn lại có CUDA → full, không CUDA → smoke. |

Local Windows/macOS: cài môi trường theo README; dùng Jupyter với Python của môi
trường đó. `smoke` chạy trên CPU/MPS, worker=0 để tránh lỗi spawn. `full` yêu cầu
CUDA theo quy định hiện hành của RES-02; không chuyển toàn bộ nghiên cứu sang CPU.
Kaggle: đặt checkout ở `/kaggle/working/Project-DL`, cài
`requirements-research.txt` bằng CUDA PyTorch sẵn có, bật T4/Internet và attach
dataset `paultimothymooney/chest-xray-pneumonia`.

Trên macOS, cài wheel PyTorch không có hậu tố `+cpu` của Windows/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 -r requirements-notebook.txt jupyterlab
CXR_RUN_MODE=smoke jupyter lab notebooks/chest_xray_research_complete.ipynb
```

Windows dùng `setup.ps1` theo README rồi cài `jupyterlab` vào cùng môi trường.

`CXR_DATA_ROOT` hoặc `DATA_ROOT_OVERRIDE` chỉ định dataset thật. `CXR_OUTPUT_DIR`
ghi đè đích xuất; mặc định local là `artifacts/notebook_complete/<mode>/<timestamp>`
và Kaggle là `/kaggle/working/chest_xray_research_complete/<mode>/<timestamp>`.
Mỗi run dùng thư mục mới; thư mục train đã tồn tại sẽ báo lỗi để giữ bằng chứng.
Metric ảnh nhiễu hoặc smoke với ảnh thật chỉ là kiểm tra kỹ thuật.

## Tích hợp với module hiện có

- `src.splits.build_manifest` và `make_research_folds`: dựng manifest, chia năm
  fold theo group và liên kết các group có cùng hash; giữ original test. Xuất
  snapshot CV đúng schema DATA-03 để truyền cho trainer.
- `src.dataset.CXRDataset`: dùng trực tiếp dataset có metadata của `src.data`.
- `src.transforms`: dùng chung eval transform và strong research augmentation;
  `src.research._strong_transform` gọi cùng implementation để giữ recipe nhất quán.
- `src.research.run_five_fold`, `PRESETS`: giữ recipe B1/v5, weighted CE, scheduler,
  early stopping, AMP và tiêu chí checkpoint của RES-02. Không nhân bản vòng train
  trong notebook. Mỗi full run huấn luyện 10 checkpoints từ pretrained weights.
- `src.evaluation.selection`: dùng chung group aggregation và khóa threshold
  pooled OOF. Không đọc benchmark để chọn ngưỡng.
- `src.explainability`: Grad-CAM từng checkpoint, luôn giải thích logit PNEUMONIA;
  median trong từng họ backbone, không coi là gradient chính xác của ensemble.

Output có environment, manifest 5 fold, CV snapshot, resolved config/history/
checkpoint/OOF của từng run, khóa ngưỡng, SHA checkpoint, prediction benchmark,
bảng metric group, ca lỗi biên và PNG Grad-CAM. Đường dẫn ảnh frozen được ánh xạ
lại bằng filename/class/group để chuyển giữa Kaggle/Windows/macOS.

## Artifact và giới hạn nghiệm thu

Frozen-input manifest và final config được nhập nguyên byte từ repository tham
khảo vào `artifacts/final/`; giữ checksum và đường dẫn artifact lịch sử. Việc nhập
hai file này không bổ sung checkpoint hay OOF còn thiếu và không chứng minh một
lần huấn luyện mới trong Project-DL.

Checkout hiện thiếu phần lớn đầu vào frozen. `reproduce` từ chối chạy thay vì bỏ
qua SHA, tạo OOF suy ngược hoặc dùng random checkpoints. Để nghiệm thu reproduce
đầy đủ cần khôi phục đúng file được liệt kê trong manifest; không tạo lại hash từ
artifact thay thế. Hai bảng ensemble group của RES-04 đủ kiểm tra lại threshold
và số đếm benchmark, nhưng không thay thế bằng chứng từng thành viên hay Grad-CAM.

Kaggle T4 và macOS cần kiểm chứng trên thiết bị tương ứng. QA local chỉ được ghi
nhận là Windows CPU. Trạng thái kiểm tra và danh sách input thiếu được lưu tại
`artifacts/research/res05/qa_summary.json`.

## Kiểm tra

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```

`tests/test_research_notebook.py` đối chiếu notebook/generator, chạy mọi code cell
ở smoke với backbone thật, kiểm tra mode/auto, group/hash leakage, bundle hợp lệ,
hash bị sửa và file bị thiếu. `tests/test_grad_cam.py` kiểm tra batch, normalization
và target class. Test dùng matplotlib Agg để không chờ cửa sổ đồ họa.


QA ngày 2026-12-12 trong Project-DL: **157 tests passed, 8 subtests passed**;
Black/isort/flake8, `git diff --check`, nbformat, cú pháp mọi code cell và đối
chiếu generator/notebook đều đạt. Test giải nén Git Bash ban đầu không khởi động
trong sandbox; test riêng và toàn bộ suite chạy ngoài sandbox đều đạt. Log tại
`artifacts/research/res05/pytest_unsandboxed.log`.

Hai bảng ensemble group đã được kiểm SHA theo manifest nhập RES-04 và tính lại
đúng threshold `0.5872680097818375`, TP=202, FN=1, TN=185, FP=40. Reproduce đầy
đủ vẫn thiếu **22/23 đầu vào** trong checkout này; chưa xác minh full trên T4 hoặc
thực thi trên macOS. Danh sách và checksum mã đã kiểm tra có trong QA summary.
