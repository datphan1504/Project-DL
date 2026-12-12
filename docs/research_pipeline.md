# RES-02 — 5-fold research trong Project-DL

Code đích là **Project-DL**. `chest-xray-pneumonia-detection` là nguồn tham
khảo công thức và bằng chứng lịch sử, không phải dependency khi chạy pipeline.

## Tích hợp

- `src/research.py`: bốn preset B1, DenseNet121 v5, ResNet18 C2 v6, DeiT-Small.
- DATA-03: `artifacts/data/splits_protocol_b.csv`, train/validation dùng
  `src.data.loaders.build_training_loaders`; giữ nguyên fold StratifiedGroupKFold
  của manifest chung. Kiểm tra đủ năm fold, group/hash leakage và nhãn.
- CORE-02: ResNet18 qua registry hiện có; DenseNet121 qua torchvision; DeiT qua
  timm. Không âm thầm thay pretrained bằng random khi tải weights thất bại.
- RES-01: dùng trực tiếp aggregation, metric, checkpoint v6 và immutable OOF
  lock của `src/evaluation/selection.py`.

Giữ stretch 224×224, grayscale ba kênh, flip, affine 30°, scale 0.8–1.2,
translate 0.1, brightness/contrast 0.2 và chuẩn hóa ImageNet. Weighted CE lấy
trọng số chỉ từ train của fold. CUDA bật autocast và GradScaler.

| Preset | Kiến trúc | Epoch/patience | Optimizer | Checkpoint |
|---|---|---|---|---|
| b1 | ResNet18 | 15/5 | Adam 1e-4, wd 1e-5 | image validation AUC |
| v5 | DenseNet121 | 12/3 | Adam 1e-4, wd 1e-5 | group Spec@97 → NLL |
| c2 | ResNet18 | 15/5 | như B1 | group Spec@97 → HSAS → NLL |
| deit | DeiT-Small | 12/4 | AdamW 5e-5, wd 0.05 | group Spec@97 → HSAS → NLL |

B1/C2 giữ scheduler plateau theo image validation AUC; v5 plateau theo group
NLL; DeiT warm-up một epoch rồi cosine theo optimizer updates, clip norm 1.
Batch CNN 32, DeiT 16. Seed từng fold là 42+fold. Full mode cần CUDA; smoke
chạy một epoch/fold 0 và không tạo khóa benchmark. Môi trường thực tế được ghi
riêng; kiểm thử CPU không được trình bày như một lần huấn luyện Tesla T4.

## Chạy

Local cài `requirements.txt`. Kaggle dùng CUDA torch/torchvision của runtime,
cài `requirements-research.txt`, bật Internet cho pretrained weights và chọn T4.
Đưa checkout **Project-DL**, manifest DATA-03 và ảnh vào runtime.

```bash
python -m src.research --preset b1 --data-root /path/chest_xray --output artifacts/research/b1
python -m src.research --preset v5 --data-root /path/chest_xray --output artifacts/research/v5
python -m src.research --preset deit --data-root /path/chest_xray --output artifacts/research/deit
python -m src.research --preset c2 --data-root /path/chest_xray --output artifacts/research/c2 \
  --b1-oof artifacts/research/b1/predictions_oof_stretch_manh_groups.csv \
  --dense-oof artifacts/research/v5/predictions_oof_densenet121_robust_groups.csv
```

Thêm `--smoke` để thử kỹ thuật local. Output phải là thư mục mới, tránh ghi đè
lần chạy cũ. Có thể thêm `--benchmark` cho B1/v5/DeiT; bước này chỉ chạy sau
khóa OOF đầy đủ. C2 từ chối cờ benchmark cho mô hình đơn.

Sinh notebook Kaggle bằng các script `scripts/make_notebook_{b1,v5,c2,deit}.py`.
Output là `notebooks/research_{b1,v5,c2,deit}.ipynb`; chỉnh PROJECT_ROOT,
DATA_ROOT và OUTPUT trong notebook. Các notebook chỉ gọi API của Project-DL,
không đọc cell hay import code từ repository tham khảo. Ô benchmark mặc định
tắt; notebook C2 không có lời gọi scorer benchmark.

Mỗi full run lưu config đã giải quyết, environment và phiên bản package,
snapshot CV manifest cùng SHA-256, năm checkpoint, năm epoch histories,
validation predictions mỗi fold, OOF image/group và `oof_threshold_lock.json`.
Group OOF giữ cột fold; mỗi ảnh development phải xuất hiện đúng một lần.
Benchmark dùng trung bình xác suất năm checkpoint, gộp group rồi áp khóa OOF.
Trước khi tạo test loader, scorer kiểm tra đủ checkpoints/OOF và kiểm tra lại
toàn bộ SHA-256 trong khóa RES-01. Không tái chọn ngưỡng theo nhãn benchmark.

## Cổng C2

E0 = 0.5 B1 + 0.5 DenseNet; E1 = 0.5 C2 + 0.5 DenseNet;
E2 = 0.25 B1 + 0.25 C2 + 0.5 DenseNet. Chỉ so sánh khi mọi thành viên có cùng
group, nhãn và fold, đủ 0..4. Không dùng inner join để bỏ group thiếu.
Thứ tự chọn: specificity (biên hòa 0.005), HSAS (0.002), NLL, số thành viên,
ưu tiên E0 khi hòa hoàn toàn. Quyết định được lưu tại `c2_gate_decision.json`;
không ghi đè một quyết định đã khóa.

E0 thắng thì dừng, không tạo test loader và không mở ảnh test. Nếu challenger
thắng, module chỉ xuất quyết định upstream; việc đánh giá ensemble mới cần
một bước triển khai riêng sau khi cố định lựa chọn. Không chấm C2 đơn rồi dùng
kết quả đó để quyết định ensemble.

## Bằng chứng tham khảo đã nhập

36 file config/environment/history/prediction cần thiết được sao chép nguyên
byte vào `notebooks/results_v4`, `results_v5`, `results_v6`, `results_c2_v6`.
Nguồn và SHA-256 ở `artifacts/research/reference_import.json`.
Manifest này cũng ghi checksum bốn notebook lịch sử đã thực thi, được giữ
nguyên nội dung trong `notebooks/legacy/` để tra cứu.
Không lấy checkpoint hay đọc benchmark C2. Đây là bằng chứng của lần chạy
lịch sử, không phải kết quả chạy code mới trong Project-DL. Không trộn các
OOF lịch sử với một lần train mới nếu fold khác nhau.

```bash
python scripts/audit_res02.py
python scripts/audit_res02.py --strict
```

Audit xuất `artifacts/research/res02`. Các số tính lại từ xác suất benchmark
và ngưỡng trong bảng OOF đã lưu:

| Mô hình | ROC-AUC | Sensitivity | Specificity | FP |
|---|---:|---:|---:|---:|
| B1 | 0.9779 | 0.9951 | 0.7689 | 52 |
| DenseNet121 | 0.9801 | 0.9951 | 0.8044 | 44 |
| DeiT-Small | 0.9789 | 0.9951 | 0.6578 | 77 |

DeiT tăng 33 FP so với DenseNet dù AUC gần ngang nhau. Mỗi benchmark có 225
group NORMAL và 203 group PNEUMONIA. Known benchmark đã được xem trong nghiên
cứu trước; các số này không phải đánh giá mới trên cohort chưa từng được xem.

Bảng OOF C2 lịch sử chọn E0: specificity ba ứng viên nằm trong biên hòa,
HSAS của E0 0.959420 cao hơn E1 0.945008 và E2 0.956432. Không mở benchmark C2.

**Chưa hoàn tất acceptance criteria thực nghiệm:** nguồn tham khảo thiếu
OOF gốc của B1/DeiT/C2 và năm epoch histories B1. V5 có đủ histories và group
OOF; DeiT/C2 có đủ năm histories. Audit `--strict` cố ý trả exit code 1 và
liệt kê tám mục thiếu. Cần lấy lại outputs Kaggle hoặc chạy mới đầy đủ trên
T4; không suy dựng OOF từ metrics tổng hợp. Không tuyên bố đã train lại từ
các file lịch sử vừa nhập.

## Kiểm tra

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```

Test mới chạy thật một smoke loop với model nhỏ, metadata test trỏ tới ảnh
không tồn tại và test-loader spy để phát hiện mở benchmark sớm. Các test còn
lại kiểm tra snapshot fold tương thích DATA-03, leakage, gate C2 lịch sử,
số liệu DeiT và cú pháp notebook độc lập với repository tham khảo.

QA local ngày 2026-12-12 trong Project-DL: Black, isort, flake8 và
`git diff --check` đạt; pytest **131 passed, 8 subtests passed**. Trên môi trường
Windows này, Git Bash cần chạy ngoài sandbox và thư mục Temp hệ thống có lỗi
ACL; lượt xác nhận dùng `$env:BASH = 'C:\Program Files\Git\bin\bash.exe'` và
`pytest tests/ -q --basetemp=.pytest_cache/res02-full-verification-20261212`.
Không sửa test để bỏ qua lỗi môi trường. Phiên bản package được lưu trong
`artifacts/research/res02/qa_environment.json`. Đây là QA CPU và smoke với model
nhỏ; chưa phải xác nhận huấn luyện pretrained năm fold trên T4.
