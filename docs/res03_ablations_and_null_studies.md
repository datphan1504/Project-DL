# RES-03 — Ablations và null studies

Thành viên 3 · Milestone 3 · Phụ thuộc RES-02.
Nhánh gợi ý: `feat/res-03-ablations-and-null-studies`.

## Thư mục triển khai

Code đích là **Project-DL**. Repository `chest-xray-pneumonia-detection` chỉ là
nguồn tham khảo; không cần repository đó khi chạy generator, audit hay C3.
Code dùng `src/evaluation/selection.py` và `src/evaluation/research.py` của
Project-DL. Artifacts audit nằm tại `artifacts/research/res03/`, đúng vị trí
bàn giao của Thành viên 3. Các CSV/JSON/log lịch sử được nhập nguyên byte,
nguồn và SHA-256 ghi tại `artifacts/research/res03/reference_import.json`.
Checksum của code trong manifest là checksum lúc nhập, trước khi chỉnh tích hợp;
checksum của bằng chứng lịch sử giữ nguyên. Không trình bày chúng như kết quả
huấn luyện mới trong Project-DL.

## Thiết kế nhân tố 2×2

Cùng backbone ResNet18, balancing weighted, tập benchmark đã biết gồm 225 group
NORMAL và 203 group PNEUMONIA. Đơn vị là filename-derived group, không phải
bệnh nhân đã được xác minh. Mỗi ô dùng ngưỡng riêng đã chọn trên OOF, không tối ưu
ngưỡng trên benchmark. Đây là phân tích khám phá trên known benchmark.

| Resize | Augmentation | Ngưỡng OOF | TN | FP | FN | TP | Specificity |
|---|---|---:|---:|---:|---:|---:|---:|
| letterbox | nhẹ (`nhe`) | 0.827976 | 151 | 74 | 1 | 202 | 0.671111 |
| stretch | nhẹ (`nhe`) | 0.767042 | 166 | 59 | 1 | 202 | 0.737778 |
| letterbox | mạnh (`manh`) | 0.796328 | 152 | 73 | 1 | 202 | 0.675556 |
| stretch | mạnh (`manh`) | 0.408912 | 173 | 52 | 1 | 202 | 0.768889 |

**74 → 52 FP, giảm 22 ca**, là đóng góp tổng hợp của resize và augmentation,
trước khi đổi/ghép kiến trúc. Không thể gọi cả 22 ca là hiệu ứng riêng của resize:

- Giữ augmentation nhẹ: letterbox → stretch giảm **15 FP** (74 → 59).
- Giữ augmentation mạnh: letterbox → stretch giảm **21 FP** (73 → 52).
- Giữ letterbox: augmentation nhẹ → mạnh giảm **1 FP** (74 → 73).
- Giữ stretch: augmentation nhẹ → mạnh giảm **7 FP** (59 → 52).

Hiệu ứng resize trung bình hai mức augmentation: −18 FP; hiệu ứng augmentation
trung bình hai mức resize: −4 FP. Difference-in-differences trên số FP: −6 ca,
cho thấy tác động của augmentation phụ thuộc cách resize. Các chênh lệch này
mang tính mô tả, bao gồm việc chọn ngưỡng OOF riêng cho từng cấu hình; chưa phải
ước lượng nhân quả hay bằng chứng từ nhiều lần train độc lập.

Đổi từ ResNet18 stretch+mạnh sang DenseNet121 v5 cho 52 → 44 FP; ensemble R+D
cho 44 → 40 FP theo kết quả RES-02. Ghi riêng các bước này, không cộng chúng
vào hiệu ứng tiền xử lý. DenseNet và ResNet có quy tắc checkpoint khác nhau,
nên đối chiếu kiến trúc cũng không phải ablation chỉ thay backbone.

## Stage-B: hard-negative fine-tuning

Generator: `scripts/make_notebook_stage_b.py`. Nguồn là notebook v5 lịch sử đã
thực thi `notebooks/legacy/model-improvement-pneumonia.ipynb`. Generator xuất
`notebooks/stage_b_hard_negative.ipynb`; không ghi đè notebook nguồn.
Notebook Stage-B tái lập công thức và định dạng checkpoint v5 lịch sử, cần gắn
đủ checkpoint/manifest/OOF nguồn tương ứng vào Kaggle. Không trộn với output
RES-02 mới nếu fold hoặc định dạng checkpoint khác nhau.

Mỗi fold chọn khoảng 25% NORMAL khó từ **training groups của fold đó**, theo
trung bình rank xác suất OOF của ResNet18 và DenseNet121. Có 244 hard groups
trong mỗi fold; fold 0 có 976 NORMAL training groups, các fold khác có 975.
Loss multiplier 2.0, Adam lr=1e-5, weight decay=1e-5, fine-tune 3 epoch.
Epoch 0 là checkpoint DenseNet121 nguồn và luôn đủ điều kiện được chọn.

Quy tắc lịch sử: specificity tại sensitivity ≥97%; chênh lệch trong biên 0.005
dùng NLL thấp hơn để phân định, hòa NLL giữ epoch sớm hơn. Không áp quy tắc
HSAS mới của v6 lên kết quả Stage-B cũ. Partial AUC chỉ được log, không chọn
checkpoint. Vì bước specificity theo fold khoảng 0.004, giảm một FP vẫn có thể
nằm trong biên hòa và bị loại khi NLL xấu hơn.

Audit tái hiện **epoch 0 ở 5/5 fold** từ đủ lịch sử epoch 0–3. Pooled OOF
Stage-B trùng DenseNet nguồn về group, label, fold và xác suất (max abs diff = 0
trong CSV hiện có). Đây là **null result**: can thiệp đã thử không tạo checkpoint
được chấp nhận theo quy tắc đã khóa. Không diễn giải thành fine-tuning thành
công hoặc tự động giảm multiplier vì đã nhìn benchmark.

Generator mới lưu thêm `stage_b_selection.csv` và `epoch_zero_checks.csv` cho
lần chạy tiếp theo. Bảng hardness, epoch histories và log lịch sử được giữ nguyên.
Teacher OOF này không phải nested OOF hoàn chỉnh: model teacher của training
groups có thể đã train trên validation groups của outer fold. Không coi đây là
ước lượng nested CV hoàn toàn độc lập.

## Stage-C3: frozen XRV verifier và OOF gate

Script: `scripts/c3_xrv_verifier.py`. Hai encoder TorchXRayVision:
`densenet121-res224-all` và `densenet121-res224-rsna`; tham số đóng băng, eval
mode, `op_threshs=None`. Tiền xử lý grayscale, normalize theo XRV, center crop
và resize 224. Linear LogisticRegression dùng StandardScaler; V3 ghép hai
encoder sau PCA. Regularization chọn bằng CV trên phần training của outer fold.
PCA V3 fit trong outer training nhưng chưa refit theo từng inner split; không
diễn giải inner loss như nested preprocessing CV hoàn chỉnh.

Stage-1 gate hướng đến sensitivity 99.5% trên phần OOF ngoài fold đang chấm;
verifier học từ groups qua gate và 40% NORMAL khó nhất còn nằm dưới gate.
Sensitivity thực tế trên held-out fold có thể thấp hơn mục tiêu gate đã fit.

| Nguồn OOF lịch sử | Specificity | HSAS@97 | Δspecificity | ΔHSAS |
|---|---:|---:|---:|---:|
| R+D | 0.990976 | 0.959420 | — | — |
| V1 all | 0.992617 | 0.963102 | +0.001641 | +0.003682 |
| V2 rsna | 0.988515 | 0.961449 | −0.002461 | +0.002028 |
| V3 dual | 0.989336 | 0.963045 | −0.001641 | +0.003625 |

Cổng nguồn yêu cầu **V1 hoặc V2** tăng specificity ≥0.005 **hoặc** HSAS ≥0.01;
đồng thời đạt sensitivity ≥97%. Bảng lịch sử cho **NO-GO**, không mở benchmark.
V3 không được tự ý thay V1/V2 để vượt gate. GO chỉ đề xuất nghiên cứu fine-tune
tiếp theo trên nguồn, không cấp quyền đọc benchmark.

`feature_manifest.json` lịch sử ghi `benchmark_loaded=false`. Tuy nhiên kiểm tra
code phát hiện script cũ không lọc manifest trước trích đặc trưng: không thể dùng
cờ này để khẳng định ảnh benchmark chưa bao giờ được đọc. Code mới lọc train/val
trước tạo đường dẫn ảnh, từ chối cache có group ngoài development, kiểm tra
coverage/labels/folds và đóng băng tham số encoder tường minh.

Code cũ cũng ghép điểm OOF bằng gate gộp, có thể điền 0 cho một group không có
verifier score theo gate của fold. Code mới dùng đúng gate từng fold, báo lỗi
khi thiếu score cần thiết, và lưu raw OOF verifier/cascade cùng fold gate.
Các metrics ở bảng trên là **lịch sử trước sửa**, chưa được tái tính bằng pipeline
mới. Không thay bảng cũ bằng số giả định. Quyết định mới ghi vào
`source_gate_decision.json`; provenance ghi `fold_specific_cascade_v2`.

Trong Project-DL, C3 đọc manifest DATA-03 Protocol B và output B1/v5 của RES-02,
kiểm tra group/label/fold khớp trước huấn luyện verifier. Không dùng
`manifest_fold*.csv` của repository tham khảo. Thư mục output phải mới để tránh
ghi đè kết quả cũ. Cài dependency tùy chọn và chạy trên runtime Kaggle:

```bash
pip install -r requirements-res03.txt
python scripts/c3_xrv_verifier.py --data-root /path/chest_xray \
  --manifest artifacts/data/splits_protocol_b.csv \
  --b1-run artifacts/research/b1 --dense-run artifacts/research/v5 \
  --output artifacts/research/c3
```

## Tái lập audit và giới hạn bằng chứng

```powershell
python scripts/audit_res03.py
python scripts/audit_res03.py --strict
python scripts/make_notebook_stage_b.py
```

Audit xuất `artifacts/research/res03/factorial_cells.csv`, `factorial_effects.json`,
`stage_b_selection.csv`, `c3_gate_decision.json`, `artifact_status.json`.
SHA-256 ghi cho mọi input đã đọc. Audit không trích đặc trưng, không train,
không đọc benchmark C3. Nó tái tính confusion counts từ xác suất benchmark
ResNet18 và ngưỡng OOF lịch sử, không tin trực tiếp cột `pred` đã lưu.

`--strict` hiện trả exit code **1**: thiếu raw OOF 5 fold của các ô factorial
và raw verifier OOF C3. Vì vậy gate audit ghi `full_oof_verified=false`, tách
quyết định từ summary lịch sử khỏi quyền chạy tiếp. Phụ thuộc RES-02 cũng còn
thiếu raw OOF ResNet18. Cần khôi phục output Kaggle để kiểm chứng đầy đủ;
pipeline C3 đã sửa cần chạy lại trên nguồn và cache development mới.
Không train local hoặc khẳng định hoàn tất acceptance về thực thi GPU mới.

## Kiểm tra trước PR

```powershell
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```

Scripts RES-03 cũng được format/lint; kiểm tra cú pháp notebook bổ sung cho QA
local, không thay thế lần thực thi trên Kaggle. Tests bảo vệ null-result replay,
cổng V1/V2, sensitivity floor, thiếu OOF/NaN/duplicate và tái tính artifact thật.

QA được chạy lại trong Project-DL; kết quả và phiên bản package ghi riêng trong
`artifacts/research/res03/qa_environment.json`. Black, isort, flake8 đạt;
pytest **143 passed, 8 subtests passed**. Lượt xác nhận dùng Git Bash ngoài
sandbox, TEMP/TMP trong workspace và `PYTHONUTF8=1` để tránh lỗi Windows như
lượt RES-02. Các thay đổi đặt nhầm ở repository tham khảo đã được khôi phục,
bản sao dự phòng ở `../.res03-recovery/`; Project-DL không dùng thư mục này
khi chạy. Notebook Stage-B có 22 code cells
parse được bằng grammar Python 3.10. Trên Windows,
dùng `python -X utf8 -m isort --check-only ...` để tránh cảnh báo encoding của
console khi file có tiếng Việt. Chưa chạy huấn luyện GPU mới.
