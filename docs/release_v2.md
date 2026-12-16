# Release v2 — ensemble ResNet18 + DenseNet121 huấn luyện lại (RES-06)

Release v2 thay v1 làm mô hình mà app phục vụ. Lý do: 10 checkpoint gốc của
RES-04 (v1) không còn, nên nhóm quyết định dùng lượt **huấn luyện lại** cùng
công thức. v1 vẫn giữ nguyên và vẫn kiểm chứng được
(`python scripts/freeze_release.py --verify v1`); v2 không ghi đè file nào của v1.

## Nguồn

- Lượt chạy `20261215_222609`, từ commit `b691af9`, GPU RTX 3050, seed 42,
  5 fold. Toàn bộ 62 file khớp `SHA256SUMS.csv` của lượt chạy.
- Nhập bằng `scripts/import_res06.py` vào
  [`artifacts/research/res06/`](../artifacts/research/res06/). Script kiểm tra
  split, tái lập ngưỡng OOF của cả hai thành viên và ensemble, kiểm tra ensemble
  bằng đúng trung bình xác suất, và bỏ cột đường dẫn tuyệt đối trên máy cá nhân.
  Chi tiết ở [`import_record.json`](../artifacts/research/res06/import_record.json).
- 10 checkpoint không commit; đặt trong `models/` (đã `.gitignore`) và được
  kiểm SHA-256 theo
  [`frozen_input_manifest_v2.csv`](../artifacts/final/provenance/frozen_input_manifest_v2.csv).

| Thành phần | v1 (RES-04) | v2 (RES-06) |
|---|---|---|
| Cấu hình | `final_model_config.json` | [`final_model_config_v2.json`](../artifacts/final/configs/final_model_config_v2.json) |
| Ngưỡng khóa (pooled OOF) | `0.5872680097818375` | `0.5022352002561092` |
| Split 5 fold | DATA-02 Protocol B | snapshot riêng của lượt chạy (`res06/run/cv_manifest.csv`) |
| Checkpoint ResNet18 | image validation AUC | image validation AUC |
| Checkpoint DenseNet121 | group Spec@97 → NLL | group Spec@97 → NLL (12 epoch, patience 3) |
| Grad-CAM, ca mẫu | `artifacts/final/explainability/` | [`artifacts/final/explainability_v2/`](../artifacts/final/explainability_v2/) |
| Release | [`artifacts/final/v1/`](../artifacts/final/v1/) | [`artifacts/final/v2/`](../artifacts/final/v2/) |

Split của v2 khác Protocol B (khoảng 20% nhóm trùng fold), nên **không so sánh
từng fold** giữa v1 và v2. Split v2 vẫn qua kiểm tra rò rỉ nhóm/SHA-256 và khớp
nhãn, nhóm với `artifacts/data/manifest.csv`.

## Kết quả tại ngưỡng khóa (mức nhóm)

| Tập | Nhóm | TN | FP | FN | TP | Specificity | Sensitivity | AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled OOF | 3.669 | 1.208 | 11 | 73 | 2.377 | 0,9910 | 0,9702 | 0,9983 |
| Known benchmark | 428 | 186 | 39 | 1 | 202 | **0,8267** | **0,9951** | 0,9784 |

Bootstrap 95% (10.000 lần, cố định ngưỡng): specificity [0,778; 0,876],
sensitivity [0,985; 1,000], AUC [0,964; 0,990]. Accuracy 0,9065, PPV 0,838,
NPV 0,995. Nguồn: [`final_metrics.json`](../artifacts/final/v2/metrics/final_metrics.json).

### So sánh thành viên (mỗi mô hình tại ngưỡng OOF riêng)

| Mô hình | Ngưỡng | FP | FN | Specificity | HSAS@97 |
|---|---:|---:|---:|---:|---:|
| ResNet18 | 0,3836 | 45 | 1 | 0,8000 | 0,8210 |
| DenseNet121 | 0,4848 | **37** | 1 | 0,8356 | 0,8429 |
| ResNet18 + DenseNet121 | 0,5022 | 39 | 1 | 0,8267 | 0,8391 |

Kiểm định McNemar ghép cặp trên 225 nhóm NORMAL
([`paired_tests.csv`](../artifacts/research/res06/paired_tests.csv)): so với
ResNet18, ensemble sửa 6 và không làm hỏng nhóm nào (p = 0,031); so với
DenseNet121, ensemble sửa 1 và làm hỏng 3 (p = 0,625). **Ở lượt chạy này
DenseNet121 đơn lẻ có ít FP hơn ensemble** trên benchmark; khác biệt không có ý
nghĩa thống kê. Ensemble được giữ vì là mô hình đã chốt từ trước, không chọn lại
trên benchmark.

## Grad-CAM và ca mẫu

Bốn ca chọn bằng cùng quy tắc như v1 (nhóm gần ngưỡng khóa nhất trong mỗi ô):
TN `NORMAL2-IM-0277-0001` (p = 0,5017), FP `NORMAL2-IM-0364-0001` (0,5131),
FN `person154_bacteria_728` (0,0071), TP `person1655_virus_2861` (0,5996).
Ảnh và SHA-256 ở `explainability_v2/showcase/`.

## Chạy lại và kiểm tra

```bash
python scripts/import_res06.py --run kq/20261215_222609          # chỉ khi nhập lại
python scripts/generate_ensemble_gradcam.py --release v2 \
    --data-root ../chest_xray --checkpoint-dir models --showcase  # tạo Grad-CAM
python scripts/freeze_release.py --create v2                      # đã chạy, không chạy lại
python scripts/freeze_release.py --verify v2 --strict             # cần đủ 10 file trong models/
```

App đọc v2 qua `app/registry.py` (`RELEASE = "v2"`) và tìm checkpoint theo thứ
tự `CXR_MODEL_DIR` → `models/` → `notebooks/results_v4|v5`.

## Giới hạn

- Benchmark là test Kaggle đã xem nhiều lần; số liệu là phát lại có khóa, không
  phải holdout sạch.
- Chạy `live_ensemble` trên CPU lệch tối đa khoảng 2·10⁻⁴ so với điểm lưu từ
  GPU. Ca TN mẫu chỉ cách ngưỡng 3·10⁻⁴, nên các ca sát ngưỡng có thể đổi nhãn
  giữa thiết bị.
- Grad-CAM DenseNet121 trên ca FN là bản đồ rỗng: mô hình không có tín hiệu
  dương nào cho PNEUMONIA ở ca này.
- Thí nghiệm khác (bảng 2×2, DeiT, hiệu chuẩn, verifier) vẫn thuộc RES-02..05
  trên split cũ; không trộn số của chúng với v2 như cùng một lượt chạy.
