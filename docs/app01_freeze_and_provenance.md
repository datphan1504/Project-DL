# APP-01 — Đóng băng kết quả cuối và provenance SHA-256

Thành viên 5 · Milestone 4 · Issue [#21](https://github.com/datphan1504/Project-DL/issues/21).
Phụ thuộc RES-04, RES-05, XAI-05. Nhánh: `feat/app-01-freeze-and-provenance`.

> Tài liệu này mô tả release **v1**. Mô hình đang phục vụ là release v2, xem
> [`release_v2.md`](release_v2.md).

APP-01 **không huấn luyện và không chọn lại** bất cứ thứ gì. Nó khóa mô hình,
ngưỡng, split và bằng chứng đã có, tái tính kết quả tại ngưỡng đã khóa, vẽ
biểu đồ từ bảng gốc và ghi SHA-256 cho từng artifact mà báo cáo được phép trích.

## Phạm vi đóng băng

| Thành phần | Giá trị khóa | Nguồn |
|---|---|---|
| Mô hình | ResNet18 v4 + DenseNet121 v5, trung bình xác suất đều | [`final_model_config.json`](../artifacts/final/configs/final_model_config.json) |
| Ngưỡng | `0.5872680097818375`; dương khi `p >= ngưỡng` | pooled OOF theo group, Spec@97 (RES-01/04) |
| Đơn vị | filename-derived group, không phải bệnh nhân đã xác minh | RES-01 |
| Dataset | 5.856 ảnh, SHA `3496eb50…` | [`manifest.csv`](../artifacts/data/manifest.csv), DATA-01 |
| Split | Protocol B 5-fold, SHA `2e2c3d8a…` | [`splits_protocol_b.csv`](../artifacts/data/splits_protocol_b.csv), DATA-02 |
| Benchmark | test gốc Kaggle, 225 group NORMAL + 203 PNEUMONIA | đã được xem nhiều lần, **không phải holdout độc lập** |

Artifact chia ba tầng:

- **repository**: commit trong Git, kiểm chứng được ngay.
- **external**: trọng số `.pth`, không đưa vào Git; chỉ ghi hash kỳ vọng.
- **release**: do APP-01 sinh ra trong `artifacts/final/<phiên bản>/`.

## Chạy

```powershell
python scripts/freeze_release.py --verify v1            # kiểm tra lại bản đã đóng băng
python scripts/freeze_release.py --verify v1 --strict   # thêm: báo lỗi khi còn file thiếu
python scripts/freeze_release.py --create v2            # chỉ khi cần phát hành bản mới
```

`--create` gọi lần lượt:

1. [`scripts/final_evaluation.py`](../scripts/final_evaluation.py): tìm lại ngưỡng
   từ pooled OOF, **dừng nếu khác** ngưỡng đã công bố, rồi chấm benchmark tại
   ngưỡng đó và **dừng nếu số đếm khác** RES-04 (TN=185, FP=40, FN=1, TP=202).
   Kiểm tra thêm cột `pred` lưu trữ khớp với quyết định tái tính và OOF không
   trùng group với benchmark.
2. [`scripts/make_final_figures.py`](../scripts/make_final_figures.py): 5 biểu đồ
   vẽ từ bảng gốc, kèm `figure_manifest.csv` ghi SHA của từng hình và của mọi
   bảng nguồn.
3. [`src/provenance.py`](../src/provenance.py): băm mọi artifact, so với hash đã
   công bố, ghi `release_manifest.csv` và `release_info.json` (commit Git,
   Python, phiên bản package, SHA của manifest).

Thư mục phiên bản được tạo một lần: chạy lại `--create v1` báo
`FileExistsError`. Một file đã tồn tại nhưng **lệch** hash đã công bố sẽ làm
dừng việc đóng băng; file **thiếu** được ghi `missing`, không tạo thay thế.

`--verify` phân loại từng artifact:

| Kết quả | Nghĩa | Exit code |
|---|---|---|
| `ok` | có lúc đóng băng, không đổi | 0 |
| `changed` / `deleted` | có lúc đóng băng, nay khác hoặc mất | **1** |
| `still_missing` | thiếu lúc đóng băng, vẫn thiếu | 0 (1 với `--strict`) |
| `restored` | thiếu lúc đóng băng, nay có và khớp hash đã công bố | 0 |
| `restored_mismatch` | nay có nhưng **khác** hash đã công bố | **1** |

## Kết quả release v1

Commit đóng băng và môi trường ghi tại
[`release_info.json`](../artifacts/final/v1/release_info.json). Số liệu đầy đủ ở
[`final_metrics.json`](../artifacts/final/v1/metrics/final_metrics.json).

| Tập | Group | TN | FP | FN | TP | Specificity | Sensitivity | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled OOF | 3.669 | 1.208 | 11 | 73 | 2.377 | 0,9910 | 0,9702 | 0,9985 |
| Known benchmark | 428 | 185 | 40 | 1 | 202 | **0,8222** | **0,9951** | 0,9792 |

KTC 95% trên benchmark (bootstrap percentile 10.000 lần, seed 42, lấy lại group
trong từng lớp, ngưỡng cố định): specificity **[0,7733; 0,8711]**, sensitivity
[0,9852; 1,0000], ROC-AUC [0,9652; 0,9905]. PPV 0,8347, NPV 0,9946, Brier
0,0898. KTC không gồm biến thiên do huấn luyện hay do chọn ngưỡng.

Specificity giảm từ 0,991 (OOF) xuống 0,822 (benchmark) trong khi sensitivity
giữ nguyên. Nguyên nhân đã được XAI-01/02 truy tới dịch chuyển miền thu nhận
ảnh của lớp NORMAL (xem [`reports/README.md`](../reports/README.md)); APP-01
chỉ ghi nhận, không hiệu chỉnh.

### Biểu đồ

| Hình | Nội dung | Bảng nguồn |
|---|---|---|
| [`fig_confusion_matrix.png`](../artifacts/final/v1/figures/fig_confusion_matrix.png) | ma trận nhầm lẫn tại ngưỡng khóa | `final_metrics.json` |
| [`fig_roc_oof_vs_benchmark.png`](../artifacts/final/v1/figures/fig_roc_oof_vs_benchmark.png) | ROC OOF và benchmark, điểm làm việc | OOF ensemble, `benchmark_group_decisions.csv` |
| [`fig_score_distribution_by_class.png`](../artifacts/final/v1/figures/fig_score_distribution_by_class.png) | phân phối log-odds theo lớp | như trên |
| [`fig_candidate_comparison.png`](../artifacts/final/v1/figures/fig_candidate_comparison.png) | FP của 8 phương án tại ngưỡng OOF riêng | `res04/ensemble_comparison.csv` |
| [`fig_oracle_frontier.png`](../artifacts/final/v1/figures/fig_oracle_frontier.png) | FP tối thiểu theo ngân sách FN, **chỉ để chẩn đoán** | `res04/oracle_frontier.csv` |

Báo cáo APP-04 và slide APP-05 nên trích hình và số liệu từ `artifacts/final/v1/`
và dẫn SHA trong `release_manifest.csv`, không chụp lại từ notebook.

### Trạng thái artifact

| Tầng | ok | missing |
|---|---:|---:|
| repository | 18 | 17 |
| external | 0 | 10 |
| release | 10 | 0 |

Thiếu: 10 checkpoint (`stretch_manh_fold{0-4}.pth`,
`densenet121_robust_fold{0-4}.pth`), 15 CSV OOF mức ảnh của ResNet18,
DenseNet121 và DeiT, 2 CSV benchmark mức ảnh. Danh sách và hash kỳ vọng nằm
trong [`release_manifest.csv`](../artifacts/final/v1/release_manifest.csv).
Vì vậy `--verify v1 --strict` hiện trả **1**.

## Ký tự xuống dòng và hash

Git trên Windows với `core.autocrlf=true` từng đổi các CSV/JSON lưu trữ sang
CRLF khi checkout, làm 5 file trong `frozen_input_manifest.csv` lệch hash dù
nội dung trong Git đúng. [`.gitattributes`](../.gitattributes) nay đánh dấu
CSV/JSON trong `artifacts/` và `notebooks/results_*/` là `-text`, nên mọi hệ
điều hành checkout cùng byte. Các file APP-01 ghi luôn dùng LF.

Hệ quả cần biết: `artifacts/research/res04/reference_import.json` và
`artifact_status.json` ghi hash lúc nhập trên máy Windows (dạng CRLF), nên các
hash đó không khớp bản LF hiện tại. Đây là bản ghi lịch sử của RES-04, APP-01
không sửa; release v1 dùng hash của chính file đang commit.

## Khi khôi phục được file thiếu

1. Đặt file đúng đường dẫn trong `release_manifest.csv`. Không commit `.pth`.
2. Chạy `python scripts/freeze_release.py --verify v1`. File khớp hiện
   `restored`; file lệch hiện `restored_mismatch` và **không được dùng**.
3. Không sửa `v1`. Khi cần một bản có đủ checkpoint/OOF, tạo `--create v2`.
   Nếu train lại mô hình, kết quả là lần chạy mới với ngưỡng khóa lại từ OOF
   mới; không gọi là tái lập v1 và không chọn ngưỡng trên benchmark.

## Đối chiếu tiêu chí nghiệm thu #21

| Tiêu chí | Đáp ứng |
|---|---|
| Checksum xác minh được | `--verify` băm lại toàn bộ; test `test_committed_release_v1_still_verifies` chạy trong CI |
| Báo cáo trỏ đúng artifact | `release_manifest.csv`, `figure_manifest.csv` ghi SHA hình và bảng nguồn |
| Thay đổi sau freeze tạo phiên bản mới | thư mục `vN` tạo một lần, manifest ghi bằng chế độ exclusive |
| Không âm thầm tối ưu trên test | ngưỡng tìm lại từ OOF phải bằng ngưỡng đã công bố; benchmark chỉ dùng để đếm |

**Chưa hoàn tất:** 10 checkpoint và OOF mức ảnh của từng thành viên chưa có
trong repository nên chưa kiểm chứng được hash của chúng; số liệu v1 là phát
lại từ bảng dự đoán ensemble đã lưu, không phải suy luận mới từ checkpoint.

## Kiểm tra

```powershell
python -m black --check src/ tests/
python -m isort --check-only src/ tests/
python -m flake8 src/ tests/
python -m pytest tests/
python scripts/freeze_release.py --verify v1
```

`tests/test_provenance.py` kiểm tra hash, đường dẫn không an toàn, tầng lưu
trữ, chặn hash mâu thuẫn, ghi manifest một lần, mọi kết quả `--verify`, ngưỡng
khóa, số đếm và bootstrap, phát lại RES-04, biểu đồ và release v1 đã commit.
QA local ngày 15/12/2026, Windows CPU, Python 3.12.10:
pytest **217 passed, 8 subtests passed**; black, isort, flake8 đạt.
