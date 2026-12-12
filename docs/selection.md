# RES-01: chọn checkpoint và khóa ngưỡng OOF

Module: `src/evaluation/selection.py`. Đơn vị đánh giá là **filename-derived
group**, không phải định danh bệnh nhân được xác nhận. `PNEUMONIA=1` là lớp
dương; quyết định dương khi `p_pneumonia >= threshold`.

## Nguồn và quy tắc cố định

Đối chiếu `report_final.pdf`: mục IV.1 (trung bình xác suất theo group), IV.4.2
(HSAS), IV.5.1 (chọn checkpoint), V.3 (biên hòa), V.5 (khóa ngưỡng).
Phụ lục báo cáo trỏ đến nhánh `results/model-improvement-final` của
[project gốc](https://github.com/AIVIETNAM-AIO-PhamTien/chest-xray-pneumonia-detection).
Bản clone được đối chiếu thực tế ở nhánh `main`, commit
`c2126cb8f55111b8779c407deee5ded5a17cdb49`: `src/evaluation/selection.py` và hàm
`to_groups` trong `notebooks/chest_xray_research_complete.ipynb`.

- Gộp ảnh bằng trung bình cộng xác suất trong từng `group_id`; mỗi group có
  trọng số bằng nhau khi tính metric. Nhãn và fold phải nhất quán trong group.
- Spec@97: độ đặc hiệu tối đa với sensitivity >= 0.97. Duyệt **mọi điểm xác
  suất quan sát được**, giữ ngưỡng cao nhất thỏa ràng buộc, kể cả các điểm trùng.
- HSAS@97 (High-Sensitivity Average Specificity):
  `integral(1 - FPR_lower(r), r=0.97..1) / 0.03`.
  Theo code gốc: giữ FPR nhỏ nhất ở mỗi TPR, nội suy tuyến tính biên này, tích
  phân hình thang trên 512 điểm trong dải sensitivity. Đây là xấp xỉ tích phân
  trong báo cáo; không phải trung bình metric trên fold hay chuẩn hóa McClish.
- Chọn checkpoint theo thứ tự **Spec@97 tăng → HSAS tăng → NLL giảm → epoch
  sớm hơn**. Biên hòa lần lượt là **0.005**, **0.002**, và **1e-9** cho cải thiện
  NLL. So sánh Spec/HSAS ngay trên biên được coi là hòa (dung sai làm tròn
  tuyệt đối 1e-12). Gọi `better_checkpoint` theo thứ tự epoch tăng dần để giữ
  epoch sớm hơn khi hòa hoàn toàn. `nll` là binary log-loss không trọng số
  trên xác suất group, cùng cách tính giữa các epoch.

Khác với fallback trong code gốc, input rỗng, thiếu một lớp, nhãn không nhị
phân hoặc target ngoài miền sẽ gây `ValueError` ở bước chọn metric/ngưỡng.
Aggregation vẫn chấp nhận subset chỉ có một lớp. Các metric checkpoint phải
đầy đủ và hữu hạn; không âm thầm bỏ qua HSAS khi thiếu/NaN.

## Tích hợp vào pipeline 5-fold

Mỗi ảnh phát triển có đúng một dự đoán khi ảnh và group của nó được giữ ngoài
tập huấn luyện. Gộp các hàng validation của năm fold thành một bảng. Schema
tương thích prediction export hiện tại: `image_id`, `group_id`, `label`,
`p_pneumonia`, bổ sung `fold`. Có thể dùng `class_id` thay `label`; nếu có
`filename`, module suy group bằng `src.dataset.parse_group_id` và kiểm tra
group đã cung cấp. `bacteria` và `virus` cùng số person là hai group khác nhau.

```python
import pandas as pd

from src.evaluation.selection import (
    LockedThreshold,
    aggregate_group_predictions,
    better_checkpoint,
    high_sensitivity_average_specificity,
    lock_threshold_from_oof,
    specificity_at_sensitivity,
)

# Trong mỗi fold/epoch: chỉ dùng validation của fold để chọn checkpoint.
groups = aggregate_group_predictions(validation_predictions)
y, p = groups["label"], groups["p_pneumonia"]
specificity, _ = specificity_at_sensitivity(y, p)
current = {
    "specificity": specificity,
    "hsas": high_sensitivity_average_specificity(y, p),
    "nll": group_validation_nll,
}
replace, reason = better_checkpoint(current, best_metrics)

# Sau khi cố định cấu hình/ensemble, dùng prediction từ checkpoint được chọn.
pooled_oof = pd.concat(fold_oof_predictions, ignore_index=True)
lock = lock_threshold_from_oof(pooled_oof, "artifacts/selection/threshold.json")

# Lần đánh giá sau: chỉ nạp artifact, không fit lại bằng benchmark.
lock = LockedThreshold.load("artifacts/selection/threshold.json")
benchmark_groups = aggregate_group_predictions(benchmark_predictions)
predicted = lock.predict(benchmark_groups["p_pneumonia"])
```

`fold_oof_predictions` là danh sách năm DataFrame của **cùng một cấu hình**,
không nối prediction của nhiều mô hình/seed thành các hàng lặp. Nếu ensemble,
tạo xác suất ensemble cho mỗi ảnh OOF trước khi khóa ngưỡng.

File khóa được tạo bằng chế độ exclusive (`x`); gọi lại cùng đường dẫn gây
`FileExistsError`, không ghi đè hay tính lại. Artifact gồm threshold, target,
số group và SHA-256 các hàng OOF chuẩn hóa (xác suất lưu dạng float hex khi
băm). Đối tượng nạp lại là frozen dataclass; `predict` không nhận nhãn.

Module từ chối image_id lặp, group nằm ở nhiều fold và metadata test/benchmark:
`split` nếu có chỉ được là `val`, `validation`, `oof`; `original_split` hoặc
`split_original` nếu có chỉ được là `train`, `val`. Caller chịu trách nhiệm
tạo prediction OOF thật và đối chiếu coverage với manifest DATA-02; metadata
không chứng minh được lịch sử huấn luyện. Module không tự huấn luyện 5 fold.

Ngưỡng 0.5872680097818375 trong báo cáo là kết quả của mô hình gốc, **không
hard-code** cho mô hình mới. Ràng buộc sensitivity là trên OOF; không bảo đảm
benchmark cũng đạt 97%. Trên benchmark, báo cáo sensitivity/specificity tại
**ngưỡng đã khóa**; không tìm lại Spec@97 để thay đổi quyết định.

## Kiểm tra

```powershell
python -m black --check src/ tests/
python -m isort --check-only src/ tests/
python -m flake8 src/ tests/
python -m pytest tests/
```

`tests/test_selection.py` kiểm tra aggregation, khả thi và tối ưu ngưỡng với
oracle duyệt đầy đủ, ties và endpoint, HSAS theo biên Pareto, tính bất biến
theo thứ tự/thang điểm đơn điệu, hierarchy, lưu/nạp khóa, từ chối benchmark
trong dữ liệu fit và tính bất biến của khóa khi đánh giá benchmark.
