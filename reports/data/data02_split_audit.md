# DATA-02 · Kiểm tra chia dữ liệu Protocol A và B

Hai giao thức dùng cùng **5.232 ảnh phát triển** từ `train + val` gốc và giữ riêng **624 ảnh test gốc**. Bản chia một lượt train/validation phục vụ baseline; bản 5-fold phục vụ cross-validation.

## Chia một lượt train/validation cho baseline

Dùng seed **42** và tỷ lệ validation mục tiêu **15%**. Protocol A phân tầng theo ảnh bằng `train_test_split`. Protocol B dùng `StratifiedGroupKFold` để chọn một lượt validation theo nhóm, nên tỷ lệ ảnh validation là xấp xỉ. Các nhóm nối với nhau qua ảnh trùng SHA-256 được gán cùng phía trong Protocol B. [API và CLI tạo holdout](../../src/splits.py)

| Giao thức | Train NORMAL | Train PNEUMONIA | Val NORMAL | Val PNEUMONIA | Nhóm giao nhau | SHA-256 giao nhau |
|---|---:|---:|---:|---:|---:|---:|
| [A · Chia theo ảnh](../../artifacts/data/holdout_protocol_a.csv) | 1.147 | 3.300 | 202 | 583 | 239 | 9 |
| [B · Chia theo nhóm](../../artifacts/data/holdout_protocol_b.csv) | 1.152 | 3.336 | 197 | 547 | 0 | 0 |

Cả hai CSV giữ đúng **234 ảnh NORMAL và 390 ảnh PNEUMONIA** của test gốc. Cột `split` ghi `train`, `val` hoặc `test`. Các CSV này được tạo với scikit-learn **1.1.3**. [Cách chạy lại và dùng với DataLoader](../../docs/data_pipeline.md#tạo-lại-tệp-chia-dữ-liệu)

## Cross-validation 5-fold

Mỗi ảnh phát triển được gán đúng một fold validation, từ 0 đến 4. Trong từng lượt, các fold phát triển còn lại tạo thành tập train.

- **Protocol A** dùng `StratifiedKFold` chia theo ảnh và phân tầng theo nhãn. Đây là đối chứng để đo ảnh hưởng của cách chia theo ảnh.
- **Protocol B** dùng `StratifiedGroupKFold`. Mỗi nhóm dựa trên tên tệp nằm trọn trong một fold. Nếu hai nhóm chứa ảnh có cùng SHA-256, script gộp chúng khi chia. Liên kết qua nhiều nhóm cũng được giữ trong cùng fold.
- Cả hai dùng seed **42**, có xáo trộn, và được kiểm tra bằng giao của các tập ID ảnh, ID nhóm và SHA-256 giữa train và validation. Quy tắc suy nhóm và giới hạn của nó được ghi trong báo cáo DATA-01. [Script chia dữ liệu](../../scripts/data/build_splits.py) · [Báo cáo audit dữ liệu](data01_dataset_audit.md)

## Kết quả từng fold

Trong hai bảng dưới đây, số giao nhau là số **giá trị duy nhất** xuất hiện ở cả train và validation. Mỗi fold của cả A và B đều có **0 ID ảnh giao nhau**.

### Protocol B · Giao thức chính

| Fold | Train NORMAL | Train PNEUMONIA | Val NORMAL | Val PNEUMONIA | Nhóm giao nhau | SHA-256 giao nhau |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.092 | 3.076 | 257 | 807 | 0 | 0 |
| 1 | 1.078 | 3.146 | 271 | 737 | 0 | 0 |
| 2 | 1.073 | 3.092 | 276 | 791 | 0 | 0 |
| 3 | 1.071 | 3.119 | 278 | 764 | 0 | 0 |
| 4 | 1.082 | 3.099 | 267 | 784 | 0 | 0 |

### Protocol A · Đối chứng theo ảnh

| Fold | Train NORMAL | Train PNEUMONIA | Val NORMAL | Val PNEUMONIA | Nhóm giao nhau | SHA-256 giao nhau |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.079 | 3.106 | 270 | 777 | 294 | 9 |
| 1 | 1.079 | 3.106 | 270 | 777 | 314 | 8 |
| 2 | 1.079 | 3.107 | 270 | 776 | 311 | 9 |
| 3 | 1.079 | 3.107 | 270 | 776 | 313 | 6 |
| 4 | 1.080 | 3.106 | 269 | 777 | 295 | 10 |

## Tập test và tái lập

Hai CSV giữ đúng **234 ảnh NORMAL và 390 ảnh PNEUMONIA** của test gốc, với `partition=test` và cột `fold` để trống. So với toàn bộ tập phát triển, test có **0 ID ảnh, 0 nhóm và 0 SHA-256 giao nhau**. Bước kiểm tra này đối chiếu metadata và phép chia.

Đã chạy lại script với **scikit-learn 1.1.3** và xác nhận hai CSV tạo lại giống từng byte với bản lưu. Để kiểm tra trên cùng phiên bản, chạy từ thư mục dự án:

```bash
split_check_dir="$(mktemp -d)"
python3 scripts/data/build_splits.py --output-dir "$split_check_dir"
cmp artifacts/data/splits_protocol_a.csv "$split_check_dir/splits_protocol_a.csv"
cmp artifacts/data/splits_protocol_b.csv "$split_check_dir/splits_protocol_b.csv"
```

| Tệp | SHA-256 |
|---|---|
| [Protocol A](../../artifacts/data/splits_protocol_a.csv) | `e203fb89ab8201d209f9bf5f366ac952353342b967a306d125ae919cae527a2d` |
| [Protocol B](../../artifacts/data/splits_protocol_b.csv) | `2e2c3d8ad962a84bc6da1756c85c02c52a765453e727b889a8f2d56915a7c531` |
