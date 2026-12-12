# RES-04 — Ensemble và kiểm định ghép cặp

Thành viên 3 · Milestone 3 · Phụ thuộc RES-02, RES-03.
Nhánh gợi ý: `feat/res-04-ensemble-and-paired-tests`.

## Thư mục triển khai

Code đích là **Project-DL**, đồng nhất RES-01/02/03. Module chung ở
`src/evaluation/ensemble.py`; CLI ở `scripts/`; test ở `tests/`; báo cáo ở
`docs/`. Kết quả bàn giao nằm tại `artifacts/research/res04/`.
Hai file prediction ensemble đóng băng dùng làm bằng chứng đầu vào nằm tại
`artifacts/research/res04/reference/predictions/`. CSV lịch sử v5/v6 giữ ở
`notebooks/results_v5/` và `notebooks/results_v6/` theo cấu trúc RES-02/03.

`reference_import.json` ghi nguồn và SHA-256 của từng file nhập. Hash code
là hash trước tích hợp; bằng chứng CSV giữ nguyên byte. Không cần repository
tham khảo khi chạy audit trong Project-DL; không coi dữ liệu nhập là kết quả
huấn luyện mới. Bảng factorial đầy đủ được nhập từ lượt bootstrap 10.000 lần
đã chạy ở repository tham khảo; có thể tái tính bằng CLI trong Project-DL.

## Cấu hình đóng băng

**ResNet18 + DenseNet121**, trung bình xác suất đều 10 checkpoint (5 fold mỗi
kiến trúc, trọng số 0.1/checkpoint lúc inference). Pooled OOF lấy prediction
held-out tương ứng của mỗi kiến trúc cho từng group rồi trung bình hai xác suất;
không dùng 10 checkpoint để tạo OOF vì sẽ gồm checkpoint đã train trên group đó.
Ngưỡng đầy đủ **0.5872680097818375**, hiển thị **0.587268**, chọn bằng ngưỡng quan
sát cao nhất giữ sensitivity OOF ≥97%. Không làm tròn trước khi phân loại.

Audit tái tìm được ngưỡng này từ prediction OOF ensemble đã đóng băng. Benchmark
225 NORMAL + 203 PNEUMONIA cho **185 TN, 40 FP, 1 FN, 202 TP**:
specificity **0.822222**, sensitivity **0.995074**.

## Đối chiếu phương án

Các ngưỡng dưới đây đều là ngưỡng OOF lưu sẵn, không tìm trên benchmark.

| Phương án | Ngưỡng | FP | FN | Specificity |
|---|---:|---:|---:|---:|
| ResNet18 B1 | 0.413318 | 52 | 1 | 0.768889 |
| DenseNet121 | 0.638860 | 44 | 1 | 0.804444 |
| DeiT-S | 0.106037 | 77 | 1 | 0.657778 |
| R+D xác suất | 0.587268 | 40 | 1 | 0.822222 |
| R+T xác suất | 0.449920 | 48 | 1 | 0.786667 |
| D+T xác suất | 0.456375 | 52 | 1 | 0.768889 |
| R+D+T xác suất | 0.511123 | 49 | 1 | 0.782222 |
| R+D rank | 0.353951 | 77 | 1 | 0.657778 |

Không giữ R+D+T: so với R+D, nó **phá 9 ca NORMAL và sửa 0 ca**, tăng FP từ
40 lên 49. **Không có bằng chứng rằng R+D+T phá 37 ca** trong CSV hiện có.
Con số 37 là số FP DeiT đơn lẻ được R+D sửa (37 sửa, 0 phá), đồng thời bằng
mức tăng ròng FP khi chuyển từ R+D xác suất sang rank (40 → 77).
Ngưỡng DeiT rất khác hai CNN, phù hợp với vấn đề khác thang điểm; không thể
chỉ từ các số này kết luận nguyên nhân là calibration hay chứng minh quan hệ
nhân quả. Việc loại ba mô hình là kết luận khám phá trên benchmark đã được xem.

## Vì sao rank không bảo đảm chuyển ngưỡng

Với rank theo cohort, `r(p) ≈ F_cohort(p)`; dưới label shift,
`F_cohort(p) = (1−π)F_NORMAL(p) + πF_PNEUMONIA(p)`. Dù hai phân phối điều kiện
theo lớp không đổi, thay prevalence π vẫn đổi điểm rank của cùng xác suất p.
Pooled OOF có π=2450/3669≈0.6678, benchmark π=203/428≈0.4743.
Do đó ngưỡng rank cố định không tương ứng một ngưỡng xác suất cố định.
Test tổng hợp giữ nguyên xác suất mỗi lớp và chỉ thay tỉ lệ lớp minh họa trực
tiếp việc NORMAL đổi quyết định khi áp cùng ngưỡng rank.

Không suy ra trung bình rank cũng phân phối đều hoặc luôn gắn cờ cùng phần
trăm cohort. Cùng prevalence cũng chưa đủ bảo đảm transfer. Trung bình xác
suất giữ cùng hàm quyết định, nhưng sensitivity/specificity vẫn có thể đổi khi
phân phối dữ liệu đổi; không khẳng định miễn nhiễm domain shift.

## Kiểm định ghép cặp

Đơn vị resampling là **filename-derived group**, chưa xác minh là bệnh nhân.
McNemar exact hai phía tính trên 225 NORMAL vì câu hỏi là specificity; không
gọi đây là kiểm định accuracy trên toàn bộ 428 group. Bootstrap percentile
95%, 10.000 lần, seed 42, dùng chung chỉ số resampling cho hai mô hình. Ngưỡng
đã khóa được giữ nguyên trong mọi bootstrap; không ước lượng biến thiên train
hoặc chọn ngưỡng. Δspecificity = R+D trừ baseline.

| Baseline → R+D | FP | Sửa | Phá | Δspecificity | KTC 95% | McNemar p |
|---|---|---:|---:|---:|---|---:|
| ResNet18 B1 | 52 → 40 | 12 | 0 | +0.0533 | [+0.0267; +0.0844] | **0.0005** |
| DenseNet121 | 44 → 40 | 6 | 2 | +0.0178 | **[−0.0044; +0.0444]** | **0.2891** |

R+D thắng ResNet18 B1 có ý nghĩa ở mức 0.05. So với DenseNet121, KTC chứa 0 và
p>0.05: **chưa đạt ý nghĩa thống kê**, không tuyên bố ensemble vượt DenseNet
chắc chắn hoặc tương đương thống kê. Sensitivity quan sát bằng nhau 202/203
không phải bằng chứng kiểm định non-inferiority. P-value chưa điều chỉnh đa
so sánh; các phân tích trên known benchmark là khám phá, không xác nhận độc lập.

## Đường biên Oracle

Oracle dùng nhãn benchmark để tìm FP tối thiểu cho mỗi ngân sách FN, chỉ là
trần chẩn đoán trên thứ hạng điểm hiện có. Bao gồm ties và hai biên dự đoán tất
cả dương/tất cả âm. Không dùng threshold Oracle để thay khóa OOF.

| FN cho phép | FP tối thiểu | Specificity trần |
|---:|---:|---:|
| 0 | 155 | 0.3111 |
| 1 | 31 | 0.8622 |
| 2 | 30 | 0.8667 |
| 3 | 25 | 0.8889 |
| 4 | 24 | 0.8933 |
| 5 | 23 | 0.8978 |
| 6 | **22** | **0.9022** |

Sensitivity ≥97% cho phép tối đa 6 FN trên 203 dương tính. Với các điểm R+D
đang có, không đạt 20 FP bằng điều chỉnh một ngưỡng duy nhất trong ràng buộc đó.
Tại cùng 1 FN quan sát, trần là 31 FP so với khóa hiện tại 40 FP.

## Tái lập và giới hạn bằng chứng

```powershell
python scripts/two_model_ensemble.py --audit
python scripts/audit_res04.py --strict
python scripts/paired_factorial_tests.py --output artifacts/research/res04/factorial_paired_tests.csv
black src/ tests/
isort src/ tests/
flake8 src/ tests/
pytest tests/
```

`--audit` xuất vào `artifacts/research/res04/`: comparison của 8 phương án, paired tests,
transitions theo group, toàn bộ Oracle frontier và status kèm SHA-256 input.
Không ghi đè CSV lịch sử v5/v6. `paired_factorial_tests.py` không đọc file khi
import và tái tính quyết định từ ngưỡng OOF summary thay vì tin cột pred đã lưu.
Chế độ raw của `two_model_ensemble.py` yêu cầu đủ OOF thành viên và xuất cả
hai kiểm định với ResNet18/DenseNet121.

`--strict` hiện trả **1**: thiếu OOF gốc 5 fold của ResNet18/DeiT và chưa xác
minh đủ 10 checkpoint. Ensemble OOF đóng băng đủ để tái tính khóa, nhưng không
thay bằng chứng provenance từng thành viên. Không đảo phép trung bình để giả
lập OOF còn thiếu. Phụ thuộc RES-02/03 vẫn có giới hạn đã ghi trong audit riêng.
Chưa thể đánh dấu hoàn thành toàn bộ acceptance về tái lập OOF/checkpoint, và
cần sửa phát biểu “R+D+DeiT phá 37 ca” cho khớp dữ liệu.

QA tích hợp Project-DL ngày 2026-12-12 được ghi tại
`artifacts/research/res04/qa_environment.json`, kèm log riêng cho Black,
isort, flake8, audit và pytest. `--strict` trả 1 do giới hạn bằng chứng đã
nêu trên. Không train GPU local.

Kết quả tích hợp: Black/isort/flake8 đạt; pytest **150 passed**. Lượt sandbox
ban đầu có một lỗi khởi động Git Bash ở test giải nén (149 passed); chạy lại
ngoài sandbox với Git Bash, TEMP/TMP trong workspace và PYTHONUTF8=1 đạt toàn bộ,
giống môi trường kiểm tra RES-03. Chín file bằng chứng nhập khớp SHA-256.
