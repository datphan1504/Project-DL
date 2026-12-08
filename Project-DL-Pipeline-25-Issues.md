# PROJECT-DL — Pipeline triển khai và đặc tả 25 GitHub Issues

> **Phạm vi:** Bản viết lại dựa trên danh sách 25 issue trong file Markdown người dùng cung cấp. Giữ nguyên mã issue, tiêu đề, phân công, milestone và liên kết gốc. Nội dung triển khai, dependencies, đầu ra và tiêu chí nghiệm thu bên dưới là đề xuất chi tiết hóa, không phải nội dung body đã xác minh trên GitHub. Chưa có kết quả chạy thực nghiệm.

Repository: https://github.com/datphan1504/Project-DL

## 1. Mục tiêu và nguyên tắc nghiên cứu

Xây dựng pipeline phân loại ảnh X-quang có khả năng tái lập, so sánh giao thức chia dữ liệu, lựa chọn mô hình và ensemble, kiểm toán thiên lệch, giải thích hậu kiểm và đóng gói demo. Protocol A (image-level) phục vụ đối chứng; Protocol B (patient-grouped) được đề xuất làm giao thức đánh giá chính để giảm nguy cơ rò rỉ dữ liệu.

- Tách tập test trước khi phát triển; chỉ dùng train/validation/OOF để chọn cấu hình, fusion, calibration và threshold. Nếu audit cuối dẫn tới sửa mô hình, cần đánh giá độc lập mới hoặc công bố giới hạn.
- Không khẳng định HSAS@97 có công thức cụ thể khi nguồn chưa cung cấp định nghĩa; RES-01 phải chốt định nghĩa trước thực nghiệm.
- Không mặc định ensemble tốt hơn baseline; báo cáo cả kết quả âm và giới hạn.
- Không đưa dữ liệu nhận dạng bệnh nhân hoặc secrets vào repository; demo chỉ dùng nghiên cứu.

## 2. Pipeline tổng thể

```mermaid
flowchart TD
  D1[DATA-01: Dataset audit] --> D2[DATA-02: Splits A/B] --> D3[DATA-03: Loaders]
  C4[CORE-04: Environment CI] --> C1[CORE-01: Config] --> C2[CORE-02: Registry]
  D3 --> D4[DATA-04: Imbalance JPEG] --> D5[DATA-05: Data tests]
  D3 --> C3[CORE-03: Baseline CLI]
  C2 --> C3
  D4 --> C3
  C3 --> C5[CORE-05: Core tests]
  D2 --> R1[RES-01: Metric and protocol]
  D5 --> R2[RES-02: 5-fold OOF]
  C5 --> R2
  R1 --> R2
  R2 --> R3[RES-03: Advanced experiments] --> R4[RES-04: Ensemble]
  D3 --> X1[XAI-01: Shortcut audit]
  R2 --> X2[XAI-02: Calibration]
  R2 --> X3[XAI-03: Probing]
  R4 --> X4[XAI-04: Grad-CAM]
  R4 --> R5[RES-05: Notebook]
  X1 --> X5[XAI-05: Audit tests and report]
  X2 --> X5
  X3 --> X5
  X4 --> X5
  R5 --> A1[APP-01: Freeze and provenance]
  X5 --> A1
  R4 --> A1
  A1 --> A2[APP-02: Blinded review package]
  A1 --> A3[APP-03: Web demo]
  A1 --> A4[APP-04: Report and Model Card]
  A2 --> A5[APP-05: Defense]
  A3 --> A5
  A4 --> A5
```

## 3. Phân công 5 thành viên

| Thành viên | Vai trò | Issues |
|---|---|---|
| Member 1 | Data & Splits | #1–#5 |
| Member 2 | Core & CI | #6–#10 |
| Member 3 | Research & Ensemble | #11–#15 |
| Member 4 | Audit & XAI | #16–#20 |
| Member 5 | Provenance, Demo & Docs | #21–#25 |

## 4. Danh sách 25 issues theo milestone

Ký hiệu **P0** giữ theo nhãn có trong nguồn; dấu `—` nghĩa là nguồn không thể hiện P0, không phải mức ưu tiên thấp. Dependencies là đề xuất, không phải quan hệ blocking đã được cấu hình trên GitHub.

### Milestone 1 — Nền tảng Data & Core Infrastructure

#### [DATA-01] #1 — Thu thập dữ liệu, xử lý mount đa môi trường & Kiểm toán cấu trúc Dataset

**Issue gốc:** [#1](https://github.com/datphan1504/Project-DL/issues/1)  
**Phụ trách:** Member 1 — Data & Splits  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** Không có

**Mục tiêu:** Tạo nguồn dữ liệu thống nhất, có thể truy vết và dùng được ở local/Colab.

**Công việc triển khai**

- [ ] Xác định nguồn, giấy phép và cấu trúc thư mục.
- [ ] cấu hình đường dẫn theo môi trường.
- [ ] lập manifest ảnh, nhãn, patient/group ID và metadata sẵn có.
- [ ] kiểm tra ảnh lỗi, thiếu nhãn, trùng lặp và thống kê lớp.

**Đầu ra:** Manifest dữ liệu, báo cáo audit, hướng dẫn mount và cấu hình đường dẫn.

**Tiêu chí nghiệm thu**

- [ ] Chạy audit trên dữ liệu thực.
- [ ] ghi rõ số ảnh hợp lệ/lỗi và quy tắc loại bỏ.
- [ ] không tự suy diễn patient ID khi thiếu bằng chứng.
- [ ] không đưa dữ liệu nhạy cảm vào Git.

---

#### [DATA-02] #2 — Xây dựng bộ chia dữ liệu Protocol A (Image-level) & Protocol B (Patient-grouped)

**Issue gốc:** [#2](https://github.com/datphan1504/Project-DL/issues/2)  
**Phụ trách:** Member 1 — Data & Splits  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #1

**Mục tiêu:** Tạo hai giao thức để đo ảnh hưởng của cách chia dữ liệu.

**Công việc triển khai**

- [ ] Xây dựng Protocol A chia theo ảnh.
- [ ] Protocol B chia theo patient/group.
- [ ] tạo train/validation/test và manifest fold phù hợp.
- [ ] kiểm tra giao nhau của ID, ảnh trùng và phân bố lớp.
- [ ] cố định seed.

**Đầu ra:** Split manifests A/B, fold manifests, thống kê và báo cáo leakage.

**Tiêu chí nghiệm thu**

- [ ] Protocol B không giao nhau group giữa các tập.
- [ ] mỗi ảnh thuộc đúng tập trong từng split.
- [ ] tái chạy cùng seed cho kết quả giống nhau.
- [ ] test được giữ riêng khỏi CV.

---

#### [DATA-03] #3 — Pipeline Tiền xử lý ảnh, Augmentation & DataLoaders (Canonical & CLI)

**Issue gốc:** [#3](https://github.com/datphan1504/Project-DL/issues/3)  
**Phụ trách:** Member 1 — Data & Splits  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #1, #2; phối hợp #6

**Mục tiêu:** Chuẩn hóa đầu vào cho huấn luyện, đánh giá và inference.

**Công việc triển khai**

- [ ] Xây dựng Dataset/DataLoader canonical.
- [ ] xử lý ảnh lỗi theo quy tắc rõ ràng.
- [ ] resize, chuyển kênh, normalize.
- [ ] augmentation chỉ cho train.
- [ ] cấu hình batch size, workers và seed.
- [ ] đồng nhất CLI và notebook.

**Đầu ra:** Module data, transform config, ví dụ chạy và mô tả tensor đầu vào.

**Tiêu chí nghiệm thu**

- [ ] Batch đúng shape/dtype/label.
- [ ] validation/test không có augmentation ngẫu nhiên.
- [ ] inference dùng preprocessing tương thích checkpoint.

---

#### [CORE-01] #6 — Hệ thống Cấu hình YAML (Config) & Tiện ích Huấn luyện (utils)

**Issue gốc:** [#6](https://github.com/datphan1504/Project-DL/issues/6)  
**Phụ trách:** Member 2 — Core & CI  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** Không có; phối hợp #3, #9

**Mục tiêu:** Thống nhất cấu hình và tiện ích dùng chung.

**Công việc triển khai**

- [ ] Thiết kế YAML schema cho data/model/training/evaluation.
- [ ] kiểm tra giá trị bắt buộc.
- [ ] triển khai seed, device, logging, checkpoint và lưu cấu hình đã resolve.
- [ ] cho phép override có kiểm soát.

**Đầu ra:** Config mẫu, loader/validator, utilities và hướng dẫn.

**Tiêu chí nghiệm thu**

- [ ] Config lỗi báo rõ nguyên nhân.
- [ ] lưu cấu hình thực tế mỗi run.
- [ ] cùng cấu hình tái lập split và thiết lập ngẫu nhiên trong giới hạn môi trường.

---

#### [CORE-02] #7 — Thiết kế Model Registry Pattern & Cài đặt Kiến trúc (SimpleCNN, ResNet18)

**Issue gốc:** [#7](https://github.com/datphan1504/Project-DL/issues/7)  
**Phụ trách:** Member 2 — Core & CI  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #6

**Mục tiêu:** Tách kiến trúc mô hình khỏi training engine.

**Công việc triển khai**

- [ ] Tạo model registry.
- [ ] triển khai SimpleCNN và ResNet18.
- [ ] chuẩn hóa giao diện logits, số lớp và input.
- [ ] hỗ trợ pretrained có ghi nguồn.
- [ ] kiểm tra forward/backward.

**Đầu ra:** Registry, hai model baseline, cấu hình và smoke test.

**Tiêu chí nghiệm thu**

- [ ] Tạo model từ tên trong config.
- [ ] output phù hợp số lớp.
- [ ] checkpoint load lại được.
- [ ] tên không hỗ trợ báo lỗi.

---

#### [CORE-04] #9 — Thiết lập Môi trường Local, Chuẩn Code Quality & GitHub Actions CI

**Issue gốc:** [#9](https://github.com/datphan1504/Project-DL/issues/9)  
**Phụ trách:** Member 2 — Core & CI  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** Không có

**Mục tiêu:** Thiết lập môi trường phát triển và kiểm tra tự động.

**Công việc triển khai**

- [ ] Khai báo dependencies và phiên bản.
- [ ] hướng dẫn local/Colab.
- [ ] thiết lập lint/format/test.
- [ ] tạo GitHub Actions chạy CPU.
- [ ] thống nhất cách quản lý secrets và artifacts.

**Đầu ra:** File môi trường, workflow CI, hướng dẫn setup.

**Tiêu chí nghiệm thu**

- [ ] Cài đặt được theo hướng dẫn.
- [ ] CI chạy khi PR.
- [ ] không yêu cầu GPU hoặc dữ liệu bệnh nhân để chạy unit tests.

---

**Quality gate Milestone 1:** Manifest, splits và DataLoader sẵn sàng; config, registry và CI có smoke test.

### Milestone 2 — Baseline CLI & Thực nghiệm 5-Fold

#### [DATA-04] #4 — Chiến lược xử lý mất cân bằng lớp & Can thiệp chuẩn hóa JPEG / Độ phân giải

**Issue gốc:** [#4](https://github.com/datphan1504/Project-DL/issues/4)  
**Phụ trách:** Member 1 — Data & Splits  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #2, #3

**Mục tiêu:** Đánh giá biện pháp xử lý mất cân bằng và tín hiệu phụ từ JPEG/độ phân giải.

**Công việc triển khai**

- [ ] Thống kê imbalance trên train.
- [ ] triển khai weighted loss hoặc sampler có cấu hình.
- [ ] tạo biến thể chuẩn hóa JPEG và resize.
- [ ] ghi lại thông số can thiệp.
- [ ] không thay đổi test tùy tiện.

**Đầu ra:** Cấu hình imbalance, module compression/resize, thống kê trước và sau.

**Tiêu chí nghiệm thu**

- [ ] Trọng số chỉ tính từ train từng fold.
- [ ] có baseline không can thiệp.
- [ ] các biến thể được tái lập và không làm đổi nhãn.

---

#### [DATA-05] #5 — Bộ Unit Tests toàn diện cho tầng Data, Splits, Imbalance & Compression

**Issue gốc:** [#5](https://github.com/datphan1504/Project-DL/issues/5)  
**Phụ trách:** Member 1 — Data & Splits  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #1–4

**Mục tiêu:** Bảo đảm tầng dữ liệu hoạt động đúng trước khi chạy thí nghiệm lớn.

**Công việc triển khai**

- [ ] Viết test cho manifest, split, group leakage, transform, loader, imbalance và JPEG.
- [ ] dùng fixture nhỏ hoặc dữ liệu tổng hợp.
- [ ] kiểm tra trường hợp ảnh hỏng/nhãn thiếu.

**Đầu ra:** Bộ unit tests data và báo cáo CI.

**Tiêu chí nghiệm thu**

- [ ] Test chạy không cần tải dataset lớn.
- [ ] phát hiện lỗi giao nhau group và transform sai.
- [ ] CI pass trước khi chạy full.

---

#### [CORE-03] #8 — Xây dựng Vòng lặp Huấn luyện CLI (src.train), Đánh giá (src.evaluate) & So sánh Protocol A/B

**Issue gốc:** [#8](https://github.com/datphan1504/Project-DL/issues/8)  
**Phụ trách:** Member 2 — Core & CI  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #2, #3, #6, #7, #9; phối hợp #4

**Mục tiêu:** Cung cấp CLI huấn luyện và đánh giá baseline có thể tái lập.

**Công việc triển khai**

- [ ] Xây dựng src.train và src.evaluate.
- [ ] triển khai loss, optimizer, scheduler, checkpoint, logging.
- [ ] xuất prediction theo sample/group.
- [ ] chạy SimpleCNN và ResNet18 trên A/B với điều kiện so sánh nhất quán.

**Đầu ra:** CLI, checkpoint, run logs, bảng baseline A/B và predictions.

**Tiêu chí nghiệm thu**

- [ ] Smoke run thành công.
- [ ] đánh giá từ checkpoint không cần train lại.
- [ ] test không tham gia early stopping.
- [ ] ghi rõ khác biệt giao thức A/B.

---

#### [CORE-05] #10 — Bộ Unit Tests cho Config, Model Registry, Training Loop & Evaluation

**Issue gốc:** [#10](https://github.com/datphan1504/Project-DL/issues/10)  
**Phụ trách:** Member 2 — Core & CI  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #6–9

**Mục tiêu:** Kiểm chứng tính đúng đắn của core engine.

**Công việc triển khai**

- [ ] Test config, registry, training step, evaluation, checkpoint round-trip.
- [ ] kiểm tra shape, loss và metric trên fixture biết trước.
- [ ] kiểm tra lỗi đầu vào.

**Đầu ra:** Bộ unit tests core, báo cáo CI.

**Tiêu chí nghiệm thu**

- [ ] Tests pass.
- [ ] checkpoint phục hồi đúng.
- [ ] metric đối chiếu được với ví dụ tính tay.
- [ ] lỗi được phát hiện thay vì bỏ qua im lặng.

---

#### [RES-01] #11 — Thiết kế Metric chọn mô hình (HSAS@97), Gộp mức Group & Khóa ngưỡng OOF

**Issue gốc:** [#11](https://github.com/datphan1504/Project-DL/issues/11)  
**Phụ trách:** Member 3 — Research & Ensemble  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #2; phối hợp #8, #12

**Mục tiêu:** Định nghĩa quy tắc chọn mô hình và ngưỡng trước đánh giá cuối.

**Công việc triển khai**

- [ ] Đặc tả chính xác HSAS@97, lớp dương, mức group, điều kiện khả thi và tie-break.
- [ ] định nghĩa group aggregation.
- [ ] xây dựng OOF threshold selection và xử lý trường hợp không đạt ràng buộc.
- [ ] ghi lại protocol trước khi xem test.

**Đầu ra:** Metric module, tài liệu định nghĩa, threshold selection script và tests.

**Tiêu chí nghiệm thu**

- [ ] Không dùng test để chọn ngưỡng.
- [ ] kiểm tra metric trên fixture.
- [ ] ngưỡng và quy tắc aggregation được lưu cùng provenance.
- [ ] không tự gán công thức HSAS@97 khi chưa thống nhất.

---

#### [RES-02] #12 — Huấn luyện 5-Fold Cross-Validation trên các họ kiến trúc CNN & Vision Transformer

**Issue gốc:** [#12](https://github.com/datphan1504/Project-DL/issues/12)  
**Phụ trách:** Member 3 — Research & Ensemble  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #2–5, #7–11

**Mục tiêu:** So sánh các họ CNN và Vision Transformer trên cùng giao thức CV.

**Công việc triển khai**

- [ ] Mở rộng registry cho kiến trúc được nhóm thống nhất.
- [ ] chạy 5-fold trên tập phát triển theo Protocol B ưu tiên.
- [ ] giữ group tách biệt.
- [ ] lưu checkpoint và OOF prediction cho từng fold.
- [ ] tổng hợp metric và tài nguyên.

**Đầu ra:** Fold logs, checkpoints, OOF table, bảng so sánh và shortlist.

**Tiêu chí nghiệm thu**

- [ ] Mỗi mẫu phát triển có prediction OOF đúng một lần cho mỗi cấu hình.
- [ ] không huấn luyện trên fold đang đánh giá.
- [ ] không xem test để chọn model.

---

**Quality gate Milestone 2:** Data/Core tests pass; baseline A/B và CV hoàn tất; metric, OOF và quy tắc chọn model được ghi nhận.

### Milestone 3 — Ensemble, Audit thiên lệch & Grad-CAM

#### [RES-03] #13 — Thực nghiệm Thiết kế 2x2 Resize/Augment, Hard-Negative Fine-tuning & Frozen XRV Verifier

**Issue gốc:** [#13](https://github.com/datphan1504/Project-DL/issues/13)  
**Phụ trách:** Member 3 — Research & Ensemble  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #4, #11, #12

**Mục tiêu:** Đánh giá có kiểm soát các cải tiến ngoài baseline.

**Công việc triển khai**

- [ ] Thiết kế factorial 2×2 resize/augment với bốn cấu hình.
- [ ] khai thác hard negatives chỉ từ dữ liệu train phù hợp.
- [ ] fine-tune có đối chứng.
- [ ] triển khai Frozen XRV Verifier với trọng số cố định và kiểm tra tương thích nhãn.
- [ ] so sánh trên validation/OOF.

**Đầu ra:** Bảng 2×2, cấu hình hard-negative, verifier và báo cáo ablation.

**Tiêu chí nghiệm thu**

- [ ] Bốn ô 2×2 có cùng điều kiện so sánh.
- [ ] không mining từ test.
- [ ] verifier không cập nhật trọng số.
- [ ] ghi rõ cải tiến có/không có lợi.

---

#### [RES-04] #14 — Ghép mô hình Ensemble (ResNet18 + DenseNet121) & Kiểm định Thống kê Ghép cặp

**Issue gốc:** [#14](https://github.com/datphan1504/Project-DL/issues/14)  
**Phụ trách:** Member 3 — Research & Ensemble  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #11–13

**Mục tiêu:** Xây dựng và đánh giá ensemble ResNet18 + DenseNet121.

**Công việc triển khai**

- [ ] Chuẩn bị checkpoint hai kiến trúc.
- [ ] căn chỉnh ID và nhãn.
- [ ] xác định fusion và trọng số trên dữ liệu phát triển.
- [ ] khóa ngưỡng.
- [ ] so sánh với từng thành phần bằng kiểm định ghép cặp ở mức đơn vị độc lập phù hợp.
- [ ] báo cáo khoảng tin cậy.

**Đầu ra:** Ensemble config, prediction table, threshold, báo cáo thống kê.

**Tiêu chí nghiệm thu**

- [ ] Không tối ưu fusion trên test.
- [ ] paired comparison dùng cùng đối tượng.
- [ ] nếu ensemble không tốt hơn phải báo cáo trung thực, không mặc định thắng.

---

#### [RES-05] #15 — Xây dựng Notebook Nghiên cứu Hợp nhất End-to-End (smoke / full / reproduce)

**Issue gốc:** [#15](https://github.com/datphan1504/Project-DL/issues/15)  
**Phụ trách:** Member 3 — Research & Ensemble  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #1–14; tích hợp #16–20 khi có

**Mục tiêu:** Tạo notebook tái lập quy trình nghiên cứu.

**Công việc triển khai**

- [ ] Thiết kế chế độ smoke/full/reproduce.
- [ ] dùng lại module CLI thay vì sao chép logic.
- [ ] kiểm tra artifact đầu vào, seed và môi trường.
- [ ] sinh bảng/biểu đồ từ kết quả có nguồn gốc.

**Đầu ra:** Notebook E2E, hướng dẫn chạy, danh mục artifacts.

**Tiêu chí nghiệm thu**

- [ ] Smoke chạy được trên dữ liệu nhỏ.
- [ ] reproduce tái tạo bảng từ artifacts đã khóa.
- [ ] full có hướng dẫn tài nguyên.
- [ ] không yêu cầu ghi đè kết quả gốc.

---

#### [XAI-01] #16 — Kiểm toán Đặc trưng Thu nhận ảnh & Đường tắt Nén JPEG (Acquisition Shortcut Audit)

**Issue gốc:** [#16](https://github.com/datphan1504/Project-DL/issues/16)  
**Phụ trách:** Member 4 — Audit & XAI  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #1–4, #8; cập nhật với #14

**Mục tiêu:** Kiểm tra mô hình có khai thác tín hiệu thu nhận ảnh thay cho bệnh lý hay không.

**Công việc triển khai**

- [ ] Phân tích metadata sẵn có như độ phân giải, JPEG và nguồn thu nhận.
- [ ] đánh giá khả năng dự đoán nhãn bằng đặc trưng phi lâm sàng.
- [ ] so sánh can thiệp chuẩn hóa.
- [ ] phân tích theo nhóm nếu đủ dữ liệu.

**Đầu ra:** Báo cáo shortcut audit, bảng và biểu đồ so sánh.

**Tiêu chí nghiệm thu**

- [ ] Phân biệt tương quan với quan hệ nhân quả.
- [ ] ghi rõ metadata thiếu.
- [ ] không điều chỉnh model dựa trên test audit rồi tái dùng test làm đánh giá độc lập.

---

#### [XAI-02] #17 — Phân tích Dịch chuyển Tỉ lệ lớp (Prior Shift) & Hiệu chuẩn Xác suất (Calibration Audit)

**Issue gốc:** [#17](https://github.com/datphan1504/Project-DL/issues/17)  
**Phụ trách:** Member 4 — Audit & XAI  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #11, #12; cập nhật với #14

**Mục tiêu:** Đo độ tin cậy xác suất và độ nhạy trước thay đổi prior.

**Công việc triển khai**

- [ ] Tính reliability diagram, Brier score/ECE nếu phù hợp.
- [ ] phân tích prior/label shift với giả định rõ.
- [ ] fit calibrator trên dữ liệu phát triển phù hợp.
- [ ] đánh giá xác suất trước/sau hiệu chuẩn và xác định lại ngưỡng trên dữ liệu phát triển nếu cần.

**Đầu ra:** Calibration plots, bảng metric, calibrator và phân tích prior shift.

**Tiêu chí nghiệm thu**

- [ ] Không fit calibrator trên test.
- [ ] nêu binning và giả định shift.
- [ ] không tuyên bố xác suất là nguy cơ lâm sàng nếu chưa xác thực.

---

#### [XAI-03] #18 — Thăm dò Biểu diễn Ẩn (Representation Probing) & Kiểm tra Lỗi Mô hình

**Issue gốc:** [#18](https://github.com/datphan1504/Project-DL/issues/18)  
**Phụ trách:** Member 4 — Audit & XAI  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #8, #12; cập nhật với #14

**Mục tiêu:** Khảo sát biểu diễn ẩn và các dạng lỗi của mô hình.

**Công việc triển khai**

- [ ] Trích xuất embeddings theo ID.
- [ ] xây dựng probe cho nhãn hoặc metadata có sẵn với split độc lập.
- [ ] trực quan hóa embedding nếu phù hợp.
- [ ] phân tích false positive/false negative và các nhóm lỗi.
- [ ] ghi nhận giới hạn.

**Đầu ra:** Embedding manifest, probe results, error taxonomy và ví dụ đã ẩn danh.

**Tiêu chí nghiệm thu**

- [ ] Probe train/eval tách group.
- [ ] không suy luận nhân quả từ embedding.
- [ ] phân tích có số lượng mẫu và giới hạn rõ.

---

#### [XAI-04] #19 — Xây dựng Module Giải thích Hậu kiểm Grad-CAM cho Ensemble Đa Kiến trúc

**Issue gốc:** [#19](https://github.com/datphan1504/Project-DL/issues/19)  
**Phụ trách:** Member 4 — Audit & XAI  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #3, #14

**Mục tiêu:** Cung cấp giải thích hậu kiểm cho ensemble đa kiến trúc.

**Công việc triển khai**

- [ ] Chọn target layer cho từng model.
- [ ] tính Grad-CAM theo lớp mục tiêu.
- [ ] ánh xạ heatmap về ảnh gốc.
- [ ] xác định cách tổng hợp hoặc hiển thị riêng theo nhánh.
- [ ] xử lý ảnh lỗi và trường hợp gradient không hợp lệ.

**Đầu ra:** Grad-CAM module, heatmap examples, giao diện inference cho demo.

**Tiêu chí nghiệm thu**

- [ ] Heatmap hữu hạn, đúng kích thước và căn chỉnh.
- [ ] ghi rõ lớp mục tiêu.
- [ ] không diễn giải heatmap như định vị tổn thương đã được xác thực.

---

#### [XAI-05] #20 — Bộ Unit Tests cho Calibration, Label Shift, Grad-CAM & Tổng hợp Báo cáo Audit

**Issue gốc:** [#20](https://github.com/datphan1504/Project-DL/issues/20)  
**Phụ trách:** Member 4 — Audit & XAI  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #16–19

**Mục tiêu:** Kiểm chứng module audit/XAI và tổng hợp kết quả.

**Công việc triển khai**

- [ ] Viết tests cho calibration, label shift, Grad-CAM, trường hợp biên.
- [ ] kiểm tra kết quả trên dữ liệu tổng hợp.
- [ ] tổng hợp audit, hạn chế và vấn đề chưa giải quyết.

**Đầu ra:** Unit tests XAI, báo cáo audit cuối và CI logs.

**Tiêu chí nghiệm thu**

- [ ] Test pass.
- [ ] số liệu audit có thể truy vết.
- [ ] phát hiện NaN và trường hợp suy biến.
- [ ] báo cáo không che giấu kết quả bất lợi.

---

**Quality gate Milestone 3:** Thực nghiệm nâng cao, ensemble, audit, Grad-CAM và notebook có artifacts; các điều chỉnh được hoàn tất trên tập phát triển trước khi khóa.

### Milestone 4 — Provenance, Web Demo & Báo cáo bảo vệ

#### [APP-01] #21 — Đóng băng Kết quả Cuối, Trực quan hóa Biểu đồ Báo cáo & Xác thực SHA-256 Provenance

**Issue gốc:** [#21](https://github.com/datphan1504/Project-DL/issues/21)  
**Phụ trách:** Member 5 — Provenance, Demo & Docs  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #14, #15, #20

**Mục tiêu:** Đóng băng kết quả và bảo đảm truy vết phiên bản.

**Công việc triển khai**

- [ ] Chốt model/config/split/threshold trước đánh giá cuối.
- [ ] tổ chức chạy test cuối theo protocol đã khóa.
- [ ] thu thập predictions, metrics và audit.
- [ ] tạo biểu đồ từ bảng gốc.
- [ ] lập manifest SHA-256 cho artifacts và ghi commit/môi trường.

**Đầu ra:** Final artifact manifest, checksums, bảng/biểu đồ, frozen release.

**Tiêu chí nghiệm thu**

- [ ] Checksum xác minh được.
- [ ] báo cáo trỏ tới đúng artifact.
- [ ] thay đổi sau freeze tạo phiên bản mới.
- [ ] không âm thầm tối ưu trên test.

---

#### [APP-02] #22 — Thiết kế Giao thức Tiền đăng ký & Đóng gói Bộ Đọc Phim Mù (Blinded Clinical Review)

**Issue gốc:** [#22](https://github.com/datphan1504/Project-DL/issues/22)  
**Phụ trách:** Member 5 — Provenance, Demo & Docs  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** Thiết kế sớm từ #2, #11; đóng gói sau #21

**Mục tiêu:** Chuẩn bị giao thức tiền đăng ký và bộ đọc phim mù.

**Công việc triển khai**

- [ ] Định nghĩa mục tiêu, tiêu chí chọn mẫu, quy tắc đánh giá và phân tích trước khi đọc.
- [ ] chuẩn bị ID ẩn danh, thứ tự ngẫu nhiên và biểu mẫu.
- [ ] tách đáp án và prediction khỏi người đọc ở giai đoạn mù.
- [ ] kiểm tra quyền sử dụng dữ liệu và yêu cầu đạo đức.

**Đầu ra:** Protocol tiền đăng ký, bộ ảnh/manifest mù, form đánh giá và kế hoạch phân tích.

**Tiêu chí nghiệm thu**

- [ ] Protocol được khóa trước review.
- [ ] không lộ nhãn hoặc kết quả model ngoài thiết kế.
- [ ] chỉ thực hiện review khi có phê duyệt phù hợp.
- [ ] không tuyên bố đã xác thực lâm sàng nếu mới đóng gói.

---

#### [APP-03] #23 — Xây dựng Ứng dụng Web Demo Tương tác (Dự đoán X-quang + Heatmap Grad-CAM)

**Issue gốc:** [#23](https://github.com/datphan1504/Project-DL/issues/23)  
**Phụ trách:** Member 5 — Provenance, Demo & Docs  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #3, #14, #19, #21

**Mục tiêu:** Tạo web demo minh họa inference và Grad-CAM.

**Công việc triển khai**

- [ ] Xây dựng upload ảnh, kiểm tra định dạng, preprocessing thống nhất.
- [ ] load model và ngưỡng frozen.
- [ ] hiển thị dự đoán, xác suất và heatmap.
- [ ] xử lý lỗi, giới hạn tài nguyên và chính sách không lưu ảnh mặc định.

**Đầu ra:** Web demo, hướng dẫn chạy, test inference và ví dụ.

**Tiêu chí nghiệm thu**

- [ ] Kết quả khớp pipeline offline trong sai số cho phép.
- [ ] lỗi đầu vào được xử lý.
- [ ] hiển thị cảnh báo chỉ phục vụ nghiên cứu, không dùng để chẩn đoán.

---

#### [APP-04] #24 — Biên soạn Báo cáo Thí nghiệm Cuối, Model Card, Phân tích Hạn chế & Tài liệu Tổng hợp

**Issue gốc:** [#24](https://github.com/datphan1504/Project-DL/issues/24)  
**Phụ trách:** Member 5 — Provenance, Demo & Docs  
**Ưu tiên gốc:** P0  
**Phụ thuộc đề xuất:** #15, #20–22; cập nhật #23

**Mục tiêu:** Tổng hợp nghiên cứu thành báo cáo và Model Card.

**Công việc triển khai**

- [ ] Mô tả dataset, A/B, CV, metric, ablation, ensemble, kiểm định và audit.
- [ ] lập Model Card gồm mục đích, dữ liệu, hiệu năng, hạn chế và phạm vi sử dụng.
- [ ] liên kết artifacts.
- [ ] ghi rõ trạng thái clinical review.

**Đầu ra:** Báo cáo cuối, Model Card, bảng tham chiếu artifacts.

**Tiêu chí nghiệm thu**

- [ ] Số liệu khớp bản frozen.
- [ ] phân biệt kết quả thực nghiệm với giả thuyết.
- [ ] nêu leakage, bias, generalization và giới hạn lâm sàng.
- [ ] không bịa kết quả chưa có.

---

#### [APP-05] #25 — Thiết kế Bộ Slide Thuyết trình, Kịch bản Live Demo & Q&A Bảo vệ Đồ án

**Issue gốc:** [#25](https://github.com/datphan1504/Project-DL/issues/25)  
**Phụ trách:** Member 5 — Provenance, Demo & Docs  
**Ưu tiên gốc:** —  
**Phụ thuộc đề xuất:** #21–24

**Mục tiêu:** Chuẩn bị bảo vệ đồ án với demo có phương án dự phòng.

**Công việc triển khai**

- [ ] Thiết kế slide theo câu hỏi nghiên cứu, phương pháp, kết quả, hạn chế.
- [ ] viết kịch bản live demo.
- [ ] chuẩn bị câu hỏi về leakage, HSAS@97, ensemble, calibration, Grad-CAM và provenance.
- [ ] phân vai và diễn tập.
- [ ] tạo phương án offline.

**Đầu ra:** Slide, demo script, Q&A và checklist bảo vệ.

**Tiêu chí nghiệm thu**

- [ ] Mọi số liệu khớp báo cáo.
- [ ] demo chạy thử.
- [ ] có phương án khi mạng/GPU lỗi.
- [ ] trả lời rõ điều đã chứng minh và chưa chứng minh.

---

**Quality gate Milestone 4:** Bản frozen có checksum; bộ đọc mù, demo, báo cáo và slide sẵn sàng; không đánh đồng demo với xác thực lâm sàng.

## 5. Handoff và thứ tự thực thi đề xuất

| Bên giao | Bên nhận | Artifact bàn giao |
|---|---|---|
| Member 1 | Member 2, 3, 4 | Manifest, splits, data API, transform config, audit |
| Member 2 | Member 3, 4 | CLI, model registry, baseline checkpoints và predictions |
| Member 3 | Member 4, 5 | OOF, ensemble config, checkpoint, threshold, kết quả nghiên cứu |
| Member 4 | Member 3, 5 | Audit, calibration, Grad-CAM, tests và giới hạn |
| Member 5 | Cả nhóm | Frozen manifest, demo, Model Card, báo cáo, slide |

**Luồng ưu tiên:** #1 → #2 → #3; song song #9, #6, #7. Sau đó #4, #8, #5, #10, #11 → #12 → #13 → #14. Audit #16–18 có thể bắt đầu sớm và cập nhật sau ensemble; #19 → #20. Notebook #15 phát triển song song và hoàn thiện khi artifacts có đủ. #22 chuẩn bị protocol sớm, đóng gói sau #21.
#14 và #17 cần phối hợp để khóa calibration/threshold trước đánh giá cuối. #21 là điểm phát hành artifacts cuối, không phải cơ hội để chọn lại mô hình từ test.

## 6. Hợp đồng artifacts đề xuất

```text
configs/                  # YAML theo từng thí nghiệm
src/                      # Data, models, train, evaluate, metrics, audit, XAI
tests/                    # Unit tests và fixtures
notebooks/                # Smoke / full / reproduce
artifacts/                # Manifest, splits, checkpoints, OOF, metrics
reports/                  # Audit, figures, Model Card, báo cáo
app/                      # Web demo
```

Cấu trúc trên là gợi ý, không phải cây thư mục repository đã kiểm chứng. Mỗi run nên lưu run ID, commit, config đã resolve, seed, phiên bản môi trường, split ID, model ID, checkpoint, predictions và metric. Artifacts lớn hoặc dữ liệu nhạy cảm cần lưu ngoài Git theo chính sách nhóm.

## 7. Checklist hoàn thành dự án

- [ ] Đủ 25 issue được review theo tiêu chí nghiệm thu.
- [ ] Protocol B không rò rỉ group; test độc lập.
- [ ] HSAS@97, aggregation, threshold và quy tắc model selection được đặc tả.
- [ ] Có kết quả baseline, 5-fold OOF, ablation, ensemble và kiểm định.
- [ ] Có audit shortcut, calibration, probing và Grad-CAM.
- [ ] Notebook và CI chạy được theo hướng dẫn.
- [ ] Frozen release có SHA-256 và báo cáo khớp số liệu.
- [ ] Web demo, bộ đọc mù, Model Card và slide hoàn chỉnh.

## 8. Nguồn và điểm cần chốt

Nguồn: danh sách GitHub Issues trong `Markdown đã dán (1).md`, liên kết từng issue ở trên. Nguồn chỉ chứa tiêu đề, nhãn và milestone, không chứa toàn bộ nội dung mô tả issue. Các chi tiết chưa được xác nhận gồm dataset cụ thể, số lớp, công thức HSAS@97, tỷ lệ split, kiến trúc CV bổ sung, hyperparameters, fusion, ngưỡng, phương pháp thống kê, tài nguyên và yêu cầu phê duyệt clinical review. Nhóm cần chốt các thông số này trong issue tương ứng trước khi thực nghiệm.
