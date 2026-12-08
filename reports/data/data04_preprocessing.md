# DATA-04 · Trọng số lớp và biến thể tiền xử lý

## Phân bố lớp trong train của Protocol B

Với mỗi fold, tính trọng số lớp theo công thức `N_train / (2 × số ảnh train của lớp)`. Cross-entropy có trọng số giữ nguyên số ảnh, thứ tự lấy mẫu và tiền xử lý. Tổng trọng số của mỗi lớp trên toàn bộ tập train bằng một nửa tổng số ảnh train.

| Fold validation | NORMAL trong train | PNEUMONIA trong train | Trọng số NORMAL | Trọng số PNEUMONIA |
|---:|---:|---:|---:|---:|
| 0 | 1.092 | 3.076 | 1,908425 | 0,677503 |
| 1 | 1.078 | 3.146 | 1,959184 | 0,671329 |
| 2 | 1.073 | 3.092 | 1,940820 | 0,673512 |
| 3 | 1.071 | 3.119 | 1,956116 | 0,671690 |
| 4 | 1.082 | 3.099 | 1,932070 | 0,674572 |

## Kiểm tra trước và sau tiền xử lý

So sánh 32 ảnh đầu tiên của validation fold 0 với baseline trên cùng ID và nhãn. Tất cả preset giữ kích thước tensor `[32, 3, 224, 224]` và cho cùng kết quả khi đọc lại batch. Không đọc ảnh test trong lần kiểm tra này.

| Preset | Số ảnh có tensor thay đổi | Sai khác tuyệt đối trung bình trên tensor đã normalize |
|---|---:|---:|
| Weighted cross-entropy | 0/32 | 0,000000 |
| JPEG quality 85 | 32/32 | 0,002531 |
| Giới hạn cạnh dài 128 px | 32/32 | 0,047850 |

Các số trên mô tả tác động lên đầu vào. Hiệu quả phân loại và mức độ giảm tín hiệu phụ từ JPEG cần được đo trong thực nghiệm đối chứng. Re-encode với quality cố định áp dụng cùng một bộ mã hóa mới cho mọi ảnh, nhưng các dấu vết từ lần nén ban đầu có thể còn trong pixel.

## Kiểm tra độ phân giải và tỷ lệ khung

```bash
python -m scripts.resolution_pilot --root-dir ../chest_xray --per-class 32
python -m scripts.aspect_matched_eval
```

Pilot lấy 32 ảnh development mỗi lớp với seed 42. Khi giới hạn cạnh dài 128 px và đưa về đầu vào letterbox 224 px, sai khác pixel grayscale trung bình trên thang 0–1 là **0,009709** cho NORMAL và **0,006218** cho PNEUMONIA.

Script ghép tỷ lệ khung tìm được **798 cặp** từ **3.669 nhóm development**. ROC-AUC của riêng log tỷ lệ khung giảm từ **0,8815 xuống 0,5654** sau ghép. Đây là số đo đặc trưng hình học trên dữ liệu development. Để đánh giá điểm mô hình trên cùng phép ghép, dùng `--predictions` với CSV chứa `group_id,p_pneumonia`; lần chạy trên dùng metadata kích thước ảnh.

[Cấu hình thực nghiệm](../../configs/data/) · [Hướng dẫn tích hợp](../../docs/data_pipeline.md#trọng-số-lớp-jpeg-và-độ-phân-giải)
