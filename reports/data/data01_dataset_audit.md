# DATA-01 · Kiểm toán bộ ảnh X-quang ngực

Audit ban đầu chạy ngày **08/12/2026** trên bản **Chest X-Ray Images (Pneumonia) v2** của Paul Mooney trên Kaggle. Ngày **09/12/2026**, nhóm chạy lại bằng CLI của Project-DL và xác nhận manifest tạo lại giống từng byte với [bản đang dùng](../../artifacts/data/manifest.csv). [Nguồn tải Kaggle](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

Nguồn dữ liệu gốc do Daniel Kermany, Kang Zhang và Michael Goldbaum công bố trên Mendeley Data, DOI `10.17632/rscbjbr9sj.2`. Bản gốc được công bố theo **CC BY 4.0**. Nhóm giữ dẫn nguồn, liên kết giấy phép và ghi rõ khi biến đổi dữ liệu. [Bộ dữ liệu gốc và giấy phép](https://data.mendeley.com/datasets/rscbjbr9sj/2) · [Điều khoản CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Số lượng ảnh được xác minh

| Split gốc | NORMAL (0) | PNEUMONIA (1) | Tổng |
|---|---:|---:|---:|
| Train | 1.341 | 3.875 | 5.216 |
| Validation | 8 | 8 | 16 |
| Test | 234 | 390 | 624 |
| **Tổng** | **1.583** | **4.273** | **5.856** |

Mỗi ảnh có một dòng manifest với ID, đường dẫn tương đối, nhãn, nhóm suy theo tên tệp, split gốc, SHA-256 và kích thước. Số ảnh đã giải mã và đối chiếu thành công là **5.856/5.856**. Có **0 ảnh lỗi giải mã**, **0 ảnh thiếu nhãn theo cấu trúc thư mục** và **0 đường dẫn chênh lệch giữa manifest và bộ ảnh đã giải nén**. SHA-256 và kích thước thực tế khớp với manifest ở toàn bộ các dòng.

Trong bản đã tải, **5.573** ảnh ở chế độ grayscale (`L`) và **283** ảnh ở chế độ `RGB`. Chiều rộng từ **384 đến 2.916 px**, chiều cao từ **127 đến 2.713 px**.

## Trùng ảnh và nhóm

- Có **5.824 SHA-256 duy nhất**. Trong đó **30 mã** xuất hiện nhiều lần, liên quan đến **62 tệp ảnh**. Có **32 bản sao vượt số nội dung duy nhất**. Các ảnh trùng nội dung đều nằm cùng split gốc và cùng nhãn.
- Có **4.097 nhóm suy ra từ tên tệp**, với **0 nhóm giao nhau** giữa các split gốc. Tên ảnh viêm phổi dùng cặp loại `bacteria`/`virus` và số `person`. Tên ảnh bình thường dùng tiền tố `IM` hoặc `NORMAL<n>-IM` và số sau `IM`.
- `group_id` là khóa kỹ thuật phục vụ chia tập. Bộ dữ liệu nhóm đang dùng thiếu ID bệnh nhân đã được xác minh, nên kết luận về rò rỉ giới hạn ở khóa nhóm và ảnh trùng byte. [Kiểm tra Protocol A/B](data02_split_audit.md)

### Kiểm chứng 170 số `person<N>` trùng giữa train và test

| Khóa so sánh | Phạm vi | Số giá trị giao nhau |
|---|---|---:|
| Chỉ số `person<N>` | Viêm phổi, train và test gốc | 170 |
| Cặp `(subtype, person<N>)` và khóa riêng của NORMAL | Train và test gốc | 0 |
| Khóa nhóm đã hiệu chỉnh | Cả ba split gốc | 0 |

Bộ ảnh có **1.437 số** riêng trong dãy bacteria và **1.216 số** riêng trong dãy virus. Có **979 số** xuất hiện ở cả hai dãy. Sau khi thêm subtype, cả 170 trường hợp giao nhau theo số đều biến mất. Kết quả này phù hợp với cách đánh số riêng theo subtype.

```bash
python -m scripts.audit_dataset --root-dir ../chest_xray
```

Lệnh đã parse **5.856/5.856** tên ảnh, với **0 lỗi parse**. [Hướng dẫn chạy lại](../../docs/README.md)

## Quy tắc đưa ảnh vào dữ liệu dự án

Gói tải chứa hai cây ảnh có cùng danh sách tệp và thông tin CRC/kích thước. Khi giải nén, nhóm giữ một cây `chest_xray/` có ba thư mục `train/`, `val/`, `test/` và bỏ qua bản sao lồng cùng các tệp phụ của macOS. Manifest lấy ảnh JPEG trong hai thư mục lớp theo từng split. Nếu gặp tệp lỗi, thiếu nhãn hoặc tên tệp không khớp quy tắc nhóm ở lần nhập sau, cần ghi rõ tệp và lý do trước khi loại.

Các bản trùng nội dung trong cùng cây được giữ lại để bảo toàn danh sách mẫu của bộ dữ liệu. Khi chia Protocol B, script giữ các mẫu trùng SHA-256 trong cùng fold. Thư mục ảnh gốc, môi trường Python và thông tin đăng nhập được lưu ngoài Git. [Hướng dẫn đặt và mount dữ liệu](../../docs/data_pipeline.md#mount-dữ-liệu-trên-google-colab)

SHA-256 của [manifest đã audit](../../artifacts/data/manifest.csv) là `3496eb50a47e9a500796fa98133dec1c3936bd2f9c40baf42838eb101d4e3c80`.
