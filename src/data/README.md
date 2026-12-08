# Module dữ liệu

`CXRDataset` đọc các ảnh trong manifest và trả về `(images, labels, metadata)` theo batch. Notebook và CLI dùng chung transform, cách đọc holdout/5-fold và cách chọn loss. API cũ `from src.data import DataConfig, build_dataloaders` và lệnh `python -m src.data` vẫn chạy.

## Smoke test

Từ thư mục dự án, với Python đã có PyTorch, torchvision và Pillow:

```bash
python -m src.data.build_loaders --verify-paths \
  --csv artifacts/data/holdout_protocol_b.csv --root-dir ../chest_xray \
  --resize letterbox --augmentation advanced --balance sampler --batch-size 8
```

`--verify-paths` kiểm tra toàn bộ đường dẫn train và validation, sau đó CLI đọc một batch của mỗi tập. Tập test có loader riêng dùng khi đánh giá cuối.

## Điểm tích hợp

- `build_transform(config)` dùng chung cho validation, test và inference. `get_train_transforms(config)` bật augmentation khi train.
- `build_dataloaders(...)` trả về cặp train/validation để tương thích các notebook hiện có.
- `build_training_loaders(...)` trả về `train`, `val` và `criterion` tương ứng. Chọn `imbalance="sampler"` sẽ ghép weighted sampler với cross-entropy thường.
- `compression.py` và `resolution.py` cung cấp các phép biến đổi xác định để pipeline và script audit dùng chung.

[Hướng dẫn sử dụng, cấu hình và kiểm thử](../../docs/data_pipeline.md)
