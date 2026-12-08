# DataLoader ảnh X-quang

Chạy các lệnh dưới đây từ thư mục `DL2026.1`. Smoke test trên Mac sử dụng Python 3.12, PyTorch 2.6.0 và torchvision 0.21.0.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 torchvision==0.21.0
.venv/bin/python -m src.data --fold 0 --batch-size 32 --num-workers 0 --seed 42
```

CLI mặc định đọc `artifacts/data/splits_protocol_b.csv` và dữ liệu từ `../chest_xray`. Để chạy Protocol A hoặc dùng đường dẫn dữ liệu khác, truyền `--split-csv artifacts/data/splits_protocol_a.csv` hoặc `--data-root <thư-mục-ảnh>`. Cột `fold` trong CSV là fold validation của ảnh. Các ảnh development ở fold khác dùng để train. Tập test có loader riêng cho đánh giá cuối.

Để kiểm tra đường dẫn train/validation và thử một cấu hình tiền xử lý cụ thể, dùng CLI sau:

```bash
.venv/bin/python -m src.data.build_loaders --verify-paths \
  --csv artifacts/data/holdout_protocol_b.csv --root-dir ../chest_xray \
  --resize letterbox --augmentation advanced --batch-size 8
```

Resize `stretch` đưa ảnh thẳng về hình vuông. `letterbox` giữ tỷ lệ khung rồi thêm viền đen. Các policy train gồm `none` (cố định), `paper` (lật ngang, zoom nhẹ ra ngoài và đổi sáng) và `advanced` (thêm xoay nhẹ, tương phản và làm mờ xác suất thấp). Mặc định `legacy` giữ cấu hình lật ngang và xoay nhẹ đã dùng trước đây. Validation, test và inference luôn dùng transform cố định.

## Mount dữ liệu trên Google Colab

1. Đưa thư mục ảnh đã giải nén lên Drive, ví dụ `My Drive/Project-DL-data/chest_xray`. Kiểm tra rằng `train/`, `val/` và `test/` là ba thư mục con trực tiếp.
2. Clone hoặc tải mã nguồn của nhóm vào runtime Colab, ví dụ `/content/Project-DL`. Chọn đúng thư mục chứa `src/data/` và `artifacts/data/splits_protocol_b.csv`.
3. Chạy cell sau. Chỉnh `project_dir` và `data_root` theo nơi bạn lưu mã nguồn và ảnh. Khi Colab yêu cầu, cấp quyền mount Drive từ tài khoản có dữ liệu. [Hướng dẫn Google Colab](https://research.google.com/colaboratory/faq.html)

```python
from pathlib import Path
import subprocess
import sys

from google.colab import drive

drive.mount("/content/drive")
project_dir = Path("/content/Project-DL")
data_root = Path("/content/drive/MyDrive/Project-DL-data/chest_xray")
assert (project_dir / "src/data/__init__.py").is_file(), project_dir
assert (project_dir / "artifacts/data/splits_protocol_b.csv").is_file(), project_dir
assert all((data_root / split).is_dir() for split in ("train", "val", "test")), data_root

subprocess.run(
    [sys.executable, "-m", "src.data", "--data-root", str(data_root),
     "--fold", "0", "--batch-size", "8", "--num-workers", "0"],
    cwd=project_dir,
    check=True,
)
```

Cell dùng PyTorch và torchvision của runtime. Nếu bước import lỗi, cài cặp thư viện tương thích với phiên bản Python của runtime. Nếu Drive đọc chậm, có thể giải nén một bản dữ liệu vào máy ảo Colab rồi đổi `data_root` sang thư mục đó. Các tệp trong runtime có thể mất khi phiên Colab kết thúc. [Lưu trữ và I/O trên Google Colab](https://research.google.com/colaboratory/faq.html)

## Tạo lại tệp chia dữ liệu

**Chia một lượt train/validation cho baseline.** Hai tệp `artifacts/data/holdout_protocol_a.csv` và `holdout_protocol_b.csv` có cột `split` ghi sẵn `train`, `val` hoặc `test`. Chọn tệp bằng `--split-csv` và dùng `fold=0`.

```bash
.venv/bin/python -m src.data --split-csv artifacts/data/holdout_protocol_b.csv --batch-size 8
```

API `src.splits` dùng pandas và scikit-learn. Module ưu tiên Protocol B, seed 42 và tỷ lệ validation mục tiêu 15%. Ví dụ tạo hai bản trong thư mục tạm:

```bash
split_check_dir="$(mktemp -d)"
python3 -m src.splits --output "$split_check_dir/holdout_protocol_b.csv"
python3 -m src.splits --protocol a_paper_compatible --output "$split_check_dir/holdout_protocol_a.csv"
```

Trong notebook, đọc `artifacts/data/manifest.csv` bằng `pandas.read_csv` rồi gọi `make_splits(manifest)`. Nếu cần lập manifest từ thư mục ảnh, dùng `build_manifest(data_root)`. `save_manifest(result, path)` xuất CSV với cột `path`, `label`, `group_id` và `split`. Đường dẫn ảnh trong các CSV của nhóm tương đối với thư mục ảnh gốc.

**Chia 5-fold cho cross-validation.** [Script tạo 5-fold](../scripts/data/build_splits.py) đọc manifest và ghi hai CSV `splits_protocol_*.csv` vào `artifacts/data/` theo mặc định. Để thử tạo lại trong thư mục riêng, chạy lệnh dưới với Python đã cài scikit-learn. Bốn CSV chia tập đang lưu được tạo bằng scikit-learn 1.1.3.

```bash
python3 scripts/data/build_splits.py --output-dir /tmp/project-dl-splits
```

## Dùng trong notebook hoặc lệnh huấn luyện

Mở notebook với thư mục làm việc là `DL2026.1` rồi dùng cùng API với CLI.

```python
from pathlib import Path

import torch

from src.data import DataConfig, build_dataloaders, build_transform

config = DataConfig(fold=0, batch_size=32, num_workers=0, seed=42)
torch.manual_seed(config.seed)
train, validation = build_dataloaders(
    Path("artifacts/data/splits_protocol_b.csv"), Path("../chest_xray"), config
)
images, labels, metadata = next(iter(train))

preprocess_for_inference = build_transform(config)
```

- `images` có shape `[B, 3, H, W]` và dtype `torch.float32`. Mặc định `H = W = 224`. Pipeline chuyển ảnh sang grayscale ba kênh, resize hình vuông rồi normalize theo ImageNet.
- `labels` có shape `[B]` và dtype `torch.int64`, với `NORMAL = 0` và `PNEUMONIA = 1`. `metadata` chứa `image_id`, `group_id` và `relative_path`.
- Train xáo trộn ảnh và dùng lật ngang với xác suất 0,5, xoay ngẫu nhiên tối đa 10°. Validation, test và inference dùng cùng transform cố định. Lưu `DataConfig` với checkpoint để khôi phục đúng kích thước đầu vào khi inference.
- `build_test_dataloader` dùng cùng manifest và config cho đánh giá cuối. Ảnh thiếu hoặc lỗi giải mã làm loader dừng và báo ID cùng đường dẫn ảnh để sửa dữ liệu tại nguồn.

## Trọng số lớp, JPEG và độ phân giải

| Preset | Thiết lập |
|---|---|
| [baseline](../configs/data/baseline.json) | Cross-entropy thường, giữ tiền xử lý mặc định |
| [weighted_ce](../configs/data/weighted_ce.json) | Trọng số lớp tính từ train của fold được chọn |
| [jpeg_q85](../configs/data/jpeg_q85.json) | Mã hóa và giải mã lại ảnh grayscale ở JPEG quality 85 trước resize đầu vào |
| [resolution_128](../configs/data/resolution_128.json) | Giới hạn cạnh dài của ảnh gốc ở 128 px, giữ tỷ lệ khung rồi resize sang kích thước đầu vào |

```bash
.venv/bin/python -m src.data --data-config configs/data/weighted_ce.json --fold 0 --batch-size 8
```

Đổi preset trong `--data-config` để kiểm tra một biến thể khác. CLI đọc các tham số từ JSON và ưu tiên cờ truyền trực tiếp. Các phép biến đổi chạy trong bộ nhớ và giữ nguyên ảnh nguồn. Để so sánh tác động của một biến thể, dùng cùng split, seed và transform của biến thể cho toàn bộ luồng liên quan. Chọn cấu hình trên tập phát triển và khóa trước khi đánh giá test.

Tuỳ chọn `--imbalance` hoặc `--balance` chọn đúng một chiến lược:

| Strategy | Sampler train | Loss |
|---|---|---|
| `none` | Xáo trộn thường | Cross-entropy |
| `weighted_ce` | Xáo trộn thường | Cross-entropy với trọng số nghịch tần suất |
| `sampler` | WeightedRandomSampler | Cross-entropy thường |
| `focal` | Xáo trộn thường | Focal loss với trọng số nghịch tần suất |
| `effective_ce` | Xáo trộn thường | Cross-entropy với trọng số effective number |
| `effective_focal` | Xáo trộn thường | Focal loss với trọng số effective number |

Member 2 nên lấy loader và loss từ cùng một lời gọi để tránh vô tình kết hợp hai cách cân bằng.

```python
from pathlib import Path

from src.data import build_training_loaders, load_data_config

split = Path("artifacts/data/splits_protocol_b.csv")
config = load_data_config(Path("configs/data/weighted_ce.json"), fold=0)
bundle = build_training_loaders(split, Path("../chest_xray"), config)
train, val, criterion = bundle.train, bundle.val, bundle.criterion
# Khi dùng GPU, chuyển criterion sang cùng thiết bị với mô hình.
```

Thứ tự trọng số là `[NORMAL, PNEUMONIA]`. Với weighted cross-entropy ở fold 0 của Protocol B, giá trị tương ứng là `[1.908425, 0.677503]`. Các trọng số, focal alpha và sampler đều được tính từ nhãn train của split đang chạy. [Số liệu cả 5 fold và kiểm tra biến thể](../reports/data/data04_preprocessing.md)

## Unit test tầng dữ liệu

Từ thư mục `DL2026.1`, chạy lệnh sau với môi trường đã có PyTorch và torchvision. Các test split cần thêm pandas và scikit-learn. Bộ test dùng ảnh và manifest tổng hợp, chạy trên CPU.

```bash
.venv/bin/python -m pip install pandas scikit-learn pytest black isort flake8
.venv/bin/python -m black --check src/ tests/
.venv/bin/python -m isort --check-only src/ tests/
.venv/bin/python -m flake8 src/ tests/
.venv/bin/python -m pytest tests/
```

Nếu môi trường nằm ở thư mục cha, thay `.venv/bin/python` bằng `../.venv/bin/python`.
