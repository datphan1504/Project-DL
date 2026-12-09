## Phân công

- **Phụ trách:** Thành viên 2 (Core Architecture, CLI Baseline & CI/Testing Infrastructure)
- **Giai đoạn:** Milestone 1
- **Phụ thuộc:** Không có

## Mô tả công việc

Chuẩn hóa môi trường phát triển cho cả nhóm trên Windows/Linux: viết script cài đặt tự động `.venv`, ghim phiên bản thư viện trong `requirements.txt`, cấu hình thống nhất bộ công cụ định dạng & kiểm tra mã nguồn (`black`, `isort`, `flake8`, `pytest`) và thiết lập GitHub Actions CI tự động chạy trên mọi push/PR.

## File / Module liên quan

- `setup.ps1`, `requirements.txt`, `requirements-notebook.txt`
- `pyproject.toml`, `.flake8`, `pytest.ini`, `.gitignore`
- `.github/workflows/ci.yml`

## Acceptance Criteria

- [ ] Chạy `powershell -ExecutionPolicy Bypass -File setup.ps1` tự động khởi tạo `.venv/` và cài đặt hoàn chỉnh dependencies.
- [ ] `.gitignore` chặn triệt để việc commit nhầm dữ liệu ảnh (`data/raw/`, `data/processed/`), trọng số (`models/*.pth`), khóa giải mù và môi trường ảo (`.venv/`).
- [ ] Cấu hình `pyproject.toml`, `.flake8`, `pytest.ini` không xung đột nhau (line-length 88 chuẩn `black`).
- [ ] Workflow `.github/workflows/ci.yml` tự động kiểm tra formatting, linting và chạy toàn bộ `pytest tests/` trên GitHub Actions.

---

### Quy chuẩn Kỹ thuật & Pull Request

- Nhánh gợi ý: `chore/core-04-ci-and-code-quality`
- Tuân thủ chuẩn code PEP 8, Google-style docstring và đầy đủ type hints cho các hàm public.
- Trước khi mở Pull Request, chạy kiểm tra đầy đủ:
  ```bash
  black src/ tests/
  isort src/ tests/
  flake8 src/ tests/
  pytest tests/
  ```
