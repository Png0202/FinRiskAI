## Tương thích và trạng thái cài đặt

- Tài liệu CPython 3.13 nêu hỗ trợ Windows 8.1 trở lên. Windows 10 x64 của máy đáp ứng mốc này. Python 3.13.17 là bản có bộ cài x64 chính thức mới nhất được xác định. Python 3.13.18 có bản vá mới hơn và chỉ phát hành mã nguồn. [Tài liệu CPython](https://docs.python.org/3.13/using/windows.html) · [Python 3.13.17](https://www.python.org/downloads/release/python-31317/) · [Python 3.13.18](https://www.python.org/downloads/release/python-31318/)
- Môi trường `.venv-train` dùng Python 3.12 x64 trên Windows 10 build 19045. PyTorch CPU 2.14.1 gặp lỗi nạp `c10.dll` (`WinError 1114`). Bản CPU 2.8.0 nạp và tính tensor được trên máy này, nên được ghim trong `requirements-training.txt`. [Kho wheel PyTorch CPU](https://download.pytorch.org/whl/cpu/torch/)
- Tải Python và Git Portable từ hai liên kết chính thức đều trả về `curl: (7)` với `Bad access` khi kết nối cổng 443. Phiên chưa nhận được bộ cài hoặc thực thi công cụ. Đây là lỗi ở bước tải. [Python x64](https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe) · [Git Portable x64](https://github.com/git-for-windows/git/releases/download/v2.56.1.windows.2/PortableGit-2.56.1.2-64-bit.7z.exe)

## Phát triển cục bộ và huấn luyện trên cloud

Dùng `.venv` cho dashboard và `.venv-train` cho huấn luyện. Lưu dữ liệu cục bộ trong `data/` và kết quả trong `artifacts/`. Dùng CPU và dữ liệu mẫu để phát triển pipeline, kiểm thử và chạy demo. Khi triển khai huấn luyện trên cloud, dùng môi trường và phụ thuộc theo nền tảng đó, giữ chung mã nguồn và cấu hình thí nghiệm. Hướng dẫn cài phụ thuộc tối thiểu và chạy LSTM nằm trong [README](README.md#huấn-luyện-lstm).

Sau khi có Python 3.13 x64 và Git Portable, chạy bằng PowerShell từ thư mục dự án. Thay đường dẫn Python bằng đường dẫn thực tế nếu khác.

```powershell
& .\.tools\python\python.exe -m venv .venv-train
& .\.venv-train\Scripts\python.exe -m pip --isolated install --no-cache-dir --only-binary=:all: -r requirements.txt
& .\.venv-train\Scripts\python.exe scripts/check_environment.py
& .\.tools\git\cmd\git.exe init -b main
& .\.tools\git\cmd\git.exe status --short
```

Script kiểm tra phiên bản Python và Git, `pip check`, import các thư viện, CUDA, phép tính Tensor, forward và backward. `requirements.txt` hiện là danh sách cài đặt ban đầu. Khóa phiên bản các gói còn lại và phụ thuộc bắc cầu từ môi trường đã kiểm thử để tái lập đúng kết quả.
