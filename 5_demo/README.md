# Demo CV Parser

Demo chạy tại localhost, xử lý CV PDF bằng mô hình và adapter LoRA FP16 trên GPU của máy. Hai lựa chọn mô hình dùng cùng pipeline. Mỗi lượt nạp tối đa một mô hình lên GPU và xử lý một CV.

## Chạy bản đã cài

Tại thư mục gốc dự án, chạy trong PowerShell:

```powershell
.\5_demo\start.ps1
```

Mở [http://127.0.0.1:8765](http://127.0.0.1:8765). Tải lên PDF tối đa 12 MB, từ 1 đến 3 trang. Chọn mô hình, bấm **Trích xuất**, rồi xem hoặc tải JSON. Lần đầu của mỗi mô hình bao gồm thời gian nạp trọng số. Dùng `Ctrl+C` trong cửa sổ PowerShell để dừng.

| CV mẫu | ID tập validation | Bố cục |
| --- | --- | --- |
| [01-classic.pdf](samples/01-classic.pdf) | r00201 | Cổ điển |
| [02-sidebar.pdf](samples/02-sidebar.pdf) | r00045 | Cột bên |
| [03-two-column.pdf](samples/03-two-column.pdf) | r00076 | Hai cột |

Ba tệp được dựng từ CV tổng hợp của Resume Parsing Vision. Bạn có thể chọn các tệp này từ thư mục `samples` khi tải PDF lên. [Đối chiếu ID và SHA-256](samples/manifest.json) · [Nguồn dữ liệu](https://huggingface.co/datasets/sukhrobnurali/resume-parsing-vision)

## Cài trên máy khác

Cần Python 3.11, Node.js 24 có npm và GPU NVIDIA với trình điều khiển hỗ trợ PyTorch CUDA 12.8. Bản này đã chạy trên RTX 4070 SUPER 12 GB. Adapter đã lưu nằm trong `2_data_result/checkpoints`. Trọng số nền cần khoảng 4,6 GB dung lượng đĩa và có thể lấy lại từ đúng phiên bản bằng script dưới đây.

Chạy các lệnh từ thư mục gốc:

```powershell
py -3.11 -m venv .\5_demo\.venv
$python = '.\5_demo\.venv\Scripts\python.exe'
& $python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r .\5_demo\requirements.txt
& $python .\5_demo\download_models.py
Push-Location .\5_demo\frontend
npm ci
npm run build
Pop-Location
.\5_demo\start.ps1
```

`download_models.py --model paddle` hoặc `--model glm` tải riêng một mô hình. `start.ps1 -Python <đường-dẫn-python.exe> -Port 8766` dùng môi trường Python hoặc cổng khác. Nếu thay cổng, mở địa chỉ do máy chủ in ra.

## Mã và cách đối chiếu

- [Giao diện](frontend/src/App.tsx) dùng React, Vite và shadcn preset `b27GcrRo` (Rhea, Neutral, Inter, Lucide), nền thành phần Radix. [shadcn CLI](https://ui.shadcn.com/docs/cli)
- [API](server.py) nhận PDF, kết xuất 150 DPI, nhận dạng chữ theo vùng bằng backbone FP16, sinh JSON bằng LoRA rồi hợp nhất ứng viên theo bằng chứng OCR. JSON trả về giữ 11 trường của bộ chấm.
- Chạy `python .\1_code\cv_parser\evaluate_saved.py` để tính lại điểm trên 75 dự đoán test đã lưu. Gemini là đối chứng trong báo cáo. Demo gồm hai mô hình cục bộ và không yêu cầu API key.
