# CV Parser tiếng Anh · IT4772

Trích xuất 11 trường từ CV PDF tiếng Anh. Demo chạy pipeline LoRA FP16 của PaddleOCR-VL 1.5 hoặc GLM-OCR trên GPU cục bộ.

| Thư mục | Nội dung |
| --- | --- |
| [1_code](1_code/cv_parser/) | Mã xử lý tài liệu, huấn luyện, chấm và tái lập điểm từ dự đoán đã lưu |
| [2_data_result](2_data_result/) | Adapter FP16, dữ liệu theo split, log huấn luyện, dự đoán trên 75 CV và cấu hình benchmark |
| [3_report](3_report/) | Báo cáo 15 trang và mã nguồn LaTeX có bìa đã điền |
| [4_slide](4_slide/) | Slide HUST 14 trang, có PowerPoint chỉnh sửa được và PDF |
| [5_demo](5_demo/) | Demo shadcn, API Python, hướng dẫn chạy và ba CV PDF mẫu |

## Chạy demo

Sau khi cài môi trường và tải trọng số nền, mở PowerShell tại thư mục dự án và chạy `.\5_demo\start.ps1`. Mở [http://127.0.0.1:8765](http://127.0.0.1:8765), tải PDF từ máy, chọn mô hình rồi bấm **Trích xuất**. Bạn có thể xem từng trường, chuyển sang tab JSON và tải kết quả. [Hướng dẫn cài đặt](5_demo/README.md#cài-trên-máy-khác)

## Kết quả trong báo cáo

| Hệ thống | Micro-F1 | JSON đúng lược đồ |
| --- | ---: | ---: |
| PaddleOCR-VL 1.5 · pipeline FP16 | 93,80% | 75/75 |
| GLM-OCR · pipeline FP16 | 93,67% | 75/75 |
| Gemini 3.5 Flash-Lite · API đối chứng | 99,79% | 75/75 |

Hai mô hình cục bộ được huấn luyện 1 epoch trên 850 CV và chấm trên cùng 75 CV test. Kết quả trên PDF tải lên được sinh khi bấm **Trích xuất**. [Bảng điểm tái lập](2_data_result/results/benchmark/metrics_fp16.json)

## Nguồn dữ liệu và mô hình

PDF kiểm thử và PDF mẫu được dựng lại từ CV tổng hợp của **sukhrobnurali**, revision `3c254be39d45f69c6e20bfb325b4e6ccb3b5e393`. Nhãn trong dự án được ánh xạ từ 23 trường gốc về 11 trường. PDF mẫu lấy từ tập validation. [Resume Parsing Vision](https://huggingface.co/datasets/sukhrobnurali/resume-parsing-vision) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Mô hình đi kèm dữ liệu](https://huggingface.co/sukhrobnurali/qwen3vl-resume-parser)

Adapter của bài được huấn luyện trên hai mô hình nền công bố. Script cài đặt tải đúng revision của từng mô hình. [PaddleOCR-VL 1.5 · Apache-2.0](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.5) · [GLM-OCR · MIT](https://huggingface.co/zai-org/GLM-OCR)
