import argparse
import gc
import json
import logging
import threading
import time
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from sys import path as module_path
from urllib.parse import parse_qs, urlsplit

import pymupdf
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
CHECKPOINTS = PROJECT / "2_data_result" / "checkpoints"
DIST = HERE / "frontend" / "dist"
MODELS = {
    "paddle": ("PaddleOCR-VL 1.5", "paddle-ocr", 9),
    "glm": ("GLM-OCR", "glm-ocr", 5),
}
MAX_BYTES = 12 * 1024 * 1024
MAX_PAGES = 3
MAX_RENDER_PIXELS = 8_000_000
LOG = logging.getLogger("cv-demo")
module_path.insert(0, str(PROJECT / "1_code" / "cv_parser"))

from common import pdf_images, valid_prediction


class DemoError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def adapter_path(kind):
    return CHECKPOINTS / f"{kind}_fp16_adapter"


def has_weights(kind):
    _, directory, _ = MODELS[kind]
    backbone = CHECKPOINTS / "backbones" / directory
    adapter = adapter_path(kind)
    return all(path.is_file() for path in (
        backbone / "model.safetensors", backbone / "config.json",
        adapter / "adapter_model.safetensors", adapter / "adapter_config.json",
    ))


def check_pdf(payload):
    try:
        with pymupdf.open(stream=payload, filetype="pdf") as document:
            if not document.is_pdf or document.needs_pass:
                raise DemoError(HTTPStatus.UNPROCESSABLE_ENTITY, "Hãy chọn PDF mở được và không có mật khẩu.")
            if not 1 <= len(document) <= MAX_PAGES:
                raise DemoError(HTTPStatus.UNPROCESSABLE_ENTITY, "Demo nhận CV từ 1 đến 3 trang.")
            if any(page.rect.get_area() * (150 / 72) ** 2 > MAX_RENDER_PIXELS for page in document):
                raise DemoError(HTTPStatus.UNPROCESSABLE_ENTITY, "Kích thước trang PDF quá lớn.")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError, ValueError) as error:
        raise DemoError(HTTPStatus.UNPROCESSABLE_ENTITY, "Không đọc được PDF. Hãy kiểm tra lại tệp.") from error


class Inference:
    def __init__(self):
        self.lock = threading.Lock()
        self.cuda_available = torch.cuda.is_available()
        self.active_model = None
        self.runner = None

    def get_runner(self, kind):
        from improved_run import Runner

        if self.active_model != kind:
            self.active_model = None
            self.runner = None
            gc.collect()
            torch.cuda.empty_cache()
            runner_kind = "paddle_matched" if kind == "paddle" else "glm"
            self.runner = Runner(runner_kind, adapter=adapter_path(kind), precision="fp16")
            self.active_model = kind
        return self.runner

    def parse(self, kind, payload):
        if not self.cuda_available:
            raise DemoError(HTTPStatus.SERVICE_UNAVAILABLE, "Chưa tìm thấy GPU NVIDIA khả dụng cho suy luận FP16.")
        if not has_weights(kind):
            raise DemoError(HTTPStatus.SERVICE_UNAVAILABLE, "Thiếu trọng số nền hoặc adapter của mô hình đã chọn.")
        check_pdf(payload)
        if not self.lock.acquire(blocking=False):
            raise DemoError(HTTPStatus.CONFLICT, "GPU đang xử lý một CV. Hãy thử lại khi lượt đó hoàn tất.")
        started = time.perf_counter()
        try:
            from glm_run import predict
            from improvement_score import extract

            runner = self.get_runner(kind)
            pages = pdf_images(payload)
            direct = predict(runner.model, runner.processor, pages, kind=kind)
            regions = runner.regions([pages], MODELS[kind][2])[0]
            result = extract({"id": "upload", "raw_text": direct["raw_text"], "regions": regions}, "ocr_adapter")
            if not result["valid_schema"] or not valid_prediction(result["prediction"]):
                raise DemoError(HTTPStatus.UNPROCESSABLE_ENTITY, "Pipeline chưa tạo được JSON đúng lược đồ cho CV này.")
            return {
                "model": kind,
                "precision": "FP16",
                "pages": len(pages),
                "seconds": round(time.perf_counter() - started, 2),
                "schema_valid": True,
                "route": result["route"],
                "prediction": result["prediction"],
            }
        except torch.cuda.OutOfMemoryError as error:
            raise DemoError(HTTPStatus.SERVICE_UNAVAILABLE, "GPU thiếu bộ nhớ khả dụng để xử lý CV này.") from error
        finally:
            torch.cuda.empty_cache()
            self.lock.release()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, inference, **kwargs):
        self.inference = inference
        super().__init__(*args, directory=DIST, **kwargs)

    def send_json(self, body, status=HTTPStatus.OK):
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/api/status":
            self.send_json({
                "cuda": self.inference.cuda_available,
                "models": [{"id": kind, "label": value[0], "ready": has_weights(kind)}
                           for kind, value in MODELS.items()],
                "max_bytes": MAX_BYTES,
                "max_pages": MAX_PAGES,
            })
        elif route.startswith("/api/"):
            self.send_json({"error": "Đường dẫn không tồn tại."}, HTTPStatus.NOT_FOUND)
        elif not DIST.is_dir():
            self.send_json({"error": "Chưa có bản build giao diện. Hãy chạy npm run build."}, HTTPStatus.NOT_FOUND)
        else:
            super().do_GET()

    def list_directory(self, path):
        self.send_error(HTTPStatus.NOT_FOUND)
        return None

    def do_POST(self):
        request = urlsplit(self.path)
        if request.path != "/api/parse":
            self.send_json({"error": "Đường dẫn không tồn tại."}, HTTPStatus.NOT_FOUND)
            return
        try:
            kind, = parse_qs(request.query).get("model", ["paddle"])
            if kind not in MODELS:
                raise DemoError(HTTPStatus.BAD_REQUEST, "Mô hình không hợp lệ.")
            if self.headers.get_content_type() != "application/pdf":
                raise DemoError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Chỉ hỗ trợ CV dạng PDF.")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                raise DemoError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Hãy chọn tệp PDF từ 1 byte đến 12 MB.")
            payload = self.rfile.read(length)
            if not payload.startswith(b"%PDF-"):
                raise DemoError(HTTPStatus.UNPROCESSABLE_ENTITY, "Không đọc được PDF. Hãy kiểm tra lại tệp.")
            response = self.inference.parse(kind, payload)
        except DemoError as error:
            self.send_json({"error": str(error)}, error.status)
            return
        except ValueError:
            self.send_json({"error": "Yêu cầu không hợp lệ."}, HTTPStatus.BAD_REQUEST)
            return
        except Exception:
            LOG.exception("Pipeline failed")
            self.send_json({"error": "Pipeline gặp lỗi. Xem cửa sổ chạy demo để biết chi tiết."},
                           HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        try:
            self.send_json(response)
        except (BrokenPipeError, ConnectionResetError):
            LOG.info("The browser closed the request.")


def main():
    parser = argparse.ArgumentParser(description="Serve the local FP16 CV parser and its demo.")
    parser.add_argument("--port", type=int, default=8765)
    options = parser.parse_args()
    logging.basicConfig(format="%(levelname)s %(message)s", level=logging.INFO)
    handler = partial(Handler, inference=Inference())
    with ThreadingHTTPServer(("127.0.0.1", options.port), handler) as server:
        print(f"CV Parser: http://127.0.0.1:{options.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
