"""Download the backbone revisions used for the FP16 demo."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
BACKBONES = ROOT / "2_data_result" / "checkpoints" / "backbones"
MODELS = {
    "paddle": ("PaddlePaddle/PaddleOCR-VL-1.5", "c58f4eb0888f3eef2be7a5e9b093476b27f4af51", "paddle-ocr"),
    "glm": ("zai-org/GLM-OCR", "2e85a62840ccac27daa451df36c736c4636b8628", "glm-ocr"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    model = parser.parse_args().model
    for kind in MODELS if model == "all" else (model,):
        repo, revision, directory = MODELS[kind]
        snapshot_download(
            repo, revision=revision, local_dir=BACKBONES / directory,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.model"],
        )


if __name__ == "__main__":
    main()
