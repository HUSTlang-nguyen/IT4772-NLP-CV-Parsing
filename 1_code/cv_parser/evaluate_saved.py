"""Recompute the benchmark from the submitted predictions and labels."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, RESULTS, read_json, read_jsonl
from score_benchmark import compare, evaluate


def main():
    manifest = read_json(DATA / "test_manifest.json")
    labels = {row["id"]: row["gold"] for row in manifest}
    if len(labels) != len(manifest) or len(labels) != 75:
        raise SystemExit("Expected 75 distinct CVs.")
    folder = RESULTS / "benchmark"
    sources = [
        ("paddle", "paddle_fp16_adapter_fp16_base_pipeline_predictions.jsonl"),
        ("glm", "glm_fp16_adapter_fp16_base_pipeline_predictions.jsonl"),
        ("gemini", "gemini.jsonl"),
    ]
    metrics = {name: evaluate(read_jsonl(folder / file), labels) for name, file in sources}
    for name, result in metrics.items():
        if not result["complete"]:
            raise SystemExit(f"Incomplete predictions for {name}.")
    summary_keys = ("n", "valid_schema", "exact", "tp", "fp", "fn", "precision", "recall", "f1")
    result = {
        "models": {name: {key: model[key] for key in summary_keys} for name, model in metrics.items()},
        "paddle_minus_glm": compare(metrics["paddle"], metrics["glm"]),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
