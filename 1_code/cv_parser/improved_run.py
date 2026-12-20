import argparse
import gc
import json
import time
from hashlib import sha256

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from common import DATA, PROMPT, RESULTS, original_cv_to_target, pdf_images, read_json, read_jsonl, save_json, save_jsonl
from glm_run import FINAL, MAX_PIXELS, PADDLE_FINAL, encode, load_model, load_rows
import scan_renderer as renderer
from shared_ocr_rules import clean_ocr_region, page_regions

RUN = RESULTS / "improvement"
MATCHED = RESULTS / "matched"
VAL = DATA / "scan_validation"
OUTPUT_LIMIT = 2048


def build_validation():
    entries = []
    VAL.mkdir(exist_ok=True)
    layouts = ("classic", "sidebar", "two_column")
    for index, row in enumerate(load_rows("validation")):
        target = original_cv_to_target(json.loads(row["ground_truth"]))
        entry = {"id": row["sample_id"], "layout": layouts[index % len(layouts)],
                 "pages": min(len(row["images"]), 2), "gold": {"en": target}}
        try:
            rendered = renderer.as_scan(entry, renderer.geometry(entry), 0)
        except (OverflowError, ValueError):
            entry["pages"] = 2
            rendered = renderer.as_scan(entry, renderer.geometry(entry), 0)
        (VAL / f"{entry['id']}.pdf").write_bytes(rendered)
        entries.append({**entry, "gold": target, "sha256": sha256(rendered).hexdigest()})
    save_json(VAL / "manifest.json", entries)
    print(f"Prepared {len(entries)} validation scans", flush=True)


def stack(parts, pad):
    length = max(item["input_ids"].shape[-1] for item in parts)
    padded = {}
    for key in parts[0]:
        items = []
        for item in parts:
            value = item[key]
            if key in {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}:
                value = torch.nn.functional.pad(value, (length-value.shape[-1], 0), value=pad if key=="input_ids" else 0)
            items.append(value)
        padded[key] = torch.cat(items).to("cuda")
    return padded


class Runner:
    def __init__(self, kind, *, adapter=None, precision="nf4"):
        self.kind = "paddle" if kind == "paddle_matched" else kind
        self.matched = kind == "paddle_matched"
        if kind == "glm" or self.matched:
            default_adapter = PADDLE_FINAL if self.matched else FINAL
            self.processor, self.model, *_ = load_model(
                adapter or default_adapter, kind=self.kind, precision=precision,
            )
        else:
            local = DATA / "paddle-ocr"
            self.processor = AutoProcessor.from_pretrained(local, local_files_only=True)
            quant = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
                llm_int8_skip_modules=["model.visual", "model.projector", "visual", "projector", "lm_head"],
            )
            base = AutoModelForImageTextToText.from_pretrained(
                local, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa",
                quantization_config=quant, device_map={"": 0},
            )
            self.model = PeftModel.from_pretrained(base, DATA / "paddle-adapter")
            assert base.is_loaded_in_4bit
        self.model.eval()

    def encode(self, pages, prompt, budget):
        minimum = 12544 if self.matched and prompt == PROMPT else 28*28*64
        return encode(self.processor, pages, kind=self.kind, prompt=prompt, minimum=minimum, maximum=budget)

    @torch.inference_mode()
    def generate(self, images, *, ocr=False, limit=OUTPUT_LIMIT, direct_budget=MAX_PIXELS):
        prompt = ("Text Recognition:" if self.kind=="glm" else "OCR:") if ocr else PROMPT
        parts = [self.encode(pages, prompt, 28*28*1280 if ocr else direct_budget) for pages in images]
        p = self.processor
        ids = stack(parts, p.tokenizer.pad_token_id)
        with torch.autocast("cuda", dtype=torch.float16):
            output = self.model.generate(**ids, max_new_tokens=limit, do_sample=False, use_cache=True)
        generated = output[:, ids["input_ids"].size(1):]
        return p.batch_decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def direct(self, docs, batch, budget=MAX_PIXELS):
        for step in range(0, len(docs), batch):
            chunk = docs[step:step+batch]
            yield from self.generate(chunk, direct_budget=budget)

    def regions(self, docs, batch):
        regions = [[] for _ in docs]
        crops = []
        for index, pages in enumerate(docs):
            for number, page in enumerate(pages, 1):
                for region in page_regions(page):
                    metadata = {"page": number, **region}
                    crops.append((index, metadata, page.crop(region["bbox"])))
        with self.model.disable_adapter():
            for step in range(0, len(crops), batch):
                chunk = crops[step:step+batch]
                predictions = self.generate([[image] for _, _, image in chunk], ocr=True, limit=768)
                for (index, meta, _), raw in zip(chunk, predictions, strict=True):
                    text = clean_ocr_region(raw)
                    if text:
                        regions[index].append({**meta, "text":text})
        return regions


def run_split(kind, split, steps, batch_size, cap=None, direct_batch_size=None, start_at=0):
    matched = kind == "paddle_matched"
    if "raw_text_equal_image_tokens" in steps and (not matched or split != "test"):
        raise ValueError("The equal-image-token sensitivity is defined for the Paddle test")
    if start_at and (not matched or split != "test"):
        raise ValueError("Partial manifest ranges are defined for the controlled Paddle test")
    if matched and split == "test" and not (MATCHED / "validation.json").is_file():
        raise ValueError("Complete and score the controlled validation run before the test")
    suffix = f"_from_{start_at}" if start_at else ""
    path = (MATCHED / f"paddle_{split}{suffix}.jsonl") if matched else (RUN / f"{kind}_{split}.jsonl")
    path.parent.mkdir(exist_ok=True)
    base = VAL if split=="validation" else DATA/"test_pdf"
    manifest = VAL/"manifest.json" if split=="validation" else DATA/"test_manifest.json"
    entries = read_json(manifest)
    entries = entries[start_at:cap]
    if not entries:
        raise ValueError("No entries in the requested manifest range")
    previous = {row["id"]: row for row in read_jsonl(path)}
    runner = Runner(kind)
    for offset in range(0,len(entries),batch_size):
        block = [e for e in entries[offset:offset+batch_size]
                 if any(step not in previous.get(e["id"],{}) for step in steps)]
        if not block:
            continue
        docs = []
        for e in block:
            file = base / f"{e['id']}.pdf"
            assert sha256(file.read_bytes()).hexdigest() == e["sha256"]
            docs.append(pdf_images(file))
        for step in steps:
            present = [i for i,e in enumerate(block) if step not in previous.get(e["id"],{})]
            if not present:
                continue
            data = [docs[i] for i in present]
            start = time.perf_counter()
            if step.startswith("raw_text"):
                direct_batch = direct_batch_size or batch_size
                direct_budget = MAX_PIXELS // 2 if step == "raw_text_equal_image_tokens" else MAX_PIXELS
                pred = list(runner.direct(data, direct_batch, direct_budget))
            else:
                pred = runner.regions(data, batch_size+1)
            assert len(pred)==len(data)
            elapsed = time.perf_counter()-start
            for i,value in zip(present,pred,strict=True):
                sample_id = block[i]["id"]
                previous.setdefault(sample_id, {"id":sample_id})[step] = value
            save_jsonl(path, previous.values())
            print(kind, split, step, sum(step in previous.get(e["id"],{}) for e in entries), "/",len(entries),round(elapsed,1),"s",flush=True)
        if matched:
            torch.cuda.empty_cache()
    del runner
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("kind",choices=("prepare","paddle","glm","paddle_matched"))
    cli.add_argument("split",choices=("validation","test"),nargs="?",default="validation")
    cli.add_argument("--steps", nargs="+", choices=("raw_text", "regions", "raw_text_equal_image_tokens"),
                     default=["raw_text", "regions"])
    cli.add_argument("--batch",type=int,default=4)
    cli.add_argument("--direct-batch", type=int)
    cli.add_argument("--start-at", type=int, default=0)
    cli.add_argument("--cap",type=int)
    args = cli.parse_args()
    if args.kind=="prepare":
        build_validation()
    else:
        if args.batch < 1 or (args.direct_batch is not None and args.direct_batch < 1):
            cli.error("Batch sizes must be positive")
        if args.start_at < 0:
            cli.error("Start index must be nonnegative")
        run_split(args.kind, args.split, args.steps, args.batch, args.cap, args.direct_batch, args.start_at)

