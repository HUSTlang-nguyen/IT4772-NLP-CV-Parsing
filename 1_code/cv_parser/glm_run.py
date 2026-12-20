import argparse
import io
import json
import math
import random
import time
from hashlib import sha256
from importlib.metadata import version

import bitsandbytes as bnb
import pyarrow.parquet as parquet
import torch
import torch.nn.functional as F
from PIL import Image
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from common import (
    DATA, RESULTS, MODEL_ROOT, DATA_REVISION, GLM_REVISION, PROMPT, original_cv_to_target,
    parse_output, pdf_images, read_json, read_jsonl, save_json, save_jsonl, valid_prediction,
)

BASE = MODEL_ROOT / "glm-ocr"
TRAIN_DATA = DATA / "resume-parsing-vision"
FINAL = RESULTS / "glm_adapter"
RANK, ALPHA, DROPOUT = 16, 32, .05
GROUP, PEAK_LR, SEED = 4, 5e-5, 42
ATTACH = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_up_proj|down_proj))"
MAX_PIXELS = 28 * 28 * 640
EOS_ID = 59253
PADDLE_BASE = MODEL_ROOT / "paddle-ocr"
PADDLE_FINAL = RESULTS / "paddle_matched_adapter"
PADDLE_REVISION = "c58f4eb0888f3eef2be7a5e9b093476b27f4af51"
PADDLE_ATTACH = r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def load_rows(split):
    rows = parquet.read_table(TRAIN_DATA / f"{split}.parquet",
                              columns=["sample_id", "images", "ground_truth"]).to_pylist()
    ids = read_json(DATA / "split_ids.json")[split]
    by_id = {row["sample_id"]: row for row in rows}
    if len(rows) != len(by_id) or set(ids) != by_id.keys():
        raise ValueError(f"The dataset does not match the archived {split} IDs")
    return [by_id[sample_id] for sample_id in ids]


def open_pages(row):
    return [Image.open(io.BytesIO(p["bytes"])).convert("RGB") for p in row["images"]]


def load_model(adapter=None, training=False, *, kind="glm", precision="nf4"):
    paddle = kind == "paddle"
    if paddle or precision == "fp16":
        # Keep inactive allocator blocks from exhausting VRAM on the desktop GPU.
        torch.cuda.set_per_process_memory_fraction(0.60 if precision == "nf4" else 0.68)
    base = PADDLE_BASE if paddle else BASE
    targets = PADDLE_ATTACH if paddle else ATTACH
    fp16_modules = ["model.visual", "lm_head"]
    if paddle:
        fp16_modules.extend(["model.projector", "visual", "projector"])
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_skip_modules=fp16_modules,
    ) if precision == "nf4" else None
    processor = AutoProcessor.from_pretrained(base, local_files_only=True)
    processor.image_processor.size = {"shortest_edge": 12544, "longest_edge": MAX_PIXELS}
    model = AutoModelForImageTextToText.from_pretrained(
        base, local_files_only=True, dtype=torch.float16, quantization_config=quant,
        device_map={"": 0}, attn_implementation="sdpa",
    )
    quantized = [name for name, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
    if precision == "nf4" and (not quantized or not getattr(model, "is_loaded_in_4bit", False)):
        raise RuntimeError("The loaded model does not contain four-bit linear layers.")
    if precision == "fp16" and (quantized or getattr(model, "is_loaded_in_4bit", False)):
        raise RuntimeError("Expected the original floating-point weights.")
    if any(".visual." in name or ".projector." in name for name in quantized):
        raise RuntimeError("Unexpected visual or projector quantization.")
    if training and quant is not None:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif training:
        model.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=training)
    elif training:
        model = get_peft_model(model, LoraConfig(
            r=RANK, lora_alpha=ALPHA, lora_dropout=DROPOUT, bias="none",
            target_modules=targets, task_type="CAUSAL_LM",
        ))
    names = [name for name, value in model.named_parameters() if value.requires_grad]
    if training and (not names or any("lora_" not in n or ".language_model." not in n for n in names)):
        raise ValueError(f"Unexpected trainable parameters: {names[:10]}")
    print(f"{precision.upper()} base, NF4 layers={len(quantized)}, trainable tensors={len(names) if training else 0}", flush=True)
    return processor, model, names, len(quantized)


def encode(processor, pages, *, kind="glm", prompt=PROMPT, minimum=12544, maximum=MAX_PIXELS):
    messages = [{"role": "user", "content": [
        *({"type": "image", "image": page} for page in pages),
        {"type": "text", "text": prompt},
    ]}]
    size = {"shortest_edge": minimum, "longest_edge": maximum}
    if kind == "paddle":
        prefix = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        features = dict(processor(
            text=prefix, images=pages,
            text_kwargs={"add_special_tokens": False, "return_mm_token_type_ids": True, "return_tensors": "pt"},
            images_kwargs={"size": size},
        ))
    else:
        processor.image_processor.size = size
        features = dict(processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ))
    if len(features["image_grid_thw"]) != len(pages):
        raise RuntimeError("The processor dropped a page")
    return features


def couple(processor, row, device, *, kind="glm"):
    target = original_cv_to_target(json.loads(row["ground_truth"]))
    if not valid_prediction(target):
        raise ValueError(f"Invalid training target {row['sample_id']}")
    answer = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    eos_id = processor.tokenizer.eos_token_id if kind == "paddle" else EOS_ID
    target_ids = processor.tokenizer(answer, add_special_tokens=False)["input_ids"] + [eos_id]
    label = torch.tensor([target_ids], dtype=torch.long)
    inputs = encode(processor, open_pages(row), kind=kind)
    inputs["input_ids"] = torch.cat((inputs["input_ids"], label), dim=-1)
    for field in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if field in inputs:
            dtype = inputs[field].dtype
            values = torch.ones_like(label, dtype=dtype) if field == "attention_mask" else torch.zeros_like(label, dtype=dtype)
            inputs[field] = torch.cat((inputs[field], values), dim=-1)
    if inputs["input_ids"].shape[-1] >= 6144:
        raise ValueError(f"{row['sample_id']} exceeds the tested sequence budget")
    return {key: value.to(device) for key, value in inputs.items()}, label.to(device)


def loss_on(model, inputs, label):
    with torch.autocast("cuda", dtype=torch.float16):
        values = model(**inputs, use_cache=False, logits_to_keep=label.shape[-1] + 1).logits
        return F.cross_entropy(values[0, :-1].float(), label[0])


@torch.inference_mode()
def predict(model, processor, pages, maximum=2048, *, kind="glm"):
    inputs = {key: value.to("cuda:0") for key, value in encode(processor, pages, kind=kind).items()}
    with torch.autocast("cuda", dtype=torch.float16):
        output = model.generate(**inputs, max_new_tokens=maximum, do_sample=False, use_cache=True)
    tail = output[:, inputs["input_ids"].shape[-1]:]
    text = processor.batch_decode(tail, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    prediction, valid_json, valid_schema = parse_output(text)
    return {
        "prediction": prediction, "valid_json": valid_json, "valid_schema": valid_schema,
        "raw_text": text, "output_tokens": tail.shape[-1],
        "stop_reason": "max_tokens" if tail.shape[-1] >= maximum else "eos",
    }


def run_training(smoke, *, kind="glm", precision="nf4"):
    torch.manual_seed(SEED)
    random.seed(SEED)
    train = load_rows("train")
    if smoke:
        order = sorted(train, key=lambda r: (len(r["images"]), len(r["ground_truth"]), r["sample_id"]))
        train = [order[0], order[-1]]
    else:
        random.Random(SEED).shuffle(train)
    name = "paddle_matched" if kind == "paddle" else "glm"
    label_name = "Paddle" if kind == "paddle" else "GLM"
    if precision == "fp16":
        name = f"{kind}_fp16"
        label_name += " FP16"
    save_folder = RESULTS / f"{name}_{'smoke' if smoke else 'training'}"
    save_folder.mkdir(parents=True, exist_ok=True)
    resume_path = save_folder / "progress.pt"
    saved = torch.load(resume_path, map_location="cpu", weights_only=True) if resume_path.is_file() and not smoke else None
    interim = save_folder / saved.get("adapter_folder", "checkpoint") if saved else None
    processor, model, names, quantized = load_model(interim, training=True, kind=kind, precision=precision)
    print(f"Device: {torch.cuda.get_device_name(0)}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=PEAK_LR)
    scaler = torch.amp.GradScaler("cuda", init_scale=512)
    log = read_jsonl(save_folder / "training.jsonl") if saved else []
    total = math.ceil(len(train) / GROUP)
    start_step = 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_step = saved["step"]
        log = [row for row in log if row["step"] <= start_step]
        if "torch_rng" in saved:
            torch.set_rng_state(saved["torch_rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
        torch.cuda.empty_cache()
        print(f"Resuming at optimizer step {start_step}", flush=True)
    start = time.perf_counter()
    previous_seconds = float(saved["seconds"]) if saved else 0.
    device = torch.device("cuda:0")
    for step in range(start_step, total):
        rows = train[step * GROUP:(step + 1) * GROUP]
        warmup = min(1., (step + 1) / max(1, math.ceil(total * .03)))
        progress = step / max(total - 1, 1)
        lr = PEAK_LR * warmup * (.1 + .9 * (1 + math.cos(math.pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = lr
        for attempt in range(4):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            lengths = []
            image_tokens = []
            for row in rows:
                encoded, label = couple(processor, row, device, kind=kind)
                if "mm_token_type_ids" in encoded:
                    image_tokens.append(int((encoded["mm_token_type_ids"] == 1).sum()))
                loss = loss_on(model, encoded, label)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss for {row['sample_id']}")
                scaler.scale(loss / len(rows)).backward()
                losses.append(float(loss.detach()))
                lengths.append(int(encoded["input_ids"].shape[-1]))
                del encoded, label, loss
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            old_scale = scaler.get_scale()
            if torch.isfinite(norm):
                scaler.step(optimizer)
                scaler.update()
                break
            scaler.update(new_scale=old_scale / 2)
        else:
            raise RuntimeError(f"Nonfinite gradient after retries at step {step + 1}")
        record = {
            "step": step + 1, "loss": sum(losses) / len(losses), "gradient_norm": float(norm),
            "lr": lr, "max_sequence": max(lengths), "gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
            "max_image_tokens": max(image_tokens, default=0),
        }
        if precision == "fp16":
            record["reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
            if smoke and record["gradient_norm"] <= 0:
                raise RuntimeError("The FP16 adapter has a zero gradient in the smoke test")
        log.append(record)
        if (step + 1) % 10 == 0 or step == start_step or step + 1 == total:
            print(f"{label_name} {'smoke' if smoke else 'SFT'} {step+1}/{total} loss={record['loss']:.4f} seq={record['max_sequence']} VRAM={record['gpu_gib']:.2f} GiB", flush=True)
            if kind == "paddle" or precision == "fp16":
                torch.cuda.empty_cache()
        if not smoke and (step + 1) % 30 == 0:
            interim = save_folder / f"checkpoint_{step+1}"
            model.save_pretrained(interim)
            save_jsonl(save_folder / "training.jsonl", log)
            state_path = resume_path.with_suffix(".tmp")
            torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "step": step + 1,
                        "adapter_folder": interim.name, "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                        "seconds": previous_seconds + time.perf_counter() - start}, state_path)
            state_path.replace(resume_path)
    adapter_path = save_folder / "adapter" if smoke else (PADDLE_FINAL if kind == "paddle" else FINAL)
    if precision == "fp16" and not smoke:
        adapter_path = RESULTS / f"{name}_adapter"
    model.save_pretrained(adapter_path)
    trainable_params = sum(parameter.numel() for parameter in parameters)
    if smoke:
        del model, parameters, optimizer
        torch.cuda.empty_cache()
        model = load_model(adapter_path, kind=kind, precision=precision)[1].eval()
        # Verify the adapter reload with at least one generated token for a real three-page input.
        generated = predict(model, processor, open_pages(train[-1]), maximum=16, kind=kind)
        print("Smoke adapter reload and generation:", generated["output_tokens"], "tokens", flush=True)
    else:
        model.eval()
    save_jsonl(save_folder / "training.jsonl", log)
    summary = {
        "status": "smoke_passed" if smoke else "trained", "samples": len(train),
        "epochs": 0 if smoke else 1, "steps": total,
        "train_loss": sum(row["loss"] for row in log) / len(log),
        "peak_allocated_gib": max(row["gpu_gib"] for row in log),
        "train_seconds": previous_seconds + time.perf_counter() - start,
        "base_revision": PADDLE_REVISION if kind == "paddle" else GLM_REVISION, "source_revision": DATA_REVISION,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "libraries": {name: version(name) for name in ("transformers", "peft", "bitsandbytes", "pymupdf")},
        "effective_batch": GROUP, "lr_peak": PEAK_LR, "seed": SEED, "dtype": "fp16",
        "quantization": "nf4" if precision == "nf4" else None,
        "double_quantization": precision == "nf4", "quantized_layers": quantized,
        "target_modules": PADDLE_ATTACH if kind == "paddle" else ATTACH,
        "trainable_tensor_count": len(names), "image_max_pixels": MAX_PIXELS,
        "lora_rank": RANK, "lora_alpha": ALPHA, "lora_dropout": DROPOUT,
        "trainable_parameters": trainable_params, "max_sequence_observed": max(row["max_sequence"] for row in log),
        "max_image_tokens_observed": max(row.get("max_image_tokens", 0) for row in log),
        "prompt_sha256": sha256(PROMPT.encode()).hexdigest(),
        "ordered_train_ids_sha256": sha256("\n".join(row["sample_id"] for row in train).encode()).hexdigest(),
    }
    if precision == "fp16":
        summary["peak_reserved_gib"] = max(row["reserved_gib"] for row in log)
    save_json(save_folder / "summary.json", summary)
    if not smoke:
        validation = load_rows("validation")
        losses = []
        with torch.inference_mode():
            for row in validation:
                inputs, target = couple(processor, row, device, kind=kind)
                loss = loss_on(model, inputs, target)
                losses.append(float(loss))
        if not all(math.isfinite(x) for x in losses):
            raise RuntimeError("Validation loss is not finite")
        summary.update(val_examples=len(losses), val_loss=sum(losses) / len(losses))
        save_json(save_folder / "summary.json", summary)
        print(f"{label_name} validation loss: {summary['val_loss']}", flush=True)


def run_test():
    processor, model, *_ = load_model(FINAL)
    model.eval()
    path = RESULTS / "glm.jsonl"
    records = read_jsonl(path)
    done = {row["id"] for row in records}
    for record in read_json(DATA / "test_manifest.json"):
        sample_id = record["id"]
        if sample_id in done:
            continue
        started = time.perf_counter()
        images = pdf_images(DATA / "test_pdf" / f"{sample_id}.pdf")
        outcome = predict(model, processor, images)
        outcome.update(id=sample_id, elapsed_s=time.perf_counter() - started)
        records.append(outcome)
        save_jsonl(path, records)
        print(f"GLM test {len(records)}/75 {sample_id} schema={outcome['valid_schema']} {outcome['elapsed_s']:.1f}s",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "train", "test"))
    parser.add_argument("--kind", choices=("glm", "paddle"), default="glm")
    parser.add_argument("--precision", choices=("nf4", "fp16"), default="nf4")
    arguments = parser.parse_args()
    if arguments.mode == "test":
        if arguments.kind != "glm" or arguments.precision != "nf4":
            parser.error("Use improved_run.py with paddle_matched for the controlled benchmark")
        run_test()
    else:
        run_training(smoke=arguments.mode == "smoke", kind=arguments.kind, precision=arguments.precision)


