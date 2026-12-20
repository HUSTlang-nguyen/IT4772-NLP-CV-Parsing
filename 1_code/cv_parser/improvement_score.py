import re
import argparse

from common import DATA, FIELDS, LISTS, RESULTS, empty_prediction, parse_output, read_json, read_jsonl, save_json, save_jsonl, valid_prediction
from score_benchmark import compare, evaluate
from shared_ocr_rules import collect_sections, divide_list, evidenced, inspect_json, names, parse_text, reconcile_en, recover_e4, TASK_VALIDATORS

RUN = RESULTS / "improvement"
PROFILES = ("direct", "normalized", "ocr_rules", "ocr_adapter", "combine")


def normalize_skills(candidate):
    if not isinstance(candidate.get("skills"), list):
        return candidate
    expanded = []
    for item in candidate["skills"]:
        if not isinstance(item, str):
            continue
        # Require three plausible list items or a strong top-level delimiter.
        parts = divide_list(item)
        split = len(parts) >= 3 or (len(parts) >= 2 and any(s in item for s in ";•·"))
        if split and all(0 < len(part.split()) <= 8 for part in parts):
            expanded.extend(parts)
        else:
            expanded.append(item)
    return {**candidate, "skills": names(expanded)}


def tidy_region(region):
    text = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]+", "", region["text"])
    text = re.sub(r"(?m)^[ \t]*[-*][ \t]+", "• ", text)
    text = re.sub(r"\*\*([^\n*]+)\*\*", r"\1", text)
    return {**region, "text": text}


def row(item, text, outcome, source):
    prediction, syntax, schema = outcome
    return {"id": item["id"], "prediction": prediction, "valid_json": syntax,
            "valid_schema": schema, "raw_text": text, "route": source}


def extract(item, profile):
    raw = item["raw_text"]
    direct = parse_output(raw)
    if profile == "direct":
        return row(item, raw, direct, profile)
    if profile == "normalized":
        prediction, syntax, schema = direct
        return row(item, raw, (normalize_skills(prediction), syntax, schema), profile)
    source = [tidy_region(region) for region in item["regions"]]
    if not source:
        prediction, syntax, schema = direct
        return row(item, raw, (normalize_skills(prediction), syntax, schema), "direct_fallback")
    sections = collect_sections(source)
    rule = parse_text(source, "en", sections=sections)
    evidence = "\n".join(region["text"] for region in source)
    if profile == "ocr_rules":
        return row(item, raw, (rule, True, valid_prediction(rule)), profile)
    candidate = normalize_skills(recover_e4(raw, inspect_json(raw, TASK_VALIDATORS["en"])))
    merged, _ = reconcile_en(candidate, evidence, sections, rule)
    if profile == "combine" and direct[2]:
        # For sections missing in the OCR route, consider direct fields only when the OCR supports them.
        for name in LISTS:
            if merged[name]:
                continue
            merged[name] = names(part for part in candidate.get(name, []) if evidenced(part, evidence))
        for name in ("education", "experience"):
            if merged[name]:
                continue
            anchor = ("school", "degree") if name == "education" else ("company", "title")
            for record in direct[0][name]:
                if all(evidenced(record[k], evidence) for k in anchor) and any(
                    evidenced(record[k], evidence) for k in ("start_date", "end_date")
                ):
                    merged[name].append(record)
    return row(item, raw, (merged, True, valid_prediction(merged)), profile)


def load_with_reference(kind, split):
    entries = read_json(DATA/"scan_validation"/"manifest.json" if split=="validation" else DATA/"test_manifest.json")
    reference = {x["id"]:x["gold"] for x in entries}
    rows = read_jsonl(RUN/f"{kind}_{split}.jsonl")
    if len(rows)!=len(reference) or {x["id"] for x in rows}!=set(reference):
        raise ValueError(f"Expected all {len(reference)} CVs for {kind} {split}")
    return rows, reference


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("select", "seed-test", "score", "archived"))
    command = cli.parse_args().mode
    if command == "select":
        trials, truth = load_with_reference("glm", "validation")
        metrics = {name:evaluate([extract(r,name) for r in trials],truth) for name in PROFILES}
        chosen = max(metrics, key=lambda name: (metrics[name]["f1"], metrics[name]["valid_schema"]))
        save_json(RUN/"selected_validation.json", {"profile":chosen,"scores":metrics})
        for n,m in metrics.items():
            print(n,f"F1={m['f1']:.4%} schema={m['valid_schema']}/{m['n']}")
        print("Selected:",chosen)
        return

    truth = {x["id"]:x["gold"] for x in read_json(DATA/"test_manifest.json")}
    if command == "seed-test":
        validation = read_json(RUN/"selected_validation.json")
        if not all(r["complete"] for r in validation["scores"].values()):
            raise ValueError("Validation settings are not locked")
        path = RUN/"glm_test.jsonl"
        saved = {r["id"]:r for r in read_jsonl(path)}
        for r in read_jsonl(RESULTS/"glm.jsonl"):
            current = saved.setdefault(r["id"], {"id":r["id"], "raw_text":r["raw_text"]})
            if current["raw_text"] != r["raw_text"]:
                raise ValueError(f"Saved direct output changed for {r['id']}")
        if set(saved) != truth.keys():
            raise ValueError("Cannot match direct outputs to all test CVs")
        save_jsonl(path,saved.values())
        return
    if command == "archived":
        raw = read_jsonl(RESULTS/"paddle_archived_raw.jsonl")
        m = evaluate([extract(r,"direct") for r in raw],truth)
        print("Paddle archived direct:",m["f1"],m["valid_schema"])
        return

    chosen = read_json(RUN/"selected_validation.json")["profile"]
    trials, _ = load_with_reference("glm","test")
    candidates = {n:[extract(r,n) for r in trials] for n in PROFILES if n in {"direct", chosen,"ocr_rules","normalized"} and
                  (not n.startswith("ocr_") or "regions" in trials[0])}
    raw_paddle = read_jsonl(RUN/"paddle_test.jsonl")
    matched = len(raw_paddle)==75 and {x["id"] for x in raw_paddle}==set(truth)
    if not matched:
        raw_paddle = read_jsonl(RESULTS/"paddle_archived_raw.jsonl")
    paddle_direct = [extract(r,"direct") for r in raw_paddle]
    groups = {
        "paddle":read_jsonl(RESULTS/"paddle.jsonl"),
        "glm_baseline":read_jsonl(RESULTS/"glm.jsonl"),
        "glm":candidates[chosen],
        "gemini":read_jsonl(RESULTS/"gemini.jsonl"),
        "paddle_direct":paddle_direct,
        "glm_direct":candidates["direct"],
        "paddle_native_direct":[extract(r,"direct") for r in read_jsonl(RESULTS/"paddle_archived_raw.jsonl")],
    }
    model_scores = {n:evaluate(rows,truth) for n,rows in groups.items()}
    if not all(m["complete"] for m in model_scores.values()):
        raise ValueError("A required test group is incomplete")
    save_jsonl(RUN/"glm_improved.jsonl",groups["glm"])
    save_jsonl(RUN/"paddle_direct.jsonl",paddle_direct)
    save_jsonl(RUN/"glm_direct.jsonl",groups["glm_direct"])
    score_pairs = (("glm","glm_baseline"),("glm","paddle"),("glm","gemini"),("paddle","gemini"),("glm_direct","paddle_direct"))
    save_json(RUN/"comparison.json", {
        "profile":chosen,"paddle_direct_matched":matched,"models":model_scores,
        "glm_component_scores":{n:evaluate(rows,truth) for n,rows in candidates.items()},
        "paired_bootstrap":{f"{l}_minus_{r}":compare(model_scores[l],model_scores[r]) for l,r in score_pairs},
    })
    for n,m in model_scores.items():
        print(n, f"F1={m['f1']:.4%} schema={m['valid_schema']}/{m['n']} exact={m['exact']}")


if __name__=="__main__":
    main()


