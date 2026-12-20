import argparse
import math
import random
from itertools import combinations
from statistics import median

from common import DATA, RESULTS, FIELDS, SUBFIELDS, empty_prediction, rate, read_json, read_jsonl, save_json, score_row


def collect(summary, fields):
    counts = [sum(summary[field][key] for field in fields) for key in ("tp", "fp", "fn")]
    return rate(*counts)


def evaluate(records, reference):
    by_id = {row["id"]: row for row in records}
    if len(by_id) != len(records) or set(by_id) - reference.keys():
        raise ValueError("Duplicate or unknown CV IDs")
    stats = []
    field_totals = {name: dict(tp=0, fp=0, fn=0, exact=0) for name in (*FIELDS, *SUBFIELDS)}
    durations = []
    usage = {}
    for sample_id in sorted(by_id):
        row = by_id[sample_id]
        prediction = row["prediction"] if row["valid_schema"] else empty_prediction()
        detail, exact = score_row(prediction, reference[sample_id], row["valid_schema"])
        stats.append({"id": sample_id, "exact": exact, **collect(detail, FIELDS)})
        for field, counters in detail.items():
            for key, count in counters.items():
                field_totals[field][key] += count
        if row.get("elapsed_s") is not None and row["valid_schema"]:
            durations.append(row["elapsed_s"])
        for key, count in row.get("token_usage", {}).items():
            if isinstance(count, int):
                usage[key] = usage.get(key, 0) + count
    durations.sort()
    return {
        "n": len(records), "n_expected": len(reference), "complete": set(by_id) == set(reference),
        "valid_json": sum(r["valid_json"] for r in records),
        "valid_schema": sum(r["valid_schema"] for r in records),
        "exact": sum(r["exact"] for r in stats), **collect(field_totals, FIELDS),
        "fields": {name: {**collect(field_totals, [name]), "exact": fields["exact"]} for name, fields in field_totals.items()},
        "p50_s": median(durations) if durations else None,
        "p95_s": durations[math.ceil(len(durations) * .95) - 1] if durations else None,
        "timed_successes": len(durations), "usage": usage, "per_cv": stats,
    }


def compare(left, right):
    rng = random.Random(42)
    a, b = left["per_cv"], right["per_cv"]
    if [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Paired comparisons require identical CV IDs")
    triples = [[tuple(r[k] for k in ("tp", "fp", "fn")) for r in lane] for lane in (a, b)]
    scores = []
    for _ in range(4000):
        picked = rng.choices(range(len(a)), k=len(a))
        f1 = [rate(*(sum(lane[i][j] for i in picked) for j in range(3)))["f1"] for lane in triples]
        scores.append(f1[0] - f1[1])
    scores.sort()
    return {"delta_f1": left["f1"] - right["f1"], "ci95": [scores[100], scores[3899]]}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--allow-partial", action="store_true")
    args = cli.parse_args()
    reference = {r["id"]: r["gold"] for r in read_json(DATA / "test_manifest.json")}
    all_scores = {}
    for name in ("paddle", "glm", "gemini"):
        records = read_jsonl(RESULTS / f"{name}.jsonl")
        if records:
            all_scores[name] = evaluate(records, reference)
    if not args.allow_partial and (not all_scores or len(all_scores) < 3 or not all(r["complete"] for r in all_scores.values())):
        raise SystemExit("The three final lanes must have all 75 CVs.")
    old = read_json(RESULTS / "paddle_provenance.json")["metrics"]
    for key in ("tp", "fp", "fn", "f1", "exact", "valid_schema"):
        if abs(all_scores["paddle"][key] - old[key]) > 1e-12:
            raise ValueError(f"Paddle reproduction mismatch: {key}")
    pairs = {f"{l}_minus_{r}": compare(all_scores[l], all_scores[r]) for l, r in combinations(all_scores, 2)
             if all_scores[l]["complete"] and all_scores[r]["complete"]}
    save_json(RESULTS / "comparison_en.json", {"models": all_scores, "paired_bootstrap": pairs})
    for name, entry in all_scores.items():
        print(name, f"{entry['n']}/{entry['n_expected']}", f"F1={entry['f1']:.4%}", f"schema={entry['valid_schema']}")


if __name__ == "__main__":
    main()

