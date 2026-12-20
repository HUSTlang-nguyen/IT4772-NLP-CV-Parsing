import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT.parents[1] / "2_data_result"
DATA = ARTIFACTS / "datasets"
RESULTS = ARTIFACTS / "results"
MODEL_ROOT = ARTIFACTS / "checkpoints" / "backbones"
GLM_REVISION = "2e85a62840ccac27daa451df36c736c4636b8628"
DATA_REVISION = "3c254be39d45f69c6e20bfb325b4e6ccb3b5e393"
SCALARS = ("full_name", "email", "phone", "address", "professional_summary")
LISTS = ("skills", "projects", "certifications", "languages")
RECORDS = {
    "education": ("school", "degree", "major", "start_date", "end_date"),
    "experience": ("company", "title", "start_date", "end_date", "description"),
}
FIELDS = (*SCALARS, *LISTS, *RECORDS)
SUBFIELDS = tuple(f"{kind}.{field}" for kind, fields in RECORDS.items() for field in fields)
MONTHS = {name: i for i, name in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
COUNTRIES = {
    **dict.fromkeys(("us", "usa", "unitedstates", "unitedstatesofamerica"), "United States"),
    **dict.fromkeys(("uk", "unitedkingdom"), "United Kingdom"),
}
PROMPT = (
    "Extract fields from this synthetic English IT resume. The images are all pages of one "
    "resume in order. Read the full document and return one JSON object with this structure: "
    '{"full_name":null,"email":null,"phone":null,"address":null,"professional_summary":null,'
    '"skills":[],"projects":[],"certifications":[],"languages":[],'
    '"education":[{"school":null,"degree":null,"major":null,"start_date":null,"end_date":null}],'
    '"experience":[{"company":null,"title":null,"start_date":null,"end_date":null,"description":null}]}. '
    "Copy only information present, preserving wording and keeping job descriptions with their jobs. "
    "The four string arrays contain only names, with one item per name. Keep records separate. "
    "Use YYYY for education dates, YYYY-MM for experience dates, and null for ongoing end dates. "
    "Use null for missing scalar values and [] for missing lists, including missing records. "
    "Skip the example empty records above. Return JSON only."
)


def clean(value):
    return unicodedata.normalize("NFC", " ".join(value.split())) if isinstance(value, str) and value.strip() else None


def unique(strings):
    values = {}
    for raw in strings:
        if text := clean(raw):
            values.setdefault(text.casefold(), text)
    return list(values.values())


def date(value, precision):
    text = (clean(value) or "").casefold()
    if re.fullmatch(r"\d{4}(?:-\d{2}){0,2}", text):
        return text[:precision]
    if (match := re.fullmatch(r"([a-z]+)\s+(\d{4})", text)) and match[1][:3] in MONTHS:
        return f"{match[2]}-{MONTHS[match[1][:3]]:02}"[:precision]
    return None


def original_cv_to_target(raw):
    address = raw.get("address") or {}
    return {
        "full_name": clean(" ".join(v for v in (raw.get("first_name"), raw.get("last_name")) if v)),
        "email": clean(raw.get("email")), "phone": clean(raw.get("phone")),
        "address": clean(", ".join(v for v in (address.get("region_name"), address.get("country_name")) if v)),
        "professional_summary": clean(raw.get("about")),
        "skills": unique(item.get("skill_name") for item in raw.get("skills") or []),
        "projects": unique(item.get("title") for item in raw.get("projects") or []),
        "certifications": unique(item.get("certificate_name") for item in raw.get("certificates") or []),
        "languages": unique(item.get("language_name") for item in raw.get("languages") or []),
        "education": [
            {
                "school": clean(item.get("name")), "degree": clean(item.get("degree")),
                "major": clean(item.get("programme")), "start_date": date(item.get("date_from"), 4),
                "end_date": date(item.get("date_to"), 4),
            }
            for item in raw.get("educations") or []
        ],
        "experience": [
            {
                "company": clean(item.get("company_name")), "title": clean(item.get("job")),
                "start_date": date(item.get("date_from"), 7), "end_date": date(item.get("date_to"), 7),
                "description": clean(item.get("description")),
            }
            for item in raw.get("experiences") or []
        ],
    }


def object_schema(properties):
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


def output_schema():
    nullable = {"type": ["string", "null"]}
    return object_schema({
        **dict.fromkeys(SCALARS, nullable),
        **{name: {"type": "array", "items": {"type": "string"}} for name in LISTS},
        **{name: {"type": "array", "items": object_schema(dict.fromkeys(fields, nullable))}
           for name, fields in RECORDS.items()},
    })


def empty_prediction():
    return {**dict.fromkeys(SCALARS), **{name: [] for name in (*LISTS, *RECORDS)}}


def valid_prediction(obj):
    if not isinstance(obj, dict) or set(obj) != set(FIELDS):
        return False
    if any(value is not None and not isinstance(value, str) for value in (obj[k] for k in SCALARS)):
        return False
    if any(not isinstance(obj[k], list) or any(not isinstance(v, str) or not v.strip() for v in obj[k])
           for k in LISTS):
        return False
    for k, fields in RECORDS.items():
        if not isinstance(obj[k], list):
            return False
        for row in obj[k]:
            if not isinstance(row, dict) or set(row) != set(fields):
                return False
            if any(v is not None and not isinstance(v, str) for v in row.values()):
                return False
    return True


def parse_output(text):
    def unique_pairs(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("duplicate JSON keys")
        return data

    def reject_constant(value):
        raise ValueError("invalid JSON constant")

    try:
        parsed = json.loads(text, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
    except (TypeError, ValueError):
        return empty_prediction(), False, False
    if valid_prediction(parsed):
        return parsed, True, True
    return empty_prediction(), True, False


def normalize(field, value):
    if field == "address" and value and "," in value:
        place, country = value.rsplit(",", 1)
        key = re.sub(r"[.\s]", "", (clean(country) or "").casefold())
        if key in COUNTRIES:
            value = f"{place}, {COUNTRIES[key]}"
    normalized = (clean(value) or "").casefold().replace("’", "'")
    if field == "phone":
        return re.sub(r"\D", "", normalized)
    if field == "address":
        normalized = re.sub(r"(?<=,)\s*(?:u\.?s\.?a?\.?|united states of america)$", " united states", normalized)
        return re.sub(r"(?<=,)\s*(?:uk|u\.k\.|england)$", " united kingdom", normalized)
    if field.endswith(("start_date", "end_date")) and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", normalized):
        return date(normalized, 4 if field.startswith("education.") else 7) or normalized
    return normalized


def tokens(field, data):
    key, _, attr = field.partition(".")
    value = data[key]
    if key in RECORDS:
        if attr:
            return Counter(k for row in value if (k := normalize(field, row[attr])))
        return Counter(tuple(normalize(f"{key}.{name}", row[name]) for name in RECORDS[key]) for row in value)
    if key in LISTS:
        return Counter(normalize(field, item) for item in value)
    return Counter([normalize(field, value)]) if value else Counter()


def score_row(prediction, reference, valid_schema):
    stats = {}
    for field in (*FIELDS, *SUBFIELDS):
        predicted, target = tokens(field, prediction), tokens(field, reference)
        tp, fp, fn = (predicted & target).total(), (predicted - target).total(), (target - predicted).total()
        stats[field] = {"tp": tp, "fp": fp, "fn": fn, "exact": bool(valid_schema and fp == fn == 0)}
    return stats, all(stats[f]["exact"] for f in FIELDS)


def rate(tp, fp, fn):
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.,
        "recall": tp / (tp + fn) if tp + fn else 0.,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.,
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def save_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def pdf_images(path):
    import pymupdf
    from PIL import Image
    document = pymupdf.open(stream=path, filetype="pdf") if isinstance(path, bytes) else pymupdf.open(path)
    with document:
        return [
            Image.frombytes("RGB", (p.width, p.height), p.samples)
            for page in document
            for p in (page.get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False),)
        ]

