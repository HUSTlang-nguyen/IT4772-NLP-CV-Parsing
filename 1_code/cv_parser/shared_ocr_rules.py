from collections import Counter, defaultdict
from jsonschema import Draft202012Validator
from PIL import Image, ImageFilter
import json
import math
import re
import unicodedata
import numpy as np

SCALARS = ("full_name", "email", "phone", "address", "professional_summary")
LISTS = ("skills", "projects", "certifications", "languages")
RECORDS = {
    "education": ("school", "degree", "major", "start_date", "end_date"),
    "experience": ("company", "title", "start_date", "end_date", "description"),
}
NULLABLE_STRING = {"type": ["string", "null"]}
STRINGS = {"type": "array", "items": {"type": "string", "minLength": 1}}


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


EN_SCHEMA = object_schema({
    **{name: NULLABLE_STRING for name in SCALARS},
    **{name: STRINGS for name in LISTS},
    **{name: {"type": "array", "items": object_schema(dict.fromkeys(fields, NULLABLE_STRING))}
       for name, fields in RECORDS.items()},
})
TASK_VALIDATORS = {"en": Draft202012Validator(EN_SCHEMA),
                   "vi": Draft202012Validator(object_schema({"skills": STRINGS}))}
DEMO_VALIDATOR = Draft202012Validator(object_schema({**EN_SCHEMA["properties"], "links": STRINGS}))


def clean(value):
    return unicodedata.normalize("NFC", " ".join(value.split())) if isinstance(value, str) and value.strip() else None


def key(value):
    return (clean(value) or "").casefold()


def names(values):
    found = {}
    for value in values:
        if (value := clean(value)):
            found.setdefault(key(value), value)
    return list(found.values())


def empty_target(task):
    return {"skills": []} if task == "vi" else {
        **dict.fromkeys(SCALARS), **{field: [] for field in (*LISTS, *RECORDS)}
    }

EN_PROMPT = (
    "Extract fields from this IT resume. The images are all pages of one resume in order. "
    "Return only one JSON object with keys full_name, email, phone, address, professional_summary, "
    "skills, projects, certifications, languages, education, experience. "
    "Education objects use school, degree, major, start_date, end_date (YYYY). "
    "Experience objects use company, title, start_date, end_date (YYYY-MM), description. "
    "Skills, projects, certifications and languages are arrays of names. Keep records separate. "
    "Copy source language. Use null for missing scalar values and [] for missing lists. Do not infer values."
)
VI_PROMPT = (
    'Trích xuất các tên kỹ năng xuất hiện trong ảnh. Chỉ trả về JSON dạng {"skills": ["..."]}. '
    "Giữ nguyên ngôn ngữ gốc, bỏ mục trùng, dùng [] nếu không có kỹ năng."
)

EN_SCAN_PROMPT = EN_PROMPT + (
    " Copy the available values from the pages. Keep each job description with its own record. "
    "Use null for the end date of ongoing education or employment."
)

def inspect_json(raw, validator):
    def unique_keys(pairs):
        item = dict(pairs)
        if len(item) != len(pairs):
            raise ValueError("JSON có key trùng.")
        return item

    def invalid_constant(value):
        raise ValueError(f"Hằng JSON không hợp lệ: {value}")

    try:
        value = json.loads(raw, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except json.JSONDecodeError as error:
        reason = "non_object_prefix" if not raw.lstrip().startswith("{") else "syntax"
        return dict(valid_json=False, valid_schema=False, reason=reason,
                    detail=error.msg, error_at=error.pos, parsed=None)
    except ValueError as error:
        return dict(valid_json=False, valid_schema=False, reason="duplicate_or_constant",
                    detail=str(error), error_at=None, parsed=None)
    violation = next(validator.iter_errors(value), None)
    if violation is not None:
        return dict(valid_json=True, valid_schema=False, reason="schema", detail=violation.message,
                    error_path=list(violation.absolute_path), parsed=value)
    return dict(valid_json=True, valid_schema=True, reason="ok", parsed=value)


HEADINGS = {
    "summary": "professional_summary", "professional summary": "professional_summary",
    "about": "professional_summary", "about me": "professional_summary",
    "skills": "skills", "technical skills": "skills", "core skills": "skills",
    "languages": "languages", "language": "languages", "experience": "experience",
    "work experience": "experience", "professional experience": "experience",
    "education": "education", "education and training": "education", "projects": "projects",
    "certificates": "certifications", "certifications": "certifications",
    "preferences": "ignore", "hobbies": "ignore", "contact": "header", "contact information": "header",
    "thong tin ca nhan": "header", "thong tin lien he": "header", "lien he": "header",
    "gioi thieu": "professional_summary", "gioi thieu ban than": "professional_summary",
    "tom tat": "professional_summary", "muc tieu nghe nghiep": "professional_summary",
    "ky nang": "skills", "ki nang": "skills", "ku nang": "skills", "ky nang chuyen mon": "skills", "ky nang ky thuat": "skills",
    "ngon ngu": "languages", "ngoai ngu": "languages", "kinh nghiem": "experience",
    "kinh nghiem lam viec": "experience", "qua trinh cong tac": "experience",
    "hoc van": "education", "trinh do hoc van": "education", "qua trinh dao tao": "education",
    "du an": "projects", "du dan": "projects", "du an ca nhan": "projects",
    "chung chi": "certifications", "chung chi va giai thuong": "certifications", "so thich": "ignore",
}
EMAIL_PATTERN = r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"
PHONE_PATTERN = r"(?<!\w)(?:\+?\d[\d ()-]{6,}\d)(?!\w)"
URL_PATTERN = r"(?:https?://|www\.)[^\s<>]+"
BULLET = re.compile(r"^(?:[-*•·]\s+|\d+[.)]\s+)")
MONTHS = dict(zip("jan feb mar apr may jun jul aug sep oct nov dec".split(), range(1, 13)))
MONTH_NAME = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
DATE_VALUE = rf"(?:{MONTH_NAME}\s+\d{{4}}|\d{{4}}(?:-\d{{2}})?|\d{{1,2}}[./]\d{{4}})"
DATE_PATTERN = re.compile(rf"(?<!\w)({DATE_VALUE})\s*(?:[-–—]|\bto\b)\s*({DATE_VALUE}|present|current)\s*\)?$", re.I)
SEPARATOR = re.compile(r"\s+[–—-]\s+")
CERT_DATE = re.compile(rf"{DATE_VALUE}(?:\s*[–—-]\s*{DATE_VALUE})?", re.I)
CERT_INLINE_DATE = re.compile(rf"\s+({CERT_DATE.pattern})$", re.I)
SCHOOL = re.compile(r"\b(?:university|college|institute|academy|school|polytechnic|dai hoc|cao dang|hoc vien|truong)\b", re.I)
DEGREE = re.compile(
    r"^(?:associate|bachelor|master|doctor|undergraduate|graduate|foundation|higher|diploma|"
    r"b\.?sc\.?|b\.?a\.?|b\.?s\.?|m\.?sc\.?|m\.?a\.?|ph\.?d\.?|a-levels|certificate|secondary|"
    r"technical diploma|vocational|professional|advanced diploma|cu nhan|ky su|thac si|tien si|"
    r"cao dang|van bang|bang|chung chi)(?=\W|$)", re.I
)
JOB_COMPANY = re.compile(r"^(?:cong ty|tap doan|doanh nghiep|trung tam|viec lam tai)\b")
JOB_ROLE = re.compile(r"^(?:chức danh|vị trí|vai trò|job title)\s*:\s*(.+)$", re.I)
CONTACT = {"full_name": r"họ\s+(?:và\s+)?tên|tên đầy đủ|full name",
           "address": r"địa chỉ|nơi ở|address|location"}
COUNTRY_NAMES = dict.fromkeys(("us", "usa", "unitedstates", "unitedstatesofamerica"), "United States")
COUNTRY_NAMES.update(dict.fromkeys(("uk", "unitedkingdom"), "United Kingdom"))


def vi_key(value):
    return "".join(character for character in unicodedata.normalize("NFD", key(value))
                   if unicodedata.category(character) != "Mn").replace("đ", "d")


def heading_for(line):
    heading, colon, value = line.partition(":")
    normalized = vi_key(heading.strip("*_# "))
    section = HEADINGS.get(normalized)
    if normalized == "du dan" and not heading.isupper():
        return None, None
    return section, clean(value) if colon and section else None


def collect_sections(source):
    regions = [{"region": "page", "text": source}] if isinstance(source, str) else source
    sections = defaultdict(list)
    streams = {}
    pending_skills = set()
    for region in regions:
        side = region["region"]
        page = region.get("page")
        current, group = streams.get(side, ("header", None))
        if side == "header":
            current, group = "header", None
        for raw in region["text"].splitlines():
            line = raw.strip().strip("|").strip()
            bullet = BULLET.match(line)
            line = BULLET.sub("", line).strip()
            if not line:
                continue
            heading, inline = heading_for(line)
            if heading:
                if side == "header" and heading == "skills" and not inline:
                    pending_skills.add(page)
                if current != heading:
                    current, group = heading, None
                line = inline
            elif current == "header" and side in {"left", "right"} and page in pending_skills and len(divide_list(line)) >= 3:
                current, group = "skills", None
                pending_skills.discard(page)
            if line and current != "ignore":
                if current == "skills" and page in pending_skills:
                    pending_skills.discard(page)
                if group is None:
                    group = []
                    sections[current].append(group)
                group.append(("• " if bullet and current == "skills" else "") + line)
        streams[side] = (current, group)
    return sections


def section_lines(sections, field):
    return [line for block in sections.get(field, ()) for line in block]


def canonical_country_address(value):
    if not value or "," not in value:
        return value
    place, country = value.rsplit(",", 1)
    normalized = re.sub(r"[.\s]", "", key(country))
    return f"{place}, {COUNTRY_NAMES[normalized]}" if normalized in COUNTRY_NAMES else value


def display_date(value, precision):
    normalized = key(value)
    if match := re.fullmatch(r"(\d{1,2})[./](\d{4})", normalized):
        normalized = f"{match[2]}-{int(match[1]):02}"
    elif (match := re.fullmatch(r"([a-z]+)\s+(\d{4})", normalized)) and match[1][:3] in MONTHS:
        normalized = f"{match[2]}-{MONTHS[match[1][:3]]:02}"
    if match := re.fullmatch(r"(\d{4})(?:-(0[1-9]|1[0-2]))?", normalized):
        return match[0][:precision]
    return None


def split_dates(line, precision):
    normalized = re.sub(r"\s+đến\s+nay\s*\)?$", " - Present", line, flags=re.I)
    normalized = re.sub(r"\b(?:hiện\s+tại|nay)\s*\)?$", "Present", normalized, flags=re.I)
    normalized = re.sub(r"\s+đến\s+", " - ", normalized, flags=re.I)
    normalized = re.sub(r"\btháng\s+(?=\d{1,2}[/\.]\d{4})", "", normalized, flags=re.I)
    match = DATE_PATTERN.search(normalized)
    if not match:
        return line, None, None
    # The input prefix is kept as written. Replacements only affect the matched date suffix.
    prefix = normalized[:match.start()].rstrip(" (|·:–—-")
    if vi_key(prefix) == "tu":
        prefix = ""
    return prefix, display_date(match[1], precision), display_date(match[2], precision)


def divide_list(text):
    items, start, depth = [], 0, 0
    for index, character in enumerate(text):
        if character in "([":
            depth += 1
        elif character in ")]":
            depth = max(0, depth - 1)
        elif character in ",;•·" and not depth:
            items.append(text[start:index])
            start = index + 1
    return names(part.strip(" ,;•·") for part in [*items, text[start:]])


def skill_items(blocks):
    items = []
    for block in blocks:
        groups = [[]]
        for line in block:
            if line.startswith("• "):
                groups.append([line[2:]])
            else:
                groups[-1].append(line)
        for group in groups:
            parts = divide_list(" ".join(group))
            if len(parts) > 1 or len(groups) > 1:
                items.extend(parts)
            else:
                items.extend(group)
    return names(item.strip(" ,;•·") for item in items if len(item) <= 120 and "@" not in item
                 and not re.search(URL_PATTERN, item, re.I))


def project_names(block):
    if any(re.match(r"^(?:tech|technologies|công nghệ)\s*:", line, re.I) for line in block):
        return names(previous for previous, line in zip(block, block[1:])
                     if re.match(r"^(?:tech|technologies|công nghệ)\s*:", line, re.I))
    return names(line for line in block if len(line) <= 115 and not split_dates(line, 7)[1]
                 and not line.endswith((".", "!", "?")))


def certificate_names(block):
    candidates = []
    for index, line in enumerate(block):
        if CERT_DATE.fullmatch(line) and index:
            candidates.append(block[index - 1])
        elif match := CERT_INLINE_DATE.search(line):
            candidates.append(line[:match.start()].rstrip(" -–—·|"))
    return names(candidates or block)


def split_degree(lines):
    combined = " ".join(lines)
    parts = re.split(r"\s+(?:[–—-]|in|chuyên ngành|ngành)\s+", combined, maxsplit=1, flags=re.I)
    return clean(parts[0]), clean(parts[1]) if len(parts) == 2 else None


def education_records(blocks):
    records = []
    for block in blocks:
        cursor = 0
        for index, line in enumerate(block):
            prefix, start, finish = split_dates(line, 4)
            if start is None:
                continue
            leading = block[cursor:index] + ([prefix] if prefix else [])
            cursor = index + 1
            degree_at = next((i for i, part in enumerate(leading) if DEGREE.search(vi_key(part))), None)
            if degree_at is None:
                continue
            school = clean(" ".join(leading[:degree_at]))
            if not school:
                # Previously supported layout with school on the first line after the date.
                if cursor < len(block) and SCHOOL.search(vi_key(block[cursor])):
                    school = clean(block[cursor].split(",")[0])
                    cursor += 1
            elif len(school) > 150 or not SCHOOL.search(vi_key(school)) and degree_at > 2:
                continue
            degree, major = split_degree(leading[degree_at:])
            if school and degree:
                records.append(dict(school=school, degree=degree, major=major, start_date=start, end_date=finish))
    return distinct_records(records, "education")


def distinct_records(records, kind):
    fields = RECORDS[kind]
    identities = set()
    output = []
    for record in records:
        identity = tuple(key(record.get(field)) for field in fields)
        if identity not in identities:
            identities.add(identity)
            output.append(record)
    return output


def job_header(lines, date_at, prefix, lower):
    preceding = lines[max(lower, date_at - 3):date_at] + ([prefix] if prefix else [])
    for index in reversed(range(len(preceding))):
        line = preceding[index]
        if len(line) > 135:
            continue
        if role := JOB_ROLE.fullmatch(line):
            if index and JOB_COMPANY.match(vi_key(preceding[index - 1])):
                return max(lower, date_at - len(preceding) + int(bool(prefix)) + index - 1), role[1], preceding[index - 1]
        parts = re.split(r"\s+(?:[–—-]|tại|at)\s+", line, maxsplit=1, flags=re.I)
        if len(parts) == 2 and all(parts):
            company = clean(" ".join([parts[1], *preceding[index + 1:]]))
            if company and len(company) <= 135 and not re.search(r"[.!?]\s+[A-ZÀ-Ỹ]", company):
                return max(lower, date_at - len(preceding) + int(bool(prefix)) + index), parts[0], company
    return None


def experience_records(blocks):
    records = []
    for lines in blocks:
        anchors = []
        previous_date = -1
        for index, line in enumerate(lines):
            prefix, start, finish = split_dates(line, 7)
            if start is None:
                continue
            header = job_header(lines, index, prefix, previous_date + 1)
            if header:
                first, title, company = header
                anchors.append((first, index, clean(title), clean(company), start, finish))
            previous_date = index
        for i, (_, date, title, company, start, finish) in enumerate(anchors):
            stop = anchors[i + 1][0] if i + 1 < len(anchors) else len(lines)
            body = lines[date + 1:stop]
            if body and re.fullmatch(r"[^,]{1,45},\s*[^,.]{1,45}", body[0]):
                body = body[1:]
            records.append(dict(company=company, title=title, start_date=start, end_date=finish,
                                description=clean(" ".join(body))))
    return distinct_records(records, "experience")


def parse_text(source, task, skill_rules=None, *, sections=None):
    sections = collect_sections(source) if sections is None else sections
    text = source if isinstance(source, str) else "\n".join(region["text"] for region in source)
    result = empty_target("en")
    header = section_lines(sections, "header")
    email = re.search(EMAIL_PATTERN, text)
    result["email"] = email[0] if email else None
    phone = next((match for line in header if (match := re.search(PHONE_PATTERN, line))), None)
    result["phone"] = clean(phone[0]) if phone else None
    if header and not re.search(EMAIL_PATTERN, header[0]) and len(header[0].split()) <= 8:
        result["full_name"] = clean(header[0])
    for field, pattern in CONTACT.items():
        found = next((match[1] for line in header if (match := re.fullmatch(rf"(?:{pattern})\s*:\s*(.+)", line, re.I))), None)
        if found:
            result[field] = clean(found)
    if vi_key(result["full_name"]) in {"cv", "resume", "so yeu ly lich", "ho so ung tuyen", "ho so xin viec"}:
        result["full_name"] = None
    if not result["address"] and phone:
        tail = re.split(r"[·•|]", phone.string[phone.end():].lstrip(" ·•|"), maxsplit=1)[0]
        result["address"] = clean(tail)
    result["address"] = canonical_country_address(result["address"])
    result["professional_summary"] = clean(" ".join(section_lines(sections, "professional_summary")))
    skill_blocks = sections.get("skills", ())
    result["skills"] = skill_items(skill_blocks)
    if task == "vi" and not result["skills"] and skill_rules:
        pattern, lookup = skill_rules
        stack = "\n".join(
            match[1] for line in text.splitlines()
            if (match := re.match(r"^\s*(?:tech(?: stack)?|technologies|công nghệ)\s*:\s*(.+)", line, re.I))
        )
        result["skills"] = names(lookup[match[0]] for match in pattern.finditer(key(stack)) if match[0] in lookup)
    result["languages"] = names(re.sub(r"\s*\([^)]*\)\s*$", "", part)
                                for block in sections.get("languages", ())
                                for part in (divide_list(" ".join(block)) if any("," in line for line in block) else block))
    result["projects"] = names(title for block in sections.get("projects", ()) for title in project_names(block))
    result["certifications"] = names(title for block in sections.get("certifications", ()) for title in certificate_names(block))
    result["education"] = education_records(sections.get("education", ()))
    result["experience"] = experience_records(sections.get("experience", ()))
    TASK_VALIDATORS["en"].validate(result)
    return result


def words_key(value):
    return " ".join(re.findall(r"\w+", key(value)))


def evidenced(value, source):
    if not isinstance(value, str) or not value.strip():
        return False
    literal = key(value)
    if not literal:
        return False
    if any(symbol in literal for symbol in ("+", "#", "@", ".")):
        return bool(re.search(r"(?<![\w.#+])" + re.escape(literal) + r"(?!(?:[\w#+]|\.(?=\w)))", key(source)))
    normalized = words_key(value)
    return bool(normalized) and f" {normalized} " in f" {words_key(source)} "


def recover_e4(raw, checked):
    parsed = checked["parsed"]
    if checked["reason"] == "duplicate_or_constant":
        def unique_fields(pairs):
            counted = Counter(name for name, _ in pairs)
            return {name: value for name, value in pairs if counted[name] == 1}

        def reject_constant(value):
            raise ValueError(value)

        try:
            parsed = json.loads(raw, object_pairs_hook=unique_fields, parse_constant=reject_constant)
        except ValueError:
            return {}
    return parsed if isinstance(parsed, dict) else {}


def reconcile_en(candidate, text, sections, rules):
    result = rules.copy()
    used = []
    for field in SCALARS:
        value = clean(candidate.get(field))
        context = " ".join(section_lines(sections, "header" if field != "professional_summary" else field)) or text
        if field == "address":
            value = canonical_country_address(value)
        # OCR's explicit contact and section values take priority when present.
        if not rules[field] and evidenced(value, context):
            result[field] = value
            used.append(field)
    for field in LISTS:
        items = candidate.get(field)
        if not isinstance(items, list):
            continue
        context = " ".join(section_lines(sections, field))
        if field == "skills":
            items = [part for value in items if isinstance(value, str) for part in divide_list(value)]
            if not context:
                candidates = [part for line in text.splitlines() if len(divide_list(line)) >= 3 and "@" not in line
                              for part in divide_list(line)]
                listed = {key(part) for part in candidates if len(part.split()) <= 8}
                items = [part for part in items if key(part) in listed]
        viable = names(value for value in items if evidenced(value, context or text))
        if not rules[field] and viable:
            result[field] = viable
            used.append(field)

    for kind, fields in RECORDS.items():
        items = candidate.get(kind)
        if not isinstance(items, list):
            continue
        parsed_records = [dict(record) for record in result[kind]]
        main = ("school", "degree") if kind == "education" else ("company", "title")
        blocks = [" ".join(block) for block in sections.get(kind, ())]
        for item in (item for item in items if isinstance(item, dict)):
            typed = {field: clean(item.get(field)) for field in fields}
            if not all(typed[k] for k in main):
                continue
            match = [record for record in parsed_records
                     if all(key(record[k]) == key(typed[k]) for k in main)
                     and all(not record[k] or not typed[k] or key(record[k]) == key(typed[k]) for k in ("start_date", "end_date"))]
            if len(match) == 1:
                local = " ".join(block for block in blocks if all(evidenced(typed[k], block) for k in main))
                # Date pairs and record anchors come from the rule parser. Only recover missing descriptive values.
                for field in ("major",) if kind == "education" else ("description",):
                    if not match[0][field] and evidenced(typed[field], local):
                        match[0][field] = typed[field]
                        used.append(kind)
            elif not match:
                # To add a record, require the full candidate to be grounded in one short local window.
                for block in sections.get(kind, ()):
                    for index in range(len(block)):
                        window = " ".join(block[index:index + 5])
                        if not all(evidenced(typed[field], window) for field in main):
                            continue
                        date_pairs = {split_dates(line, 4 if kind == "education" else 7)[1:] for line in block[index:index + 5]}
                        if not typed["start_date"] or (typed["start_date"], typed["end_date"]) not in date_pairs:
                            continue
                        field = "major" if kind == "education" else "description"
                        if typed[field] and not evidenced(typed[field], window):
                            continue
                        parsed_records.append(typed)
                        used.append(kind)
                        break
                    else:
                        continue
                    break
        result[kind] = distinct_records(parsed_records, kind)
    return result, sorted(set(used))



def page_regions(image):
    """Return reading-order regions using whitespace and local contrast."""
    width, height = image.size
    scaled_width = min(width, 420)
    scaled_height = max(1, round(height * scaled_width / width))
    full = {"region": "page", "bbox": (0, 0, width, height)}
    if scaled_width < 120 or scaled_height < 144:
        return [full]
    gray = image.convert("L").resize((scaled_width, scaled_height), Image.Resampling.BILINEAR)
    light = np.asarray(gray, dtype=np.int16)
    background = np.asarray(gray.filter(ImageFilter.MedianFilter(9)), dtype=np.int16)
    ink = np.abs(light - background) > 27
    ink[ink.mean(axis=1) > 0.44] = False
    if not ink.any():
        return [full]

    band_height = 24
    bands = list(range(0, scaled_height - band_height + 1, band_height))
    half_gutter = round(scaled_width * 0.012)
    side_window = round(scaled_width * 0.24)
    candidates, sparse_candidates = [], []
    for x in range(round(scaled_width * 0.24), round(scaled_width * 0.75), 2):
        supported, clear = 0, []
        for y in bands:
            band = ink[y:y + band_height]
            left = band[:, max(0, x - side_window):x - half_gutter - 3]
            right = band[:, x + half_gutter + 3:min(scaled_width, x + side_window)]
            if min(left.mean(), right.mean()) < 0.018:
                continue
            supported += 1
            if band[:, x - half_gutter:x + half_gutter].mean() < 0.012:
                clear.append(y)
        first = next((y for a, b, y in zip(clear, clear[1:], clear[2:])
                      if y - b == b - a == band_height), None)
        if first is not None and first - 2 * band_height < scaled_height * 0.48 and len(clear) / supported >= 0.58:
            candidates.append((len(clear), len(clear) / supported, -first, x))
        elif len(clear) >= 2 and len(clear) / supported >= 0.82:
            # A wider clear gutter separates sparse columns with only two overlapping bands.
            adjacent = next((b for a, b in zip(clear, clear[1:]) if b - a == band_height), None)
            if adjacent is not None and adjacent - band_height < scaled_height * 0.44:
                radius = max(half_gutter, round(scaled_width * 0.021))
                interior = ink[adjacent - band_height:adjacent + band_height, x - radius:x + radius]
                if interior.size and interior.mean() < 0.012:
                    sparse_candidates.append((len(clear), len(clear) / supported, -(adjacent + band_height), x))

    candidates = candidates or sparse_candidates
    if candidates:
        _, _, start, x = max(candidates)
        first = -start - 2 * band_height
        low, high = max(0, first - band_height), max(1, first + 1)
        blank_rows = np.flatnonzero(ink[low:high].mean(axis=1) < 0.012)
        cut = low + int(blank_rows[-1]) if len(blank_rows) else first
        pieces = [("header", 0, 0, scaled_width, cut),
                  ("left", 0, cut, x, scaled_height),
                  ("right", x, cut, scaled_width, scaled_height)]
    else:
        pieces = [("page", 0, 0, scaled_width, scaled_height)]

    regions = []
    for label, l, t, r, b in pieces:
        yy, xx = np.nonzero(ink[t:b, l:r])
        if len(xx) < 12:
            continue
        px0, py0 = max(l, l + int(xx.min()) - 6), max(t, t + int(yy.min()) - 6)
        px1, py1 = min(r, l + int(xx.max()) + 7), min(b, t + int(yy.max()) + 7)
        bbox = (math.floor(px0 * width / scaled_width), math.floor(py0 * height / scaled_height),
                math.ceil(px1 * width / scaled_width), math.ceil(py1 * height / scaled_height))
        regions.append({"region": label, "bbox": bbox})
    return regions or [full]

def clean_ocr_region(raw):
    kept = []
    for line in raw.splitlines():
        line = line.strip()
        if re.fullmatch(r"[_=|\-–—*·•\s]{3,}", line):
            continue
        if not line or (kept and key(line) == key(kept[-1])):
            continue
        kept.append(line)
    return "\n".join(kept)

