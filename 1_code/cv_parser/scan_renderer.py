import unicodedata
from pathlib import Path
import matplotlib
import pymupdf

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts/ttf"
FONT_FILES = {False: FONT_DIR / "DejaVuSans.ttf", True: FONT_DIR / "DejaVuSans-Bold.ttf"}
FONT_NAMES = {False: "CVRegular", True: "CVBold"}
FONTS = {bold: pymupdf.Font(fontfile=str(path)) for bold, path in FONT_FILES.items()}
LANGS = ("en",)
DPI = 150
WIDTH, HEIGHT = 595, 842
MARGIN = 36
TOP = 112
BOTTOM = HEIGHT - MARGIN
INK, ACCENT = (0.1, 0.14, 0.18), (0.08, 0.27, 0.42)
TITLES = {
    "professional_summary": ("SUMMARY", "GIỚI THIỆU"), "skills": ("SKILLS", "KỸ NĂNG"),
    "experience": ("EXPERIENCE", "KINH NGHIỆM LÀM VIỆC"), "education": ("EDUCATION", "HỌC VẤN"),
    "projects": ("PROJECTS", "DỰ ÁN"), "certifications": ("CERTIFICATIONS", "CHỨNG CHỈ"),
    "languages": ("LANGUAGES", "NGOẠI NGỮ"),
}
ORDER = {
    "classic": (tuple(TITLES),),
    "two_column": (("professional_summary", "experience", "projects"),
                   ("skills", "education", "certifications", "languages")),
    "sidebar": (("skills", "education", "certifications", "languages"),
                ("professional_summary", "experience", "projects")),
}


def date_range(item, task):
    start, end = item["start_date"], item["end_date"]
    if not start:
        return end
    if not end:
        end = "Present" if task == "en" else "Hiện tại"
    return f"{start} – {end}"


def entries(target, field, task):
    value = target[field]
    if not value:
        return []
    if field == "professional_summary":
        return [[(value, False)]]
    if field == "experience":
        return [[(" — ".join(filter(None, (record["title"], record["company"]))), True),
                 (date_range(record, task), False), (record["description"], False)] for record in value]
    if field == "education":
        return [[(record["school"], True), (" — ".join(filter(None, (record["degree"], record["major"]))), False),
                 (date_range(record, task), False)] for record in value]
    if field in ("skills", "languages"):
        return [[(", ".join(value), False)]]
    return [[(item, False)] for item in value]


def wrapping(text, size, bold, width):
    text = unicodedata.normalize("NFC", text)
    font = FONTS[bold]
    lines = []
    current = ""
    for word in text.split():
        joined = f"{current} {word}" if current else word
        if font.text_length(joined, fontsize=size) <= width:
            current = joined
            continue
        if not current:
            raise OverflowError(f"Word does not fit the PDF column: {word}")
        lines.append(current)
        current = word
    if current:
        if font.text_length(current, fontsize=size) > width:
            raise OverflowError(f"Word does not fit the PDF column: {current}")
        lines.append(current)
    return lines


def column_blocks(gold, fields, size, width):
    blocks = []
    for field in fields:
        variants = [entries(gold[task], field, task) for task in LANGS]
        for (en,) in zip(*variants, strict=True):
            bands = []
            for (left,) in zip(en, strict=True):
                lines = [wrapping(text, size, bold, width) if text else [] for text, bold in (left,)]
                if any(lines):
                    bands.append((lines, left[1]))
            blocks.append((field, bands))
    return blocks


def height(block, size):
    return size * 1.26 * sum(max(map(len, lines)) for lines, _ in block[1]) + 6


def column_height(blocks, size):
    previous = None
    total = 0
    for block in blocks:
        if block[0] != previous:
            total += 21
            previous = block[0]
        total += height(block, size)
    return total


def paginate(blocks, page_count, size):
    if page_count == 1:
        return [blocks] if column_height(blocks, size) <= BOTTOM - TOP else None
    if page_count != 2:
        raise ValueError(f"Unsupported pinned-test page count: {page_count}")
    capacity = BOTTOM - TOP
    cuts = []
    for index in range(len(blocks) + 1):
        first = column_height(blocks[:index], size)
        second = column_height(blocks[index:], size)
        if first <= capacity and second <= capacity:
            cuts.append((abs(first - second) + (0 if 0 < index < len(blocks) else capacity), index))
    if cuts:
        cut = min(cuts)[1]
        return [blocks[:cut], blocks[cut:]]
    return None


def geometry(pair):
    widths = {"classic": (523,), "two_column": (295, 204), "sidebar": (171, 328)}[pair["layout"]]
    for size in (10.8, 10.4, 10, 9.6, 9.2, 8.8, 8.4):
        try:
            columns = [paginate(column_blocks(pair["gold"], fields, size, width), pair["pages"], size)
                       for fields, width in zip(ORDER[pair["layout"]], widths, strict=True)]
        except OverflowError:
            continue
        if all(column is not None for column in columns):
            return size, widths, columns
    raise ValueError(f"No shared layout fits {pair['id']}.")


def draw_text(page, x, y, text, size, bold=False, color=INK):
    page.insert_text((x, y), unicodedata.normalize("NFC", text), fontsize=size,
                     fontname=FONT_NAMES[bold], color=color)


def draw_header(page, target, task):
    draw_text(page, MARGIN, 55, target["full_name"], 23, True)
    draw_text(page, MARGIN, 77, f"{target['email']}   |   {target['phone']}", 10.4)
    address = "Address" if task == "en" else "Địa chỉ"
    draw_text(page, MARGIN, 93, f"{address}: {target['address']}", 10.4)
    page.draw_line((MARGIN, 101), (WIDTH - MARGIN, 101), color=ACCENT, width=1)


def draw_column(page, x, y, blocks, size, lang_index):
    last = None
    expected = []
    for block in blocks:
        field, bands = block
        if field != last:
            heading = TITLES[field][lang_index]
            draw_text(page, x, y + 12, heading, 11.2, True, ACCENT)
            expected.append(heading)
            y += 21
            last = field
        for lines, bold in bands:
            for line_number, line in enumerate(lines[lang_index]):
                draw_text(page, x, y + size + line_number * size * 1.26, line, size, bold)
                expected.append(line)
            y += max(map(len, lines)) * size * 1.26
        y += 6
    return expected


def as_scan(pair, config, lang_index):
    size, widths, columns = config
    task = LANGS[lang_index]
    target = pair["gold"][task]
    with pymupdf.open() as vector, pymupdf.open() as scan:
        for page_no in range(pair["pages"]):
            page = vector.new_page(width=WIDTH, height=HEIGHT)
            for bold, font in FONT_FILES.items():
                page.insert_font(fontname=FONT_NAMES[bold], fontfile=str(font))
            if page_no == 0:
                draw_header(page, target, task)
            x = MARGIN
            rendered = []
            for width, pages in zip(widths, columns, strict=True):
                rendered.extend(draw_column(page, x, TOP if page_no == 0 else 43, pages[page_no], size, lang_index))
                x += width + 24
            extracted = unicodedata.normalize("NFC", page.get_text())
            for line in rendered:
                if line not in extracted:
                    raise ValueError(f"Lost text in {pair['id']}/{task}: {line}")
            if page_no == 0 and any(target[field] not in extracted for field in ("full_name", "email", "phone", "address")):
                raise ValueError(f"Lost contact information in {pair['id']}/{task}.")
            pixmap = page.get_pixmap(dpi=DPI, alpha=False)
            output_page = scan.new_page(width=WIDTH, height=HEIGHT)
            output_page.insert_image(output_page.rect, stream=pixmap.tobytes("jpeg", jpg_quality=92))
        return scan.tobytes(garbage=4, deflate=True)

