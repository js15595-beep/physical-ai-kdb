"""Keep source observations separate from accepted result rows."""
from collections import Counter, defaultdict
import hashlib
import json
import re
from types import SimpleNamespace
from pypdf import PdfReader

import pdfplumber
from kdb_tools.locate import find_quote


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def norm(text):
    return re.sub(r"\s+", "", text).casefold()


def box(page, word):
    return [round(word["x0"], 2), round(page.height-word["bottom"], 2),
            round(word["x1"], 2), round(page.height-word["top"], 2)]


def lines(page):
    rows = []
    for word in sorted(page.extract_words(), key=lambda w: (w["top"], w["x0"])):
        if not rows or abs(word["top"]-rows[-1][0]["top"]) > 2:
            rows.append([])
        rows[-1].append(word)
    return [sorted(words, key=lambda w: w["x0"]) for words in rows]


def observations(page, rows, item):
    """Review-only geometry for flat numeric rows with an immediately associated caption."""
    caption = re.compile(r"^" + re.escape(norm(item.table)) + r"[:.](?!\d)")
    captions = [i for i, row in enumerate(rows) if caption.match(norm("".join(w["text"] for w in row)))]
    if len(captions) != 1:
        return []
    result = []
    for hi, header in enumerate(rows):
        indexes = [j for j,w in enumerate(header) if norm(w["text"]) == norm(item.evaluation_column)]
        if len(indexes) != 1 or not indexes[0]:
            continue
        hi_col = indexes[0]
        section = None
        found = []
        end = hi + 1
        while end < len(rows):
            row = rows[end]
            if len(row) == 1 and len(row[0]["text"]) < 48 and row[0]["text"][0].isalpha():
                section = row[0]["text"]
                end += 1
                continue
            if len(row) != len(header) or not all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?%?",w["text"]) for w in row[1:]):
                break
            if norm(row[hi_col]["text"]) == norm(item.printed_value):
                # Check alignment independently of the ordinal column.
                value = row[hi_col]
                cx = (value["x0"] + value["x1"])/2
                centers = [(w["x0"]+w["x1"])/2 for w in header]
                if min(range(len(header)), key=lambda j: abs(centers[j]-cx)) == hi_col:
                    found.append(dict(page=item.page, table=item.table, section=section,
                        printed_row=row[0]["text"], row_label_matches=norm(row[0]["text"])==norm(item.model_row),
                        header=header[hi_col]["text"], printed_value=value["text"], bbox=box(page,value),
                        header_bbox=box(page,header[hi_col]), row_label_bbox=box(page,row[0]),
                        row_context=[dict(header=h["text"], text=w["text"], bbox=box(page,w))
                                     for h,w in zip(header,row)]))
            end += 1
        if captions[0] in (end, hi-1):
            result.extend(found)
    return result


def seen(condition):
    return bool(re.search(r"\bseen\s*tasks?\b|\btraining (?:tasks?|instructions?)\b", condition, re.I))


def prose_sources(paper, facts, pages):
    names = {f.entity for f in facts if f.kind == "model" and f.entity.strip()}
    yield from (f for f in facts if f.kind == "model")
    if pages and names:
        reader = PdfReader(paper.pdf)
        for page in sorted(pages):
            raw = reader.pages[page-1].extract_text() or ""
            # Mixed bibliography pages already have filtered, verified fact quotes.
            if re.search(r"(?im)^\s*(?:references|bibliography)\s*$", raw):
                continue
            text = " ".join(raw.split())
            for sentence in re.split(r"(?<=[.!?])\s+", text):
                if "%" not in sentence:
                    continue
                for name in names:
                    if name.casefold() in sentence.casefold():
                        yield SimpleNamespace(kind="model", entity=name, page=page, quote=sentence)


def prose_results(doc, facts, tables):
    # Strict positive patterns. Percent improvements and relative comparisons are excluded.
    out = {}
    for fact in facts:
        if fact.kind != "model" or not 1 <= fact.page <= len(doc.pages):
            continue
        model = re.escape(fact.entity)
        prefix = rf"(?<![\w-])(?P<name>{model})(?![\w-])\s+"
        number = r"(?P<value>\d+(?:\.\d+)?)\s*%"
        patterns = [
            prefix + r"(?:can\s+)?(?:perform|performs|completes?)\s+(?P<condition>[^.;:%]{1,120}?)\s+(?:at|with)\s+" + number + r"\s+success rate\b",
            prefix + r"(?:achieves?|reaches?|achieved|reached)\s+(?:an?\s+)?" + number + r"\s+success rate\s+on\s+(?P<condition>[^,.;:%]{1,100})(?=[,.;]|$)",
        ]
        for pattern in patterns:
            for m in re.finditer(pattern, fact.quote, re.I):
                quote = m[0].strip()
                hits = find_quote(doc.pages[fact.page-1], quote)
                if len(hits) != 1 or float(m["value"]) > 100:
                    continue
                matches = []
                for uid, record in tables.items():
                    c = record["candidate"]
                    base_model = re.sub(r"\s*\(ours\)$", "", c["model_row"], flags=re.I)
                    compatible_condition = (norm(m["condition"]) == norm(c["evaluation_column"])
                                            or seen(m["condition"]) and seen(c["evaluation_column"]))
                    if norm(base_model) != norm(fact.entity) or not compatible_condition:
                        continue
                    if c["printed_value"].strip("% ") != m["value"]:
                        continue
                    for obs in record["observations"]:
                        if obs["row_label_matches"]:
                            matches.append(dict(candidate_id=uid,page=c["page"],table=c["table"],bbox=obs["bbox"]))
                entry = dict(model=fact.entity, condition=m["condition"], metric="success rate (%)",
                             value=float(m["value"]), trials=None, page=fact.page, quote=quote,
                             bbox=hits[0], compatible_table_cells=matches, status="candidate")
                out[digest([fact.page, norm(quote)])] = entry
    return out


def collect(root, paper, items, facts, cell_key, save, pages=()):
    path = root / "candidates" / "index.json"
    book = json.loads(path.read_text(encoding="utf8")) if path.exists() else dict(
        paper=paper.arxiv_id,sha256=paper.sha256,coordinates="PDF points, bottom-left",tables={},prose={})
    tables = book["tables"]
    counts = Counter()
    with pdfplumber.open(paper.pdf) as doc:
        by_page = {}
        for item in items:
            candidate = item.model_dump()
            uid = digest(candidate)
            counts[uid] += 1
            if uid in tables:
                continue
            locations = []
            if 1 <= item.page <= len(doc.pages):
                page = doc.pages[item.page-1]
                if item.page not in by_page:
                    by_page[item.page] = lines(page)
                locations = observations(page, by_page[item.page], item)
            tables[uid] = dict(candidate=candidate, group=cell_key(item), observations=locations)
        for uid,n in counts.items():
            tables[uid]["occurrences"] = max(n,tables[uid].get("occurrences",0))
        book["prose"].update(prose_results(doc, prose_sources(paper, facts, pages), tables))
    save(path,book)
    groups = defaultdict(set)
    for uid,record in tables.items():
        groups[record["group"]].add(uid)
    return groups
