"""Table safeguards. A reconstructed subcolumn is a review hint, never an approval."""
import re
from .measurements import norm, box

NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
PAIR = re.compile(rf"({NUM})\s*(±|\+/-|/)\s*({NUM})(%?)")
SETTING = re.compile(
    r"(?:batch size|learning rate(?: for (?:backbone|head))?|weight decay|"
    r"warm[- ]?up steps|mixed precision|optimizer|training steps|"
    r"large model|large multi[- ]robot data|modeling|dimensionality|"
    r"hyper[- ]?parameter(?: value)?|trainable params|total params|parameter count|epochs)", re.I
)


def classify(item):
    labels = (item.model_row, item.evaluation_column, item.metric)
    if any(SETTING.fullmatch(" ".join(t.split())) for t in labels if t):
        return {"kind": "configuration"}
    m = PAIR.fullmatch(item.printed_value.strip())
    if not m:
        return {}
    return {"kind": "paired" if m[2] == "/" else "uncertainty",
            "first": m[1], "second": m[3], "unit": m[4]}


def join_words(words, text):
    return dict(text=text, x0=words[0]["x0"], x1=words[-1]["x1"],
                top=min(w["top"] for w in words), bottom=max(w["bottom"] for w in words))


def merge_errors(words):
    """Merge only tightly typeset numeric ± numeric sequences on the same line."""
    out = []
    i = 0
    while i < len(words):
        a = words[i:i+3]
        if (len(a) == 3 and a[1]["text"] in ("±", "+/-")
                and re.fullmatch(NUM, a[0]["text"]) and re.fullmatch(NUM + "%?", a[2]["text"])
                and all(0 <= u["x0"]-v["x1"] <= 5 and abs(u["bottom"]-v["bottom"]) <= 2
                        for v, u in zip(a, a[1:]))):
            out.append(join_words(a, "".join(w["text"] for w in a)))
            i += 3
        else:
            out.append(words[i])
            i += 1
    return out


def series(page):
    """Find repeated numeric blocks under an explicit 'task: A | B | C' legend."""
    rows = []
    for w in sorted(page.extract_words(x_tolerance=1), key=lambda w: (w["top"], w["x0"])):
        if not rows or abs(w["top"]-rows[-1][0]["top"]) > 2:
            rows.append([])
        rows[-1].append(w)
    for line in rows:
        line.sort(key=lambda w: w["x0"])
    table = None
    found = {}
    for i,line in enumerate(rows[:-2]):
        text = " ".join(w["text"] for w in line)
        cap = re.match(r"^Table\s+(\d+|[IVXLCDM]+)[:.]", text, re.I)
        if cap:
            table = "table"+cap[1].lower()
        if not table or "|" not in text or ":" not in text:
            continue
        title, rest = text.split(":", 1)
        labels = [x.strip() for x in rest.split("|")]
        if not 2 <= len(labels) <= 8 or not all(labels) or len(set(map(norm, labels))) != len(labels):
            continue
        header = rows[i+1]
        if header[0]["top"]-line[0]["bottom"] > 16:
            continue
        previous = header
        for row in rows[i+2:]:
            if row[0]["top"]-previous[0]["bottom"] > 14:
                break
            previous = row
            first = next((j for j,w in enumerate(row) if re.fullmatch(NUM+"%?",w["text"])), 0)
            values = row[first:]
            size = len(labels)
            if (not first or len(values) < 2*size or len(values)%size
                    or not all(re.fullmatch(NUM+"%?",w["text"]) for w in values)):
                break
            groups = [values[j:j+size] for j in range(0,len(values),size)]
            centers = [(g[0]["x0"]+g[-1]["x1"])/2 for g in groups]
            blocks = [[] for g in groups]
            for word in header:
                x = (word["x0"]+word["x1"])/2
                blocks[min(range(len(groups)),key=lambda j: abs(centers[j]-x))].append(word)
            if any(not b or abs((b[0]["x0"]+b[-1]["x1"])/2-c)>6 for b,c in zip(blocks,centers)):
                continue
            model = " ".join(w["text"] for w in row[:first])
            for block,group in zip(blocks,groups):
                stage = " ".join(w["text"] for w in block)
                key = (table,norm(model),norm(stage))
                found.setdefault(key,[]).append(dict(
                    legend=text, header=stage, model=model, task=title,
                    legend_bbox=box(page,join_words(line,text)),
                    header_bbox=box(page,join_words(block,stage)),
                    model_bbox=box(page,join_words(row[:first],model)),
                    cells=[dict(condition=l, printed_value=w["text"],bbox=box(page,w))
                           for l,w in zip(labels,group)]))
    return found
