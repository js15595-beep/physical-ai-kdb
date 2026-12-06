"""Exact grouped SR/rank columns and previously reviewed LIBERO protocols."""
import re
from kdb_tools.locate import find_quote


def single(boxes):
    return boxes[0] if len(boxes) == 1 else None


def mid(box):
    return (box[0] + box[2]) / 2


def ranked(page, item):
    if "SR (↑)" not in item.evaluation_column:
        return
    match = re.fullmatch(r"(.+?)\s+(?:/\s*)?SR \(↑\)", item.evaluation_column)
    num = re.fullmatch(r"(\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)%", item.printed_value)
    if not match or not num or not re.fullmatch(r"success rates?(?: \(%\))?", item.metric, re.I):
        return
    if not re.fullmatch(r"Table (?:[IVXL]+|\d+)", item.table, re.I):
        return
    anchor = single(find_quote(page, item.table + ":"))
    row = single(find_quote(page, item.model_row))
    if not row or not anchor or not 0 < anchor[1]-row[1] < 155:
        return
    # Do not span another caption or infer a row group from a nearby table.
    words = [w for w in page.extract_words() if row[1] < page.height-w["bottom"] < anchor[1]-3]
    if any(w["text"].lower() in ("table", "figure", "fig.") for w in words):
        return
    parent = match[1]
    pb = single([b for b in find_quote(page, parent) if row[3] < b[1] < anchor[1]])
    if not pb:
        return
    def leaves(label):
        return sorted(b for b in find_quote(page, label) if 0 < pb[1]-b[1] < 14 and b[1] > row[3])
    rates, ranks = leaves("SR (↑)"), leaves("Rank (↓)")
    if len(rates) < 2 or len(rates) != len(ranks):
        return
    pairs = list(zip(rates, ranks))
    if any(a[2] >= b[0] or abs(a[1]-b[1]) > 2 for a,b in pairs):
        return
    if any(b[2] >= a[0] for b,a in zip(ranks, rates[1:])):
        return
    pair = single([ab for ab in pairs if abs((ab[0][0]+ab[1][2])/2-mid(pb)) < 5])
    if not pair:
        return
    sr, rank = pair
    raw = single([b for b in find_quote(page, item.printed_value)
                  if abs(b[1]-row[1]) < 2 and abs(mid(b)-mid(sr)) < 4
                  and row[2] < b[0] and b[2] < rank[0]])
    if not raw:
        return
    mean = single([b for b in find_quote(page, num[1])
                   if abs(b[0]-raw[0]) < 1 and abs(b[1]-raw[1]) < 1])
    if mean and 0 <= float(num[1]) <= 100:
        return dict(model_bbox=row, headers=[(parent,pb),("SR (↑)",sr)],
                    bbox=mean, whole_bbox=raw, mean=num[1], raw_value=item.printed_value,
                    measurement=("success rate (%)",float(num[1])), anchor=anchor)


def protocol(page, item, cell, catalog, con):
    parent = cell["headers"][0][0]
    if parent not in {"LIBERO-Goal","LIBERO-Object","LIBERO-Long","LIBERO-Spatial"}:
        return
    if item.trials not in (None,500) or item.trials_quote not in (None,"","500 trials","three random seeds with 500 trials"):
        return
    anchor = cell["anchor"]
    caption = "LIBERO Simulation Benchmark Results"
    trials = "three random seeds with 500 trials"
    def inside(label):
        box = single(find_quote(page, label))
        return box and cell["headers"][0][1][3] < box[1] <= anchor[1]+2
    if not all(inside(t) for t in (caption,trials,"success rate (SR) and standard error","across four task suites")):
        return
    area = " ".join(w["text"] for w in page.extract_words()
                    if cell["headers"][0][1][3] < page.height-w["bottom"] <= anchor[1]+2)
    if re.search(r"widowx|aloha|ur5|google robot|gr-1|real.world|modified|custom|embodiment|platform|except",area,re.I):
        return
    if len(re.findall(r"\btrials?\b",area,re.I)) != 1:
        return
    return reviewed_suite(item, cell, catalog, con, parent, caption, trials)


def reviewed_suite(item, cell, catalog, con, parent, caption, trials):
    bench = catalog.one("benchmarks","LIBERO")
    task = catalog.one("tasks",f"LIBERO / {parent} SR (↑)")
    suite = catalog.one("benchmarks","LIBERO / 3 seeds, 500 trials per suite / "+item.model_row)
    if not all((bench,task,suite)):
        return
    # Only reuse unanimous protocol metadata. Never read prior scores or rank.
    rows = con.execute("SELECT DISTINCT benchmark,model,embodiment,trials,metric FROM results WHERE suite = ?",[suite]).fetchall()
    if any(r[3] not in (None, 500) for r in rows) or len({(r[0],r[1],r[2],r[4]) for r in rows}) != 1:
        return
    rows = [r for r in rows if r[3] == 500]
    if len(rows)!=1:
        return
    b, model, arm, count, metric = rows[0]
    if (b,count,metric)!=(bench,500,"success rate (%)") or not arm or not arm.endswith("/embodiments/franka-panda"):
        return
    def ref(iri, label):
        return dict(page=item.page,iri=iri,quote=label)
    cell.update(trials=500,trials_quote=trials,protocol_model=model)
    return dict(task=ref(task,parent),benchmark=ref(bench,caption),
                embodiment=ref(arm,caption),suite=ref(suite,item.model_row))


def flat_libero(page, item, catalog, con):
    # Require the complete protocol, not just a benchmark name or a score.
    col = re.fullmatch(r"(Spatial|Object|Goal|Long)\s*\(↑\)", item.evaluation_column)
    num = re.fullmatch(r"(\d+(?:\.\d+)?)\s*±\s*\d+(?:\.\d+)?%", item.printed_value)
    trials = "3 seeds with 500 episodes each"
    if (not col or not num or float(num[1]) > 100 or item.trials not in (None, 500)
            or item.trials_quote not in (None, "", trials)
            or not re.fullmatch(r"Table \d+", item.table)
            or not re.fullmatch(r"(?:average )?success rate", item.metric, re.I)):
        return
    def unique(label):
        return single(find_quote(page, label))
    caption = "LIBERO benchmark experimental results."
    anchor = unique(item.table + ".")
    bench = unique(caption)
    start = unique("For each task suite (Spatial, Object, Goal, Long), we report the average success")
    end = unique("rate and standard error across " + trials + ".")
    row, header = unique(item.model_row), unique(item.evaluation_column)
    if not all((anchor, bench, start, end, row, header, unique(trials))):
        return
    if not (anchor[2] < bench[0] < bench[2] < start[0]
            and max(abs(b[1]-anchor[1]) for b in (bench,start)) < 2
            and 0 < anchor[1]-end[1] < 16 and abs(end[0]-anchor[0]) < 4
            and anchor[3] < row[1] < row[3] < header[1] < anchor[1]+150):
        return
    labels = [unique(x+" (↑)") for x in ("Average","Spatial","Object","Goal","Long")]
    if not all(labels) or any(abs(b[1]-header[1]) > 2 for b in labels):
        return
    if any(a[2] >= b[0] for a,b in zip(labels,labels[1:])) or row[2] >= labels[0][0]:
        return
    words = [w["text"] for w in page.extract_words()
             if anchor[3] < page.height-w["bottom"] < header[1]+20]
    if re.search(r"table|figure|modified|custom|except|real.world|widowx|aloha|ur5|platform|embodiment", " ".join(words), re.I):
        return
    raw = single([b for b in find_quote(page,item.printed_value)
                  if abs(b[1]-row[1]) < 2 and abs(mid(b)-mid(header)) < 4
                  and all(not (b[0] <= mid(h) <= b[2]) for h in labels if h!=header)])
    if not raw:
        return
    mean = single([b for b in find_quote(page,num[1])
                   if abs(b[0]-raw[0]) < 1 and abs(b[1]-raw[1]) < 1])
    if not mean:
        return
    cell = dict(model_bbox=row, headers=[(item.evaluation_column,header)], bbox=mean,
                whole_bbox=raw, raw_value=item.printed_value, mean=num[1],
                measurement=("success rate (%)",float(num[1])), anchor=anchor)
    refs = reviewed_suite(item,cell,catalog,con,"LIBERO-"+col[1],caption,trials)
    if refs:
        refs["task"]["quote"] = item.evaluation_column
        return cell, refs
