"""Resolve flat numeric grids attached to a printed table caption."""
import re
from functools import cached_property
from kdb_tools.locate import find_quote
from .measurements import lines, norm, box


def text(row):
    return " ".join(w["text"] for w in row)


class ScopedTables:
    def __init__(self, page):
        self.page = page

    @cached_property
    def grids(self):
        rows = lines(self.page)
        grids = {}
        for hi, header in enumerate(rows):
            axis = norm(header[0]["text"])
            if axis not in {"task", "tasks", "model", "models", "method", "methods"} or len(header) < 2:
                continue
            n = len(header)-1
            cells = []
            end = hi+1
            while end < len(rows):
                row = rows[end]
                if len(row) <= n or not all(re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)%?", w["text"]) for w in row[-n:]):
                    break
                cells.append((row[:-n],row[-n:]))
                end += 1
            if not cells:
                continue
            # Some tables put symbol definitions between the last data row and caption.
            while end < len(rows) and rows[end][0]["text"].startswith(("*","∗","†","‡")):
                end += 1
            if end == len(rows):
                continue
            m = re.match(r"^table\s*([0-9]+|[ivxlcdm]+)(?=\s|[:.(])",text(rows[end]),re.I)
            if not m:
                continue
            caption = list(rows[end])
            for idx in range(end+1,len(rows)):
                if rows[idx][0]["top"] - rows[idx-1][0]["bottom"] > 7 or re.match(r"^(?:table|fig|task\b|models?\b)", text(rows[idx]),re.I):
                    break
                caption.extend(rows[idx])
            grids.setdefault("table"+m[1].lower(),[]).append((axis,header[1:],cells,caption))
        return grids

    def resolve(self,item):
        grids = self.grids.get(norm(item.table),[])
        if len(grids)!=1:
            return None
        axis,headers,rows,caption = grids[0]
        task_rows = axis in {"task","tasks"}
        row_text, col_text = (item.evaluation_column,item.model_row) if task_rows else (item.model_row,item.evaluation_column)
        matches = [(i,h) for i,h in enumerate(headers) if norm(h["text"])==norm(col_text)]
        row_hits = [(label,cells) for label,cells in rows if norm(text(label)).rstrip("∗*†‡")==norm(row_text).rstrip("∗*†‡")]
        if len(row_hits)!=1 or len(matches)!=1:
            return None
        i,h = matches[0]
        label,cells = row_hits[0]
        w=cells[i]
        cx=(w["x0"]+w["x1"])/2
        if not h["x0"]<=cx<=h["x1"] or norm(w["text"])!=norm(item.printed_value):
            return None
        label_box=[min(x["x0"] for x in label),min(x["top"] for x in label),max(x["x1"] for x in label),max(x["bottom"] for x in label)]
        rb=box(self.page,dict(zip(("x0","top","x1","bottom"),label_box)))
        out=dict(orientation="tasks_in_rows" if task_rows else "models_in_rows",raw_value=w["text"],bbox=box(self.page,w),
                 model_bbox=box(self.page,h) if task_rows else rb, task_bbox=rb if task_rows else box(self.page,h))
        # Recover only an explicit per-task success-rate statement in this caption.
        # Aggregate cells and training/global counts have different denominators.
        counts=re.findall(r"successratesareaveragedover(\d+)trials\.",norm(text(caption)))
        if len(counts)!=1 or re.search(r"\b(?:avg|average|overall|mean|aggregate|total)\b",item.evaluation_column,re.I):
            return out
        count=int(counts[0])
        q=f"Success rates are averaged over {count} trials."
        top=min(x["top"] for x in caption)
        bottom=max(x["bottom"] for x in caption)
        hits=[b for b in find_quote(self.page,q) if self.page.height-bottom-0.1<=b[1] and b[3]<=self.page.height-top+0.1]
        if len(hits)!=1 or count<=0 or item.trials not in (None,count):
            return out
        out.update(trials=count,trials_quote=q,trials_bbox=hits[0])
        fractions=[v["text"] for _,vs in rows for v in vs]
        if norm(item.metric) in {"successrate","successrates"} and all(re.fullmatch(r"(?:0?\.\d+|1\.0+|[01])",v) for v in fractions) and any("." in v for v in fractions):
            out.update(unit="fraction",metric="success rate",percent_value=round(100*float(w["text"]),10))
        return out
