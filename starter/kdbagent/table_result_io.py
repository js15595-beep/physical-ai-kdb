"""Ground table candidates and use reviewed experimental conditions for result writes."""
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import pdfplumber
from .ranked_results import ranked, protocol, flat_libero
from .review_index import ReviewIndex, is_figure
from .condition_lookup import Terms, explicit, prior_cells
from .scoped_tables import ScopedTables
from .grouped import Grouped
from .table_checks import classify, series, norm
from .measurements import collect, digest
from kdb_tools.actions.objects import RegisterMedia, UpsertObjects
from kdb_tools.annotate import highlight
from kdb_tools.locate import find_quote
from kdb_tools.seed import already_highlighted

GROUPS = {"task": "tasks", "benchmark": "benchmarks", "suite": "benchmarks",
          "embodiment": "embodiments"}


def key(text):
    return " ".join(text.casefold().split())


def cell_key(item):
    fields = [item.page, key(item.table), key(item.model_row), key(item.evaluation_column)]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()


def save(path, obj):
    data = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


class Deferred(ValueError):
    pass


def grounded_row(ctx, paper, doc, item, conditions, tools, aliases=None, located=None, catalog=None):
    def evidence(page, text):
        if not isinstance(page, int) or not 1 <= page <= len(doc.pages) or not text:
            raise Deferred("missing evidence page or text")
        hits = find_quote(doc.pages[page - 1], text)
        if len(hits) != 1:
            raise Deferred(f"ambiguous or missing quote on page {page}: {text}")
        return {"page": page, "quote": text, "bbox": hits[0], "sha256": paper.sha256}

    # A flat header needs one directly locatable label on each axis.
    # Closely stacked text above the column may be a spanning parent header.
    if located:
        def at(label, bbox):
            return dict(page=item.page, quote=label, bbox=bbox, sha256=paper.sha256)
        row_label = at(item.model_row, located["model_bbox"])
        col_label = at(*located["headers"][-1]) if located.get("headers") else at(item.evaluation_column, located["task_bbox"])
        hits = [located["bbox"]]
    else:
        try:
            row_label = evidence(item.page, item.model_row)
            col_label = evidence(item.page, item.evaluation_column)
            row_box, col_box = row_label["bbox"], col_label["bbox"]
            page = doc.pages[item.page - 1]
            hits = [box for box in find_quote(page, item.printed_value)
                    if row_box[1] <= (box[1] + box[3]) / 2 <= row_box[3]
                    and col_box[0] <= (box[0] + box[2]) / 2 <= col_box[2]
                    and box[3] < col_box[1] and box[0] > row_box[2]]
            if len(hits) != 1:
                raise Deferred("could not verify a unique row/column intersection")
        except Deferred as exc:
            raise Deferred(f"unverified configuration row or complete column header: {exc}") from exc
        words = page.extract_words()
        # locate.find_quote uses a bottom-origin bbox; pdfplumber words use top-origin.
        top = page.height - col_box[3]
        for word in words:
            if (word["x1"] >= col_box[0] and word["x0"] <= col_box[2]
                    and 0 <= top - word["bottom"] <= 1.5 * (col_box[3] - col_box[1])):
                raise Deferred("possible multi-level column header: parent and leaf not verified")
    missing = [field for field in GROUPS if not conditions.get(field)]
    if missing:
        raise Deferred("missing reviewed conditions: " + ", ".join(missing))
    terms = {}
    sources = []
    for field, group in GROUPS.items():
        ref = conditions[field]
        iri = ref["iri"]
        if catalog is None:
            catalog = Terms(ctx.root)
        if catalog.groups.get(iri) != {group}:
            raise Deferred(f"unknown or conflicting term for {field}: {iri}")
        terms[field] = iri
        # A verified header can locate an exact task or suite even when the
        # same word occurs in another table. Never resolve by proximity alone.
        matches = [at(t, b) for t, b in (located or {}).get("headers", [])
                   if ref["page"] == item.page and t == ref["quote"]
                   and field in ("task", "suite")]
        if len(matches) > 1:
            raise Deferred("multiple matching condition headers")
        sources.append(matches[0] if matches else evidence(ref["page"], ref["quote"]))

    parent = catalog.parents.get(terms["suite"])
    if terms["suite"]==terms["benchmark"] or (parent and catalog.paths.get(terms["benchmark"]) not in parent):
        raise Deferred("suite and benchmark do not agree")
    model = re.sub(r"\s*\(ours\)$", "", item.model_row, flags=re.I).strip()
    model = (aliases or {}).get(model.casefold(), model)
    model_iri = ctx.iri_base + "models/" + quote(model.casefold(), safe="")
    if located and "protocol_model" in located:
        canonical = re.sub(r" (fine-tuned|from scratch)$", "", item.model_row, flags=re.I)
        expected = ctx.iri_base + "models/" + quote(canonical.casefold(), safe="")
        if located["protocol_model"] != expected or (model != item.model_row and model_iri != expected):
            raise Deferred("reviewed protocol conflicts with model")
        model_iri = expected
    if not tools.get_object(model_iri):
        raise Deferred("missing model: " + model)
    measurement = (located or {}).get("measurement")
    if located and located.get("headers") and not measurement:
        raise Deferred("unverified grouped metric, unit or uncertainty")
    if measurement:
        metric, value = measurement
    else:
        metric = "success rate (%)"
        if not (located and "percent_value" in located) and not re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)\s*%", item.printed_value.strip()):
            raise Deferred("unhandled numeric format")
        if key(item.metric) not in {"success rate", "success rates", "success rate (%)"}:
            raise Deferred("unhandled metric")
        value = located["percent_value"] if located and "percent_value" in located else float(item.printed_value.strip().rstrip("%"))
    if metric == "success rate (%)" and not 0 <= value <= 100:
        raise Deferred("success percentage outside 0 to 100")
    if located and "trials" not in located:
        raise Deferred("trial count not verified in this table caption")
    if located and "trials" in located:
        item = item.model_copy(update={k:located[k] for k in ("trials","trials_quote")})
    if not item.trials or item.trials < 1 or not re.search(rf"(?<!\d){item.trials}(?!\d)", item.trials_quote or ""):
        raise Deferred("unconfirmed trial count")
    trials_ref = at(item.trials_quote, located["trials_bbox"]) if located and "trials_bbox" in located else evidence(item.page, item.trials_quote)
    value_ref = {"page": item.page, "value": (located or {}).get("mean", item.printed_value), "sha256": paper.sha256, "bbox": hits[0]}
    refs = []
    hierarchy = [at(t,b) for t,b in (located or {}).get("headers", [])]
    if located and "whole_bbox" in located:
        hierarchy.append(at(located["raw_value"],located["whole_bbox"]))
    for ref in [value_ref, row_label, col_label, trials_ref, *hierarchy, *sources]:
        if ref not in refs:
            refs.append(ref)
    return {"iri": ctx.iri_base + f"results/{paper.arxiv_id}-{cell_key(item)}",
            "title": f"{item.model_row} on {item.evaluation_column} ({item.table})",
            "model": model_iri, **terms, "trials": item.trials, "trials_reported": True,
            "value": value, "metric": metric, "evidence": refs}


def process_tables(ctx, paper, items, tools, aliases=None, facts=(), pages=()):
    changed = []
    if not items and not facts:
        return changed
    root = ctx.root.parent / "result_reviews" / paper.arxiv_id / paper.sha256
    groups = collect(root, paper, items, facts, cell_key, save, pages)
    with pdfplumber.open(paper.pdf) as doc:
        review_indexes = {}
        layouts = {}
        grouped = {}
        series_by_page = {}
        catalog = Terms(ctx.root)
        existing = prior_cells(ctx, paper)
        for item in items:
            path = root / (cell_key(item) + ".json")
            record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            uid = digest(item.model_dump())
            legacy = record.get("candidate")
            ambiguous = len(groups[cell_key(item)]) > 1 or (legacy and digest(legacy) != uid)
            if ambiguous:
                # Old approvals have only a label key. Keep them intact for manual reconciliation.
                path = root / "variants" / (uid + ".json")
                record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            conditions = record.get("conditions", {})
            record.update(paper=paper.arxiv_id, sha256=paper.sha256, candidate=item.model_dump(), conditions=conditions)
            record.pop("review_context", None)
            info = classify(item)
            record.pop("subcolumns", None)
            record["value_details"] = info
            located = None
            if 1 <= item.page <= len(doc.pages):
                if item.page not in layouts:
                    layouts[item.page] = ScopedTables(doc.pages[item.page-1])
                    grouped[item.page] = Grouped(doc.pages[item.page-1])
                    series_by_page[item.page] = series(doc.pages[item.page-1])
                key_parts = (norm(item.table), norm(item.model_row), norm(item.evaluation_column))
                options = series_by_page[item.page].get(key_parts)
                if options:
                    record["subcolumns"] = options
                group = grouped[item.page]
                is_grouped = re.sub(r"\s+", "", item.table.casefold()) in group.tables
                located = group.resolve(item) if is_grouped else layouts[item.page].resolve(item)
            ranked_refs = None
            if not located and item.page in layouts and not ambiguous and not record.get("subcolumns"):
                page = doc.pages[item.page-1]
                candidate = ranked(page, item)
                if candidate:
                    ranked_refs = protocol(page, item, candidate, catalog, ctx.lake.con)
                    if ranked_refs:
                        located = candidate
                if not located and not is_grouped and not layouts[item.page].grids.get(norm(item.table)):
                    fallback = flat_libero(page, item, catalog, ctx.lake.con)
                    if fallback:
                        located, ranked_refs = fallback
            if located:
                record["verified_cell"] = located
            else:
                record.pop("verified_cell", None)
            try:
                if is_figure(item.table):
                    raise Deferred("figure requires task, legend and unit review; do not infer a percentage")
                if info.get("kind") == "configuration":
                    raise Deferred("configuration or training metadata; exclude from performance results")
                if info.get("kind") == "paired":
                    raise Deferred("paired values require explicit variant mapping")
                if record.get("subcolumns"):
                    raise Deferred("multiple physical subcolumns; review each condition separately")
                if located is None and item.page in layouts and is_grouped:
                    raise Deferred("need unique full row group, parent and leaf inside this table")
                if located is None and item.page in layouts and re.sub(r"\s+", "", item.table.casefold()) in layouts[item.page].grids:
                    raise Deferred("could not verify a unique cell inside the named table")
                if ambiguous:
                    raise Deferred("label shared by multiple candidates; review configuration and physical cell")
                if located:
                    if ranked_refs:
                        if any(conditions[k]["iri"] != v["iri"] for k,v in ranked_refs.items() if k in conditions):
                            raise Deferred("reviewed conditions conflict with protocol")
                        conditions = {**ranked_refs, **conditions}
                    prior = existing.get((item.page,tuple(located["bbox"])), [])
                    if prior:
                        name = re.sub(r"\s*\(ours\)$", "", item.model_row, flags=re.I).strip()
                        name = (aliases or {}).get(name.casefold(), name)
                        iri = ctx.iri_base + "models/" + quote(name.casefold(), safe="")
                        if ranked_refs:
                            base_name = re.sub(r" (fine-tuned|from scratch)$", "", item.model_row, flags=re.I)
                            iri = ctx.iri_base + "models/" + quote(base_name.casefold(),safe="")
                            if iri != located["protocol_model"]:
                                raise Deferred("conflicting protocol model")
                        percent = located.get("percent_value")
                        if percent is None and not located.get("measurement") and item.printed_value.strip().endswith("%"):
                            raw = item.printed_value.strip()[:-1]
                            if not re.fullmatch(r"(?:\d+(?:\.\d+)?|\.\d+)", raw):
                                raise Deferred("non-scalar percent on replay")
                            percent = float(raw)
                        old = prior[0]
                        parsed = located.get("measurement")
                        if parsed:
                            metric,percent=parsed
                        elif located.get("headers") or key(item.metric) not in {"success rate","success rates","success rate (%)"}:
                            raise Deferred("unverified metric on replay")
                        else:
                            metric="success rate (%)"
                        if (len(prior)!=1 or old["model"]!=iri or old["value"]!=percent
                                or old["metric"]!=metric
                                or old["trials"] != located.get("trials")
                                or any(old.get(k) != v.get("iri") for k,v in conditions.items())):
                            raise Deferred("conflict with stored measurement at this PDF position")
                        record.update(status="stored", reason=None, result_iri=old["iri"])
                        save(path, record)
                        continue
                    suggestions = ranked_refs or explicit(catalog, layouts[item.page], item, GROUPS)
                    record["matched_conditions"] = suggestions
                    if any(conditions[k]["iri"] != v["iri"] for k,v in suggestions.items() if k in conditions):
                        raise Deferred("caption conflicts with reviewed conditions")
                    conditions = {**suggestions, **conditions}
                row = grounded_row(ctx, paper, doc, item, conditions, tools, aliases, located, catalog)
                if existing.get((item.page,tuple(row["evidence"][0]["bbox"]))):
                    raise Deferred("position already used by a stored measurement")
                params = {"class_iri": "https://kdb.aegean.ai/vla/classes/result", "rows": [row]}
                action = UpsertObjects()
                plan = action.dry_run(ctx, params)
                if any(edit.op != "insert" for edit in plan.row_edits):
                    raise Deferred("existing result differs; review before changing it")
                marked = ctx.root / "annotated" / paper.pdf.name
                marks = [(r["page"], r.get("quote") or r["value"], "Table result", r["bbox"])
                         for r in row["evidence"] if not already_highlighted(marked, r["page"], r["bbox"])]
                if marks and not all(highlight(paper.pdf, marked, marks)):
                    raise Deferred("highlight did not match verified boxes")
                RegisterMedia().submit(ctx, {"path": f"annotated/{paper.pdf.name}",
                    "origin": "highlights by kdb ingest", "annotates": paper.sha256})
                plan = action.dry_run(ctx, params)
                if plan.row_edits:
                    if [e.op for e in plan.row_edits] != ["insert"]:
                        raise Deferred("result changed during processing")
                    action.submit(ctx, params, plan)
                    changed.append("results/" + row["iri"])
                existing[item.page,tuple(row["evidence"][0]["bbox"])].append(row)
                record.update(status="stored", reason=None, result_iri=row["iri"])
            except Deferred as exc:
                record.update(status="deferred", reason=str(exc))
                if item.page in layouts and info.get("kind") != "configuration":
                    if item.page not in review_indexes:
                        review_indexes[item.page] = ReviewIndex(doc.pages[item.page-1])
                    record["review_context"] = review_indexes[item.page].context(item)
                print(f"Deferred {item.table}, {item.evaluation_column}: {exc}")
            save(path, record)
    return changed
