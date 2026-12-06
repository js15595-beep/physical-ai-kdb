"""Resolve ontology conditions inside one verified table, without paper-specific aliases."""
from collections import defaultdict
import json
import re
import yaml
from .measurements import norm
from .scoped_tables import text


def metadata(path):
    return yaml.safe_load(path.read_text(encoding="utf-8").split("---", 2)[1])


class Terms:
    def __init__(self, root):
        self.paths = {}
        self.parents = {}
        self.groups = defaultdict(set)
        self.labels = defaultdict(set)
        directory = root / "ontology"
        domains = {"robotics"}
        parents = {p.parent.name: metadata(p).get("extends", []) for p in directory.glob("*/ontology.md")}
        while True:
            children = {name for name, links in parents.items()
                        if any(f"/ontology/{d}/ontology.md" in links for d in domains)}
            if children <= domains:
                break
            domains.update(children)
        for domain in sorted(domains):
            for group in ("tasks", "benchmarks", "embodiments"):
                for path in (directory / domain / group).glob("*.md"):
                    term = metadata(path)
                    if term.get("type") != "Term":
                        continue
                    iri = term["iri"]
                    self.groups[iri].add(group)
                    if group == "benchmarks":
                        self.paths[iri] = "/" + path.relative_to(root).as_posix()
                        self.parents[iri] = term.get("broader") or []
                    for label in [term.get("pref_label"), term.get("title"), *(term.get("alt_labels") or [])]:
                        if label:
                            self.labels[group, norm(label)].add(iri)

    def one(self, group, label):
        hits = self.labels[group, norm(label)]
        if len(hits) == 1:
            return next(iter(hits))


def explicit(terms, layout, item, groups):
    grids = layout.grids.get(norm(item.table), [])
    from .grouped import Grouped
    if len(grids)==1:
        caption = text(grids[0][3])
    else:
        group = Grouped(layout.page).resolve(item)
        if not group:
            return {}
        caption = group["caption"]
    refs = {}
    for field, group in groups.items():
        # Only accept explicit field labels. A passing mention is insufficient.
        matches = list(re.finditer(r"\b" + field + r"\s*[:=]\s*([^,;.\n()]+)", caption, re.I))
        if len(matches) == 1:
            label = matches[0].group(1).strip()
            iri = terms.one(group, label)
            if iri:
                refs[field] = dict(iri=iri, quote=matches[0].group().strip(), page=item.page)
    if not re.search(r"\btask\s*[:=]", caption, re.I) and "task" not in refs:
        iri = terms.one("tasks", item.evaluation_column)
        if iri:
            refs["task"] = dict(iri=iri, quote=item.evaluation_column, page=item.page)
    # A table column can itself name a suite. Require the parent benchmark in the caption.
    suite_label = item.evaluation_column
    parts = [v.strip() for v in suite_label.split("/") if len(norm(v))>=6 and terms.one("benchmarks",v.strip())]
    if len(parts)==1:
        suite_label=parts[0]
    suite = terms.one("benchmarks", suite_label)
    if suite and len(terms.parents.get(suite, [])) == 1 and len(norm(item.evaluation_column)) >= 6:
        parent = terms.parents[suite][0]
        for (group, label), ids in terms.labels.items():
            if group != "benchmarks" or len(ids) != 1:
                continue
            iri = next(iter(ids))
            if parent == terms.paths.get(iri):
                match = re.search(r"(?<![\w-])" + re.escape(label) + r"(?![\w-])", caption, re.I)
                if match and "benchmark" not in refs and "suite" not in refs:
                    refs["benchmark"] = dict(iri=iri, quote=match[0], page=item.page)
                    refs["suite"] = dict(iri=suite, quote=suite_label, page=item.page)
    if "suite" in refs and "benchmark" in refs :
        suite_id = refs["suite"]["iri"]
        benchmark_id = refs["benchmark"]["iri"]
        parents = terms.parents.get(suite_id)
        if suite_id == benchmark_id or (parents and terms.paths[benchmark_id] not in parents):
            return {}
    if "task" not in refs and not re.search(r"\btask\s*[:=]",caption,re.I):
        labels = [t.strip() for t in item.evaluation_column.split("/") if t.strip()]
        matches = [(t,terms.one("tasks",t)) for t in labels if terms.one("tasks",t)]
        if len(matches)==1:
            t,iri=matches[0]
            refs["task"]=dict(iri=iri,quote=t,page=item.page)
    # Repeated labels at different levels cannot establish a unique condition.
    for field in groups:
        if len(re.findall(r"\b" + field + r"\s*[:=]", caption, re.I)) > 1:
            return {}
    return refs


def prior_cells(ctx, paper):
    cells = defaultdict(list)
    if not getattr(ctx, "lake", None):
        return cells
    cursor = ctx.lake.con.execute("SELECT iri, model, task, benchmark, suite, embodiment, "
                                  "value, metric, trials, evidence FROM results")
    names = [c[0] for c in cursor.description]
    for values in cursor.fetchall():
        row = dict(zip(names, values))
        refs = row["evidence"] or []
        if isinstance(refs, str):
            refs = json.loads(refs)
        for ref in refs:
            if ref.get("sha256") == paper.sha256 and "value" in ref and ref.get("bbox"):
                cells[ref["page"], tuple(ref["bbox"])].append(row)
    return cells

