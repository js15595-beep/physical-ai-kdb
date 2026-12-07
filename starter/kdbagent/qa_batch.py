"""Read-only caches scoped to one question and balanced multi-paper retrieval."""
import json
import re
from functools import cached_property

from kdb_tools.tools import KdbTools
from .qa_lookup import norm, ranked


class QuestionTools(KdbTools):
    @cached_property
    def ontology_snapshot(self):
        return super()._ontology()

    def _ontology(self):
        return self.ontology_snapshot

    @cached_property
    def objects(self):
        return {}

    def get_object(self, iri):
        if iri not in self.objects:
            self.objects[iri] = super().get_object(iri)
        return self.objects[iri]


def compare(con, question, papers, limit):
    from .qa_scope import accepts
    sources, label = limit
    names = {sha: pid for _, pid, sha in papers if sha in sources}
    if not names:
        return []
    text = norm(re.sub(r"\b\d{4}\.\d{4,5}\b", "", question))
    stop = set("the and each paper papers in english compare original for page cite what are of on to how do a is an".split())
    words = [w for w in text.split() if w not in stop]
    groups = {sha: [] for sha in sorted(names, key=names.get)}
    hits = ranked(con, words, scoped=True, all_hits=True)
    tables = {}
    for hit in hits:
        tables.setdefault(hit["table"], []).append(hit["row"]["iri"])
    raw = {}
    for table, keys in tables.items():
        if "evidence" not in {c[0] for c in con.execute(f"describe {table}").fetchall()}:
            continue
        # Table names come from the fixed list in ranked().
        for key, value in con.execute(
            f"SELECT iri,evidence FROM {table} WHERE iri IN (SELECT unnest(?))", [keys]
        ).fetchall():
            raw[table, key] = value
    if re.search(r"\b(train\w*|pretrain\w*|dataset\w*|tuning)\b", text):
        if ("trained_on",) in con.execute("show tables").fetchall():
            links = []
            for key, model, dataset, role, value in con.execute(
                "SELECT iri,model,dataset,role,evidence FROM trained_on ORDER BY iri"
            ).fetchall():
                if set(words).intersection(norm(f"{model} {dataset}").split()):
                    raw["trained_on", key] = value
                    links.append(dict(table="trained_on", row=dict(iri=key, model=model, dataset=dataset, role=role)))
            terms = set(words)
            links.sort(key=lambda h: -len(terms.intersection(
                norm(h["row"]["model"] + " " + h["row"]["dataset"]).split())))
            hits = links + hits
    for hit in hits:
        row = hit["row"]
        value = raw.get((hit["table"], row["iri"]))
        entries = json.loads(value) if isinstance(value, str) else value
        refs = {}
        for i, e in enumerate(entries or []):
            sha = e.get("sha256")
            if sha in groups and len(groups[sha]) < 3:
                refs.setdefault(sha, []).append((i, e))
        for sha, pairs in refs.items():
            if not accepts((sha, label), row, [e for _, e in pairs]):
                continue
            evidence = [dict(index=i, page=e.get("page"), excerpt=str(e.get("quote") or e.get("value"))[:210])
                        for i, e in pairs[:5]]
            groups[sha].append(dict(paper=names[sha], table=hit["table"], row=row, evidence=evidence))
        if all(len(g) == 3 for g in groups.values()):
            break
    return [g[i] for i in range(3) for g in groups.values() if i < len(g)][:8]

