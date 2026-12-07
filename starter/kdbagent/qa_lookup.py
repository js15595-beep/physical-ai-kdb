"""Read-only retrieval. Candidate ranks are never evidence."""
import json
import re
import unicodedata
from urllib.parse import unquote


def norm(value):
    text = unicodedata.normalize("NFKC", unquote(str(value))).casefold().replace("π", "pi")
    return " ".join(re.findall(r"[^\W_]+", text))


def training(con, name):
    rows = con.execute("""
        SELECT l.iri,m.title,m.aliases,d.title,d.aliases,l.role,l.evidence,l.model,l.dataset
        FROM trained_on l JOIN models m ON l.model=m.iri JOIN datasets d ON d.iri=l.dataset
        ORDER BY m.title,d.title,l.role,l.iri
    """).fetchall()
    papers = dict(con.execute("select media, arxiv_id from papers").fetchall())
    matches = []
    key = norm(name).replace(" ", "")
    for iri, model, ma, dataset, da, role, ev, mid, did in rows:
        aliases = [model, dataset, mid.split("/")[-1], did.split("/")[-1]]
        for value in (ma, da):
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except ValueError:
                    value = [value]
            aliases.extend(value if isinstance(value, list) else [])
        names = [norm(v).replace(" ", "") for v in aliases if v]
        if not key or not any(key in n for n in names):
            continue
        entries = json.loads(ev) if isinstance(ev, str) else ev
        refs = [dict(index=i, paper=papers.get(e["sha256"]), page=e["page"],
                     excerpt=str(e.get("quote", e.get("value", "")))[:240])
                for i,e in enumerate(entries or [])]
        matches.append(dict(iri=iri, model=model, dataset=dataset, role=role.split("/")[-1],
                            exact=key in names, evidence=refs))
    return [m for m in matches if m["exact"]] or matches


def ranked(con, terms, offset=0, *, scoped=False, all_hits=False):
    words = set(norm(" ".join(terms)).split())
    if not words:
        return []
    available = {r[0] for r in con.execute("show tables").fetchall()}
    hits = []
    for table in ("results", "measurements", "statistical_tests", "figure_observations", "datasets", "papers", "models"):
        if table not in available:
            continue
        cols = [r[0] for r in con.execute(f"describe {table}").fetchall()
                if r[0] not in ("type","team","evidence","label_box","description")]
        fields = ",".join('"' + col.replace('"','""') + '"' for col in cols)
        for values in con.execute(f"select {fields} from {table}").fetchall():
            row = dict(zip(cols, values))
            text = norm(" ".join(str(v) for v in values if v is not None))
            common = words.intersection(text.split())
            if not common:
                continue
            score = len(common)
            if scoped:
                fields_text = norm(" ".join(str(row.get(k,"")) for k in ("title","protocol","suite","model")))
                score = 4 * len(words.intersection(fields_text.split())) + len(common)
                for condition in ("id","ood","average","long","spatial","goal","object"):
                    if condition in words and condition in fields_text.split():
                        score += 10
            hits.append((score, table, row["iri"], dict(table=table, matched=sorted(common), row=row)))
    hits.sort(key=lambda h: (-h[0], h[1], h[2]))
    if all_hits:
        return [h[-1] for h in hits]
    start = max(offset, 0)
    return [h[-1] for h in hits[start:start+(80 if scoped else 12)]]
