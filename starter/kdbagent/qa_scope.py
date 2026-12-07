"""Question-scoped evidence selection for the read-only QA agent."""
import json
import re
from contextvars import ContextVar

from .qa_lookup import norm, ranked, training

scope = ContextVar("qa_scope", default=(None, None))
LABEL = re.compile(r"\b(table|figure|fig)\.?\s*([a-z]-?[ivxlcdm]+|[ivxlcdm]+|\d+[a-z]?)\b", re.I)


def labels(text):
    return {("table" if k.lower()=="table" else "figure", n.lower())
            for k,n in LABEL.findall(text)}


def accepts(limit, row, entries):
    paper, label = limit
    if isinstance(paper, frozenset):
        if not entries or any(e.get("sha256") not in paper for e in entries):
            return False
    elif paper and any(e.get("sha256") != paper for e in entries):
        return False
    if label:
        title = labels(row.get("title") or "")
        if not title:
            title = labels(re.sub("[-_]", " ", row.get("iri","").split("/")[-1]))
        if title:
            return label in title
        return any(label in labels(e.get("quote") or "") for e in entries)
    return True


def prepare(con, question):
    q = " " + norm(question) + " "
    papers = con.execute("select title,arxiv_id,media from papers").fetchall()
    names = {sha:norm(title.split(":")[0]) for title,_,sha in papers}
    ids = set(re.findall(r"\b\d{4}\.\d{4,5}\b",question))
    found = labels(question)
    label = next(iter(found)) if len(found)==1 else None
    candidates = [sha for _,pid,sha in papers if pid in ids or
                  (not ids and names[sha] and (" "+names[sha]+" paper " in q
                   or " paper "+names[sha]+" " in q))]
    if not ids and " paper " not in q:
        named = [sha for sha, name in names.items()
                 if len(name) >= 3 and f" {name} " in q]
        if len(named) >= 2:
            candidates = named
    paper = candidates[0] if len(candidates)==1 and len(ids)<=1 else None
    if len(ids) >= 2 or len(candidates) >= 2:
        from .qa_batch import compare
        limit = (frozenset(candidates), label)
        return limit, compare(con, question, papers, limit)
    limit = (paper,label)
    data = []
    if re.search(r"\b(?:trained|pretrain\w*|fine tuning|training datasets?)\b|训练|微调",q):
        models = con.execute("select title from models").fetchall()
        hits = sorted({m for m, in models if m and " "+norm(m)+" " in q},key=len,reverse=True)
        for m in hits[:3]:
            if any(norm(m) in norm(other) for other in hits if len(other)>len(m)):
                continue
            for link in training(con,m):
                if not link["exact"]:
                    continue
                for e in link["evidence"]:
                    e["source"] = next((title for title,pid,_ in papers if pid==e["paper"]),None)
                data.append(link)
    if not data and (paper or label):
        words = [w for w in q.split() if w not in
                 "what is the of on in a and to according paper provide cite supporting evidence page number and no co training".split()]
        for hit in ranked(con,words,scoped=True):
            r = hit["row"]
            if hit["table"] not in {"results","figure_observations","measurements","statistical_tests"}:
                continue
            raw = con.execute("select evidence from "+hit["table"]+" where iri=?", [r["iri"]]).fetchone()[0]
            ev = json.loads(raw) if isinstance(raw,str) else raw
            selected = [(i,e) for i,e in enumerate(ev or []) if not paper or e["sha256"] == paper]
            if not selected or not accepts(limit,r,[e for _,e in selected]):
                continue
            r["evidence"] = [dict(index=i,page=e["page"],excerpt=str(e.get("quote") or e.get("value"))[:210])
                             for i,e in selected[:4]]
            data.append(r)
            if len(data)==4:
                break
    return limit, data[:8]
