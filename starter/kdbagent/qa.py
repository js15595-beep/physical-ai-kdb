"""Grounded CLI answers and local audit trail."""
import hashlib, json, sqlite3, subprocess, webbrowser, html
from contextlib import closing
from pathlib import Path
from kdb_tools.actions.objects import UpsertObjects
from kdb_tools.tools import KdbTools


def history(root, record=None):
    with closing(sqlite3.connect(root.parent / 'qa_history.sqlite3')) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS qa(id INTEGER PRIMARY KEY, utc TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT)')
        if record is not None:
            db.execute('INSERT INTO qa(payload) VALUES (?)', (json.dumps(record, ensure_ascii=False),))
            return
        items = db.execute('SELECT id,utc,payload FROM qa ORDER BY id DESC').fetchall()
        if not items:
            print('No questions yet.')
        for i, utc, raw in items:
            d = json.loads(raw)
            print(i, utc, d['commit'], 'snapshot', d['snapshot'], d['question'])
            print(d['answer'])


def show(root, refs, papers):
    import pdfplumber
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix='qa-', dir=root.parent))
    body = ['<meta charset="utf-8"><title>Evidence</title>']
    for i, e in enumerate(refs, 1):
        sha = e['sha256']
        name = papers.get(sha)
        paths = [root/'papers'/(name+'.pdf')] if name and Path(name).name == name else (root/'papers').glob('*.pdf')
        path = next(p for p in paths if hashlib.sha256(p.read_bytes()).hexdigest()==sha)
        with pdfplumber.open(path) as pdf:
            page = pdf.pages[e['page']-1]
            x,y,r,t = e['bbox']
            box = (x,page.height-t,r,page.height-y)
            crop = (max(0,x-100),max(0,box[1]-60),min(page.width,r+100),min(page.height,box[3]+60))
            im = page.crop(crop).to_image(resolution=150)
            im.draw_rect(box, fill=(255,220,0,80),stroke=(255,110,0,255))
            im.save(folder/f'{i}.png')
        body.append(f'<p>[{i}] {html.escape(path.stem)} p.{e["page"]}</p><img src="{i}.png">')
    file = folder/'index.html'
    file.write_text(''.join(body),encoding='utf8')
    print(file)
    webbrowser.open(file.as_uri())


def finish(ctx, args, out, snapshot, *, tools=None):
    root = ctx.root.resolve()
    tools = tools or KdbTools(root,ctx=ctx)
    papers = dict(ctx.lake.con.execute('select media,arxiv_id from papers').fetchall())
    lines, refs, sources = [], [], []
    if not out.answerable:
        lines.append('Insufficient evidence in the lake.')
    citations, numbers, claims = [], {}, {}
    for claim in out.claims if out.answerable else []:
        row = tools.get_object(claim.object)
        sources.append(claim.object)
        ids = claims.setdefault(" ".join(claim.text.split()), [])
        for idx in claim.evidence:
            e = row["evidence"][idx]
            key = (claim.object, idx)
            if key not in numbers:
                refs.append(e)
                numbers[key] = len(refs)
                paper = papers.get(e["sha256"], e["sha256"])
                quote = e.get("quote", e.get("value", ""))
                citations.append(f"[{len(refs)}] {paper} p.{e['page']} | {quote} | {claim.object}#evidence/{idx}")
            if numbers[key] not in ids:
                ids.append(numbers[key])
    for sentence, ids in claims.items():
        lines.append(sentence + " " + " ".join(f"[{i}]" for i in ids))
    if citations:
        lines.extend(["", "Sources", *citations])
    text = '\n'.join(lines)
    import os
    if os.getenv("KDB_FULL_SOURCES") == "1" or not citations:
        print(text)
    else:
        print("\n".join(lines[:-len(citations)]))
        for citation in citations:
            short = citation.rsplit(" | ", 1)[0]
            print((short if len(short) <= 115 else short[:112] + "...") + "  #evidence/" + citation.rsplit("#evidence/", 1)[-1])
    git = subprocess.run(['git','-C',str(root),'rev-parse','HEAD'],capture_output=True,text=True)
    record = dict(question=args.question,answer=text,commit=git.stdout.strip() or 'unversioned',
                  snapshot=snapshot,citations=refs)
    history(root,record)
    if refs and args.show:
        show(root,refs,papers)
    if refs and args.save:
        key = hashlib.sha256(json.dumps([args.question,text,refs],sort_keys=True).encode()).hexdigest()
        row = dict(iri=ctx.iri_base+'analyses/'+key,title='Analysis '+key[:16],question=args.question,
                   answer=text,drew_on=list(dict.fromkeys(sources)),evidence=refs)
        params = dict(class_iri='https://kdb.aegean.ai/vla/classes/analysis',rows=[row])
        action = UpsertObjects()
        if action.dry_run(ctx,params).row_edits:
            action.submit(ctx,params)
        print('Analysis',row['iri'])
