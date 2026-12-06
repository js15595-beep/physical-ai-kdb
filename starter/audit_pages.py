from pathlib import Path
import csv,hashlib,json,re,sys
from kdbagent.ingest import readable_pdf_chunks
from kdbagent.sections import reference_cuts
from pypdf import PdfReader
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()
ids='2112.03227 2212.06817 2303.04137 2304.13705 2306.03310 2307.15818 2308.12952 2310.08864 2403.12945 2405.12213 2406.09246'.split()
out=Path('coverage_11.csv')
report=[]
for pid in ids:
    pdf=root/'kdb/papers'/(pid+'.pdf')
    raw=[p.extract_text() or '' for p in PdfReader(pdf).pages]
    cuts=reference_cuts(raw)
    planned={chunk.pages[0]:text for chunk,text in readable_pdf_chunks(pdf,1)}
    cached=set()
    for f in (root/'batch_runs'/pid/hashlib.sha256(pdf.read_bytes()).hexdigest()).glob('*/*.json'):
        m=re.match(r'^(\d+)-',f.name)
        if m and isinstance(json.loads(f.read_text(encoding='utf8')),dict):
            cached.add(int(m[1]))
    for n,t in enumerate(raw,1):
        note='filtered' if n not in planned else 'partial' if n-1 in cuts else 'full'
        if t.strip().startswith('Checklist'):note='checklist'
        if n in planned and len(planned[n].strip())<105:note+=':short'
        report.append([pid,n,n in planned,n in cached,note,' '.join(t.split())[:85]])
    if pid=='2307.15818':
        assert set(range(19,27))<=planned.keys() and not set(range(14,19))&planned.keys()
        for n,i in [(23,4),(24,5),(24,6)]:
            assert 'table'+str(i) in re.sub(r'\s+','',planned[n].lower())
    print(pid,len(raw),len(planned),'excluded',sorted(set(range(1,len(raw)+1))-planned.keys()),'cache',len(cached),'no cache',sorted(planned.keys()-cached) if cached else 'unknown',flush=True)
with out.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['id','page','planned','cache_any_version','note','opening']);w.writerows(report)
print('PASS coverage',len(ids),len(report),'pages',out.resolve())
