"""Conservative two-tier table resolver. Never use a value to choose a row."""
import re
from functools import cached_property
from .measurements import lines, norm, box
from .table_checks import merge_errors, PAIR
from kdb_tools.locate import find_quote

def mid(w):
    return (w["x0"]+w["x1"])/2

def partition(parents, leaves, tolerance=6):
    # Require a unique contiguous partition with centered spanning labels.
    states={0:[()]}
    for p in parents:
        nxt={}
        for start,paths in states.items():
            for end in range(start+1,len(leaves)+1):
                center=(mid(leaves[start])+mid(leaves[end-1]))/2
                if abs(center-mid(p)) <= tolerance:
                    dest=nxt.setdefault(end,[])
                    dest.extend(q+(p,)*(end-start) for q in paths[:2])
        states=nxt
    hits=states.get(len(leaves),[])
    return hits[0] if len(hits)==1 else ()

def clean(t):
    return re.sub(r'\([\u2191\u2193]\)$','',norm(t))

def number(raw,metric,header,caption):
    name=norm(metric)
    if not re.fullmatch(r'(?:\d+\.?\d*|\.\d+)%?',raw):
        return
    v=float(raw.rstrip('%'))
    if name in ('successrate','successrates','successrate(%)','success(%)'):
        if 0<=v<=100 and re.search(r'\bsuccess\s+rates?\s*\(\s*%\s*\)',caption,re.I) and clean(header) not in ('iou','coverage','fwt'):
            return 'success rate (%)',v
        return
    for label,aliases in [('IoU',('iou','intersectionoverunion')),('Coverage',('coverage',)),('FWT',('fwt','forwardtransfer'))]:
        if name in aliases and clean(header) in aliases and 0<=v<=1 and '%' not in raw+caption:
            return label,v

def mixed_headers(top, lower, values):
    """Map full-height headings and grouped leaves to physical columns."""
    if not 1 < len(lower) < len(values):
        return []
    slots = {}
    for word in lower:
        hits = [i for i,v in enumerate(values) if abs(mid(word)-mid(v)) <= 6]
        if len(hits) != 1 or hits[0] in slots:
            return []
        slots[hits[0]] = word
    leaves = [slots.get(i,v) for i,v in enumerate(values)]
    parents = partition(top, leaves, tolerance=9)
    if not parents:
        return []
    result = []
    for i,p in enumerate(parents):
        span = sum(q is p for q in parents)
        if (span > 1) != (i in slots):
            return []
        result.append([p,slots[i]] if i in slots else [p])
    return result


class Grouped:
    def __init__(self,page):
        self.page=page

    @cached_property
    def tables(self):
        rows=[]
        for line in lines(self.page):
            line = merge_errors(line)
            if (rows and len(rows[-1])==1 and len(line)>=2
                    and rows[-1][0]['x1']<line[0]['x0']
                    and abs(rows[-1][0]['bottom']-line[0]['bottom'])<4
                    and all(re.fullmatch(r'\d+(?:\.\d+)?%?',w['text']) for w in line)):
                rows[-1].extend(line)
            else:
                rows.append(line)
        tables={}
        for i,r in enumerate(rows):
            m=re.match(r'^table\s*(\d+|[ivxlcdm]+)(?=[:.\s])',' '.join(w['text'] for w in r),re.I)
            if not m:
                continue
            key='table'+m[1].lower()
            if key in tables:
                tables[key]=None
                continue
            data=[]
            j=i-1
            while j>=0 and rows[j+1][0]['top']-rows[j][0]['bottom']<20:
                a=rows[j]
                if len(a)>=3 and all(re.fullmatch(r'\d+(?:\.\d+)?(?:(?:\u00b1|\+/-)\d+(?:\.\d+)?)?%?',w['text']) for w in a[1:]):
                    data.append(a)
                elif len(a)==1 and data and abs(mid(a[0])-(mid(data[0][1])+mid(data[0][-1]))/2)<40:
                    data.append(a)
                else:
                    break
                j-=1
            if not data or j<1:
                continue
            if j<1:
                continue
            leaves=rows[j]
            values=data[-1][1:]
            if (len(values)>len(leaves)>1 and len(rows[j-1])>=3
                    and norm(rows[j-1][0]['text']) in ('model','method','policy','approach')
                    and leaves[0]['top']-rows[j-1][0]['bottom']<18):
                heads=mixed_headers(rows[j-1][1:],leaves,values)
                if heads and all(len(a)==len(values)+1 and all(abs(mid(v)-mid(b))<6 for v,b in zip(a[1:],values)) for a in data):
                    tables[key]=([(a[0],h,v) for a in data for h,v in zip(heads,a[1:])],r)
                    continue
            k=j-1
            if len(rows[k])==1 and rows[k][0]['x1']<leaves[0]['x0']:
                k-=1
            if k<0 or len(rows[k])<2 or len(rows[k])>=len(leaves) or leaves[0]['top']-rows[k][0]['bottom']>24:
                continue
            parents=partition(rows[k],leaves)
            if not parents:
                continue
            hits=[]
            group=None
            for a in reversed(data):
                if len(a)==1:
                    group=a[0]
                    continue
                if len(a)!=len(leaves)+1 or any(abs(mid(h)-mid(v))>6 for h,v in zip(leaves,a[1:])):
                    hits=[]
                    break
                for p,h,v in zip(parents,leaves,a[1:]):
                    hits.append((a[0],[x for x in (group,p,h) if x],v))
            if hits:
                tables[key]=(hits,r)
        return tables

    def resolve(self,item):
        table=self.tables.get(norm(item.table))
        if not table:
            return
        hits,cap=table
        targets=[(a,b,v) for a,b,v in hits if norm(a['text'])==norm(item.model_row)
                 and clean(item.evaluation_column) in ('/'.join(clean(x['text']) for x in b), ''.join(clean(x['text']) for x in b))]
        if len(targets)!=1:
            return
        a,b,v=targets[0]
        if norm(v['text'])!=norm(item.printed_value):
            return
        caption=' '.join(w['text'] for w in cap)
        out=dict(orientation='models_in_rows',raw_value=v['text'],bbox=box(self.page,v),
                 model_bbox=box(self.page,a),task_bbox=box(self.page,b[-1]),
                 headers=[(w['text'],box(self.page,w)) for w in b],caption=caption)
        mean = v['text']
        pair = PAIR.fullmatch(mean)
        sep = pair and pair[2] != "/"
        if sep:
            mean = pair[1]
            if not re.search(r'\b(?:standard error|standard deviation|mean and std)\b',caption,re.I):
                return out
            bounds=out['bbox']
            parts=[z for z in find_quote(self.page,mean) if abs(z[0]-bounds[0])<1 and abs(z[1]-bounds[1])<1]
            if len(parts)!=1:
                return out
            out.update(whole_bbox=bounds,bbox=parts[0],mean=mean)
        parsed=number(mean,item.metric,b[-1]['text'],caption)
        if parsed:
            out['measurement']=parsed
        # Never infer per-task trials from an aggregate or checkpoint count.
        if re.search(r"\b(?:avg|average|overall|aggregate|mean|total)\b", item.evaluation_column, re.I):
            return out
        # A global evaluation count or seed count cannot substitute for trials.
        statement = trial_statement(caption, item)
        if statement:
            count, q = statement
            found = find_quote(self.page, q)
            if len(found) == 1 and abs(found[0][1]-box(self.page,cap[0])[1]) < 3:
                out.update(trials=count, trials_quote=q, trials_bbox=found[0])
        return out


def trial_statement(caption, item):
    """Recover a complete, unqualified per-task sentence from this caption."""
    if re.search(r"\b(?:except|excluding|unless|respectively|different numbers|not all)\b", caption, re.I):
        return
    if len(re.findall(r"\btrials?\b", caption, re.I)) != 1:
        return
    match = re.search(
        r"(?:^|(?<=[.!?:])\s+)((?:each task (?:was|is) evaluated (?:over|in|for)|"
        r"success rates are averaged over|we (?:evaluate|evaluated) each task (?:over|in|for)) "
        r"([1-9]\d*) trials\.)(?=\s|$)", caption, re.I)
    if not match:
        return
    q, n = match[1], int(match[2])
    if item.trials not in (None, n) or (item.trials_quote and norm(item.trials_quote) != norm(q)):
        return
    return n, q
