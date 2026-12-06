from types import SimpleNamespace as NS
from pathlib import Path
import json
import pdfplumber
import pytest
from kdbagent.grouped import Grouped, number, partition
from kdbagent.condition_lookup import explicit, Terms
from kdbagent.table_result_io import grounded_row, GROUPS, Deferred
from kdbagent.ingest import TableResult

@pytest.mark.parametrize("raw,metric,leaf,expected",[
 ("0.74","IoU","IoU",("IoU",0.74)),("0.77","Coverage","Coverage",("Coverage",0.77)),
 ("0.64","FWT","FWT",("FWT",0.64)),("74","IoU","IoU",None),
 ("0.74","IoU","Coverage",None),("0.7","Success Rate","Open",None),
 ("0.74/0.50","IoU","IoU",None)])
def test_units(raw,metric,leaf,expected):
    assert number(raw,metric,leaf,"")==expected

def test_spans():
    w=lambda x:dict(x0=x-1,x1=x+1)
    assert not partition([w(50),w(50)],[w(10),w(30),w(70),w(90)])
    assert len(partition([w(20),w(80)],[w(10),w(30),w(70),w(90)]))==4

def test_grouped_result():
    import io
    from fpdf import FPDF
    f=FPDF(unit="pt")
    f.add_page()
    f.set_font("Helvetica",size=9)
    def draw(y,x,t):
        f.text(x-f.get_string_width(t)/2,y,t)
    for x,t in [(170,"Lift"),(310,"Push")]:
        draw(80,x,t)
    for x,t in zip([140,200,280,340],["IoU","Coverage"]*2):
        draw(94,x,t)
    for x,t in zip([70,140,200,280,340],["Nova","0.42","0.25","0.72","0.84"]):
        draw(108,x,t)
    q="Each task was evaluated over 10 trials."
    f.text(40,122,"Table 5: benchmark: Tools, suite: Small, embodiment: Arm. "+q)
    with pdfplumber.open(io.BytesIO(bytes(f.output()))) as doc:
        item=TableResult(page=1,table="Table 5",model_row="Nova",evaluation_column="Push / IoU",
                         printed_value="0.72",metric="IoU",trials=10,trials_quote=q)
        g=Grouped(doc.pages[0])
        loc=g.resolve(item)
        assert loc["measurement"]==("IoU",0.72)
        assert not g.resolve(item.model_copy(update={"evaluation_column":"Lift / IoU"}))
        assert not g.resolve(item.model_copy(update={"evaluation_column":"IoU"}))
        assert "trials" not in g.resolve(item.model_copy(update={"trials":3000}))
        cat=NS(one=lambda group,t:t if t in ("Push","Tools","Small","Arm") else None,
               groups={v:{GROUPS[k]} for k,v in zip(GROUPS,["Push","Tools","Small","Arm"])},
               parents={},paths={})
        refs=explicit(cat,NS(page=g.page,grids={}),item,GROUPS)
        args=(NS(iri_base="test/"),NS(arxiv_id="demo",sha256="demo"),doc,item,refs,NS(get_object=lambda iri:True))
        row=grounded_row(*args,located=loc,catalog=cat)
        assert (row["value"],row["metric"],row["trials"],row["task"])==(0.72,"IoU",10,"Push")
        with pytest.raises(Deferred):
            grounded_row(*args,located={k:v for k,v in loc.items() if k!="trials"},catalog=cat)

def test_archived_geometry():
    root=Path(__file__).resolve().parents[1]
    audit=root/"batch_runs/review_06_08/audit.json"
    if not audit.exists():
        pytest.skip("optional local PDF replay")
    records=json.loads(audit.read_text(encoding="utf8"))
    for pid,page,table in [("2304.13705",8,"tableii"),("2306.03310",7,"table1")]:
        with pdfplumber.open(root/"kdb/papers"/(pid+".pdf")) as doc:
            g=Grouped(doc.pages[page-1])
            assert len(g.tables[table][0])== (28 if page==8 else 72)
            items=[TableResult.model_validate(r["candidate"]) for r in records[pid]["deferred"] if r["candidate"]["page"]==page]
            if page==8:
                assert any(i.printed_value=="84" and g.resolve(i) for i in items)
            else:
                i=next(i for i in items if i.model_row=="RESNET-T" and "0.64" in i.printed_value)
                assert not g.resolve(i)
                assert g.resolve(i.model_copy(update={"evaluation_column":"LIBERO-GOAL / ER / FWT"}))
