from kdbagent.ingest import _recover_subscript_title as recover


def test_subscript_title():
    def w(text, size=24, top=60):
        return dict(text=text, size=size, top=top)
    head = w("π", 25)
    tail = [w(":"), w("A"), w("Model", 24, 87), w("Author", 11, 125)]
    for number in ("0", "0.5"):
        words = [head] + [w(x, 17, 69) for x in number] + tail
        assert recover(words, "π") == "π" + number + ": A Model"
        assert recover(words, "Normal title") == "Normal title"
    for bad in ("", "1..5", "abc"):
        assert recover([head, w(bad, 17, 69)] + tail, "π") == "π"
    assert recover([head, w("1", 17, 69)], "π") == "π"

from types import SimpleNamespace as NS
import pytest
from kdbagent import ranked_results as rr


def test_flat_protocol(monkeypatch):
    item = NS(table="Table 1", model_row="Nova fine-tuned", evaluation_column="Goal (↑)",
              metric="average success rate", printed_value="72.5 ± 1.0%", trials=None, trials_quote=None, page=1)
    boxes = {"Table 1.":[0,100,12,108], "LIBERO benchmark experimental results.":[15,100,90,108],
        "For each task suite (Spatial, Object, Goal, Long), we report the average success":[92,100,300,108],
        "rate and standard error across 3 seeds with 500 episodes each.":[0,89,180,98],
        "3 seeds with 500 episodes each":[90,89,178,98],item.model_row:[0,125,40,135],
        item.printed_value:[191,125,229,135],"72.5":[191,125,206,135]}
    for i,label in enumerate(("Average","Spatial","Object","Goal","Long")):
        boxes[label+" (↑)"]=[50+50*i,150,70+50*i,160]
    monkeypatch.setattr(rr,"find_quote",lambda p,t:[boxes[t]] if t in boxes else [])
    page=NS(height=800, extract_words=lambda:[])
    cat=NS(one=lambda group,label:label)
    con=NS(execute=lambda *args:NS(fetchall=lambda:[("LIBERO","models/nova","x/embodiments/franka-panda",500,"success rate (%)")]))
    def run():
        return rr.flat_libero(page,item,cat,con)
    cell,refs=run()
    assert cell["measurement"]==("success rate (%)",72.5)
    assert refs["task"]["quote"]=="Goal (↑)"
    for field,bad in [("trials",10),("evaluation_column","Average (↑)"),("metric","precision"),("table","Table 2")]:
        old=getattr(item,field)
        setattr(item,field,bad)
        assert run() is None
        setattr(item,field,old)
    assert rr.flat_libero(page,item,cat,NS(execute=lambda *a:NS(fetchall=lambda:[]))) is None
    boxes[item.printed_value][0]+=15
    assert run() is None
