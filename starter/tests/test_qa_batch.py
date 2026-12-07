import json
from types import SimpleNamespace
import duckdb
from kdb_tools.tools import KdbTools
from kdbagent import ask
from kdbagent.qa_batch import QuestionTools
from kdbagent.qa_scope import accepts, prepare


def test_balanced_sources_and_indices():
    with duckdb.connect() as db:
        db.execute("create table papers(iri varchar,title varchar,arxiv_id varchar,media varchar)")
        db.execute("insert into papers values ('a','Alpha: A','1234.11111','a'),('b','Beta: B','1234.22222','b')")
        db.execute("create table results(iri varchar,title varchar,evidence varchar)")
        for i in range(90):
            ev = [dict(sha256='other',page=1),dict(sha256='b' if i==89 else 'a',page=2)]
            db.execute("insert into results values (?, 'Benchmark', ?)",[str(i),json.dumps(ev)])
        for q in ('Compare Alpha and Beta benchmark','Benchmark 1234.11111 and 1234.22222'):
            limit, rows = prepare(db,q)
            assert {x['paper'] for x in rows} == {'1234.11111','1234.22222'}
            assert all(x['evidence'][0]['index']==1 for x in rows)
            assert not accepts(limit,{},[ev[0]])


def test_per_question_cache(monkeypatch,tmp_path):
    calls=[]
    monkeypatch.setattr(KdbTools,'_ontology',lambda self:calls.append('ontology'))
    monkeypatch.setattr(KdbTools,'get_object',lambda self,key:calls.append(key))
    for _ in range(2):
        tools=QuestionTools(tmp_path)
        for _ in range(3):
            tools._ontology()
            tools.get_object('r')
    assert calls==['ontology','r']*2


def test_request_budget(monkeypatch,tmp_path):
    monkeypatch.setattr(ask,'prepare',lambda *args: ((None,None),[]))
    def run(q, deps, usage_limits):
        assert usage_limits.request_limit==6
        return SimpleNamespace(output='ok')
    ctx=SimpleNamespace(root=tmp_path,lake=SimpleNamespace(con=None))
    assert ask.answer(SimpleNamespace(run_sync=run),ctx,'?')=='ok'
