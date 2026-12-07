from types import SimpleNamespace as NS
import duckdb
from kdbagent import qa, ask
from kdbagent.qa_lookup import training, ranked
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, ToolCallPart


def test_qa_lookup():
    with duckdb.connect() as db:
        db.execute("""
            create table models(iri varchar,title varchar,aliases varchar);
            insert into models values ('a','Alpha','["A1"]'),('b','Alpha Plus',null);
            create table datasets as select 'd' iri, 'Robot Data' title, '[]' aliases;
            create table trained_on as select iri, iri as model, 'd' dataset, 'roles/train' as role, '[]' evidence from models;
            create table papers(media varchar,arxiv_id varchar,iri varchar);
        """)
        assert [x["model"] for x in training(db,"Alpha")] == ["Alpha"]
        assert training(db,"A1")[0]["dataset"] == "Robot Data"
        assert len(training(db,"robot-data")) == 2
        assert ranked(db,["Alpha-Plus","other"])[0]["row"]["iri"] == "b"
        assert not ranked(db,["unrelated"])


def test_qa_refusal():
    seen = []
    def model(messages, info):
        seen.append(len(messages))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answerable":False})])
    assert not ask.make_agent(FunctionModel(model)).run_sync("Unknown?",deps=NS()).output.answerable
    assert len(seen) == 2


def test_qa_unique_refs(monkeypatch,tmp_path,capsys):
    with duckdb.connect() as db:
        db.execute("create table papers(media varchar,arxiv_id varchar)")
        obj = {"evidence":[dict(sha256="abc",page=2,value="12")]}
        monkeypatch.setattr(qa,"KdbTools",lambda *a,**kw:NS(get_object=lambda iri:obj))
        saved = []
        monkeypatch.setattr(qa,"history",lambda root,record:saved.append(record))
        claim = ask.Claim(text="Value 12.",object="row",evidence=[0,0])
        qa.finish(NS(root=tmp_path,lake=NS(con=db)),NS(question="?",save=False,show=False),
                  ask.Answer(answerable=True,claims=[claim,claim]),1)
        text = capsys.readouterr().out
        assert text.count("#evidence/0")==text.count("Value 12.")==len(saved[0]["citations"])==1
