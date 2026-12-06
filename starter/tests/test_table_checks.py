from types import SimpleNamespace
import pytest
from kdbagent.table_checks import classify, merge_errors, series
from kdbagent.grouped import number


def sample(label, raw):
    return SimpleNamespace(model_row="Example", evaluation_column=label,
                           printed_value=raw, metric="success rate")


@pytest.mark.parametrize("label", ["Batch Size", "Learning Rate for Backbone", "Weight Decay", "Mixed Precision"])
def test_settings(label):
    assert classify(sample(label, "4"))["kind"] == "configuration"


def test_uncertainty():
    assert classify(sample("Lift", "0 ± 0")) == dict(kind="uncertainty", first="0", second="0", unit="")
    assert classify(sample("Lift", "81.1+/-2%"))["second"] == "2"
    assert classify(sample("Lift", "0.7 / 0.8"))["kind"] == "paired"
    assert not classify(sample("Lift", "0.7"))


def test_unit():
    assert number("48", "success rate", "Lift", "Success rates (%)") == ("success rate (%)", 48)
    assert number("101", "success rate", "Lift", "Success rates (%)") is None


def word(x,y,t):
    return dict(x0=x-2,x1=x+2,top=y,bottom=y+5,text=t)


def test_spacing():
    row = [word(x,4,t) for x,t in zip((10,16,22),("10","±","2"))]
    assert merge_errors(row)[0]["text"] == "10±2"
    row[-1]["x0"] += 9
    assert len(merge_errors(row)) == 3


def test_subcolumns():
    words = [word(10,1,"Table 2: Scores"), word(35,11,"Lift: Red | Blue"),
             word(30,21,"Left"),word(70,21,"Right"),word(5,31,"A")]
    words += [word(x,31,t) for x,t in zip((20,40,60,80),("0","0","4","5"))]
    page = SimpleNamespace(height=200, extract_words=lambda **kwargs:words)
    data = series(page)
    cells = data["table2","a","left"][0]["cells"]
    assert [c["condition"] for c in cells] == ["Red","Blue"]
    assert cells[0]["bbox"] != cells[1]["bbox"]
    words.pop()
    assert not series(page)



def test_broken_parameter_name():
    item = sample("2", "0.9")
    item.metric = "hyper-parameter value"
    assert classify(item)["kind"] == "configuration"


def test_avg_does_not_inherit_per_task_trials():
    from kdbagent.ingest import local_trial_count
    assert not local_trial_count(10, "10 trials per task", "Avg.")
