from types import SimpleNamespace as NS
import pytest
from kdbagent.grouped import trial_statement
from kdbagent import ranked_results as rr


@pytest.mark.parametrize("sentence", ["Each task was evaluated over 10 trials.",
                                      "We evaluate each task for 10 trials.",
                                      "Success rates are averaged over 10 trials."])
def test_caption_recovers_missing_count(sentence):
    item = NS(trials=None, trials_quote=None)
    assert trial_statement("Table 1: " + sentence, item) == (10, sentence)
    item.trials = 20
    assert trial_statement(sentence, item) is None


@pytest.mark.parametrize("caption", ["We ran 10 trials.", "Each task was evaluated over 0 trials.",
    "Each task was evaluated over 10 trials. Except Push.",
    "Each task was evaluated over 10 trials. We ran 5 extra trials.",
    "Not each task was evaluated over 10 trials.", "We evaluated each task over 10 trials per seed."])
def test_unverified_count(caption):
    assert trial_statement(caption, NS(trials=None, trials_quote=None)) is None


def test_ranked_geometry(monkeypatch):
    boxes = {"Table 1:": [[0,100,30,110]], "Nova": [[1,40,25,45]],
             "Push": [[30,70,70,75]], "SR (↑)": [[30,60,40,65],[80,60,90,65]],
             "Rank (↓)": [[50,60,70,65],[100,60,120,65]],
             "70 ± 1%": [[26,40,44,45]], "70": [[26,40,30,45]]}
    monkeypatch.setattr(rr, "find_quote", lambda p,t: boxes.get(t, []))
    page = NS(extract_words=lambda: [])
    item = NS(evaluation_column="Push / SR (↑)", printed_value="70 ± 1%", metric="success rate",
              table="Table 1", model_row="Nova")
    assert rr.ranked(page,item)["measurement"] == ("success rate (%)",70)
    boxes["70 ± 1%"] = [[51,40,69,45]]
    assert rr.ranked(page,item) is None
    boxes["Push"] *= 2
    assert rr.ranked(page,item) is None


def test_average_is_not_suite():
    assert rr.protocol(None,None,{"headers":[("Average",[])]},None,None) is None
