from dataclasses import replace
from types import SimpleNamespace

import pytest

from kdbagent import disputes as d


def source(key, quote):
    return d.Source(key + "#evidence/0", dict(sha256=key, page=1, quote=quote),
                    "DemoPolicy", {}, "models")


a = source("old", "DemoPolicy used demonstrations.")
b = source("new", "DemoPolicy did not use demonstrations.")


def test_distinct_sources_and_duplicate_quotes():
    assert list(d.candidates([a], [b])) == [(a, b)]
    assert not list(d.candidates([a], [a, source("other", a.evidence["quote"])]))
    with pytest.raises(ValueError):
        d.record(None, [(a, a)])


@pytest.mark.parametrize("field", ["suite", "metric", "trials", "perturbation", "task"])
def test_incompatible_results(field):
    first = replace(a, table="results", conditions={"metric": "accuracy"},
                    evidence={"sha256": "old", "value": 20})
    second = replace(b, table="results", conditions={"metric": "accuracy", field: "other"},
                     evidence={"sha256": "new", "quote": "Corrected score is 42."})
    assert not list(d.candidates([first], [second]))


def test_abstain_and_invalid_index(monkeypatch):
    monkeypatch.setattr(d, "sources", lambda con: iter([a, b]))
    ctx = SimpleNamespace(lake=SimpleNamespace(con=None))
    review = d.Review(findings=[])
    reviewer = SimpleNamespace(run_sync=lambda *args, **kwargs: SimpleNamespace(output=review))
    assert d.review(ctx, "new", reviewer, 32768) == []
    review.findings.append(d.Finding(pair=1, relation="contradicts", reason="Invalid reference"))
    with pytest.raises(ValueError, match="Invalid conflict"):
        d.review(ctx, "new", reviewer, 32768)


def test_two_numbers_alone_are_not_a_dispute():
    def result(key, value):
        return d.Source(key, {"sha256": key, "value": value}, "DemoPolicy",
                        {"metric": "accuracy"}, "results")
    assert not list(d.candidates([result("old", 20)], [result("new", 42)]))
