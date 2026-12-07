from kdbagent.qa_scope import accepts, labels


def test_requested_source_and_table():
    limit = ("original", ("table","12"))
    row = {"title":"Policy (Table 12)"}
    assert accepts(limit,row,[{"sha256":"original"}])
    assert not accepts(limit,row,[{"sha256":"secondary"}])
    assert not accepts(limit,{"title":"Table III"},[{"sha256":"original"}])
    assert labels("Fig. 8") == labels("Figure 8")
