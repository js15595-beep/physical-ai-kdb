from types import SimpleNamespace
import pytest
from kdbagent.review_index import ReviewIndex, is_figure


def index(n=2):
    words = [dict(text=t, top=y, bottom=y+8, x0=x, x1=x+16)
             for i in range(n) for y in [20+i*12]
             for x,t in enumerate_words(i)]
    words.append(dict(text="Avg.", top=4, bottom=12, x0=120, x1=138))
    return ReviewIndex(SimpleNamespace(height=300, extract_words=lambda **kw: words))


def enumerate_words(i):
    return zip([0, 30, 60, 90, 120], ["Model"+str(i), "0.10", "0.20", "0.30", "0.40"])


def item(value="0.40", table="Table 1"):
    return SimpleNamespace(printed_value=value, model_row="Model1", table=table)


@pytest.mark.parametrize("name", ["Fig. 7", "Figure 6(a)", "Extended Figure 4", "Supplementary Fig. S3"])
def test_figure(name):
    assert is_figure(name)
    assert not is_figure("Table II")


def test_repeated_vectors_are_hints():
    data = index().context(item())
    assert data["review_only"] and data["hit_count"] == 2
    first = data["options"][0]
    assert first["bbox"] == [120, 260, 136, 268]
    assert first["nearby_above"][0]["text"] == "Avg."
    assert len(first["same_vector_other_rows"]) == 1


def test_no_coercion():
    assert not index().context(item("0.4"))["options"]
    assert not index().context(item("40%"))["options"]
    assert index().context(item("up to 2x", "Fig. 7"))["kind"] == "non_scalar"


def test_limit():
    data = index(20).context(item())
    assert data["truncated"] and len(data["options"]) == 8 and data["hit_count"] == 20


def test_dual_percent():
    words = [dict(text=t, top=1, bottom=9, x0=x, x1=x+8)
             for t, x in zip(["54.1%", "±", "1.0%"], [0, 10, 20])]
    page = SimpleNamespace(height=300, extract_words=lambda **kw: words)
    assert ReviewIndex(page).context(item("54.1% ± 1.0%"))["hit_count"] == 1
    words[-1]["x0"] = 30
    words[-1]["x1"] = 38
    assert not ReviewIndex(page).context(item("54.1% ± 1.0%"))["options"]
