from types import SimpleNamespace
import pytest
from pydantic import BaseModel
from pydantic_ai.exceptions import UnexpectedModelBehavior
from kdbagent.page_cache import PageExtractor

class Output(BaseModel):
    value: int

def make(tmp_path, errors):
    calls = []
    def invoke(text, **kw):
        calls.append(text)
        if errors:
            raise UnexpectedModelBehavior(errors.pop())
        return SimpleNamespace(output=Output(value=7))
    agent = PageExtractor(SimpleNamespace(run_sync=invoke), Output, tmp_path, "test")
    return lambda: agent.run_sync("page", deps=SimpleNamespace(pages=[19])), calls

def test_output_retry_and_cache(tmp_path):
    run, calls = make(tmp_path, ["Exceeded maximum output retries (2)"])
    assert run().output.value == run().output.value == 7
    assert len(calls) == 2 and calls[1].startswith(calls[0])

def test_invalid_cache_refresh(tmp_path):
    run, calls = make(tmp_path, [])
    run()
    next(tmp_path.glob("*.json")).write_text("{")
    assert run().output.value == run().output.value == 7
    assert len(calls) == 2

@pytest.mark.parametrize("message,count", [("other", 1), ("Exceeded maximum output retries (2)", 2)])
def test_fail_closed(tmp_path, message, count):
    run, calls = make(tmp_path, [message] * 3)
    with pytest.raises(UnexpectedModelBehavior):
        run()
    assert len(calls) == count and not list(tmp_path.glob("*.json"))
