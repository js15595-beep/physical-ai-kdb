from types import SimpleNamespace
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.usage import UsageLimits
from kdbagent import ask


def test_budget_closes_search_but_allows_correction():
    rounds = []
    def model(messages, info):
        rounds.append(len(info.function_tools))
        if info.function_tools:
            return ModelResponse(parts=[ToolCallPart("get_object", {"iri": "missing"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name,
            {"answerable": len(rounds) == 5, "claims": []})])
    result = ask.make_agent(FunctionModel(model)).run_sync(
        "Compare two papers", deps=SimpleNamespace(get_object=lambda iri: None),
        usage_limits=UsageLimits(request_limit=6))
    assert not result.output.answerable
    assert len(rounds) == 6 and all(rounds[:4]) and rounds[4:] == [0, 0]
