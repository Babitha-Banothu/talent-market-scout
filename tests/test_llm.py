
from src.llm import get_llm


def test_llm_has_search_jobs_tool(monkeypatch):

    monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")

    llm = get_llm()

    assert hasattr(llm, "kwargs")

    tools = llm.kwargs.get("tools", [])

    assert len(tools) == 1
    assert tools[0]["function"]["name"] == "search_jobs"
