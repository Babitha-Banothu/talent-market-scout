from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.nodes.clarify import clarify_node
from src.state import ScoutState
from src.schemas import AmbiguityCheck


def test_clarification_interrupt_and_resume():

    builder = StateGraph(ScoutState)

    builder.add_node("clarify", clarify_node)

    builder.add_edge(START, "clarify")
    builder.add_edge("clarify", END)

    graph = builder.compile(checkpointer=MemorySaver())

    config = {
        "configurable": {
            "thread_id": "clarification-test-1"
        }
    }

    initial_state = {
        "ambiguity": AmbiguityCheck(
            is_clear=False,
            reasons=["Engineering role is too broad"],
            questions=["Which engineering discipline?"],
        ),
        "clarify_rounds": 0,
    }

    # First execution should pause for human input.
    result = graph.invoke(initial_state, config=config)

    assert "__interrupt__" in result

    # Resume the same thread with the user's answer.
    resumed_result = graph.invoke(
        Command(
            resume=["Software Engineering"]
        ),
        config=config,
    )

    assert resumed_result["clarify_rounds"] == 1

    assert (
        resumed_result["clarifications"][0]["answers"]
        == ["Software Engineering"]
    )