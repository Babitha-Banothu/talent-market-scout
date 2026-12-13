from langgraph.types import interrupt

from src.schemas import AmbiguityCheck
from src.state import ScoutState


def clarify_node(state: ScoutState) -> dict:
    """
    Pause execution and collect clarification from the user
    when the hiring request is ambiguous.
    """

    ambiguity = state.get("ambiguity")

    if ambiguity is None:
        return {
            "errors": ["Ambiguity assessment is missing."]
        }

    if ambiguity.is_clear:
        return {}

    # Pause the graph and wait for human input.
    answers = interrupt({
        "message": "I need more information about your hiring request.",
        "questions": ambiguity.questions,
    })

    return {
        "clarifications": [
            {
                "questions": ambiguity.questions,
                "answers": answers,
            }
        ],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }