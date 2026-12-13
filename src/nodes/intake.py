from src.state import ScoutState


def intake_node(state: ScoutState) -> dict:
    """Capture and validate the initial hiring request."""

    raw_request = state.get("raw_request", "").strip()

    if not raw_request:
        return {
            "errors": ["Hiring request cannot be empty."]
        }

    return {
        "raw_request": raw_request,
        "run_notes": [
            f"Received hiring request: {raw_request}"
        ],
    }