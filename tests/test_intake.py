from src.nodes.intake import intake_node


def test_intake_node():
    state = {
        "raw_request": "Find entry-level Data Analysts in Bangalore"
    }

    result = intake_node(state)

    assert result["raw_request"] == state["raw_request"]
    assert len(result["run_notes"]) == 1


def test_empty_request():
    state = {
        "raw_request": ""
    }

    result = intake_node(state)

    assert "Hiring request cannot be empty." in result["errors"]