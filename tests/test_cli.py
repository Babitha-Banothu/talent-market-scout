import json
import sys
from types import SimpleNamespace

import cli


class StubGraph:
    def invoke(self, state, config):
        return {"brief": SimpleNamespace(model_dump=lambda mode: {"summary": "test brief"})}


def test_main_creates_nonexistent_directory_for_directory_style_output(monkeypatch, tmp_path):
    output_directory = tmp_path / "nested" / "reports"
    monkeypatch.setattr(cli, "build_graph", lambda: StubGraph())
    monkeypatch.setattr(cli, "render_markdown", lambda brief: "# Test brief\n")
    monkeypatch.setattr(sys, "argv", [
        "cli.py",
        "Data Analyst in Bangalore",
        "--output",
        f"{output_directory}/",
    ])

    assert cli.main() == 0
    assert json.loads((output_directory / "talent_brief.json").read_text()) == {
        "summary": "test brief"
    }
    assert (output_directory / "talent_brief.md").read_text() == "# Test brief\n"


def test_main_preserves_file_prefix_output_names_and_creates_parent(monkeypatch, tmp_path):
    output_prefix = tmp_path / "nested" / "reports" / "analyst"
    monkeypatch.setattr(cli, "build_graph", lambda: StubGraph())
    monkeypatch.setattr(cli, "render_markdown", lambda brief: "# Test brief\n")
    monkeypatch.setattr(sys, "argv", [
        "cli.py",
        "Data Analyst in Bangalore",
        "--output",
        str(output_prefix),
    ])

    assert cli.main() == 0
    assert (output_prefix.parent / "analyst.json").exists()
    assert (output_prefix.parent / "analyst.md").exists()