import argparse
import json
from pathlib import Path

from langgraph.types import Command

from src.graph import build_graph
from src.nodes.brief import render_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("request", help="Hiring request, such as 'Data Analyst in Bangalore'")
    parser.add_argument("--output", help="Directory or path prefix for JSON and Markdown output")
    args = parser.parse_args()

    graph = build_graph()
    thread_id = "talent-market-scout-cli"
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke({"raw_request": args.request}, config=config)

    if "__interrupt__" in result:
        interrupt = result["__interrupt__"][0]
        questions = interrupt.value.get("questions", [])
        print("Clarification required:")
        for question in questions:
            print(f"- {question}")

        answers = [input(f"{question} ") for question in questions]
        result = graph.invoke(Command(resume=answers), config=config)

    brief = result.get("brief")
    if brief is None:
        print("Could not generate a market brief.")
        return 1

    markdown = render_markdown(brief)
    print(markdown)

    if args.output:
        output_path = Path(args.output)
        directory_style = args.output.endswith(("/", "\\")) or output_path.is_dir()
        prefix = output_path / "talent_brief" if directory_style else output_path
        json_path = Path(f"{prefix}.json")
        markdown_path = Path(f"{prefix}.md")
        json_path.parent.mkdir(parents=True, exist_ok=True)

        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(brief.model_dump(mode="json"), handle, indent=2)
        with markdown_path.open("w", encoding="utf-8") as handle:
            handle.write(markdown)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
