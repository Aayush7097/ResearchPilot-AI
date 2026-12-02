"""Command-line entry point for ResearchPilot AI."""

import argparse
import sys

from researchpilot.agent.graph import ResearchAgent
from researchpilot.agent.planner import ResearchPlanner
from researchpilot.agent.observability import sanitize_sensitive_text
from researchpilot.config import Settings
from researchpilot.tools import SafeCalculator, WebReaderTool, WebSearchTool
from researchpilot.utils.report_generator import ResearchReportGenerator


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Plan and run an autonomous, source-backed research task."
    )
    parser.add_argument(
        "goal",
        nargs="?",
        help="Research goal. If omitted, the CLI prompts for one.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=30,
        help="Maximum number of tool attempts (default: 30; maximum: 100).",
    )
    args = parser.parse_args()

    goal = (args.goal or input("Research goal: ")).strip()
    if not goal:
        parser.error("A non-empty research goal is required.")

    try:
        settings = Settings.from_env()
        planner = ResearchPlanner(api_key=settings.groq_api_key)
        tools = {
            "web_search": WebSearchTool(api_key=settings.tavily_api_key),
            "web_reader": WebReaderTool(),
            "calculator": SafeCalculator(),
        }
        agent = ResearchAgent(
            planner=planner,
            tools=tools,
            max_retries=settings.max_tool_retries,
            max_execution_steps=args.max_steps,
        )
        state = agent.run(goal)
        report_generator = ResearchReportGenerator(
            api_key=settings.groq_api_key
        )
        report = report_generator.generate(state)
        report_paths = report_generator.save(report)
        markdown_report = report_generator.to_markdown(report)
        state["final_report"] = markdown_report
        state["report_markdown"] = markdown_report
    except KeyboardInterrupt:
        print("\nExecution cancelled.", file=sys.stderr)
        return 130
    except Exception as exc:
        message = sanitize_sensitive_text(
            f"{type(exc).__name__}: {exc}"
        )[:500]
        print(f"ResearchPilot failed: {message}", file=sys.stderr)
        return 1

    print(f"Markdown report saved to: {report_paths['markdown']}")
    print(f"JSON report saved to: {report_paths['json']}")
    print("\n" + markdown_report)
    print("\nStructured JSON report:")
    print(report_generator.to_json(report))
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
