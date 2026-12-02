"""Compatibility checks for shared workflow state and registered tools."""

from typing import get_args

from researchpilot.agent.planner import AvailableTool, PlannedTask, ResearchPlan
from researchpilot.agent.state import (
    ResearchState,
    ResearchTask,
    ToolName,
)
from researchpilot.tools import SafeCalculator, WebReaderTool, WebSearchTool


def test_planner_and_shared_state_use_the_same_tool_names() -> None:
    supported = {"web_search", "web_reader", "calculator"}

    assert set(get_args(ToolName)) == supported
    assert get_args(AvailableTool) == get_args(ToolName)
    assert set(get_args(PlannedTask.model_fields["required_tool"].annotation)) == supported


def test_planned_tools_have_compatible_callable_interfaces() -> None:
    tool_methods = {
        "web_search": (WebSearchTool, "search"),
        "web_reader": (WebReaderTool, "read"),
        "calculator": (SafeCalculator, "calculate"),
    }
    plan = ResearchPlan.model_validate(
        {
            "tasks": [
                {
                    "task_id": tool_name,
                    "description": f"Run the {tool_name} tool.",
                    "required_tool": tool_name,
                    "expected_result": "A structured tool result.",
                    "dependencies": [],
                }
                for tool_name in tool_methods
            ]
        }
    )

    for task in plan.tasks:
        tool_class, method_name = tool_methods[task.required_tool]
        assert callable(getattr(tool_class, method_name))


def test_shared_state_covers_planning_execution_and_reporting() -> None:
    state_keys = ResearchState.__annotations__
    task_keys = ResearchTask.__annotations__

    assert {
        "goal",
        "plan",
        "current_task",
        "completed_tasks",
        "failed_tasks",
        "tool_results",
        "execution_history",
        "retry_counts",
        "final_report",
    } <= state_keys.keys()
    assert {"task_id", "required_tool", "dependencies", "status"} <= task_keys.keys()

