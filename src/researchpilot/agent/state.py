"""Typed shared state for planning and autonomous execution nodes."""

from typing import Any, Literal, NotRequired, TypedDict


ToolName = Literal["web_search", "web_reader", "calculator"]
RunStatus = Literal["pending", "running", "completed", "partial", "failed"]
TaskStatus = Literal["pending", "running", "completed", "failed"]
ToolCallStatus = Literal["success", "failure"]


class ResearchTask(TypedDict):
    """A task in the same shape produced by ``ResearchPlanner``."""

    task_id: str
    description: str
    required_tool: ToolName
    expected_result: str
    dependencies: list[str]
    status: NotRequired[TaskStatus]


class TaskResult(TypedDict):
    """Outcome and evidence collected while executing one research task."""

    task_id: str
    status: TaskStatus
    summary: str
    source_urls: list[str]
    error: str | None


class ToolExecutionResult(TypedDict):
    """Structured result from one tool call, including its raw output."""

    task_id: str
    tool_name: ToolName
    input_summary: str
    status: ToolCallStatus
    output: Any
    output_summary: str
    error: str | None
    attempt: int
    timestamp: NotRequired[str]


class ToolEvent(TypedDict):
    """Auditable execution-history entry for a tool call or retry."""

    task_id: str
    tool_name: ToolName
    status: ToolCallStatus
    attempt: int
    input_summary: str
    output_summary: str
    source_urls: list[str]
    error: str | None
    timestamp: NotRequired[str]


class ResearchState(TypedDict):
    """Shared workflow data, prepared for execution without implementing it."""

    run_id: str
    goal: str
    plan: list[ResearchTask]
    approved: bool
    current_task_index: int
    task_results: list[TaskResult]
    tool_events: list[ToolEvent]
    report_markdown: str | None
    status: RunStatus
    error: str | None
    current_task: ResearchTask | None
    completed_tasks: list[TaskResult]
    failed_tasks: list[TaskResult]
    tool_results: list[ToolExecutionResult]
    execution_history: list[ToolEvent]
    retry_counts: dict[str, int]
    final_report: str | None
    execution_steps: int
    max_execution_steps: int
