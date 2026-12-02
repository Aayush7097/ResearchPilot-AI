"""LangGraph orchestration for autonomous research execution."""

import uuid
from collections.abc import Callable, Mapping
from typing import Any

from langgraph.graph import END, START, StateGraph

from .evaluator import TaskEvaluator
from .executor import AgentExecutor
from .planner import ResearchPlan, ResearchPlanner
from .observability import log_execution_event
from .state import ResearchState


DEFAULT_MAX_EXECUTION_STEPS = 30
DEFAULT_MAX_RETRIES = 2


def create_initial_state(
    goal: str,
    *,
    max_execution_steps: int = DEFAULT_MAX_EXECUTION_STEPS,
) -> ResearchState:
    """Build a fully initialized graph state for a new natural-language goal."""
    if not goal.strip():
        raise ValueError("The research goal must not be empty.")
    if not 1 <= max_execution_steps <= 100:
        raise ValueError("max_execution_steps must be between 1 and 100.")
    return {
        "run_id": str(uuid.uuid4()),
        "goal": goal.strip(),
        "plan": [],
        "approved": True,
        "current_task_index": 0,
        "task_results": [],
        "tool_events": [],
        "report_markdown": None,
        "status": "pending",
        "error": None,
        "current_task": None,
        "completed_tasks": [],
        "failed_tasks": [],
        "tool_results": [],
        "execution_history": [],
        "retry_counts": {},
        "final_report": None,
        "execution_steps": 0,
        "max_execution_steps": max_execution_steps,
    }


def build_research_graph(
    *,
    planner: Any | None = None,
    tools: Mapping[str, Any] | None = None,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_execution_steps: int = DEFAULT_MAX_EXECUTION_STEPS,
    observer: Callable[[str], None] = print,
) -> Any:
    """Compile planner, executor, and evaluator nodes into a StateGraph.

    Planner and tools are injectable for offline tests. When omitted, their
    existing API-backed implementations are used.
    """
    if not 1 <= max_execution_steps <= 100:
        raise ValueError("max_execution_steps must be between 1 and 100.")
    if not 0 <= max_retries <= 5:
        raise ValueError("max_retries must be between 0 and 5.")

    active_planner = planner if planner is not None else ResearchPlanner()
    executor = AgentExecutor(
        tools=tools,
        observer=observer,
        max_execution_steps=max_execution_steps,
    )
    evaluator = TaskEvaluator(max_retries=max_retries, observer=observer)

    def planner_node(state: ResearchState) -> dict[str, Any]:
        """Generate and print the LLM-selected plan before tool execution."""
        if state["plan"]:
            plan = [dict(task) for task in state["plan"]]
        else:
            try:
                raw_plan = active_planner.create_plan(state["goal"])
                research_plan = (
                    raw_plan
                    if isinstance(raw_plan, ResearchPlan)
                    else ResearchPlan.model_validate(raw_plan)
                )
                plan = [
                    {**task.model_dump(), "status": "pending"}
                    for task in research_plan.tasks
                ]
            except Exception as exc:
                error = AgentExecutor._safe_error(exc)
                log_execution_event(
                    observer,
                    task_id="planner",
                    tool_name="planner",
                    attempt=1,
                    status="failure",
                    error=error,
                    recovery="terminate",
                    message="Planning failed",
                )
                report = (
                    "# Research execution report\n\n"
                    f"**Goal:** {state['goal']}\n"
                    "**Status:** failed\n\n"
                    f"Planning failed: {error}"
                )
                return {
                    "plan": [],
                    "status": "failed",
                    "error": error,
                    "final_report": report,
                    "report_markdown": report,
                    "current_task_index": 0,
                }

        if not plan:
            error = "The planner returned an empty task plan."
            log_execution_event(
                observer,
                task_id="planner",
                tool_name="planner",
                attempt=1,
                status="failure",
                error=error,
                recovery="terminate",
                message="Planner returned no tasks",
            )
            return {
                "plan": [],
                "status": "failed",
                "error": error,
                "final_report": error,
                "report_markdown": error,
            }

        log_execution_event(
            observer,
            task_id="run",
            tool_name="planner",
            attempt=0,
            status="planned",
            recovery="none",
            message="[plan] generated execution plan",
        )
        for index, task in enumerate(plan, start=1):
            dependencies = ", ".join(task.get("dependencies", [])) or "none"
            log_execution_event(
                observer,
                task_id=task["task_id"],
                tool_name=task["required_tool"],
                attempt=0,
                status="planned",
                recovery="none",
                message=(
                    f"{index}/{len(plan)}: {task['description']} "
                    f"(depends on: {dependencies})"
                ),
            )
        return {"plan": plan, "status": "running", "error": None}

    def after_planning(state: ResearchState) -> str:
        return END if state["status"] == "failed" else "executor"

    def after_evaluation(state: ResearchState) -> str:
        if state["current_task_index"] >= len(state["plan"]):
            return END
        return "executor"

    builder = StateGraph(ResearchState)
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor.execute)
    builder.add_node("evaluator", evaluator.evaluate)
    builder.add_edge(START, "planner")
    builder.add_conditional_edges(
        "planner",
        after_planning,
        {END: END, "executor": "executor"},
    )
    builder.add_edge("executor", "evaluator")
    builder.add_conditional_edges(
        "evaluator",
        after_evaluation,
        {END: END, "executor": "executor"},
    )
    return builder.compile()


class ResearchAgent:
    """Convenience wrapper that builds and invokes the compiled graph."""

    def __init__(
        self,
        *,
        planner: Any | None = None,
        tools: Mapping[str, Any] | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        max_execution_steps: int = DEFAULT_MAX_EXECUTION_STEPS,
        observer: Callable[[str], None] = print,
    ) -> None:
        self.max_execution_steps = max_execution_steps
        self.graph = build_research_graph(
            planner=planner,
            tools=tools,
            max_retries=max_retries,
            max_execution_steps=max_execution_steps,
            observer=observer,
        )

    def run(self, goal: str) -> ResearchState:
        """Plan and execute a goal, returning the complete execution state."""
        initial_state = create_initial_state(
            goal,
            max_execution_steps=self.max_execution_steps,
        )
        recursion_limit = self.max_execution_steps * 2 + 32
        return self.graph.invoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
