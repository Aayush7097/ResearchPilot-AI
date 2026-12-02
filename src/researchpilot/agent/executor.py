"""Single-attempt execution for planner-selected research tools."""

import re
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel

from researchpilot.tools import SafeCalculator, WebReaderTool, WebSearchTool
from researchpilot.tools.web_reader import normalize_source_url

from .state import (
    ResearchState,
    ResearchTask,
    TaskResult,
    TaskStatus,
    ToolCallStatus,
    ToolEvent,
    ToolExecutionResult,
)
from .observability import log_execution_event, sanitize_log_value


MAX_READER_URLS = 1
_ARITHMETIC_PATTERN = re.compile(
    r"(?<![\w.])[-+]?\d+(?:\.\d+)?"
    r"(?:\s*(?:\*\*|//|[+*/%\-])\s*[-+]?\d+(?:\.\d+)?)+"
    r"(?![\w]|\.\d)"
)


class ToolInputError(ValueError):
    """Raised when a planned task cannot be translated to safe tool input."""


class AgentExecutor:
    """Select and call the tool named by the current planner task.

    Each call to execute performs at most one attempt. The evaluator decides
    whether another attempt is warranted, which keeps retry routing visible
    in the graph and bounds every cycle.
    """

    def __init__(
        self,
        *,
        tools: Mapping[str, Any] | None = None,
        observer: Callable[[str], None] = print,
        max_reader_urls: int = MAX_READER_URLS,
        max_execution_steps: int | None = None,
    ) -> None:
        self.tools = dict(
            {
                "web_search": WebSearchTool(),
                "web_reader": WebReaderTool(),
                "calculator": SafeCalculator(),
            }
            if tools is None
            else tools
        )
        self.observer = observer
        self.max_reader_urls = max_reader_urls
        if max_execution_steps is not None and not 1 <= max_execution_steps <= 100:
            raise ValueError("max_execution_steps must be between 1 and 100.")
        self.max_execution_steps = max_execution_steps

    def execute(self, state: ResearchState) -> dict[str, Any]:
        """Run the next planner task or record a blocked/limited task."""
        plan = [dict(task) for task in state["plan"]]
        task_index = state["current_task_index"]
        if task_index >= len(plan):
            return {"current_task": None}

        task = plan[task_index]
        task_id = task["task_id"]
        completed_ids = {result["task_id"] for result in state["completed_tasks"]}
        failed_ids = {result["task_id"] for result in state["failed_tasks"]}
        failed_dependencies = set(task.get("dependencies", [])) & failed_ids
        unmet_dependencies = set(task.get("dependencies", [])) - completed_ids

        if failed_dependencies or unmet_dependencies:
            reason = (
                "Required task(s) failed: "
                + ", ".join(sorted(failed_dependencies))
                if failed_dependencies
                else "Required task(s) have not completed: "
                + ", ".join(sorted(unmet_dependencies))
            )
            log_execution_event(
                self.observer,
                task_id=task_id,
                tool_name=task["required_tool"],
                attempt=state["retry_counts"].get(task_id, 0) + 1,
                status="blocked",
                error=reason,
                recovery="skip_task",
            )
            failure = self._task_result(task_id, "failed", "", reason)
            plan[task_index]["status"] = "failed"
            return self._advance_without_tool(state, plan, failure, reason)

        step_limit = min(
            state["max_execution_steps"],
            self.max_execution_steps or state["max_execution_steps"],
        )
        if state["execution_steps"] >= step_limit:
            reason = (
                "Maximum execution step limit reached "
                f"({step_limit})."
            )
            for pending in plan[task_index:]:
                pending_reason = (
                    reason
                    if pending["task_id"] == task_id
                    else "Not run: " + reason
                )
                log_execution_event(
                    self.observer,
                    task_id=pending["task_id"],
                    tool_name=pending["required_tool"],
                    attempt=state["retry_counts"].get(pending["task_id"], 0) + 1,
                    status="not_run",
                    error=pending_reason,
                    recovery="terminate",
                )
            for pending in plan[task_index:]:
                if pending["task_id"] not in completed_ids | failed_ids:
                    pending_id = pending["task_id"]
                    pending["status"] = "failed"
                    failed_ids.add(pending_id)
                    result = self._task_result(
                        pending_id,
                        "failed",
                        "",
                        reason if pending_id == task_id else "Not run: " + reason,
                    )
                    state["failed_tasks"].append(result)
                    state["task_results"].append(result)
            return {
                "plan": plan,
                "failed_tasks": state["failed_tasks"],
                "task_results": state["task_results"],
                "current_task": None,
                "current_task_index": len(plan),
                "status": "failed",
                "error": reason,
            }

        current_task: ResearchTask = {**task, "status": "running"}
        plan[task_index]["status"] = "running"
        attempt = state["retry_counts"].get(task_id, 0) + 1
        tool_name = task["required_tool"]
        log_execution_event(
            self.observer,
            task_id=task_id,
            tool_name=tool_name,
            attempt=attempt,
            status="running",
            recovery="none",
            message=f"Task {task_index + 1}/{len(plan)} attempt started",
        )

        input_summary = "Input could not be prepared."
        tool_input: dict[str, Any] = {}
        requested_url: str | None = None
        try:
            tool_input = self._build_input(task, state)
            input_summary = self._summarize_input(tool_name, tool_input)
            requested_url = (
                tool_input.get("url") if tool_name == "web_reader" else None
            )
            tool = self.tools.get(tool_name)
            if tool is None:
                raise ToolInputError(f"No implementation is registered for {tool_name}.")
            output = self._invoke(tool_name, tool, tool_input)
            output_summary = self._summarize_output(output)
            urls = [sanitize_log_value(url) for url in self._extract_urls(output)]
            event_status: ToolCallStatus = "success"
            error = None
        except Exception as exc:  # Tool adapters may expose third-party errors.
            output = None
            urls = (
                [sanitize_log_value(requested_url)]
                if requested_url
                else []
            )
            output_summary = ""
            event_status = "failure"
            error = self._safe_error(exc)
        timestamp = log_execution_event(
            self.observer,
            task_id=task_id,
            tool_name=tool_name,
            attempt=attempt,
            status=event_status,
            error=error,
            recovery="none",
            message="Tool attempt finished",
        )

        result: ToolExecutionResult = {
            "task_id": task_id,
            "tool_name": tool_name,
            "input_summary": input_summary,
            "status": event_status,
            "output": output,
            "output_summary": output_summary,
            "error": error,
            "attempt": attempt,
            "timestamp": timestamp,
        }
        event: ToolEvent = {
            "task_id": task_id,
            "tool_name": tool_name,
            "status": event_status,
            "attempt": attempt,
            "input_summary": input_summary,
            "output_summary": output_summary,
            "source_urls": urls,
            "error": error,
            "timestamp": timestamp,
        }
        return {
            "plan": plan,
            "current_task": current_task,
            "tool_results": [*state["tool_results"], result],
            "tool_events": [*state["tool_events"], event],
            "execution_history": [*state["execution_history"], event],
            "execution_steps": state["execution_steps"] + 1,
            "status": "running",
        }

    def _build_input(
        self,
        task: ResearchTask,
        state: ResearchState,
    ) -> dict[str, Any]:
        """Derive only bounded arguments required by the selected tool."""
        tool_name = task["required_tool"]
        if tool_name == "web_search":
            query = (
                f"{task['description'].strip()} "
                f"Research goal: {state['goal'].strip()}"
            ).strip()
            if len(query) > 1000:
                query = query[:1000]
            if not query:
                raise ToolInputError("The search task has no usable query.")
            return {"query": query}

        if tool_name == "web_reader":
            dependency_ids = set(task.get("dependencies", []))
            sources: list[dict[str, Any]] = []
            for result in state["tool_results"]:
                if result["task_id"] in dependency_ids and result["status"] == "success":
                    sources.extend(self._extract_sources(result["output"]))

            attempted_urls: set[str] = set()
            for event in state["execution_history"]:
                if event["tool_name"] != "web_reader":
                    continue
                attempted_urls.update(
                    self._source_key(url) for url in event["source_urls"]
                )
                match = re.search(
                    r"\burl=(https?://\S+)",
                    event.get("input_summary", ""),
                )
                if match:
                    attempted_urls.add(self._source_key(match.group(1)))

            unique_sources: dict[str, dict[str, Any]] = {}
            for source in sources:
                key = self._source_key(str(source["url"]))
                if key not in attempted_urls:
                    unique_sources.setdefault(key, source)
            ranked_sources = sorted(
                unique_sources.values(),
                key=lambda source: (
                    -self._credibility_rank(str(source["url"])),
                    -(source["score"] or 0.0),
                    str(source["title"]).casefold(),
                    str(source["url"]),
                ),
            )
            selected_sources = ranked_sources[: self.max_reader_urls]
            if not selected_sources:
                previous_source_error = next(
                    (
                        event.get("error")
                        for event in reversed(state["execution_history"])
                        if event["tool_name"] == "web_reader" and event.get("error")
                    ),
                    None,
                )
                detail = (
                    f" Previous source error: {previous_source_error}"
                    if previous_source_error
                    else ""
                )
                raise ToolInputError(
                    "No source URL was available from the task dependencies "
                    "that has not already been attempted." + detail
                )
            return {"url": str(selected_sources[0]["url"])}

        if tool_name == "calculator":
            expression = self._find_expression(task["description"], state["goal"])
            if expression is None:
                raise ToolInputError(
                    "No explicit arithmetic expression was found in the task "
                    "description or user goal."
                )
            return {"expression": expression}

        raise ToolInputError(f"Unsupported tool name: {tool_name}.")

    @staticmethod
    def _invoke(tool_name: str, tool: Any, tool_input: dict[str, Any]) -> Any:
        methods = {
            "web_search": "search",
            "web_reader": "read",
            "calculator": "calculate",
        }
        method = getattr(tool, methods[tool_name], None)
        if not callable(method):
            raise ToolInputError(f"The {tool_name} tool has no compatible method.")
        return method(**tool_input)

    @staticmethod
    def _find_expression(description: str, goal: str) -> str | None:
        for text in (description, goal):
            match = _ARITHMETIC_PATTERN.search(text)
            if match:
                return match.group(0).strip()
        return None

    @classmethod
    def _extract_urls(cls, output: Any) -> list[str]:
        """Extract URL fields from known structured tool outputs."""
        found: list[str] = []
        if isinstance(output, BaseModel):
            found.extend(cls._extract_urls(output.model_dump(mode="python")))
        elif isinstance(output, Mapping):
            for key, value in output.items():
                if str(key).casefold() in {"url", "source_url"}:
                    candidate = str(value)
                    if urlsplit(candidate).scheme in {"http", "https"}:
                        found.append(candidate)
                elif isinstance(value, (Mapping, list, tuple, BaseModel)):
                    found.extend(cls._extract_urls(value))
        elif isinstance(output, (list, tuple)):
            for value in output:
                found.extend(cls._extract_urls(value))
        return list(dict.fromkeys(found))

    @classmethod
    def _extract_sources(cls, output: Any) -> list[dict[str, Any]]:
        """Extract Tavily source titles, URLs, and scores without losing metadata."""
        if isinstance(output, BaseModel):
            output = output.model_dump(mode="python")
        if isinstance(output, Mapping):
            results = output.get("results")
            if isinstance(results, (list, tuple)):
                sources: list[dict[str, Any]] = []
                for item in results:
                    if isinstance(item, BaseModel):
                        item = item.model_dump(mode="python")
                    if isinstance(item, Mapping) and item.get("url"):
                        url = str(item["url"])
                        if urlsplit(url).scheme in {"http", "https"}:
                            sources.append(
                                {
                                    "title": str(item.get("title") or ""),
                                    "url": url,
                                    "score": item.get("score")
                                    if isinstance(item.get("score"), (int, float))
                                    else 0.0,
                                }
                            )
                return sources
        return [
            {"title": "", "url": url, "score": 0.0}
            for url in cls._extract_urls(output)
        ]

    @staticmethod
    def _source_key(url: str) -> str:
        """Normalize URL variants for duplicate-source checks."""
        return normalize_source_url(url)

    @staticmethod
    def _credibility_rank(url: str) -> int:
        hostname = (urlsplit(url).hostname or "").casefold().rstrip(".")
        suffixes = (
            ".gov",
            ".gov.in",
            ".edu",
            ".edu.in",
            ".ac.uk",
            ".ac.in",
        )
        return 2 if hostname.endswith(suffixes) else 1

    @staticmethod
    def _summarize_input(tool_name: str, tool_input: dict[str, Any]) -> str:
        summary = f"{tool_name} input: " + "; ".join(
            f"{key}={str(value)[:300]}" for key, value in tool_input.items()
        )
        return sanitize_log_value(summary)

    @staticmethod
    def _summarize_output(output: Any) -> str:
        if isinstance(output, BaseModel):
            data = output.model_dump(mode="json")
        elif isinstance(output, Mapping):
            data = dict(output)
        else:
            data = output
        summary = str(data)
        summary = summary if len(summary) <= 1200 else summary[:1197] + "..."
        return sanitize_log_value(summary)

    @staticmethod
    def _task_result(
        task_id: str,
        status: TaskStatus,
        summary: str,
        error: str | None,
    ) -> TaskResult:
        return {
            "task_id": task_id,
            "status": status,
            "summary": summary,
            "source_urls": [],
            "error": error,
        }

    @staticmethod
    def _advance_without_tool(
        state: ResearchState,
        plan: list[ResearchTask],
        result: TaskResult,
        reason: str,
    ) -> dict[str, Any]:
        plan[state["current_task_index"]]["status"] = "failed"
        return {
            "plan": plan,
            "current_task": None,
            "failed_tasks": [*state["failed_tasks"], result],
            "task_results": [*state["task_results"], result],
            "current_task_index": state["current_task_index"] + 1,
            "status": "running",
            "error": reason,
        }

    @staticmethod
    def _safe_error(exc: Exception) -> str:
        return sanitize_log_value(f"{type(exc).__name__}: {exc}")
