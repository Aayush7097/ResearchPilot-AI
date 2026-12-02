"""Task-result validation and bounded retry decisions."""

import math
import re
from collections.abc import Callable
from typing import Any

import requests

from researchpilot.tools.calculator import CalculatorOutput
from researchpilot.tools.web_reader import (
    WebReaderOutput,
    WebReaderRequestError,
    WebReaderResponseError,
    WebReaderTimeoutError,
    normalize_source_url,
    validate_readable_content,
)
from researchpilot.tools.web_search import (
    WebSearchOutput,
    WebSearchTimeoutError,
)

from .state import ResearchState, TaskResult
from .observability import log_execution_event


class TaskEvaluator:
    """Validate tool output and decide retry, continue, or terminate."""

    def __init__(
        self,
        *,
        max_retries: int = 2,
        observer: Callable[[str], None] = print,
    ) -> None:
        if not 0 <= max_retries <= 5:
            raise ValueError("max_retries must be between 0 and 5.")
        self.max_retries = max_retries
        self.observer = observer

    def evaluate(self, state: ResearchState) -> dict[str, Any]:
        """Evaluate the latest attempt and update task/run status."""
        task = state["current_task"]
        if task is None or not state["tool_results"]:
            return self._finish_if_done(state)

        attempt_result = state["tool_results"][-1]
        if attempt_result["task_id"] != task["task_id"]:
            return self._finish_if_done(state)

        is_useful, validation_message = self._validate_output(
            task["required_tool"], attempt_result
        )
        if is_useful and task["required_tool"] == "web_reader":
            output = attempt_result["output"]
            output_url = self._normalized_url(str(output.url))
            completed_ids = {
                item["task_id"] for item in state["completed_tasks"]
            }
            duplicate = any(
                prior["task_id"] in completed_ids
                and prior["task_id"] != task["task_id"]
                and prior["tool_name"] == "web_reader"
                and prior["status"] == "success"
                and isinstance(prior["output"], WebReaderOutput)
                and self._normalized_url(str(prior["output"].url)) == output_url
                for prior in state["tool_results"]
            )
            if duplicate:
                is_useful = False
                validation_message = (
                    "Web reader returned a duplicate source already read by "
                    "another completed task."
                )
        if attempt_result["status"] == "success" and is_useful:
            source_urls = self._urls_for_task(state, task["task_id"])
            result: TaskResult = {
                "task_id": task["task_id"],
                "status": "completed",
                "summary": attempt_result["output_summary"],
                "source_urls": source_urls,
                "error": None,
            }
            plan = [dict(item) for item in state["plan"]]
            plan[state["current_task_index"]]["status"] = "completed"
            log_execution_event(
                self.observer,
                task_id=task["task_id"],
                tool_name=task["required_tool"],
                attempt=attempt_result["attempt"],
                status="completed",
                recovery="continue",
                message="Task evaluation succeeded",
            )
            return self._advance(state, plan, result, completed=True)

        event_was_corrected = False
        if attempt_result["status"] == "success":
            error = validation_message or "The tool returned an unusable result."
            attempt_result = {
                **attempt_result,
                "status": "failure",
                "error": error,
            }
            tool_results = [*state["tool_results"][:-1], attempt_result]
            execution_history = self._mark_latest_event_failed(
                state["execution_history"],
                task["task_id"],
                attempt_result["attempt"],
                error,
            )
            tool_events = self._mark_latest_event_failed(
                state["tool_events"],
                task["task_id"],
                attempt_result["attempt"],
                error,
            )
            state = {
                **state,
                "tool_results": tool_results,
                "execution_history": execution_history,
                "tool_events": tool_events,
            }
            event_was_corrected = True

        error = (
            attempt_result["error"]
            or validation_message
            or "The tool returned an unusable result."
        )
        retry_counts = dict(state["retry_counts"])
        retries_used = retry_counts.get(task["task_id"], 0)
        if self._is_retryable(attempt_result) and retries_used < self.max_retries:
            retry_counts[task["task_id"]] = retries_used + 1
            log_execution_event(
                self.observer,
                task_id=task["task_id"],
                tool_name=task["required_tool"],
                attempt=attempt_result["attempt"],
                status="failure",
                error=error,
                recovery=(
                    f"retry {retry_counts[task['task_id']]}/{self.max_retries}"
                ),
                message="Transient failure; retry scheduled",
            )
            updates = {
                "retry_counts": retry_counts,
                "status": "running",
                "error": error,
            }
            if event_was_corrected:
                updates.update(
                    {
                        "tool_results": state["tool_results"],
                        "execution_history": state["execution_history"],
                        "tool_events": state["tool_events"],
                    }
                )
            return updates

        result = {
            "task_id": task["task_id"],
            "status": "failed",
            "summary": "",
            "source_urls": [],
            "error": error,
        }
        plan = [dict(item) for item in state["plan"]]
        plan[state["current_task_index"]]["status"] = "failed"
        log_execution_event(
            self.observer,
            task_id=task["task_id"],
            tool_name=task["required_tool"],
            attempt=attempt_result["attempt"],
            status="failure",
            error=error,
            recovery="terminate_task",
            message="Task evaluation failed",
        )
        updates = self._advance(state, plan, result, completed=False, error=error)
        if event_was_corrected:
            updates.update(
                {
                    "tool_results": state["tool_results"],
                    "execution_history": state["execution_history"],
                    "tool_events": state["tool_events"],
                }
            )
        return updates

    def _finish_if_done(self, state: ResearchState) -> dict[str, Any]:
        if state["current_task_index"] < len(state["plan"]):
            return {"status": "running"}
        completed = len(state["completed_tasks"])
        failed = len(state["failed_tasks"])
        status = "completed" if failed == 0 else "partial" if completed else "failed"
        report = self._build_report(state, status)
        log_execution_event(
            self.observer,
            task_id="run",
            tool_name="workflow",
            attempt=0,
            status=status,
            error=state["error"],
            recovery="terminate",
            message=f"finished with status: {status}",
        )
        return {
            "status": status,
            "final_report": report,
            "report_markdown": report,
            "current_task": None,
        }

    def _advance(
        self,
        state: ResearchState,
        plan: list[dict[str, Any]],
        result: TaskResult,
        *,
        completed: bool,
        error: str | None = None,
    ) -> dict[str, Any]:
        completed_tasks = list(state["completed_tasks"])
        failed_tasks = list(state["failed_tasks"])
        (completed_tasks if completed else failed_tasks).append(result)
        task_results = [*state["task_results"], result]
        next_index = state["current_task_index"] + 1
        updates: dict[str, Any] = {
            "plan": plan,
            "current_task": None,
            "completed_tasks": completed_tasks,
            "failed_tasks": failed_tasks,
            "task_results": task_results,
            "current_task_index": next_index,
            "status": "running",
            "error": error,
        }
        if next_index >= len(plan):
            completed_count = len(completed_tasks)
            failed_count = len(failed_tasks)
            status = (
                "completed"
                if failed_count == 0
                else "partial"
                if completed_count
                else "failed"
            )
            report = self._build_report({**state, **updates}, status)
            updates.update(
                {
                    "status": status,
                    "final_report": report,
                    "report_markdown": report,
                }
            )
            log_execution_event(
                self.observer,
                task_id="run",
                tool_name="workflow",
                attempt=0,
                status=status,
                error=error,
                recovery="terminate",
                message=f"finished with status: {status}",
            )
        return updates

    @staticmethod
    def _validate_output(tool_name: str, result: dict[str, Any]) -> tuple[bool, str]:
        if result["status"] != "success":
            return False, result["error"] or "Tool execution failed."

        output = result["output"]
        if tool_name == "web_search":
            if not isinstance(output, WebSearchOutput) or not output.results:
                return False, "Web search returned no usable sources."
            return True, ""
        if tool_name == "web_reader":
            if (
                not isinstance(output, WebReaderOutput)
                or not output.content.strip()
                or not str(output.url).startswith(("http://", "https://"))
            ):
                return False, "Web reader returned no usable page content."
            content_error = validate_readable_content(
                output.title,
                output.content,
            )
            if content_error:
                return False, f"Web reader returned invalid content: {content_error}"
            return True, ""
        if tool_name == "calculator":
            if (
                not isinstance(output, CalculatorOutput)
                or isinstance(output.result, bool)
                or not isinstance(output.result, (int, float))
                or (isinstance(output.result, float) and not math.isfinite(output.result))
            ):
                return False, "Calculator returned an invalid numeric result."
            return True, ""
        return False, f"Unsupported tool name: {tool_name}."

    @staticmethod
    def _is_retryable(result: dict[str, Any]) -> bool:
        if result["status"] != "failure":
            return False
        error = result["error"] or ""
        retryable_types = (
            WebSearchTimeoutError,
            WebReaderRequestError,
            WebReaderTimeoutError,
            requests.Timeout,
            requests.ConnectionError,
            TimeoutError,
            ConnectionError,
        )
        # Safe error strings retain exception type but omit sensitive details.
        if error.startswith("WebSearchAPIError:"):
            return "Tavily search failed (" in error
        if any(
            error.startswith(f"{error_type.__name__}:")
            for error_type in retryable_types
        ):
            return True
        if error.startswith("WebReaderHTTPError:"):
            status_match = re.search(r"HTTP status (\d{3})", error)
            if status_match:
                status_code = int(status_match.group(1))
                # A 403 is specific to one source URL. Retrying is useful
                # only because the executor excludes every attempted URL
                # and can select another search candidate.
                return status_code in {403, 408, 425, 429} or status_code >= 500
        if error.startswith("WebReaderResponseError:"):
            return True
        if error.startswith("Web reader returned invalid content:") or error.startswith(
            "Web reader returned a duplicate source"
        ):
            return True
        return False

    @staticmethod
    def _normalized_url(url: str) -> str:
        return normalize_source_url(url)

    @staticmethod
    def _urls_for_task(state: ResearchState, task_id: str) -> list[str]:
        urls: list[str] = []
        for event in state["execution_history"]:
            if event["task_id"] == task_id and event["status"] == "success":
                urls.extend(event["source_urls"])
        return list(dict.fromkeys(urls))

    @staticmethod
    def _mark_latest_event_failed(
        events: list[dict[str, Any]],
        task_id: str,
        attempt: int,
        error: str,
    ) -> list[dict[str, Any]]:
        updated = list(events)
        for index in range(len(updated) - 1, -1, -1):
            event = updated[index]
            if event["task_id"] == task_id and event["attempt"] == attempt:
                updated[index] = {
                    **event,
                    "status": "failure",
                    "error": error,
                    "output_summary": "",
                }
                break
        return updated

    @staticmethod
    def _build_report(state: ResearchState, status: str) -> str:
        lines = [
            "# Research execution report",
            "",
            f"**Goal:** {state['goal']}",
            f"**Status:** {status}",
            "",
            "## Tasks",
            "",
        ]
        results_by_id = {item["task_id"]: item for item in state["task_results"]}
        for task in state["plan"]:
            result = results_by_id.get(task["task_id"])
            task_status = result["status"] if result else "failed"
            lines.append(
                f"- **{task['task_id']}** ({task['required_tool']}): {task_status}"
            )
            if result and result["summary"]:
                lines.append(f"  - Result: {result['summary']}")
            if result and result["error"]:
                lines.append(f"  - Error: {result['error']}")
            if result:
                lines.extend(f"  - Source: {url}" for url in result["source_urls"])
        return "\n".join(lines)
