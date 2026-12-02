"""Executor, evaluator, and LangGraph workflow tests using offline doubles."""

from typing import Any
from datetime import datetime
from urllib.parse import urlsplit

import pytest

from researchpilot.agent.evaluator import TaskEvaluator
from researchpilot.agent.executor import AgentExecutor, ToolInputError
from researchpilot.agent.graph import (
    ResearchAgent,
    create_initial_state,
)
from researchpilot.agent.planner import PlannerAPIError, ResearchPlan
from researchpilot.tools import (
    CalculatorOutput,
    SafeCalculator,
    WebReaderOutput,
    WebSearchOutput,
)
from researchpilot.tools.web_search import WebSearchTimeoutError
from researchpilot.tools.web_reader import WebReaderHTTPError


def _plan(*tasks: dict[str, Any]) -> ResearchPlan:
    return ResearchPlan.model_validate({"tasks": list(tasks)})


def _task(
    task_id: str,
    tool: str,
    description: str,
    dependencies: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "description": description,
        "required_tool": tool,
        "expected_result": "A useful structured result.",
        "dependencies": dependencies or [],
    }


class FakePlanner:
    def __init__(self, plan: ResearchPlan) -> None:
        self.plan = plan
        self.goals: list[str] = []

    def create_plan(self, goal: str) -> ResearchPlan:
        self.goals.append(goal)
        return self.plan


class FakeSearch:
    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.queries: list[str] = []

    def search(self, query: str) -> WebSearchOutput:
        self.queries.append(query)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeReader:
    def __init__(self, output: WebReaderOutput) -> None:
        self.output = output
        self.urls: list[str] = []

    def read(self, url: str) -> WebReaderOutput:
        self.urls.append(url)
        return self.output


class URLReader:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def read(self, url: str) -> WebReaderOutput:
        self.urls.append(url)
        return WebReaderOutput(
            title=f"Article: {urlsplit(url).hostname}",
            url=url,
            content="Meaningful article content with evidence, findings, context, and several useful supporting observations.",
        )


class ForbiddenThenAlternativeReader:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def read(self, url: str) -> WebReaderOutput:
        self.urls.append(url)
        if "blocked.example" in url:
            raise WebReaderHTTPError("The webpage returned HTTP status 403.")
        return WebReaderOutput(
            title="Accessible research article",
            url=url,
            content="Meaningful article content contains evidence, context, and several useful observations.",
        )


class ContentOutcomeReader:
    def __init__(self) -> None:
        self.urls: list[str] = []

    def read(self, url: str) -> WebReaderOutput:
        self.urls.append(url)
        if len(self.urls) == 1:
            return WebReaderOutput(
                title="Login",
                url=url,
                content="Sign in with your account and password to continue.",
            )
        return WebReaderOutput(
            title="Research article",
            url=url,
            content="Meaningful article content with evidence, findings, context, and several useful supporting observations.",
        )


class FakeCalculator:
    def __init__(self) -> None:
        self.expressions: list[str] = []

    def calculate(self, expression: str) -> CalculatorOutput:
        self.expressions.append(expression)
        return SafeCalculator().calculate(expression)


def _successful_outputs() -> tuple[WebSearchOutput, WebReaderOutput]:
    search = WebSearchOutput.model_validate(
        {
            "query": "find authoritative sources",
            "results": [
                {
                    "title": "Source",
                    "url": "https://example.com/source",
                    "content": "Evidence from the source includes a measured change and several supporting observations.",
                    "score": 0.9,
                }
            ],
        }
    )
    reader = WebReaderOutput(
        title="Source",
        url="https://example.com/source",
        content="Evidence from the source includes a measured change and several supporting observations.",
    )
    return search, reader


def _agent_state(goal: str, plan: ResearchPlan) -> dict[str, Any]:
    state = create_initial_state(goal)
    state["plan"] = [
        {**task.model_dump(), "status": "pending"} for task in plan.tasks
    ]
    state["status"] = "running"
    return state


def test_executor_selects_tool_and_builds_query_from_planned_task() -> None:
    plan = _plan(_task("search-topic", "web_search", "Find sources about Mars."))
    state = _agent_state("Research Mars", plan)
    search = FakeSearch([_successful_outputs()[0]])
    executor = AgentExecutor(
        tools={"web_search": search},
        observer=lambda _: None,
    )

    update = executor.execute(state)  # type: ignore[arg-type]

    assert search.queries == [
        "Find sources about Mars. Research goal: Research Mars"
    ]
    assert update["tool_results"][0]["tool_name"] == "web_search"
    assert update["tool_results"][0]["status"] == "success"
    assert update["execution_history"][0]["attempt"] == 1


def test_evaluator_never_marks_a_failed_attempt_as_successful() -> None:
    plan = _plan(_task("search-topic", "web_search", "Find sources about Mars."))
    state = _agent_state("Research Mars", plan)
    state["current_task"] = {**state["plan"][0], "status": "running"}
    state["tool_results"].append(
        {
            "task_id": "search-topic",
            "tool_name": "web_search",
            "input_summary": "search input",
            "status": "failure",
            "output": None,
            "output_summary": "",
            "error": "WebSearchTimeoutError: Tavily search timed out.",
            "attempt": 1,
        }
    )
    evaluator = TaskEvaluator(max_retries=0, observer=lambda _: None)

    update = evaluator.evaluate(state)  # type: ignore[arg-type]

    assert update["failed_tasks"][0]["task_id"] == "search-topic"
    assert update["failed_tasks"][0]["status"] == "failed"
    assert update["completed_tasks"] == []
    assert update["status"] == "failed"


def test_graph_executes_generated_plan_in_dependency_order() -> None:
    search_output, reader_output = _successful_outputs()
    planner = FakePlanner(
        _plan(
            _task("find-sources", "web_search", "Find authoritative sources."),
            _task("read-sources", "web_reader", "Read a selected source.", ["find-sources"]),
            _task("calculate", "calculator", "Calculate 12 / 3.", ["read-sources"]),
        )
    )
    search = FakeSearch([search_output])
    reader = FakeReader(reader_output)
    calculator = FakeCalculator()
    logs: list[str] = []
    agent = ResearchAgent(
        planner=planner,
        tools={
            "web_search": search,
            "web_reader": reader,
            "calculator": calculator,
        },
        observer=logs.append,
    )

    state = agent.run("Research the topic and calculate 12 / 3.")

    assert planner.goals == ["Research the topic and calculate 12 / 3."]
    assert [event["tool_name"] for event in state["execution_history"]] == [
        "web_search",
        "web_reader",
        "calculator",
    ]
    assert reader.urls == ["https://example.com/source"]
    assert calculator.expressions == ["12 / 3"]
    assert state["status"] == "completed"
    assert len(state["completed_tasks"]) == 3
    assert state["failed_tasks"] == []
    assert state["final_report"]
    assert any("[plan]" in line for line in logs)
    assert any(
        "message=finished with status: completed" in line
        for line in logs
    )


def test_graph_logs_sanitized_planner_bad_request_details() -> None:
    error = PlannerAPIError(
        "Groq planning request failed "
        "(BadRequestError; HTTP 400; code=invalid_tool_schema): "
        "The schema was rejected.",
        status_code=400,
        provider_message="The schema was rejected.",
    )

    class FailingPlanner:
        def create_plan(self, goal: str) -> ResearchPlan:
            raise error

    logs: list[str] = []
    agent = ResearchAgent(
        planner=FailingPlanner(),
        tools={},
        observer=logs.append,
    )

    state = agent.run("Plan a research task.")

    assert state["status"] == "failed"
    assert "HTTP 400" in "\n".join(logs)
    assert "The schema was rejected." in "\n".join(logs)
    assert state["plan"] == []
    assert state["completed_tasks"] == []


def test_reader_selects_three_distinct_ranked_sources_and_skips_duplicate_urls() -> None:
    search_output = WebSearchOutput.model_validate(
        {
            "query": "find sources",
            "results": [
                {
                    "title": "First result duplicate",
                    "url": "https://research.example.org/article/?utm_source=a",
                    "content": "Search snippet one",
                    "score": 0.99,
                },
                {
                    "title": "Duplicate URL variant",
                    "url": "https://research.example.org/article/",
                    "content": "Search snippet duplicate",
                    "score": 0.98,
                },
                {
                    "title": "Government report",
                    "url": "https://data.example.gov/report",
                    "content": "Search snippet two",
                    "score": 0.75,
                },
                {
                    "title": "University report",
                    "url": "https://library.example.edu/research",
                    "content": "Search snippet three",
                    "score": 0.70,
                },
            ],
        }
    )
    planner = FakePlanner(
        _plan(
            _task("find-sources", "web_search", "Find three source pages."),
            _task("read-one", "web_reader", "Read a source.", ["find-sources"]),
            _task("read-two", "web_reader", "Read another source.", ["find-sources"]),
            _task("read-three", "web_reader", "Read a third source.", ["find-sources"]),
        )
    )
    search = FakeSearch([search_output])
    reader = URLReader()
    agent = ResearchAgent(
        planner=planner,
        tools={"web_search": search, "web_reader": reader},
        observer=lambda _: None,
    )

    state = agent.run("Compare three reliable sources.")

    assert state["status"] == "completed"
    assert len(reader.urls) == 3
    assert len({AgentExecutor._source_key(url) for url in reader.urls}) == 3
    assert reader.urls[0] == "https://data.example.gov/report"
    assert reader.urls[1] == "https://library.example.edu/research"


def test_duplicate_search_result_urls_are_deduplicated_before_reading() -> None:
    duplicate_results = WebSearchOutput.model_validate(
        {
            "query": "find sources",
            "results": [
                {
                    "title": "Preferred title",
                    "url": "https://example.org/research?utm_source=one",
                    "content": "First candidate",
                    "score": 0.9,
                },
                {
                    "title": "Duplicate alias",
                    "url": "https://example.org/research/",
                    "content": "Duplicate candidate",
                    "score": 0.8,
                },
            ],
        }
    )
    plan = _plan(
        _task("find-sources", "web_search", "Find sources."),
        _task("read-source", "web_reader", "Read a source.", ["find-sources"]),
    )
    state = _agent_state("Read a source.", plan)
    state["current_task_index"] = 1
    state["tool_results"].append(
        {
            "task_id": "find-sources",
            "tool_name": "web_search",
            "input_summary": "web_search input: query=research",
            "status": "success",
            "output": duplicate_results,
            "output_summary": "Two results with one URL.",
            "error": None,
            "attempt": 1,
        }
    )
    executor = AgentExecutor(tools={}, observer=lambda _: None)
    task = state["plan"][1]
    selected_input = executor._build_input(task, state)  # type: ignore[arg-type]
    assert selected_input["url"] == "https://example.org/research?utm_source=one"
    assert AgentExecutor._extract_sources(duplicate_results)[0]["title"] == (
        "Preferred title"
    )

    state["execution_history"].append(
        {
            "task_id": "read-source",
            "tool_name": "web_reader",
            "status": "failure",
            "attempt": 1,
            "input_summary": executor._summarize_input(
                "web_reader", selected_input
            ),
            "output_summary": "",
            "source_urls": [selected_input["url"]],
            "error": "simulated",
        }
    )
    with pytest.raises(ToolInputError, match="No source URL"):
        executor._build_input(task, state)  # type: ignore[arg-type]


def test_evaluator_rejects_http_success_with_login_page_output() -> None:
    plan = _plan(
        _task("find-sources", "web_search", "Find a source."),
        _task("read-source", "web_reader", "Read the source.", ["find-sources"]),
    )
    planner = FakePlanner(plan)
    search_output, _ = _successful_outputs()
    search = FakeSearch([search_output])
    reader = FakeReader(
        WebReaderOutput(
            title="Sign in",
            url="https://example.com/source",
            content="Please sign in with your account and password to continue.",
        )
    )
    agent = ResearchAgent(
        planner=planner,
        tools={"web_search": search, "web_reader": reader},
        max_retries=0,
        observer=lambda _: None,
    )

    state = agent.run("Read a useful source.")

    assert state["status"] == "partial"
    assert [item["task_id"] for item in state["completed_tasks"]] == ["find-sources"]
    assert [item["task_id"] for item in state["failed_tasks"]] == ["read-source"]
    assert state["tool_results"][-1]["status"] == "failure"
    assert "login page" in (state["tool_results"][-1]["error"] or "").casefold()


def test_evaluator_retries_invalid_page_content_using_an_alternate_source() -> None:
    search_output = WebSearchOutput.model_validate(
        {
            "query": "find sources",
            "results": [
                {
                    "title": "First candidate",
                    "url": "https://first.example/article",
                    "content": "Candidate one",
                    "score": 0.9,
                },
                {
                    "title": "Second candidate",
                    "url": "https://second.example/article",
                    "content": "Candidate two",
                    "score": 0.8,
                },
            ],
        }
    )
    planner = FakePlanner(
        _plan(
            _task("find-sources", "web_search", "Find source pages."),
            _task("read-source", "web_reader", "Read a source.", ["find-sources"]),
        )
    )
    reader = ContentOutcomeReader()
    agent = ResearchAgent(
        planner=planner,
        tools={
            "web_search": FakeSearch([search_output]),
            "web_reader": reader,
        },
        max_retries=1,
        observer=lambda _: None,
    )

    state = agent.run("Read a useful source.")

    assert state["status"] == "completed"
    assert len(set(reader.urls)) == 2
    assert state["retry_counts"] == {"read-source": 1}
    assert [result["status"] for result in state["tool_results"][-2:]] == [
        "failure",
        "success",
    ]
    assert state["completed_tasks"][-1]["task_id"] == "read-source"


def test_evaluator_rejects_duplicate_read_url() -> None:
    search_output, reader_output = _successful_outputs()
    second_search_output = WebSearchOutput.model_validate(
        {
            "query": "find sources",
            "results": [
                {
                    "title": "First source",
                    "url": "https://example.com/source",
                    "content": "First snippet",
                    "score": 0.9,
                },
                {
                    "title": "Second source",
                    "url": "https://example.com/second",
                    "content": "Second snippet",
                    "score": 0.8,
                },
            ],
        }
    )
    planner = FakePlanner(
        _plan(
            _task("find-sources", "web_search", "Find two sources."),
            _task("read-one", "web_reader", "Read the first source.", ["find-sources"]),
            _task("read-two", "web_reader", "Read another source.", ["find-sources"]),
        )
    )
    reader = FakeReader(reader_output)
    agent = ResearchAgent(
        planner=planner,
        tools={
            "web_search": FakeSearch([second_search_output or search_output]),
            "web_reader": reader,
        },
        max_retries=0,
        observer=lambda _: None,
    )

    state = agent.run("Read distinct sources.")

    assert state["status"] == "partial"
    assert [task["task_id"] for task in state["completed_tasks"]] == [
        "find-sources",
        "read-one",
    ]
    assert [task["task_id"] for task in state["failed_tasks"]] == ["read-two"]
    assert "duplicate source" in (state["failed_tasks"][0]["error"] or "").casefold()


def test_graph_retries_transient_tool_failure_and_records_each_attempt() -> None:
    search_output, _ = _successful_outputs()
    planner = FakePlanner(
        _plan(_task("find-sources", "web_search", "Find authoritative sources."))
    )
    search = FakeSearch([WebSearchTimeoutError("timed out"), search_output])
    agent = ResearchAgent(
        planner=planner,
        tools={"web_search": search},
        max_retries=1,
        observer=lambda _: None,
    )

    state = agent.run("Find reliable sources.")

    assert [item["attempt"] for item in state["execution_history"]] == [1, 2]
    assert [item["status"] for item in state["execution_history"]] == [
        "failure",
        "success",
    ]
    assert state["retry_counts"] == {"find-sources": 1}
    assert state["status"] == "completed"


def test_simulated_calculator_failure_recovers_to_57_with_timestamped_logs() -> None:
    class FlakyCalculator:
        def __init__(self) -> None:
            self.calls = 0

        def calculate(self, expression: str) -> CalculatorOutput:
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("simulated temporary calculator failure")
            return SafeCalculator().calculate(expression)

    planner = FakePlanner(
        _plan(_task("calculate-product", "calculator", "Calculate 19 * 3."))
    )
    calculator = FlakyCalculator()
    logs: list[str] = []
    agent = ResearchAgent(
        planner=planner,
        tools={"calculator": calculator},
        max_retries=1,
        observer=logs.append,
    )

    state = agent.run("Calculate 19 * 3.")

    assert calculator.calls == 2
    assert [event["status"] for event in state["execution_history"]] == [
        "failure",
        "success",
    ]
    assert [event["attempt"] for event in state["execution_history"]] == [1, 2]
    assert [datetime.fromisoformat(event["timestamp"]) for event in state["execution_history"]]
    assert state["retry_counts"] == {"calculate-product": 1}
    assert state["completed_tasks"][0]["status"] == "completed"
    assert state["tool_results"][-1]["output"].result == 57
    assert state["failed_tasks"] == []
    assert state["status"] == "completed"
    assert any("recovery=retry 1/1" in line for line in logs)
    assert all(
        "task_id=" in line and "tool=" in line and "attempt=" in line and "status=" in line
        for line in logs
    )


def test_invalid_tool_output_is_a_failed_event_and_is_not_retried() -> None:
    planner = FakePlanner(
        _plan(_task("find-sources", "web_search", "Find authoritative sources."))
    )
    search = FakeSearch([{"results": [{"title": "not a validated source"}]}])
    agent = ResearchAgent(
        planner=planner,
        tools={"web_search": search},
        max_retries=3,
        observer=lambda _: None,
    )

    state = agent.run("Find sources.")

    assert state["status"] == "failed"
    assert len(state["execution_history"]) == 1
    assert state["execution_history"][0]["status"] == "failure"
    assert "no usable sources" in (state["execution_history"][0]["error"] or "")
    assert state["retry_counts"] == {}
    assert state["completed_tasks"] == []


def test_reader_fails_clearly_when_completed_dependency_has_no_result() -> None:
    plan = _plan(
        _task("find-sources", "web_search", "Find sources."),
        _task("read-source", "web_reader", "Read a source.", ["find-sources"]),
    )
    state = _agent_state("Research sources.", plan)
    state["current_task_index"] = 1
    state["plan"][0]["status"] = "completed"
    state["completed_tasks"].append(
        {
            "task_id": "find-sources",
            "status": "completed",
            "summary": "Search finished.",
            "source_urls": [],
            "error": None,
        }
    )
    reader = FakeReader(
        WebReaderOutput(
            title="Unused",
            url="https://example.com",
            content="Not called.",
        )
    )
    executor = AgentExecutor(
        tools={"web_reader": reader},
        observer=lambda _: None,
    )

    update = executor.execute(state)  # type: ignore[arg-type]

    assert reader.urls == []
    assert update["tool_results"][0]["status"] == "failure"
    assert "No source URL" in (update["tool_results"][0]["error"] or "")
    assert update["execution_history"][0]["attempt"] == 1


def test_permanent_tool_error_is_not_retried_even_when_retries_are_available() -> None:
    planner = FakePlanner(
        _plan(_task("find-sources", "web_search", "Find sources."))
    )
    search = FakeSearch([RuntimeError("permanent invalid request")])
    logs: list[str] = []
    agent = ResearchAgent(
        planner=planner,
        tools={"web_search": search},
        max_retries=3,
        observer=logs.append,
    )

    state = agent.run("Find sources.")

    assert len(state["execution_history"]) == 1
    assert state["retry_counts"] == {}
    assert state["status"] == "failed"
    assert any("recovery=terminate_task" in line for line in logs)


def test_sensitive_credentials_are_redacted_from_execution_logs(
    monkeypatch: Any,
) -> None:
    secret = "tvly-private-secret-token"
    monkeypatch.setenv("TAVILY_API_KEY", secret)
    planner = FakePlanner(
        _plan(_task("find-sources", "web_search", "Find sources."))
    )
    search = FakeSearch([RuntimeError(f"provider rejected api_key={secret}")])
    logs: list[str] = []
    agent = ResearchAgent(
        planner=planner,
        tools={"web_search": search},
        max_retries=0,
        observer=logs.append,
    )

    state = agent.run("Find sources.")

    assert state["status"] == "failed"
    assert secret not in "\n".join(logs)
    assert secret not in str(state["execution_history"])
    assert "[REDACTED]" in str(state["execution_history"])


def test_graph_marks_dependents_failed_when_dependency_fails() -> None:
    planner = FakePlanner(
        _plan(
            _task("find-sources", "web_search", "Find authoritative sources."),
            _task("read-source", "web_reader", "Read the source.", ["find-sources"]),
        )
    )
    search = FakeSearch([RuntimeError("permanent provider error")])
    reader = FakeReader(
        WebReaderOutput(
            title="Unused",
            url="https://example.com",
            content="Should not be called.",
        )
    )
    agent = ResearchAgent(
        planner=planner,
        tools={"web_search": search, "web_reader": reader},
        max_retries=0,
        observer=lambda _: None,
    )

    state = agent.run("Research a topic.")

    assert state["status"] == "failed"
    assert [item["task_id"] for item in state["failed_tasks"]] == [
        "find-sources",
        "read-source",
    ]
    assert reader.urls == []
    assert len(state["execution_history"]) == 1


def test_graph_stops_at_execution_limit_and_creates_report() -> None:
    planner = FakePlanner(
        _plan(
            _task("calculate-one", "calculator", "Calculate 2 + 2."),
            _task("calculate-two", "calculator", "Calculate 3 + 3."),
        )
    )
    calculator = FakeCalculator()
    agent = ResearchAgent(
        planner=planner,
        tools={"calculator": calculator},
        max_execution_steps=1,
        observer=lambda _: None,
    )

    state = agent.run("Calculate 2 + 2 and 3 + 3.")

    assert state["execution_steps"] == 1
    assert state["status"] == "partial"
    assert len(state["execution_history"]) == 1
    assert state["failed_tasks"][0]["task_id"] == "calculate-two"
    assert "Maximum execution step limit" in (state["failed_tasks"][0]["error"] or "")
    assert state["final_report"]


def test_graph_terminates_after_retry_limit_without_success() -> None:
    planner = FakePlanner(
        _plan(_task("find-sources", "web_search", "Find authoritative sources."))
    )
    search = FakeSearch(
        [
            WebSearchTimeoutError("timed out"),
            WebSearchTimeoutError("timed out"),
            WebSearchTimeoutError("should not be reached"),
        ]
    )
    agent = ResearchAgent(
        planner=planner,
        tools={"web_search": search},
        max_retries=1,
        observer=lambda _: None,
    )

    state = agent.run("Find sources.")

    assert state["status"] == "failed"
    assert len(state["execution_history"]) == 2
    assert len(search.queries) == 2
    assert len(state["failed_tasks"]) == 1


def _two_candidate_search() -> WebSearchOutput:
    return WebSearchOutput.model_validate(
        {
            "query": "find sources",
            "results": [
                {"title": "Blocked source", "url": "https://blocked.example/article", "content": "Candidate", "score": 0.95},
                {"title": "Alternative source", "url": "https://open.example/article", "content": "Candidate", "score": 0.8},
            ],
        }
    )


def test_http_403_retries_with_distinct_alternative_source() -> None:
    reader = ForbiddenThenAlternativeReader()
    agent = ResearchAgent(
        planner=FakePlanner(_plan(
            _task("find", "web_search", "Find sources."),
            _task("read", "web_reader", "Read a source.", ["find"]),
        )),
        tools={"web_search": FakeSearch([_two_candidate_search()]), "web_reader": reader},
        max_retries=1,
        observer=lambda _: None,
    )
    state = agent.run("Read two research sources.")

    assert state["status"] == "completed"
    assert reader.urls == ["https://blocked.example/article", "https://open.example/article"]
    assert len(set(reader.urls)) == 2
    assert state["retry_counts"]["read"] == 1
    assert "HTTP status 403" in state["execution_history"][1]["error"]
    assert [event["status"] for event in state["execution_history"] if event["tool_name"] == "web_reader"] == ["failure", "success"]


def test_http_403_without_alternatives_terminates_without_repeating_url() -> None:
    search_output = WebSearchOutput.model_validate(
        {"query": "find source", "results": [{"title": "Only source", "url": "https://blocked.example/article", "content": "Candidate", "score": 0.9}]}
    )
    reader = ForbiddenThenAlternativeReader()
    agent = ResearchAgent(
        planner=FakePlanner(_plan(
            _task("find", "web_search", "Find a source."),
            _task("read", "web_reader", "Read a source.", ["find"]),
        )),
        tools={"web_search": FakeSearch([search_output]), "web_reader": reader},
        max_retries=1,
        observer=lambda _: None,
    )

    state = agent.run("Read a source.")

    assert state["status"] == "partial"
    assert reader.urls == ["https://blocked.example/article"]
    assert len(set(reader.urls)) == len(reader.urls)
    assert state["retry_counts"]["read"] == 1
    assert "HTTP status 403" in (state["failed_tasks"][-1]["error"] or "")
    assert "not already been attempted" in (state["failed_tasks"][-1]["error"] or "")
