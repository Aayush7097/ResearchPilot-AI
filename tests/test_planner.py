"""Tests for LLM-generated research plan validation and recovery."""

from collections.abc import Sequence
from typing import Any

import pytest
from groq import APIError, BadRequestError
from httpx import Request, Response
from langchain_core.messages import AIMessage
from langchain_core.output_parsers.openai_tools import JsonOutputKeyToolsParser

import researchpilot.agent.planner as planner_module
from researchpilot.agent.planner import (
    EmptyGoalError,
    PLAN_TOOL_NAME,
    PlannerAPIError,
    PlannerConfigurationError,
    PlannerOutputError,
    ResearchPlan,
    ResearchPlanner,
)


VALID_RESPONSE = {
    "tasks": [
        {
            "task_id": "find-sources",
            "description": "Find authoritative sources about the topic.",
            "required_tool": "web_search",
            "expected_result": "A list of relevant source URLs.",
            "dependencies": [],
        },
        {
            "task_id": "read-sources",
            "description": "Extract key evidence from selected source pages.",
            "required_tool": "web_reader",
            "expected_result": "A summary of evidence from the source pages.",
            "dependencies": ["find-sources"],
        },
        {
            "task_id": "calculate-change",
            "description": "Calculate the percentage change using sourced values.",
            "required_tool": "calculator",
            "expected_result": "The percentage change and calculation inputs.",
            "dependencies": ["read-sources"],
        },
    ]
}


class FakeStructuredModel:
    """Return queued outputs or raise queued exceptions, without network calls."""

    def __init__(self, outcomes: Sequence[Any]) -> None:
        self.outcomes = list(outcomes)
        self.prompts: list[str] = []

    def invoke(self, input: str) -> Any:
        self.prompts.append(input)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_create_plan_validates_tasks_tools_and_dependencies() -> None:
    model = FakeStructuredModel([VALID_RESPONSE])
    planner = ResearchPlanner(model=model)

    plan = planner.create_plan("Assess the topic and calculate its recent change.")

    assert isinstance(plan, ResearchPlan)
    assert [task.required_tool for task in plan.tasks] == [
        "web_search",
        "web_reader",
        "calculator",
    ]
    assert plan.tasks[2].dependencies == ["read-sources"]
    assert "Assess the topic and calculate its recent change." in model.prompts[0]


def test_qualitative_comparison_is_not_assigned_to_calculator() -> None:
    qualitative_plan = {
        "tasks": [
            VALID_RESPONSE["tasks"][0],
            VALID_RESPONSE["tasks"][1],
        ]
    }
    model = FakeStructuredModel([qualitative_plan])
    planner = ResearchPlanner(model=model)

    plan = planner.create_plan("Compare the themes across these research sources.")

    assert [task.required_tool for task in plan.tasks] == ["web_search", "web_reader"]
    assert "never use for qualitative comparison" in model.prompts[0]
    assert "final report generation performs evidence-based synthesis" in model.prompts[0]


@pytest.mark.parametrize("goal", ["", "  ", None])
def test_empty_goal_is_rejected_without_calling_model(goal: str | None) -> None:
    model = FakeStructuredModel([])
    planner = ResearchPlanner(model=model)

    with pytest.raises(EmptyGoalError):
        planner.create_plan(goal)  # type: ignore[arg-type]

    assert model.prompts == []


def test_invalid_tool_is_reported_as_invalid_llm_output() -> None:
    invalid_response = {
        "tasks": [
            {
                **VALID_RESPONSE["tasks"][0],
                "required_tool": "browser",
            }
        ]
    }
    model = FakeStructuredModel([invalid_response])
    planner = ResearchPlanner(model=model, max_retries=2)

    with pytest.raises(PlannerOutputError):
        planner.create_plan("Research the topic.")

    assert len(model.prompts) == 1


def test_duplicate_ids_and_later_dependencies_are_rejected() -> None:
    duplicate_ids = {
        "tasks": [
            VALID_RESPONSE["tasks"][0],
            {
                **VALID_RESPONSE["tasks"][1],
                "task_id": "find-sources",
            },
        ]
    }
    later_dependency = {
        "tasks": [
            {
                **VALID_RESPONSE["tasks"][0],
                "dependencies": ["later"],
            }
        ]
    }
    for invalid_response in (duplicate_ids, later_dependency):
        planner = ResearchPlanner(model=FakeStructuredModel([invalid_response]))
        with pytest.raises(PlannerOutputError):
            planner.create_plan("Plan the research.")


def test_transient_error_retries_then_returns_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeStructuredModel([TimeoutError(), VALID_RESPONSE])
    planner = ResearchPlanner(
        model=model,
        max_retries=1,
        retry_delay_seconds=0.1,
    )
    delays: list[float] = []
    monkeypatch.setattr("researchpilot.agent.planner.time.sleep", delays.append)

    plan = planner.create_plan("Research the topic.")

    assert len(plan.tasks) == 3
    assert len(model.prompts) == 2
    assert delays == [0.1]


def test_transient_error_stops_after_retry_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = FakeStructuredModel([TimeoutError(), TimeoutError(), VALID_RESPONSE])
    planner = ResearchPlanner(model=model, max_retries=1)
    monkeypatch.setattr("researchpilot.agent.planner.time.sleep", lambda _: None)

    with pytest.raises(PlannerAPIError, match="exhausted its bounded retries"):
        planner.create_plan("Research the topic.")

    assert len(model.prompts) == 2


def test_non_transient_groq_error_is_not_retried() -> None:
    api_error = APIError(
        "request rejected",
        request=Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
        body=None,
    )
    model = FakeStructuredModel([api_error, VALID_RESPONSE])
    planner = ResearchPlanner(model=model, max_retries=2)

    with pytest.raises(PlannerAPIError, match="Groq planning request failed"):
        planner.create_plan("Research the topic.")

    assert len(model.prompts) == 1


def test_bad_request_preserves_sanitized_status_and_provider_message() -> None:
    fake_credential = "gsk_mockcredentialnotarealsecret123"
    request = Request(
        "POST",
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {fake_credential}"},
    )
    response = Response(status_code=400, request=request)
    api_error = BadRequestError(
        "Bad request",
        response=response,
        body={
            "error": {
                "message": (
                    "Tool call validation failed: attempted to call tool "
                    "'researchPlan' which was not in request.tools. "
                    "Authorization: Bearer "
                    f"{fake_credential}"
                ),
                "type": "invalid_request_error",
                "code": "tool_use_failed",
            }
        },
    )
    planner = ResearchPlanner(
        model=FakeStructuredModel([api_error]),
        max_retries=2,
    )

    with pytest.raises(PlannerAPIError) as caught:
        planner.create_plan("Research the topic.")

    diagnostic = str(caught.value)
    assert caught.value.status_code == 400
    assert caught.value.provider_message is not None
    assert "HTTP 400" in diagnostic
    assert "tool_use_failed" in diagnostic
    assert "researchPlan" in diagnostic
    assert fake_credential not in diagnostic
    assert fake_credential not in (caught.value.provider_message or "")
    assert "Authorization: Bearer" not in diagnostic
    assert caught.value.__cause__ is api_error
    assert caught.value.registered_tool == PLAN_TOOL_NAME
    assert caught.value.requested_tool_choice == PLAN_TOOL_NAME
    assert f"registered_tool={PLAN_TOOL_NAME}" in diagnostic
    assert f"requested_tool_choice={PLAN_TOOL_NAME}" in diagnostic


def test_retry_configuration_is_bounded() -> None:
    with pytest.raises(PlannerConfigurationError):
        ResearchPlanner(model=FakeStructuredModel([]), max_retries=6)


def test_groq_key_is_required_without_injected_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(PlannerConfigurationError, match="GROQ_API_KEY"):
        ResearchPlanner()


def test_groq_model_uses_key_and_pydantic_schema_without_exposing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    structured_model = FakeStructuredModel([VALID_RESPONSE])

    class FakeChatGroq:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def with_structured_output(
            self,
            schema: dict[str, Any],
            **kwargs: Any,
        ) -> FakeStructuredModel:
            captured["schema"] = schema
            captured["structured_output_kwargs"] = kwargs
            return structured_model

    monkeypatch.setattr(planner_module, "ChatGroq", FakeChatGroq)
    planner = ResearchPlanner(api_key="test-key-never-log", model_name="test-model")

    assert planner.create_plan("Research the topic.")
    assert captured["api_key"] == "test-key-never-log"
    assert captured["model"] == "test-model"
    assert captured["max_retries"] == 0
    assert captured["reasoning_format"] == "hidden"
    assert captured["schema"]["function"]["name"] == PLAN_TOOL_NAME
    plan_parameters = captured["schema"]["function"]["parameters"]
    assert plan_parameters["required"] == ["tasks"]
    assert plan_parameters["properties"]["tasks"]["minItems"] == 1
    assert captured["structured_output_kwargs"] == {
        "method": "function_calling"
    }
    assert "test-key-never-log" not in repr(planner)


def test_langchain_registers_and_selects_the_same_named_plan_tool() -> None:
    planner = ResearchPlanner(
        api_key="mock-placeholder-never-used",
        model_name="openai/gpt-oss-120b",
    )

    binding = planner._model.steps[0]  # type: ignore[attr-defined]
    registered_tools = binding.kwargs["tools"]
    registered_names = [
        tool["function"]["name"] for tool in registered_tools
    ]
    requested_choice = binding.kwargs["tool_choice"]

    assert registered_names == [PLAN_TOOL_NAME]
    assert requested_choice == {
        "type": "function",
        "function": {"name": PLAN_TOOL_NAME},
    }


def test_correct_named_tool_call_parses_and_validates_as_research_plan() -> None:
    raw_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": PLAN_TOOL_NAME,
                "args": VALID_RESPONSE,
                "id": "call-correct",
                "type": "tool_call",
            }
        ],
    )
    parser = JsonOutputKeyToolsParser(
        key_name=PLAN_TOOL_NAME,
        first_tool_only=True,
    )
    parsed = parser.invoke(raw_message)
    planner = ResearchPlanner(model=FakeStructuredModel([parsed]))

    plan = planner.create_plan("Research the topic.")

    assert isinstance(plan, ResearchPlan)
    assert [task.required_tool for task in plan.tasks] == [
        "web_search",
        "web_reader",
        "calculator",
    ]


def test_mismatched_tool_call_is_rejected_without_fallback() -> None:
    raw_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "ResearchPlan",
                "args": VALID_RESPONSE,
                "id": "call-mismatched",
                "type": "tool_call",
            }
        ],
    )
    parser = JsonOutputKeyToolsParser(
        key_name=PLAN_TOOL_NAME,
        first_tool_only=True,
    )
    parsed = parser.invoke(raw_message)
    planner = ResearchPlanner(model=FakeStructuredModel([parsed]))

    with pytest.raises(PlannerOutputError, match=PLAN_TOOL_NAME):
        planner.create_plan("Research the topic.")
