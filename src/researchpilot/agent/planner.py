"""LLM-powered planning for ResearchPilot AI."""

import os
import re
import time
from collections.abc import Mapping
from typing import Any, NamedTuple, Protocol

from dotenv import load_dotenv
from groq import APIError as GroqAPIError
from langchain_core.exceptions import OutputParserException
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .observability import sanitize_sensitive_text
from .state import ToolName


AvailableTool = ToolName
DEFAULT_MODEL = "openai/gpt-oss-120b"
PLAN_TOOL_NAME = "researchPlan"
MAX_TASKS = 12
MAX_RETRIES = 5


class PlannerError(Exception):
    """Base exception for planning failures."""


class EmptyGoalError(PlannerError):
    """Raised when the supplied research goal is empty."""


class PlannerConfigurationError(PlannerError):
    """Raised when planner configuration is missing or invalid."""


class PlannerOutputError(PlannerError):
    """Raised when the LLM produces an invalid research plan."""


class PlannerAPIError(PlannerError):
    """Raised when a Groq request fails or exhausts its retries."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider_message: str | None = None,
        registered_tool: str | None = None,
        requested_tool_choice: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider_message = provider_message
        self.registered_tool = registered_tool
        self.requested_tool_choice = requested_tool_choice


class PlannerErrorDetails(NamedTuple):
    """Sanitized diagnostics extracted from a Groq exception response."""

    message: str
    status_code: int | None
    provider_message: str | None


_SENSITIVE_HEADER_PATTERN = re.compile(
    r"(?i)\b(authorization|proxy-authorization|x-api-key)\s*[:=]\s*"
    r"(?:bearer\s+)?[^\s,;]+"
)


class PlannedTask(BaseModel):
    """One ordered research task produced by the planning model."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    task_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]*$",
        description="Unique identifier for this task.",
    )
    description: str = Field(
        min_length=3,
        max_length=500,
        description="The research action to perform.",
    )
    required_tool: AvailableTool = Field(
        description="The single registered tool required for this task.",
    )
    expected_result: str = Field(
        min_length=3,
        max_length=500,
        description="The concrete information this task should produce.",
    )
    dependencies: list[str] = Field(
        default_factory=list,
        description="IDs of tasks that must complete before this task.",
    )

    @model_validator(mode="after")
    def dependencies_are_unique(self) -> "PlannedTask":
        """Reject duplicate dependency references within a task."""
        if len(self.dependencies) != len(set(self.dependencies)):
            raise ValueError("A task cannot list the same dependency twice.")
        return self


class ResearchPlan(BaseModel):
    """Validated, ordered plan returned by the planning model."""

    model_config = ConfigDict(extra="forbid")

    tasks: list[PlannedTask] = Field(
        min_length=1,
        max_length=MAX_TASKS,
        description="Ordered research tasks needed to address the goal.",
    )

    @model_validator(mode="after")
    def task_ids_and_dependencies_are_valid(self) -> "ResearchPlan":
        """Ensure IDs are unique and dependencies point only to prior tasks."""
        seen_ids: set[str] = set()
        for task in self.tasks:
            if task.task_id in seen_ids:
                raise ValueError(f"Duplicate task ID: {task.task_id}.")
            missing_dependencies = set(task.dependencies) - seen_ids
            if missing_dependencies:
                missing = ", ".join(sorted(missing_dependencies))
                raise ValueError(
                    f"Task {task.task_id} depends on unknown or later task(s): "
                    f"{missing}."
                )
            seen_ids.add(task.task_id)
        return self


class StructuredPlannerModel(Protocol):
    """Minimal interface required from a structured-output chat model."""

    def invoke(self, input: str) -> Any:
        """Generate a structured response for the given prompt."""


_TOOL_DESCRIPTIONS: dict[AvailableTool, str] = {
    "web_search": "Find current information and candidate source URLs on the web.",
    "web_reader": "Read and extract relevant content from a supplied webpage URL.",
    "calculator": "Perform explicit arithmetic expressions only; never use for qualitative comparison, summarization, or theme identification.",
}


class ResearchPlanner:
    """Create validated, ordered research plans using Groq structured output.

    Args:
        model: Optional structured-output model, primarily useful for testing.
            When omitted, a Groq chat model is created from environment settings.
        api_key: Optional Groq key override. Prefer the ``GROQ_API_KEY``
            environment variable in application use.
        model_name: Optional Groq model override. Defaults to ``GROQ_MODEL``
            or the module's default model.
        max_retries: Number of additional attempts for transient API failures.
        retry_delay_seconds: Initial delay between transient-failure retries.
    """

    def __init__(
        self,
        *,
        model: StructuredPlannerModel | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
        max_retries: int = 2,
        retry_delay_seconds: float = 0.25,
    ) -> None:
        if not 0 <= max_retries <= MAX_RETRIES:
            raise PlannerConfigurationError(
                f"max_retries must be between 0 and {MAX_RETRIES}."
            )
        if retry_delay_seconds < 0:
            raise PlannerConfigurationError(
                "retry_delay_seconds cannot be negative."
            )

        self._max_retries = max_retries
        self._retry_delay_seconds = retry_delay_seconds

        if model is not None:
            self._model = model
            return

        load_dotenv()
        resolved_api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not resolved_api_key:
            raise PlannerConfigurationError(
                "GROQ_API_KEY is required to initialize the research planner."
            )

        resolved_model_name = (
            model_name or os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        ).strip()
        if not resolved_model_name:
            raise PlannerConfigurationError("GROQ_MODEL cannot be empty.")

        chat_model = ChatGroq(
            model=resolved_model_name,
            api_key=resolved_api_key,
            temperature=0,
            reasoning_format="hidden",
            max_retries=0,
        )
        plan_tool = convert_to_openai_tool(ResearchPlan)
        plan_tool["function"]["name"] = PLAN_TOOL_NAME
        self._model = chat_model.with_structured_output(
            plan_tool,
            method="function_calling",
        )

    def create_plan(self, goal: str) -> ResearchPlan:
        """Generate and validate an ordered plan for a natural-language goal.

        Raises:
            EmptyGoalError: If ``goal`` is empty or contains only whitespace.
            PlannerOutputError: If the model response does not satisfy the
                structured plan schema.
            PlannerAPIError: If the model request fails or transient retries
                are exhausted.
        """
        if not isinstance(goal, str) or not goal.strip():
            raise EmptyGoalError("The research goal must not be empty.")

        prompt = self._build_prompt(goal.strip())
        for attempt in range(self._max_retries + 1):
            try:
                response = self._model.invoke(prompt)
            except (ValidationError, OutputParserException) as exc:
                raise PlannerOutputError(
                    "Groq returned output that does not match the research "
                    "plan schema."
                ) from exc
            except (GroqAPIError, TimeoutError, ConnectionError) as exc:
                diagnostic = self._format_api_error(exc)
                context = (
                    f"registered_tool={PLAN_TOOL_NAME}; "
                    f"requested_tool_choice={PLAN_TOOL_NAME}"
                )
                if not self._is_transient_error(exc):
                    raise PlannerAPIError(
                        f"Groq planning request failed "
                        f"({diagnostic.message}; {context}).",
                        status_code=diagnostic.status_code,
                        provider_message=diagnostic.provider_message,
                        registered_tool=PLAN_TOOL_NAME,
                        requested_tool_choice=PLAN_TOOL_NAME,
                    ) from exc
                if attempt >= self._max_retries:
                    raise PlannerAPIError(
                        "Groq planning request exhausted its bounded retries "
                        f"({diagnostic.message}; {context}).",
                        status_code=diagnostic.status_code,
                        provider_message=diagnostic.provider_message,
                        registered_tool=PLAN_TOOL_NAME,
                        requested_tool_choice=PLAN_TOOL_NAME,
                    ) from exc
                self._sleep_before_retry(attempt)
                continue

            try:
                if response is None:
                    raise PlannerOutputError(
                        "Groq did not return the required structured tool call "
                        f"'{PLAN_TOOL_NAME}'."
                    )
                if isinstance(response, ResearchPlan):
                    return response
                return ResearchPlan.model_validate(response)
            except (ValidationError, TypeError, ValueError) as exc:
                raise PlannerOutputError(
                    "Groq returned an invalid research plan; verify task "
                    "fields, tool names, IDs, and dependency order."
                ) from exc

        raise PlannerAPIError("Groq planning request failed unexpectedly.")

    @classmethod
    def _format_api_error(
        cls,
        error: Exception,
    ) -> "PlannerErrorDetails":
        """Extract only safe response diagnostics, never request headers."""
        raw_status = getattr(error, "status_code", None)
        status_code = raw_status if isinstance(raw_status, int) else None
        body = getattr(error, "body", None)
        detail: Any = body
        if isinstance(body, Mapping):
            detail = body.get("error", body)
        provider_message: str | None = None
        provider_type: str | None = None
        provider_code: str | None = None
        provider_param: str | None = None
        if isinstance(detail, Mapping):
            raw_message = detail.get("message")
            provider_message = cls._safe_provider_text(raw_message)
            provider_type = cls._safe_provider_text(detail.get("type"))
            provider_code = cls._safe_provider_text(detail.get("code"))
            provider_param = cls._safe_provider_text(detail.get("param"))
        if not provider_message:
            provider_message = cls._safe_provider_text(
                getattr(error, "message", None)
            )

        parts = [type(error).__name__]
        if status_code is not None:
            parts.append(f"HTTP {status_code}")
        if provider_type:
            parts.append(f"type={provider_type}")
        if provider_code:
            parts.append(f"code={provider_code}")
        if provider_param:
            parts.append(f"param={provider_param}")
        message = "; ".join(parts)
        if provider_message:
            message += f": {provider_message}"
        return PlannerErrorDetails(
            message=message,
            status_code=status_code,
            provider_message=provider_message,
        )

    @staticmethod
    def _safe_provider_text(value: Any) -> str | None:
        if not isinstance(value, str) or not value.strip():
            return None
        safe = sanitize_sensitive_text(value.strip())
        safe = _SENSITIVE_HEADER_PATTERN.sub(r"\1=[REDACTED]", safe)
        return safe.replace("\r", " ").replace("\n", " ")[:400]

    @staticmethod
    def _build_prompt(goal: str) -> str:
        """Build instructions that let the model select tools per task."""
        tool_list = "\n".join(
            f"- {tool}: {description}"
            for tool, description in _TOOL_DESCRIPTIONS.items()
        )
        return (
            "You are a research planning assistant. Decompose the user's goal "
            "into the smallest useful sequence of ordered research tasks. "
            "Return only a structured plan matching the provided schema; do "
            "not answer the research question or invent findings. Assign a "
            "unique concise task_id to each task. Select exactly one required "
            "tool for each task from this available registry:\n"
            f"{tool_list}\n"
            "Use dependencies only when a task genuinely needs the result of "
            "an earlier task. List tasks in execution order, with every "
            "dependency appearing before the task that depends on it. Do not "
            f"create more than {MAX_TASKS} tasks.\n\n"
            "Use calculator only for explicit arithmetic requested by the user. "
            "For qualitative comparison, summarization, and theme identification, "
            "plan the required retrieval tasks (search and reading); final report "
            "generation performs evidence-based synthesis. Never assign qualitative "
            "analysis to the calculator. Preserve separate search and reading "
            "steps when source evidence is needed.\n\n"
            f"User goal:\n{goal}"
        )

    @staticmethod
    def _is_transient_error(error: Exception) -> bool:
        """Identify network and retryable server-side API failures."""
        if isinstance(error, (TimeoutError, ConnectionError)):
            return True

        status_code = getattr(error, "status_code", None)
        if isinstance(status_code, int):
            return status_code in {408, 409, 425, 429} or 500 <= status_code < 600

        error_name = type(error).__name__.casefold()
        return any(
            marker in error_name
            for marker in (
                "timeout",
                "connection",
                "ratelimit",
                "internalserver",
                "serviceunavailable",
            )
        )

    def _sleep_before_retry(self, attempt: int) -> None:
        """Wait with bounded exponential backoff before the next request."""
        delay = min(self._retry_delay_seconds * (2**attempt), 2.0)
        if delay:
            time.sleep(delay)
