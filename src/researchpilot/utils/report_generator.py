"""Validated Markdown and JSON report generation from completed agent state."""

import json
import ipaddress
import os
import re
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlsplit

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from researchpilot.agent.observability import sanitize_sensitive_text
from researchpilot.agent.planner import DEFAULT_MODEL
from researchpilot.agent.state import ResearchState, TaskStatus, ToolName
from researchpilot.tools.web_reader import WebReaderOutput, normalize_source_url
from researchpilot.tools.web_search import WebSearchOutput


FinalStatus = Literal["completed", "partial", "failed"]
SourceCategory = Literal["academic", "government/agency", "mainstream news"]
FindingAttribution = Literal[
    "sourced_fact",
    "agent_interpretation",
    "tool_result",
]
DEFAULT_REPORT_DIRECTORY = Path("outputs/reports")
MAX_ANALYSIS_EVIDENCE_CHARS = 24_000


class ReportGenerationError(RuntimeError):
    """Raised when the agent state cannot produce a valid structured report."""


class ReportConfigurationError(ReportGenerationError):
    """Raised when the report analyzer cannot be configured."""


class ReportFinding(BaseModel):
    """A finding with explicit attribution and traceable task/source references."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    statement: str = Field(min_length=3, max_length=3000)
    attribution: FindingAttribution
    source_urls: list[HttpUrl] = Field(default_factory=list, max_length=20)
    task_ids: list[str] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def sourced_facts_need_sources(self) -> "ReportFinding":
        if self.attribution == "sourced_fact" and not self.source_urls:
            raise ValueError("Sourced facts must cite at least one source URL.")
        return self


class ReportObservation(BaseModel):
    """A key observation distinguished as fact, interpretation, or tool output."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    statement: str = Field(min_length=3, max_length=2000)
    attribution: FindingAttribution
    source_urls: list[HttpUrl] = Field(default_factory=list, max_length=20)
    task_ids: list[str] = Field(min_length=1, max_length=20)

    @model_validator(mode="after")
    def sourced_facts_need_sources(self) -> "ReportObservation":
        if self.attribution == "sourced_fact" and not self.source_urls:
            raise ValueError("Sourced observations must cite a source URL.")
        return self


class ReportAnalysis(BaseModel):
    """Structured synthesis requested from the configured LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    executive_summary: str = Field(min_length=5, max_length=5000)
    research_findings: list[ReportFinding] = Field(default_factory=list, max_length=50)
    key_observations: list[ReportObservation] = Field(default_factory=list, max_length=50)
    limitations: list[str] = Field(default_factory=list, max_length=30)


class ReportTask(BaseModel):
    """One planned task and its terminal outcome."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    description: str
    required_tool: ToolName
    dependencies: list[str]
    status: TaskStatus
    summary: str
    error: str | None
    attempts: int = Field(ge=0)


class TaskExecutionSummary(BaseModel):
    """Counts and per-task outcomes used to validate final run status."""

    model_config = ConfigDict(extra="forbid")

    total_tasks: int = Field(ge=0)
    completed_tasks: int = Field(ge=0)
    failed_tasks: int = Field(ge=0)
    pending_tasks: int = Field(ge=0)
    tasks: list[ReportTask]

    @model_validator(mode="after")
    def counts_match_tasks(self) -> "TaskExecutionSummary":
        if self.total_tasks != len(self.tasks):
            raise ValueError("total_tasks must match the task list.")
        task_ids = [task.task_id for task in self.tasks]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("Task IDs must be unique in the report.")
        completed = sum(task.status == "completed" for task in self.tasks)
        failed = sum(task.status == "failed" for task in self.tasks)
        pending = sum(task.status in {"pending", "running"} for task in self.tasks)
        if (self.completed_tasks, self.failed_tasks, self.pending_tasks) != (
            completed,
            failed,
            pending,
        ):
            raise ValueError("Task execution counts do not match task statuses.")
        return self


class RetryRecoveryRecord(BaseModel):
    """A failed tool attempt and the retry or termination decision that followed."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    tool_name: ToolName
    attempt: int = Field(ge=1)
    timestamp: str | None
    error: str
    recovery_decision: Literal["retried", "terminated"]


class ReportSource(BaseModel):
    """A candidate source and whether the agent extracted usable page content."""

    model_config = ConfigDict(extra="forbid")

    title: str
    url: HttpUrl
    reading_status: Literal["read", "failed", "not_attempted"]
    source_category: SourceCategory | None = None
    search_task_ids: list[str] = Field(default_factory=list)
    reader_task_ids: list[str] = Field(default_factory=list)


class SourceCategoryStatus(BaseModel):
    """Whether a requested category has a successfully read source."""

    model_config = ConfigDict(extra="forbid")

    category: SourceCategory
    satisfied: bool
    source_urls: list[HttpUrl] = Field(default_factory=list)

    @model_validator(mode="after")
    def satisfaction_matches_sources(self) -> "SourceCategoryStatus":
        if self.satisfied != bool(self.source_urls):
            raise ValueError("Category satisfaction must match its source URLs.")
        return self


class StructuredResearchReport(BaseModel):
    """Final validated report; citations must reference observed source URLs."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=3, max_length=300)
    original_user_goal: str = Field(min_length=1, max_length=4000)
    executive_summary: str = Field(min_length=5, max_length=6000)
    research_findings: list[ReportFinding] = Field(max_length=100)
    key_observations: list[ReportObservation] = Field(max_length=100)
    source_urls: list[HttpUrl] = Field(max_length=100)
    sources: list[ReportSource] = Field(default_factory=list, max_length=100)
    requested_source_categories: list[SourceCategory] = Field(default_factory=list)
    source_category_status: list[SourceCategoryStatus] = Field(default_factory=list)
    unmet_source_categories: list[SourceCategory] = Field(default_factory=list)
    task_execution_summary: TaskExecutionSummary
    tools_used: list[ToolName] = Field(max_length=3)
    successful_tasks: list[ReportTask]
    failed_tasks: list[ReportTask]
    retry_recovery_history: list[RetryRecoveryRecord]
    final_execution_status: FinalStatus
    limitations: list[str] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def report_status_and_citations_are_consistent(
        self,
    ) -> "StructuredResearchReport":
        summary = self.task_execution_summary
        if summary.total_tasks == 0 or summary.completed_tasks == 0:
            expected_status: FinalStatus = "failed"
        elif summary.failed_tasks or summary.pending_tasks:
            expected_status = "partial"
        else:
            expected_status = "completed"
        if self.final_execution_status != expected_status:
            raise ValueError(
                "Final execution status does not match the task outcomes."
            )
        category_status = {item.category: item for item in self.source_category_status}
        if len(self.requested_source_categories) != len(set(self.requested_source_categories)):
            raise ValueError("Requested source categories must be unique.")
        if set(category_status) != set(self.requested_source_categories):
            raise ValueError("Source category status must cover each requested category once.")
        if set(self.unmet_source_categories) != {
            category for category, item in category_status.items() if not item.satisfied
        }:
            raise ValueError("Unmet source categories do not match category status.")
        read_source_urls = {
            str(source.url) for source in self.sources
            if source.reading_status == "read"
        }
        for item in self.source_category_status:
            if not {str(url) for url in item.source_urls} <= read_source_urls:
                raise ValueError("Only successfully read sources can satisfy a category.")
            classified_urls = {
                str(source.url)
                for source in self.sources
                if source.reading_status == "read"
                and source.source_category == item.category
            }
            if {str(url) for url in item.source_urls} != classified_urls:
                raise ValueError("Category sources must match source classifications.")

        source_urls = {str(url) for url in self.source_urls}
        for finding in [*self.research_findings, *self.key_observations]:
            if not {str(url) for url in finding.source_urls} <= source_urls:
                raise ValueError("A finding cites a URL absent from source_urls.")

        completed_ids = {
            task.task_id for task in self.task_execution_summary.tasks
            if task.status == "completed"
        }
        for finding in [*self.research_findings, *self.key_observations]:
            if not set(finding.task_ids) <= completed_ids:
                raise ValueError("A finding references a task without a successful result.")
        if {
            task.task_id for task in self.successful_tasks
        } != completed_ids:
            raise ValueError("successful_tasks do not match completed task outcomes.")
        failed_ids = {
            task.task_id for task in self.task_execution_summary.tasks
            if task.status == "failed"
        }
        if {task.task_id for task in self.failed_tasks} != failed_ids:
            raise ValueError("failed_tasks do not match failed task outcomes.")
        serialized = self.model_dump_json()
        if sanitize_sensitive_text(serialized) != serialized:
            raise ValueError("Report contains an API credential or token-like value.")
        return self

    @field_validator("source_urls")
    @classmethod
    def source_urls_are_public_http_urls(
        cls,
        urls: list[HttpUrl],
    ) -> list[HttpUrl]:
        for url in urls:
            parsed = urlsplit(str(url))
            if (
                parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
            ):
                raise ValueError("Source URLs must be public HTTP(S) URLs.")
            hostname = parsed.hostname.casefold().rstrip(".")
            if hostname == "localhost" or hostname.endswith(".localhost"):
                raise ValueError("Source URLs cannot point to localhost.")
            try:
                address = ipaddress.ip_address(hostname)
            except ValueError:
                continue
            if not address.is_global:
                raise ValueError("Source URLs cannot point to private IP addresses.")
        return urls


class StructuredAnalysisModel(Protocol):
    """Minimal interface for Groq structured output and deterministic test doubles."""

    def invoke(self, input: str) -> Any:
        """Return a ReportAnalysis object or a compatible mapping."""


class ResearchReportGenerator:
    """Analyze actual execution evidence and generate validated report formats."""

    def __init__(
        self,
        *,
        analysis_model: StructuredAnalysisModel | None = None,
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> None:
        if analysis_model is not None:
            self._analysis_model = analysis_model
            return

        load_dotenv()
        resolved_api_key = (api_key or os.getenv("GROQ_API_KEY", "")).strip()
        if not resolved_api_key:
            raise ReportConfigurationError(
                "GROQ_API_KEY is required to analyze the final report."
            )
        selected_model = (
            model_name or os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        ).strip()
        if not selected_model:
            raise ReportConfigurationError("GROQ_MODEL cannot be empty.")

        chat_model = ChatGroq(
            model=selected_model,
            api_key=resolved_api_key,
            temperature=0,
            max_retries=0,
        )
        self._analysis_model = chat_model.with_structured_output(ReportAnalysis)

    def generate(self, state: ResearchState) -> StructuredResearchReport:
        """Analyze successful tool outputs and validate a report against state."""
        execution_summary = self._task_summary(state)
        final_status = self._derive_status(execution_summary)
        if state["status"] not in {"completed", "partial", "failed"}:
            raise ReportGenerationError(
                "A final report can only be generated after execution terminates."
            )
        if state["status"] != final_status:
            raise ReportGenerationError(
                "Run status does not match the recorded task outcomes."
            )
        successful_ids = {
            task.task_id
            for task in execution_summary.tasks
            if task.status == "completed"
        }
        (
            evidence,
            observed_urls,
            url_task_map,
            verified_source_urls,
            verified_url_aliases,
            verified_url_task_map,
        ) = self._evidence(
            state,
            successful_ids,
        )
        sources = self._source_records(state, successful_ids)
        requested_categories = self._requested_source_categories(state)
        category_status = [
            SourceCategoryStatus(
                category=category,
                satisfied=bool(
                    urls := [
                        source.url
                        for source in sources
                        if source.reading_status == "read"
                        and source.source_category == category
                    ]
                ),
                source_urls=urls,
            )
            for category in requested_categories
        ]
        unmet_categories = [
            item.category for item in category_status if not item.satisfied
        ]
        limitations = self._automatic_limitations(
            execution_summary,
            observed_urls,
        )
        if unmet_categories:
            limitations.append(
                "Requested source categories not verified by successfully read "
                "sources: " + ", ".join(unmet_categories) + "."
            )
        if read_source_count := sum(
            source.reading_status == "read" for source in sources
        ):
            limitations.append(
                "Web-reader results contain length-limited extracted text; "
                "findings are based on the returned excerpts and do not imply "
                "full-page analysis."
            )
        if (
            any(
                task.required_tool == "web_reader"
                for task in execution_summary.tasks
            )
            and read_source_count == 0
        ):
            limitations.append(
                "No distinct webpage source was successfully read; search "
                "results are candidates and were not treated as analyzed pages."
            )

        analysis: ReportAnalysis
        if evidence:
            try:
                analysis = self._invoke_analysis(
                    state["goal"],
                    final_status,
                    execution_summary,
                    evidence,
                    verified_source_urls,
                    url_task_map,
                    verified_url_aliases,
                    verified_url_task_map,
                )
            except Exception as exc:
                analysis = self._fallback_analysis(evidence)
                diagnostic = (
                    sanitize_sensitive_text(str(exc))
                    if isinstance(exc, ReportGenerationError)
                    else "The analysis response could not be validated."
                )
                limitations.append(
                    "LLM synthesis was unavailable or could not be validated; "
                    "findings below are limited to direct tool outputs. "
                    f"Diagnostic: {diagnostic}"
                )
        else:
            analysis = ReportAnalysis(
                executive_summary="No completed task produced validated evidence.",
                limitations=["No validated tool results were available for analysis."],
            )

        limitations.extend(
            sanitize_sensitive_text(item) for item in analysis.limitations
        )
        findings = [
            self._sanitize_finding(finding)
            for finding in analysis.research_findings
        ]
        findings.extend(self._direct_tool_findings(state, successful_ids))
        observations = [
            self._sanitize_observation(item)
            for item in analysis.key_observations
        ]
        findings = self._validate_references(
            findings,
            successful_ids,
            set(verified_source_urls),
            verified_url_task_map,
            verified_url_task_map,
            verified_url_aliases,
        )
        observations = self._validate_references(
            observations,
            successful_ids,
            set(verified_source_urls),
            verified_url_task_map,
            verified_url_task_map,
            verified_url_aliases,
        )
        if not observations and findings:
            observations = [
                ReportObservation(
                    statement=(
                        f"{len(findings)} finding(s) were assembled from "
                        "completed tool tasks."
                    ),
                    attribution="agent_interpretation",
                    source_urls=[],
                    task_ids=sorted(
                        {
                            task_id
                            for finding in findings
                            for task_id in finding.task_ids
                        }
                    ),
                )
            ]

        if final_status == "completed":
            executive_summary = (
                f"Execution completed all {execution_summary.total_tasks} "
                f"planned tasks and successfully read {read_source_count} "
                "distinct webpage source(s). "
                + sanitize_sensitive_text(analysis.executive_summary)
            )
        elif final_status == "partial":
            executive_summary = (
                f"Execution was partial: {execution_summary.completed_tasks} of "
                f"{execution_summary.total_tasks} planned tasks completed; "
                f"{execution_summary.failed_tasks} failed and "
                f"{execution_summary.pending_tasks} remained incomplete. "
                f"{read_source_count} distinct webpage source(s) were "
                "successfully read. "
                "Findings below use completed tasks only."
            )
        else:
            executive_summary = (
                "Execution failed before any planned task completed. "
                f"{read_source_count} distinct webpage source(s) were "
                "successfully read. No validated findings are available."
            )

        report_data = {
            "title": self._title(state["goal"]),
            "original_user_goal": sanitize_sensitive_text(state["goal"]),
            "executive_summary": executive_summary,
            "research_findings": findings,
            "key_observations": observations,
            "source_urls": observed_urls,
            "sources": sources,
            "requested_source_categories": requested_categories,
            "source_category_status": category_status,
            "unmet_source_categories": unmet_categories,
            "task_execution_summary": execution_summary,
            "tools_used": self._tools_used(state),
            "successful_tasks": [
                task for task in execution_summary.tasks
                if task.status == "completed"
            ],
            "failed_tasks": [
                task for task in execution_summary.tasks
                if task.status == "failed"
            ],
            "retry_recovery_history": self._recovery_history(state),
            "final_execution_status": final_status,
            "limitations": list(dict.fromkeys(limitations)) or [
                "No material execution limitations were recorded."
            ],
        }
        try:
            report = StructuredResearchReport.model_validate(report_data)
        except ValidationError as exc:
            raise ReportGenerationError(
                "The generated report did not pass validation: "
                + self._format_validation_errors(exc)
            ) from exc
        self._assert_no_credentials(report)
        return report

    @staticmethod
    def to_json(report: StructuredResearchReport) -> str:
        """Serialize a validated report as readable UTF-8 JSON text."""
        return json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)

    @staticmethod
    def to_markdown(report: StructuredResearchReport) -> str:
        """Render the same validated report as Markdown."""
        lines = [
            f"# {report.title}",
            "",
            f"**Final status:** {report.final_execution_status.upper()}",
            "",
            "## Original user goal",
            "",
            report.original_user_goal,
            "",
            "## Executive summary",
            "",
            report.executive_summary,
            "",
            "## Research findings",
            "",
        ]
        if report.research_findings:
            for finding in report.research_findings:
                lines.append(
                    f"- **{finding.attribution.replace('_', ' ').title()}:** "
                    f"{finding.statement}"
                )
                lines.extend(
                    f"  - Source: [{url}]({url})"
                    for url in finding.source_urls
                )
                if finding.task_ids:
                    lines.append(
                        "  - Task(s): " + ", ".join(finding.task_ids)
                    )
        else:
            lines.append("No validated findings were produced.")

        lines.extend(["", "## Key observations", ""])
        if report.key_observations:
            for observation in report.key_observations:
                lines.append(
                    f"- **{observation.attribution.replace('_', ' ').title()}:** "
                    f"{observation.statement}"
                )
                lines.extend(
                    f"  - Source: [{url}]({url})"
                    for url in observation.source_urls
                )
        else:
            lines.append("No additional observations were produced.")

        lines.extend(["", "## Sources", ""])
        read_count = sum(
            source.reading_status == "read" for source in report.sources
        )
        lines.append(
            f"{read_count} distinct webpage source(s) successfully read."
        )
        if report.sources:
            lines.append("")
            lines.extend(
                f"- **{source.title or 'Untitled source'}** — "
                f"[{source.url}]({source.url}) "
                f"(reading status: {source.reading_status})"
                for source in report.sources
            )
        elif report.source_urls:
            lines.extend(f"- [{url}]({url}) (reading status: unknown)" for url in report.source_urls)
        else:
            lines.append("No valid source URLs were collected.")

        lines.extend(["", "## Requested source categories", ""])
        if report.source_category_status:
            for item in report.source_category_status:
                outcome = "satisfied" if item.satisfied else "NOT SATISFIED"
                source_links = ", ".join(str(url) for url in item.source_urls)
                suffix = f" — {source_links}" if source_links else ""
                lines.append(f"- **{item.category}: {outcome}**{suffix}")
        else:
            lines.append("No source categories were explicitly requested.")

        lines.extend(
            [
                "",
                "## Task execution summary",
                "",
                (
                    f"{report.task_execution_summary.completed_tasks}/"
                    f"{report.task_execution_summary.total_tasks} completed; "
                    f"{report.task_execution_summary.failed_tasks} failed; "
                    f"{report.task_execution_summary.pending_tasks} incomplete."
                ),
                "",
                "| Task | Tool | Status | Attempts |",
                "| --- | --- | --- | ---: |",
            ]
        )
        for task in report.task_execution_summary.tasks:
            lines.append(
                f"| {task.task_id} | {task.required_tool} | {task.status} | "
                f"{task.attempts} |"
            )

        lines.extend(["", "## Successful tasks", ""])
        lines.extend(
            f"- {task.task_id}: {task.summary or task.description}"
            for task in report.successful_tasks
        )
        if not report.successful_tasks:
            lines.append("None.")

        lines.extend(["", "## Failed tasks", ""])
        for task in report.failed_tasks:
            detail = task.error or "No successful result was produced."
            lines.append(f"- {task.task_id}: {detail}")
        if not report.failed_tasks:
            lines.append("None.")

        lines.extend(["", "## Tools used", ""])
        lines.append(", ".join(report.tools_used) if report.tools_used else "None.")

        lines.extend(["", "## Retry and recovery history", ""])
        if report.retry_recovery_history:
            for entry in report.retry_recovery_history:
                lines.append(
                    f"- {entry.task_id} / {entry.tool_name} attempt "
                    f"{entry.attempt}: {entry.recovery_decision}. "
                    f"Error: {entry.error}"
                )
        else:
            lines.append("No retries or recovery actions were recorded.")

        lines.extend(["", "## Limitations", ""])
        lines.extend(f"- {item}" for item in report.limitations)
        return "\n".join(lines).strip() + "\n"

    def save(
        self,
        report: StructuredResearchReport,
        output_dir: Path = DEFAULT_REPORT_DIRECTORY,
    ) -> dict[str, Path]:
        """Save Markdown and JSON using one unique, non-overwriting filename stem."""
        output_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(
            r"[^a-z0-9]+",
            "-",
            sanitize_sensitive_text(report.original_user_goal).casefold(),
        ).strip("-")[:40] or "research-report"

        while True:
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            stem = f"{slug}-{timestamp}-{uuid.uuid4().hex}"
            markdown_path = output_dir / f"{stem}.md"
            json_path = output_dir / f"{stem}.json"
            markdown_created = False
            try:
                markdown_file = markdown_path.open("x", encoding="utf-8")
                markdown_created = True
                with markdown_file:
                    markdown_file.write(self.to_markdown(report))
                with json_path.open("x", encoding="utf-8") as json_file:
                    json_file.write(self.to_json(report))
                break
            except FileExistsError:
                if markdown_created:
                    markdown_path.unlink(missing_ok=True)
            except OSError:
                if markdown_created:
                    markdown_path.unlink(missing_ok=True)
                raise
        return {"markdown": markdown_path, "json": json_path}

    def _invoke_analysis(
        self,
        goal: str,
        final_status: FinalStatus,
        task_summary: TaskExecutionSummary,
        evidence: list[dict[str, Any]],
        source_urls: list[str],
        url_task_map: dict[str, set[str]],
        verified_url_aliases: dict[str, str],
        verified_url_task_map: dict[str, set[str]],
    ) -> ReportAnalysis:
        prompt_data = {
            "goal": sanitize_sensitive_text(goal),
            "final_execution_status": final_status,
            "completed_task_ids": [
                task.task_id
                for task in task_summary.tasks
                if task.status == "completed"
            ],
            "available_source_urls": source_urls,
            "source_url_task_map": {
                url: sorted(task_ids)
                for url, task_ids in verified_url_task_map.items()
            },
            "verified_source_urls": source_urls,
            "url_aliases_to_verified_sources": verified_url_aliases,
            "successful_tool_results": evidence,
        }
        prompt = (
            "Analyze the supplied ResearchPilot tool results and create a "
            "structured report analysis. Use only the supplied results; do not "
            "invent facts or citations. Mark externally sourced claims as "
            "sourced_fact and cite only the exact verified_source_urls or an "
            "explicit URL alias mapped to one of them. Search results are candidate links and "
            "snippets, not evidence that the linked page was read. Mark reasoning "
            "without claiming that candidate links were analyzed or that more "
            "webpage sources were read than the supplied read-source map shows. "
            "as agent_interpretation. Mark direct calculations or tool "
            "outputs as tool_result. Every finding and observation must "
            "reference completed task IDs. The run status is authoritative: "
            "never claim that the goal or all tasks succeeded when status is "
            "partial or failed. If evidence is insufficient, say so and "
            "return fewer findings. Do not cite search-only candidate URLs. "
            "Web-reader text may be a length-limited excerpt; do not claim full-page "
            "analysis or add details absent from the supplied text. Do not call a "
            "source recent or current unless its publication date is present in the "
            "supplied evidence; preserve verified dates such as December 2021."
            "\n\nEvidence JSON:\n"
            + json.dumps(prompt_data, ensure_ascii=False)
        )
        if len(prompt) > MAX_ANALYSIS_EVIDENCE_CHARS:
            prompt = prompt[:MAX_ANALYSIS_EVIDENCE_CHARS] + (
                "\n[Evidence was truncated to the configured analysis limit.]"
            )
        raw_analysis = self._analysis_model.invoke(prompt)
        analysis = (
            raw_analysis
            if isinstance(raw_analysis, ReportAnalysis)
            else ReportAnalysis.model_validate(raw_analysis)
        )
        sanitized_findings = [
            self._sanitize_finding(finding)
            for finding in analysis.research_findings
        ]
        sanitized_observations = [
            self._sanitize_observation(item)
            for item in analysis.key_observations
        ]
        analysis = ReportAnalysis(
            executive_summary=sanitize_sensitive_text(
                analysis.executive_summary
            ),
            research_findings=sanitized_findings,
            key_observations=sanitized_observations,
            limitations=[
                sanitize_sensitive_text(item)
                for item in analysis.limitations
            ],
        )
        self._validate_references(
            [*analysis.research_findings, *analysis.key_observations],
            {
                task.task_id
                for task in task_summary.tasks
                if task.status == "completed"
            },
            set(source_urls),
            verified_url_task_map,
            verified_url_task_map,
            verified_url_aliases,
        )
        return analysis

    @staticmethod
    def _task_summary(
        state: ResearchState,
    ) -> TaskExecutionSummary:
        completed = {
            task["task_id"]: task
            for task in state["completed_tasks"]
            if task["status"] == "completed"
        }
        failed = {
            task["task_id"]: task
            for task in state["failed_tasks"]
            if task["status"] == "failed"
        }
        attempts: dict[str, int] = {}
        for event in state["execution_history"]:
            attempts[event["task_id"]] = max(
                attempts.get(event["task_id"], 0),
                event["attempt"],
            )

        tasks: list[ReportTask] = []
        for planned in state["plan"]:
            task_id = planned["task_id"]
            result = completed.get(task_id) or failed.get(task_id)
            status: TaskStatus = (
                result["status"]
                if result is not None
                else planned.get("status", "pending")
            )
            if status not in {"pending", "running", "completed", "failed"}:
                status = "failed"
            tasks.append(
                ReportTask(
                    task_id=task_id,
                    description=sanitize_sensitive_text(planned["description"]),
                    required_tool=planned["required_tool"],
                    dependencies=list(planned.get("dependencies", [])),
                    status=status,
                    summary=sanitize_sensitive_text(
                        result["summary"] if result is not None else ""
                    ),
                    error=(
                        sanitize_sensitive_text(result["error"])
                        if result is not None and result["error"]
                        else None
                    ),
                    attempts=attempts.get(task_id, 0),
                )
            )

        summary = TaskExecutionSummary(
            total_tasks=len(tasks),
            completed_tasks=sum(task.status == "completed" for task in tasks),
            failed_tasks=sum(task.status == "failed" for task in tasks),
            pending_tasks=sum(
                task.status in {"pending", "running"} for task in tasks
            ),
            tasks=tasks,
        )
        return summary

    @classmethod
    def _evidence(
        cls,
        state: ResearchState,
        successful_ids: set[str],
    ) -> tuple[
        list[dict[str, Any]],
        list[str],
        dict[str, set[str]],
        list[str],
        dict[str, str],
        dict[str, set[str]],
    ]:
        tool_results = {
            (result["task_id"], result["attempt"]): result
            for result in state["tool_results"]
            if result["task_id"] in successful_ids and result["status"] == "success"
        }
        event_by_key = {
            (event["task_id"], event["attempt"]): event
            for event in state["execution_history"]
            if event["status"] == "success"
        }
        evidence: list[dict[str, Any]] = []
        url_task_map: dict[str, set[str]] = {}
        canonical_urls: dict[str, str] = {}
        verified_url_task_map: dict[str, set[str]] = {}
        alias_targets: dict[str, set[str]] = {}
        for key, result in tool_results.items():
            event = event_by_key.get(key)
            if event is None:
                continue
            task_id, attempt = key
            urls: list[str] = []
            for raw_url in [
                *event.get("source_urls", []),
                *cls._extract_output_urls(result.get("output")),
            ]:
                normalized = cls._valid_source_url(raw_url)
                if normalized:
                    source_key = cls._source_key(normalized)
                    canonical = canonical_urls.setdefault(
                        source_key,
                        normalized,
                    )
                    if canonical not in urls:
                        urls.append(canonical)
                    url_task_map.setdefault(canonical, set()).add(task_id)
            evidence.append(
                {
                    "task_id": task_id,
                    "tool_name": result["tool_name"],
                    "attempt": attempt,
                    "input_summary": sanitize_sensitive_text(
                        result["input_summary"]
                    ),
                    "output_summary": sanitize_sensitive_text(
                        result["output_summary"]
                    ),
                    "source_urls": urls,
                }
            )
            output = result.get("output")
            if (
                result["tool_name"] == "web_reader"
                and isinstance(output, WebReaderOutput)
            ):
                verified_url = cls._valid_source_url(str(output.url))
                if verified_url:
                    verified_url_task_map.setdefault(verified_url, set()).add(task_id)
                    aliases = [verified_url]
                    requested_url = cls._url_from_input(
                        event.get("input_summary", "")
                    )
                    if requested_url:
                        validated_request = cls._valid_source_url(requested_url)
                        if validated_request:
                            aliases.append(validated_request)
                    for alias in aliases:
                        alias_targets.setdefault(cls._source_key(alias), set()).add(
                            verified_url
                        )
        source_urls = sorted(url_task_map)
        verified_source_urls = sorted(verified_url_task_map)
        verified_url_aliases = {
            alias: next(iter(targets))
            for alias, targets in alias_targets.items()
            if len(targets) == 1
        }
        return (
            evidence,
            source_urls,
            url_task_map,
            verified_source_urls,
            verified_url_aliases,
            verified_url_task_map,
        )

    @classmethod
    def _source_records(
        cls,
        state: ResearchState,
        successful_ids: set[str],
    ) -> list[ReportSource]:
        planned_tasks = {task["task_id"]: task for task in state["plan"]}
        records: dict[str, dict[str, Any]] = {}
        for result in state["tool_results"]:
            if (
                result["tool_name"] != "web_search"
                or result["status"] != "success"
                or result["task_id"] not in successful_ids
                or not isinstance(result["output"], WebSearchOutput)
            ):
                continue
            for source in result["output"].results:
                url = cls._valid_source_url(str(source.url))
                if not url:
                    continue
                key = cls._source_key(url)
                record = records.setdefault(
                    key,
                    {
                        "title": sanitize_sensitive_text(source.title),
                        "url": url,
                        "search_task_ids": set(),
                        "reader_task_ids": set(),
                        "attempted": False,
                        "read": False,
                        "source_category": None,
                    },
                )
                record["search_task_ids"].add(result["task_id"])

        for result in state["tool_results"]:
            if result["tool_name"] != "web_reader":
                continue
            event = next(
                (
                    event
                    for event in reversed(state["execution_history"])
                    if event["task_id"] == result["task_id"]
                    and event["attempt"] == result["attempt"]
                ),
                None,
            )
            requested_url = cls._url_from_input(
                event.get("input_summary", "") if event else result["input_summary"]
            )
            output = result["output"]
            resolved_url = (
                cls._valid_source_url(str(output.url))
                if isinstance(output, WebReaderOutput)
                else None
            )
            read_successfully = (
                result["status"] == "success"
                and result["task_id"] in successful_ids
            )
            target_url = requested_url or resolved_url
            if not target_url:
                continue
            key = cls._source_key(target_url)
            record = records.setdefault(
                key,
                {
                    "title": (
                        sanitize_sensitive_text(output.title)
                        if isinstance(output, WebReaderOutput)
                        else target_url
                    ),
                    "url": target_url,
                    "search_task_ids": set(),
                    "reader_task_ids": set(),
                    "attempted": False,
                    "read": False,
                    "source_category": None,
                },
            )
            record["attempted"] = True
            record["read"] = record["read"] or read_successfully
            record["reader_task_ids"].add(result["task_id"])
            if read_successfully and isinstance(output, WebReaderOutput):
                reader_task = planned_tasks.get(result["task_id"], {})
                search_dependencies = [
                    dependency
                    for dependency in reader_task.get("dependencies", [])
                    if planned_tasks.get(dependency, {}).get("required_tool")
                    == "web_search"
                ]
                matching_search_tasks = sorted(
                    set(search_dependencies) & record["search_task_ids"]
                )
                provenance_tasks = matching_search_tasks or (
                    search_dependencies if len(search_dependencies) == 1 else []
                )
                provenance_categories = {
                    category
                    for search_id in provenance_tasks
                    if (
                        category := cls._category_from_search_task(
                            planned_tasks[search_id]
                        )
                    )
                }
                provenance_category = (
                    next(iter(provenance_categories))
                    if len(provenance_categories) == 1
                    else None
                )
                detected_category = provenance_category or cls._classify_source(
                    target_url,
                    str(output.title),
                    str(output.content),
                )
                if detected_category:
                    prior_category = record["source_category"]
                    record["source_category"] = (
                        detected_category
                        if prior_category in {None, detected_category}
                        else None
                    )
            if (
                isinstance(output, WebReaderOutput)
                and read_successfully
                and not record["title"]
            ):
                record["title"] = sanitize_sensitive_text(output.title)

        sources: list[ReportSource] = []
        for record in records.values():
            sources.append(
                ReportSource(
                    title=record["title"] or record["url"],
                    url=record["url"],
                    reading_status=(
                        "read"
                        if record["read"]
                        else "failed"
                        if record["attempted"]
                        else "not_attempted"
                    ),
                    source_category=(
                        record["source_category"] if record["read"] else None
                    ),
                    search_task_ids=sorted(record["search_task_ids"]),
                    reader_task_ids=sorted(record["reader_task_ids"]),
                )
            )
        return sorted(sources, key=lambda source: (str(source.url), source.title))

    @staticmethod
    def _requested_source_categories(state: ResearchState) -> list[SourceCategory]:
        request_text = " ".join(
            [state["goal"]]
            + [
                str(task.get("description", ""))
                for task in state["plan"]
            ]
        ).casefold()
        aliases: dict[SourceCategory, tuple[str, ...]] = {
            "academic": ("academic", "scholarly", "peer-reviewed", "peer reviewed", "journal article", "research paper"),
            "government/agency": ("government", "agency", "official government", "public agency"),
            "mainstream news": ("mainstream news", "news outlet", "newspaper", "news source", "mainstream media"),
        }
        return [
            category
            for category, terms in aliases.items()
            if any(term in request_text for term in terms)
        ]

    @staticmethod
    def _classify_source(url: str, title: str, content: str) -> SourceCategory | None:
        """Classify a source from its actual URL and successfully read page."""
        host = (urlsplit(url).hostname or "").casefold().rstrip(".")
        text = f"{title} {content[:4000]}".casefold()
        if host.endswith((".gov", ".gov.in", ".gov.uk", ".gov.au", ".gc.ca")):
            return "government/agency"
        academic_host = host.endswith(
            (".edu", ".edu.in", ".ac.uk", ".ac.in", ".edu.au")
        )
        academic_evidence = any(
            marker in text
            for marker in (
                "peer-reviewed",
                "peer reviewed",
                "doi:",
                "journal article",
                "abstract",
                "methodology",
            )
        )
        recognized_academic_publisher = any(
            host == domain or host.endswith("." + domain)
            for domain in (
                "doi.org",
                "pubmed.ncbi.nlm.nih.gov",
                "nature.com",
                "sciencedirect.com",
                "springer.com",
                "wiley.com",
            )
        )
        if recognized_academic_publisher or (
            academic_host and academic_evidence
        ) or (not academic_host and academic_evidence and "doi:" in text):
            return "academic"
        news_domains = (
            "bbc.com", "bbc.co.uk", "reuters.com", "apnews.com", "nytimes.com",
            "theguardian.com", "npr.org", "cnn.com", "wsj.com", "washingtonpost.com",
            "cnbc.com",
        )
        if any(host == domain or host.endswith("." + domain) for domain in news_domains):
            return "mainstream news"
        # A non-recognized domain is deliberately left uncategorized; task
        # wording and search-result labels are not evidence of source type.
        return None

    @staticmethod
    def _category_from_search_task(task: Mapping[str, Any]) -> SourceCategory | None:
        """Infer a source category from its originating search task provenance."""
        text = f"{task.get('task_id', '')} {task.get('description', '')}".casefold()
        if any(marker in text for marker in ("mainstream news", "news", "newspaper")):
            return "mainstream news"
        if any(marker in text for marker in ("academic", "scholarly", "journal", "peer reviewed")):
            return "academic"
        if any(marker in text for marker in ("government", "agency", "official source")):
            return "government/agency"
        return None

    @staticmethod
    def _source_key(url: str) -> str:
        return normalize_source_url(url)

    @staticmethod
    def _url_from_input(input_summary: str) -> str | None:
        match = re.search(r"\burl=(https?://\S+)", input_summary)
        return match.group(1).rstrip(";,") if match else None

    @staticmethod
    def _extract_output_urls(output: Any) -> list[str]:
        urls: list[str] = []
        if isinstance(output, BaseModel):
            data = output.model_dump(mode="python")
        elif isinstance(output, Mapping):
            data = output
        else:
            return urls
        for key, value in data.items():
            if str(key).casefold() in {"url", "source_url"}:
                urls.append(str(value))
            elif isinstance(value, list):
                for item in value:
                    urls.extend(
                        ResearchReportGenerator._extract_output_urls(item)
                    )
            elif isinstance(value, (BaseModel, Mapping)):
                urls.extend(
                    ResearchReportGenerator._extract_output_urls(value)
                )
        return urls

    @staticmethod
    def _valid_source_url(raw_url: str) -> str | None:
        sanitized = sanitize_sensitive_text(raw_url)
        if sanitized != raw_url:
            return None
        try:
            url = TypeAdapter(HttpUrl).validate_python(sanitized)
        except (ValidationError, TypeError, ValueError):
            return None
        parsed = urlsplit(str(url))
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            return None
        hostname = parsed.hostname.casefold().rstrip(".")
        if hostname == "localhost" or hostname.endswith(".localhost"):
            return None
        try:
            address = ipaddress.ip_address(hostname)
        except ValueError:
            pass
        else:
            if not address.is_global:
                return None
        return str(url)

    @staticmethod
    def _automatic_limitations(
        summary: TaskExecutionSummary,
        source_urls: list[str],
    ) -> list[str]:
        limitations: list[str] = []
        if summary.failed_tasks or summary.pending_tasks:
            missing = [
                task.task_id
                for task in summary.tasks
                if task.status in {"failed", "pending", "running"}
            ]
            limitations.append(
                "The run did not complete every planned task; results for "
                "failed or incomplete tasks are unavailable: "
                + ", ".join(missing)
                + "."
            )
        requires_sources = any(
            task.status == "completed"
            and task.required_tool in {"web_search", "web_reader"}
            for task in summary.tasks
        )
        if requires_sources and not source_urls:
            limitations.append(
                "Completed tasks produced no valid source URLs; findings "
                "cannot be independently checked against linked sources."
            )
        if not summary.completed_tasks:
            limitations.append(
                "No task completed successfully, so no validated research "
                "findings are available."
            )
        return limitations

    @staticmethod
    def _direct_tool_findings(
        state: ResearchState,
        successful_ids: set[str],
    ) -> list[ReportFinding]:
        findings: list[ReportFinding] = []
        for result in state["tool_results"]:
            if result["task_id"] not in successful_ids or result["status"] != "success":
                continue
            output = result["output"]
            # Search snippets are candidate discovery data, not verified page
            # evidence. The analyzer can see them as such, but they are not
            # emitted as standalone research findings.
            if result["tool_name"] == "web_search":
                continue
            source_urls = [
                url
                for url in ResearchReportGenerator._extract_output_urls(output)
                if ResearchReportGenerator._valid_source_url(url)
            ]
            if result["tool_name"] == "calculator" and isinstance(output, BaseModel):
                fields = output.model_dump(mode="python")
                statement = (
                    f"Calculator evaluated {fields.get('expression', 'the expression')} "
                    f"and returned {fields.get('result')}."
                )
            elif result["tool_name"] == "web_reader" and isinstance(output, BaseModel):
                statement = (
                    f"Page {getattr(output, 'title', '')!r} contained extracted text: "
                    f"{sanitize_sensitive_text(getattr(output, 'content', ''))[:300]}"
                )
            else:
                statement = sanitize_sensitive_text(result["output_summary"])[:500]
            findings.append(
                ReportFinding(
                    statement=statement,
                    attribution="tool_result",
                    source_urls=source_urls[:20],
                    task_ids=[result["task_id"]],
                )
            )
        return findings

    @staticmethod
    def _validate_references(
        findings: list[ReportFinding | ReportObservation],
        successful_ids: set[str],
        available_urls: set[str],
        url_task_map: dict[str, set[str]],
        read_source_url_task_map: dict[str, set[str]] | None = None,
        verified_url_aliases: dict[str, str] | None = None,
    ) -> list[Any]:
        validated: list[Any] = []
        for finding in findings:
            resolved_urls: list[str] = []
            for citation in finding.source_urls:
                raw_url = str(citation)
                canonical = (verified_url_aliases or {}).get(
                    ResearchReportGenerator._source_key(raw_url)
                )
                if canonical is None or canonical not in available_urls:
                    safe_url = sanitize_sensitive_text(raw_url)
                    raise ReportGenerationError(
                        "LLM analysis cited an unverified webpage URL; it does "
                        "not match a successfully read source: " + safe_url
                    )
                if canonical not in resolved_urls:
                    resolved_urls.append(canonical)
            urls = set(resolved_urls)
            if not set(finding.task_ids) <= successful_ids:
                raise ReportGenerationError(
                    "LLM analysis referenced a task without a successful result."
                )
            if any(
                not (url_task_map.get(url, set()) & set(finding.task_ids))
                for url in urls
            ):
                raise ReportGenerationError(
                    "LLM analysis linked a source to an unrelated task."
                )
            if finding.attribution == "sourced_fact" and (
                read_source_url_task_map is None
                or not urls
                or any(
                    not (read_source_url_task_map.get(url, set()) & set(finding.task_ids))
                    for url in urls
                )
            ):
                raise ReportGenerationError(
                    "Sourced facts must cite a source successfully read by "
                    "one of their referenced tasks."
                )
            validated.append(
                finding.model_copy(
                    update={
                        "source_urls": [
                            TypeAdapter(HttpUrl).validate_python(url)
                            for url in resolved_urls
                        ]
                    }
                )
            )
        return validated

    @staticmethod
    def _sanitize_finding(finding: ReportFinding) -> ReportFinding:
        return ReportFinding(
            statement=sanitize_sensitive_text(finding.statement),
            attribution=finding.attribution,
            source_urls=finding.source_urls,
            task_ids=finding.task_ids,
        )

    @staticmethod
    def _sanitize_observation(
        observation: ReportObservation,
    ) -> ReportObservation:
        return ReportObservation(
            statement=sanitize_sensitive_text(observation.statement),
            attribution=observation.attribution,
            source_urls=observation.source_urls,
            task_ids=observation.task_ids,
        )

    @staticmethod
    def _fallback_analysis(evidence: list[dict[str, Any]]) -> ReportAnalysis:
        task_ids = list(dict.fromkeys(item["task_id"] for item in evidence))
        return ReportAnalysis(
            executive_summary=(
                "LLM analysis was unavailable. Direct outputs from completed "
                "tool tasks are included as tool results."
            ),
            limitations=["LLM analysis was unavailable for this report."],
            key_observations=[
                ReportObservation(
                    statement=(
                        f"{len(evidence)} successful tool result(s) were "
                        "available for reporting."
                    ),
                    attribution="agent_interpretation",
                    task_ids=task_ids,
                )
            ],
        )

    @staticmethod
    def _derive_status(summary: TaskExecutionSummary) -> FinalStatus:
        if summary.total_tasks == 0 or summary.completed_tasks == 0:
            return "failed"
        if summary.failed_tasks or summary.pending_tasks:
            return "partial"
        return "completed"

    @staticmethod
    def _tools_used(state: ResearchState) -> list[ToolName]:
        return list(
            dict.fromkeys(event["tool_name"] for event in state["execution_history"])
        )

    @staticmethod
    def _recovery_history(
        state: ResearchState,
    ) -> list[RetryRecoveryRecord]:
        history: list[RetryRecoveryRecord] = []
        events = state["execution_history"]
        for index, event in enumerate(events):
            if event["status"] != "failure":
                continue
            later_attempt = any(
                later["task_id"] == event["task_id"]
                and later["attempt"] > event["attempt"]
                for later in events[index + 1 :]
            )
            history.append(
                RetryRecoveryRecord(
                    task_id=event["task_id"],
                    tool_name=event["tool_name"],
                    attempt=event["attempt"],
                    timestamp=event.get("timestamp"),
                    error=sanitize_sensitive_text(
                        event["error"] or "Tool attempt failed."
                    ),
                    recovery_decision=(
                        "retried" if later_attempt else "terminated"
                    ),
                )
            )
        return history

    @staticmethod
    def _title(goal: str) -> str:
        clean_goal = sanitize_sensitive_text(goal).strip()
        return f"Research Report: {clean_goal[:260]}"

    @staticmethod
    def _assert_no_credentials(report: StructuredResearchReport) -> None:
        serialized = report.model_dump_json()
        configured_secrets = [
            os.getenv(name)
            for name in ("GROQ_API_KEY", "TAVILY_API_KEY")
            if os.getenv(name)
        ]
        if any(secret in serialized for secret in configured_secrets):
            raise ReportGenerationError(
                "Report validation rejected exposed credential data."
            )
        if re.search(
            r"(?i)(?:gsk_[A-Za-z0-9_-]{6,}|tvly-[A-Za-z0-9_-]{6,}|"
            r"sk-[A-Za-z0-9_-]{8,})",
            serialized,
        ):
            raise ReportGenerationError(
                "Report validation rejected a token-like value."
            )

    @staticmethod
    def _format_validation_errors(error: ValidationError) -> str:
        """Expose field-level validation diagnostics without echoing inputs."""
        details: list[str] = []
        for item in error.errors(include_url=False):
            location = ".".join(str(part) for part in item.get("loc", ())) or "report"
            message = sanitize_sensitive_text(str(item.get("msg", "Invalid value.")))
            error_type = sanitize_sensitive_text(str(item.get("type", "validation_error")))
            details.append(f"{location}: {message} [{error_type}]")
        return "; ".join(details[:25]) or "Unknown report validation error."

