"""Structured report tests using mocked agent results and LLM analysis."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from researchpilot.agent.graph import create_initial_state
from researchpilot.agent.state import ResearchState
from researchpilot.tools import WebReaderOutput, WebSearchOutput
from researchpilot.utils.report_generator import (
    ReportGenerationError,
    ResearchReportGenerator,
    StructuredResearchReport,
)


SOURCE_URL = "https://example.com/research"


class FakeAnalysisModel:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.prompts: list[str] = []

    def invoke(self, input: str) -> dict[str, Any]:
        self.prompts.append(input)
        return self.response


def _analysis(
    source_urls: list[str] | None = None,
    task_ids: list[str] | None = None,
    *,
    summary: str = "The completed tool results address the research request.",
) -> dict[str, Any]:
    return {
        "executive_summary": summary,
        "research_findings": [
            {
                "statement": "The source reports a measurable change.",
                "attribution": "sourced_fact",
                "source_urls": source_urls or [SOURCE_URL],
                "task_ids": task_ids or ["read-page"],
            },
            {
                "statement": "The reported change may indicate a broader trend.",
                "attribution": "agent_interpretation",
                "source_urls": source_urls or [SOURCE_URL],
                "task_ids": task_ids or ["read-page"],
            },
        ],
        "key_observations": [
            {
                "statement": "The reader task produced evidence for this report.",
                "attribution": "tool_result",
                "source_urls": source_urls or [SOURCE_URL],
                "task_ids": task_ids or ["read-page"],
            }
        ],
        "limitations": ["The report reflects only the supplied tool output."],
    }


def _state(*, partial: bool = False, recovered: bool = False) -> ResearchState:
    state = create_initial_state("Assess the reported change.")
    state["plan"] = [
        {
            "task_id": "read-page",
            "description": "Read the source and extract evidence.",
            "required_tool": "web_reader",
            "expected_result": "Evidence from the source page.",
            "dependencies": [],
            "status": "completed",
        }
    ]
    state["completed_tasks"] = [
        {
            "task_id": "read-page",
            "status": "completed",
            "summary": "The source reports a measurable change.",
            "source_urls": [SOURCE_URL],
            "error": None,
        }
    ]
    state["tool_results"] = [
        {
            "task_id": "read-page",
            "tool_name": "web_reader",
            "input_summary": f"web_reader input: url={SOURCE_URL}",
            "status": "success",
            "output": WebReaderOutput(
                title="Research source",
                url=SOURCE_URL,
                content="Observed evidence from the page includes a measured change and several supporting details.",
            ),
            "output_summary": "Observed evidence from the page.",
            "error": None,
            "attempt": 2 if recovered else 1,
            "timestamp": "2026-12-01T10:00:02+00:00",
        }
    ]
    state["execution_history"] = []
    if recovered:
        state["execution_history"].append(
            {
                "task_id": "read-page",
                "tool_name": "web_reader",
                "status": "failure",
                "attempt": 1,
                "input_summary": f"web_reader input: url={SOURCE_URL}",
                "output_summary": "",
                "source_urls": [],
                "error": "WebReaderTimeoutError: request timed out",
                "timestamp": "2026-12-01T10:00:01+00:00",
            }
        )
        state["retry_counts"] = {"read-page": 1}
    state["execution_history"].append(
        {
            "task_id": "read-page",
            "tool_name": "web_reader",
            "status": "success",
            "attempt": 2 if recovered else 1,
            "input_summary": f"web_reader input: url={SOURCE_URL}",
            "output_summary": "Observed evidence from the page.",
            "source_urls": [SOURCE_URL],
            "error": None,
            "timestamp": "2026-12-01T10:00:02+00:00",
        }
    )
    if partial:
        state["plan"].append(
            {
                "task_id": "second-page",
                "description": "Read a second source page.",
                "required_tool": "web_reader",
                "expected_result": "Evidence from another source.",
                "dependencies": ["read-page"],
                "status": "failed",
            }
        )
        state["failed_tasks"] = [
            {
                "task_id": "second-page",
                "status": "failed",
                "summary": "",
                "source_urls": [],
                "error": "The source URL was unavailable.",
            }
        ]
        state["status"] = "partial"
    else:
        state["status"] = "completed"
    return state


def test_generates_valid_markdown_and_json_from_actual_tool_results() -> None:
    analyzer = FakeAnalysisModel(_analysis())
    generator = ResearchReportGenerator(analysis_model=analyzer)

    report = generator.generate(_state(recovered=True))
    markdown = generator.to_markdown(report)
    json_report = json.loads(generator.to_json(report))

    assert report.final_execution_status == "completed"
    assert report.original_user_goal == "Assess the reported change."
    assert [str(url) for url in report.source_urls] == [SOURCE_URL]
    assert "Sourced Fact" in markdown
    assert "Agent Interpretation" in markdown
    assert SOURCE_URL in markdown
    assert json_report["retry_recovery_history"][0]["recovery_decision"] == "retried"
    assert json_report["task_execution_summary"]["tasks"][0]["attempts"] == 2
    assert "Observed evidence from the page" in analyzer.prompts[0]


def test_partial_report_keeps_available_findings_and_names_missing_task() -> None:
    analyzer = FakeAnalysisModel(
        _analysis(
            summary="One completed task found useful information.",
        )
    )
    generator = ResearchReportGenerator(analysis_model=analyzer)

    report = generator.generate(_state(partial=True))
    markdown = generator.to_markdown(report)

    assert report.final_execution_status == "partial"
    assert "Execution was partial" in report.executive_summary
    assert "all tasks completed" not in report.executive_summary.casefold()
    assert len(report.research_findings) >= 1
    assert [task.task_id for task in report.failed_tasks] == ["second-page"]
    assert any("second-page" in item for item in report.limitations)
    assert "The source reports a measurable change." in markdown


def test_partial_report_distinguishes_search_candidates_from_read_sources() -> None:
    state = _state(partial=True)
    second_url = "https://example.com/second"
    search_result = WebSearchOutput.model_validate(
        {
            "query": "find research source",
            "results": [
                {
                    "title": "Research source title",
                    "url": SOURCE_URL,
                    "content": "Candidate snippet only.",
                    "score": 0.9,
                },
                {
                    "title": "Unread candidate title",
                    "url": second_url,
                    "content": "Another candidate snippet.",
                    "score": 0.8,
                },
            ],
        }
    )
    state["plan"].append(
        {
            "task_id": "find-sources",
            "description": "Find candidate sources.",
            "required_tool": "web_search",
            "expected_result": "Candidate links.",
            "dependencies": [],
            "status": "completed",
        }
    )
    state["completed_tasks"].append(
        {
            "task_id": "find-sources",
            "status": "completed",
            "summary": "Two candidate sources returned.",
            "source_urls": [SOURCE_URL, second_url],
            "error": None,
        }
    )
    state["tool_results"].append(
        {
            "task_id": "find-sources",
            "tool_name": "web_search",
            "input_summary": "web_search input: query=research",
            "status": "success",
            "output": search_result,
            "output_summary": "Two search candidates.",
            "error": None,
            "attempt": 1,
        }
    )
    state["execution_history"].append(
        {
            "task_id": "find-sources",
            "tool_name": "web_search",
            "status": "success",
            "attempt": 1,
            "input_summary": "web_search input: query=research",
            "output_summary": "Two search candidates.",
            "source_urls": [SOURCE_URL, second_url],
            "error": None,
        }
    )
    state["tool_results"].append(
        {
            "task_id": "second-page",
            "tool_name": "web_reader",
            "input_summary": f"web_reader input: url={second_url}",
            "status": "failure",
            "output": None,
            "output_summary": "",
            "error": "WebReaderResponseError: The page appears to be a login page.",
            "attempt": 1,
        }
    )
    state["execution_history"].append(
        {
            "task_id": "second-page",
            "tool_name": "web_reader",
            "status": "failure",
            "attempt": 1,
            "input_summary": f"web_reader input: url={second_url}",
            "output_summary": "",
            "source_urls": [second_url],
            "error": "WebReaderResponseError: The page appears to be a login page.",
        }
    )
    generator = ResearchReportGenerator(
        analysis_model=FakeAnalysisModel(
            _analysis(task_ids=["read-page"])
        )
    )

    report = generator.generate(state)
    markdown = generator.to_markdown(report)

    source_statuses = {
        str(source.url).rstrip("/"): source.reading_status
        for source in report.sources
    }
    assert report.final_execution_status == "partial"
    assert source_statuses[SOURCE_URL] == "read"
    assert source_statuses[second_url] == "failed"
    assert any(source.title == "Research source title" for source in report.sources)
    assert "reading status: read" in markdown
    assert "reading status: failed" in markdown
    assert "Two candidate sources returned." not in report.executive_summary


def test_partial_run_with_all_categories_read_and_another_reader_failed_is_valid() -> None:
    goal = "Compare academic, government agency, and mainstream news sources."
    state = create_initial_state(goal)
    candidates = [
        ("academic", "https://journal.example.edu/study", "Peer reviewed abstract and methodology findings from the research paper."),
        ("agency", "https://data.example.gov/report", "The official agency report describes measured outcomes and evidence."),
        ("news", "https://www.cnbc.com/2021/12/10/urban-heat-mapping-project-in-nyc-finds-poor-neighborhoods-hotter.html", "The article describes urban heat mapping findings and its reported context."),
    ]
    tasks: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    completed: list[dict[str, Any]] = []
    search_outputs: dict[str, WebSearchOutput] = {}
    for category, url, content in candidates:
        search_id = f"search-{category}"
        reader_id = f"read-{category}"
        title = f"{category.title()} source"
        search_url = url + "?utm_source=tavily" if category == "news" else url
        search_outputs[search_id] = WebSearchOutput.model_validate(
            {"query": category, "results": [{"title": title, "url": search_url, "content": "Candidate snippet.", "score": 0.8}]}
        )
        tasks.extend(
            [
                {"task_id": search_id, "description": f"Find {category} source.", "required_tool": "web_search", "expected_result": "Candidate URL.", "dependencies": [], "status": "completed"},
                {"task_id": reader_id, "description": f"Read {category} source.", "required_tool": "web_reader", "expected_result": "Verified page content.", "dependencies": [search_id], "status": "completed"},
            ]
        )
        completed.extend(
            [
                {"task_id": search_id, "status": "completed", "summary": "Candidate source found.", "source_urls": [url], "error": None},
                {"task_id": reader_id, "status": "completed", "summary": "Page content read.", "source_urls": [url], "error": None},
            ]
        )
        search_result = search_outputs[search_id]
        tool_results.extend(
            [
                {"task_id": search_id, "tool_name": "web_search", "input_summary": "search query", "status": "success", "output": search_result, "output_summary": "Candidate found.", "error": None, "attempt": 1},
                {"task_id": reader_id, "tool_name": "web_reader", "input_summary": f"web_reader input: url={url}", "status": "success", "output": WebReaderOutput(title=title, url=url, content=content), "output_summary": content, "error": None, "attempt": 1},
            ]
        )
        history.extend(
            [
                {"task_id": search_id, "tool_name": "web_search", "status": "success", "attempt": 1, "input_summary": "search query", "output_summary": "Candidate found.", "source_urls": [url], "error": None},
                {"task_id": reader_id, "tool_name": "web_reader", "status": "success", "attempt": 1, "input_summary": f"web_reader input: url={url}", "output_summary": content, "source_urls": [url], "error": None},
            ]
        )
    failed_url = "https://apnews.com/unavailable"
    tasks.append({"task_id": "read-news-fallback", "description": "Read an alternative news source.", "required_tool": "web_reader", "expected_result": "News article content.", "dependencies": ["search-news"], "status": "failed"})
    failed = {"task_id": "read-news-fallback", "status": "failed", "summary": "", "source_urls": [], "error": "Retries exhausted after HTTP 403."}
    state.update(
        {
            "plan": tasks,
            "completed_tasks": completed,
            "failed_tasks": [failed],
            "tool_results": tool_results + [{"task_id": "read-news-fallback", "tool_name": "web_reader", "input_summary": f"web_reader input: url={failed_url}", "status": "failure", "output": None, "output_summary": "", "error": failed["error"], "attempt": 2}],
            "execution_history": history + [{"task_id": "read-news-fallback", "tool_name": "web_reader", "status": "failure", "attempt": 2, "input_summary": f"web_reader input: url={failed_url}", "output_summary": "", "source_urls": [failed_url], "error": failed["error"]}],
            "status": "partial",
        }
    )
    analysis = {
        "executive_summary": "The three successfully read source categories provide complementary evidence.",
        "research_findings": [
            {"statement": f"Finding from the {category} source.", "attribution": "sourced_fact", "source_urls": [url], "task_ids": [f"read-{category}"]}
            for category, url, _ in candidates
        ],
        "key_observations": [],
        "limitations": ["One additional news source could not be read after bounded retries."],
    }
    analyzer = FakeAnalysisModel(analysis)
    report = ResearchReportGenerator(analysis_model=analyzer).generate(state)

    assert report.final_execution_status == "partial"
    assert len(report.successful_tasks) == 6
    assert [task.task_id for task in report.failed_tasks] == ["read-news-fallback"]
    assert all(item.satisfied for item in report.source_category_status)
    assert report.unmet_source_categories == []
    assert {finding.task_ids[0] for finding in report.research_findings if finding.attribution == "sourced_fact"} == {"read-academic", "read-agency", "read-news"}
    source_status = {str(source.url): source.reading_status for source in report.sources}
    assert source_status[failed_url] == "failed"
    cnbc_source = next(source for source in report.sources if "cnbc.com" in str(source.url))
    assert cnbc_source.source_category == "mainstream news"
    assert cnbc_source.reading_status == "read"
    assert cnbc_source.search_task_ids == ["search-news"]
    assert cnbc_source.reader_task_ids == ["read-news"]
    assert any("length-limited extracted text" in item for item in report.limitations)
    assert "Do not call a source recent or current" in analyzer.prompts[0]
    markdown = ResearchReportGenerator.to_markdown(report)
    json_report = json.loads(ResearchReportGenerator.to_json(report))
    assert "Retries exhausted after HTTP 403." in markdown
    assert json_report["final_execution_status"] == "partial"
    assert any(source["url"] == failed_url and source["reading_status"] == "failed" for source in json_report["sources"])


def test_report_validation_error_diagnostic_identifies_fields_without_echoing_input() -> None:
    with pytest.raises(ValidationError) as captured:
        StructuredResearchReport.model_validate({"unexpected_private_value": "do-not-echo"})

    diagnostic = ResearchReportGenerator._format_validation_errors(captured.value)

    assert "title" in diagnostic
    assert "executive_summary" in diagnostic
    assert "extra_forbidden" in diagnostic
    assert "do-not-echo" not in diagnostic


@pytest.mark.parametrize("reading_outcome", ["not_attempted", "failed"])
def test_search_only_or_failed_cnbc_source_does_not_satisfy_news_category(
    reading_outcome: str,
) -> None:
    state = _state(partial=True)
    state["goal"] = "Research this topic using mainstream news sources."
    cnbc_url = "https://www.cnbc.com/2021/12/10/urban-heat-mapping-project-in-nyc-finds-poor-neighborhoods-hotter.html"
    search_task = {
        "task_id": "search_news",
        "description": "Find mainstream news sources.",
        "required_tool": "web_search",
        "expected_result": "News candidate URLs.",
        "dependencies": [],
        "status": "completed",
    }
    search_output = WebSearchOutput.model_validate(
        {"query": "news", "results": [{"title": "CNBC article", "url": cnbc_url, "content": "Candidate snippet only.", "score": 0.8}]}
    )
    state["plan"].insert(1, search_task)
    state["completed_tasks"].append(
        {"task_id": "search_news", "status": "completed", "summary": "Found CNBC candidate.", "source_urls": [cnbc_url], "error": None}
    )
    state["tool_results"].append(
        {"task_id": "search_news", "tool_name": "web_search", "input_summary": "web_search input: query=news", "status": "success", "output": search_output, "output_summary": "Candidate found.", "error": None, "attempt": 1}
    )
    state["execution_history"].append(
        {"task_id": "search_news", "tool_name": "web_search", "status": "success", "attempt": 1, "input_summary": "web_search input: query=news", "output_summary": "Candidate found.", "source_urls": [cnbc_url], "error": None}
    )
    if reading_outcome == "failed":
        state["plan"][2] = {
            "task_id": "read_news",
            "description": "Read the mainstream news article.",
            "required_tool": "web_reader",
            "expected_result": "Extracted news content.",
            "dependencies": ["search_news"],
            "status": "failed",
        }
        state["failed_tasks"][0]["task_id"] = "read_news"
        state["failed_tasks"][0]["error"] = "HTTP 403 after bounded retries."
        state["tool_results"].append(
            {"task_id": "read_news", "tool_name": "web_reader", "input_summary": f"web_reader input: url={cnbc_url}", "status": "failure", "output": None, "output_summary": "", "error": "HTTP 403 after bounded retries.", "attempt": 2}
        )
        state["execution_history"].append(
            {"task_id": "read_news", "tool_name": "web_reader", "status": "failure", "attempt": 2, "input_summary": f"web_reader input: url={cnbc_url}", "output_summary": "", "source_urls": [cnbc_url], "error": "HTTP 403 after bounded retries."}
        )

    report = ResearchReportGenerator(
        analysis_model=FakeAnalysisModel(_analysis(task_ids=["read-page"]))
    ).generate(state)

    cnbc_source = next(source for source in report.sources if "cnbc.com" in str(source.url))
    assert cnbc_source.reading_status == reading_outcome
    assert cnbc_source.source_category is None
    assert report.source_category_status[0].satisfied is False
    assert report.unmet_source_categories == ["mainstream news"]


def test_requested_source_categories_count_only_successfully_read_evidence() -> None:
    state = _state(partial=True)
    state["goal"] = (
        "Compare academic, government/agency, and mainstream news sources."
    )
    government_url = "https://data.example.gov/report"
    state["completed_tasks"][0]["source_urls"] = [government_url]
    state["tool_results"][0]["input_summary"] = f"web_reader input: url={government_url}"
    state["tool_results"][0]["output"] = WebReaderOutput(
        title="Agency annual report",
        url=government_url,
        content="Official agency findings describe measured outcomes and supporting evidence.",
    )
    state["execution_history"][-1]["input_summary"] = f"web_reader input: url={government_url}"
    state["execution_history"][-1]["source_urls"] = [government_url]
    generator = ResearchReportGenerator(
        analysis_model=FakeAnalysisModel(
            _analysis(source_urls=[government_url], task_ids=["read-page"])
        )
    )

    report = generator.generate(state)

    assert report.final_execution_status == "partial"
    assert report.requested_source_categories == [
        "academic", "government/agency", "mainstream news"
    ]
    assert report.source_category_status[0].satisfied is False
    assert report.source_category_status[1].satisfied is True
    assert [str(url) for url in report.source_category_status[1].source_urls] == [government_url]
    assert report.unmet_source_categories == ["academic", "mainstream news"]
    assert any("academic, mainstream news" in item for item in report.limitations)
    assert "NOT SATISFIED" in ResearchReportGenerator.to_markdown(report)


def test_report_rejects_run_status_that_disagrees_with_task_outcomes() -> None:
    generator = ResearchReportGenerator(
        analysis_model=FakeAnalysisModel(_analysis())
    )
    inconsistent = _state(partial=True)
    inconsistent["status"] = "completed"

    with pytest.raises(ReportGenerationError, match="does not match"):
        generator.generate(inconsistent)


def test_unknown_llm_citation_is_excluded_and_report_falls_back_to_tool_evidence() -> None:
    response = _analysis(
        source_urls=["https://unobserved.example/private-fact"],
    )
    generator = ResearchReportGenerator(
        analysis_model=FakeAnalysisModel(response)
    )

    report = generator.generate(_state())

    assert [str(url) for url in report.source_urls] == [SOURCE_URL]
    assert all(
        str(url) != "https://unobserved.example/private-fact/"
        for finding in report.research_findings
        for url in finding.source_urls
    )
    assert any("LLM synthesis was unavailable" in item for item in report.limitations)
    assert any("unverified webpage URL" in item for item in report.limitations)
    assert any(
        finding.attribution == "tool_result"
        for finding in report.research_findings
    )


@pytest.mark.parametrize(
    "citation_url",
    [
        "https://example.com/research/",
        "https://example.com/research#overview",
        "https://example.com/research?utm_source=reader",
    ],
)
def test_equivalent_url_variants_resolve_to_verified_read_source(
    citation_url: str,
) -> None:
    state = _state()
    reader_event = state["execution_history"][0]
    reader_event["input_summary"] = (
        "web_reader input: url=https://example.com/research?utm_source=search"
    )
    reader_event["source_urls"] = [SOURCE_URL]
    state["tool_results"][0]["input_summary"] = reader_event["input_summary"]
    analyzer = FakeAnalysisModel(_analysis(source_urls=[citation_url]))

    report = ResearchReportGenerator(analysis_model=analyzer).generate(state)

    cited = {
        str(url)
        for finding in report.research_findings
        if finding.attribution == "sourced_fact"
        for url in finding.source_urls
    }
    assert cited == {SOURCE_URL}


def test_query_parameter_order_is_treated_as_the_same_verified_url() -> None:
    state = _state()
    final_url = "https://example.com/research?a=1&b=2"
    state["tool_results"][0]["output"] = WebReaderOutput(
        title="Research article",
        url=final_url,
        content="Verified research article content provides meaningful evidence and additional context for the subject being examined.",
    )
    state["execution_history"][0]["source_urls"] = [final_url]
    analyzer = FakeAnalysisModel(
        _analysis(source_urls=["https://example.com/research?b=2&a=1"])
    )

    report = ResearchReportGenerator(analysis_model=analyzer).generate(state)

    cited = {
        str(url)
        for finding in report.research_findings
        if finding.attribution == "sourced_fact"
        for url in finding.source_urls
    }
    assert cited == {final_url}


def test_redirect_request_url_is_mapped_only_to_its_successfully_read_final_url() -> None:
    state = _state()
    requested_url = "https://publisher.example/redirect?utm_source=search"
    final_url = "https://content.example.org/article?b=2&a=1"
    state["tool_results"][0]["input_summary"] = (
        f"web_reader input: url={requested_url}"
    )
    state["tool_results"][0]["output"] = WebReaderOutput(
        title="Final article",
        url=final_url,
        content="The final redirected article contains verified evidence and enough meaningful context to support the reported findings.",
    )
    state["execution_history"][0]["input_summary"] = (
        f"web_reader input: url={requested_url}"
    )
    state["execution_history"][0]["source_urls"] = [final_url]
    analyzer = FakeAnalysisModel(
        _analysis(source_urls=["https://publisher.example/redirect/#section"])
    )

    report = ResearchReportGenerator(analysis_model=analyzer).generate(state)

    cited = {
        str(url)
        for finding in report.research_findings
        if finding.attribution == "sourced_fact"
        for url in finding.source_urls
    }
    assert cited == {final_url}
    assert final_url in {str(url) for url in report.source_urls}


def test_search_only_candidate_cannot_be_cited_as_read_evidence() -> None:
    state = _state()
    candidate = "https://candidate.example/source"
    state["plan"].append(
        {
            "task_id": "find-candidate",
            "description": "Find an additional candidate.",
            "required_tool": "web_search",
            "expected_result": "A candidate URL.",
            "dependencies": [],
            "status": "completed",
        }
    )
    state["completed_tasks"].append(
        {
            "task_id": "find-candidate",
            "status": "completed",
            "summary": "Candidate found.",
            "source_urls": [candidate],
            "error": None,
        }
    )
    state["tool_results"].append(
        {
            "task_id": "find-candidate",
            "tool_name": "web_search",
            "input_summary": "web_search input: query=candidate",
            "status": "success",
            "output": WebSearchOutput.model_validate(
                {
                    "query": "candidate",
                    "results": [
                        {"title": "Candidate", "url": candidate, "content": "Snippet only.", "score": 0.5}
                    ],
                }
            ),
            "output_summary": "Candidate URL returned.",
            "error": None,
            "attempt": 1,
        }
    )
    state["execution_history"].append(
        {
            "task_id": "find-candidate",
            "tool_name": "web_search",
            "status": "success",
            "attempt": 1,
            "input_summary": "web_search input: query=candidate",
            "output_summary": "Candidate URL returned.",
            "source_urls": [candidate],
            "error": None,
        }
    )
    analyzer = FakeAnalysisModel(_analysis(source_urls=[candidate]))

    report = ResearchReportGenerator(analysis_model=analyzer).generate(state)

    assert any("LLM synthesis was unavailable" in item for item in report.limitations)
    assert all(
        str(url) != candidate + "/"
        for finding in report.research_findings
        for url in finding.source_urls
    )


def test_saved_markdown_and_json_reports_have_unique_names(tmp_path: Path) -> None:
    generator = ResearchReportGenerator(
        analysis_model=FakeAnalysisModel(_analysis())
    )
    report = generator.generate(_state())

    first = generator.save(report, tmp_path / "reports")
    second = generator.save(report, tmp_path / "reports")

    assert first["markdown"].suffix == ".md"
    assert first["json"].suffix == ".json"
    assert first["markdown"].exists() and first["json"].exists()
    assert second["markdown"].exists() and second["json"].exists()
    assert first["markdown"] != second["markdown"]
    assert first["json"] != second["json"]
    assert json.loads(first["json"].read_text(encoding="utf-8"))[
        "final_execution_status"
    ] == "completed"


def test_report_redacts_credentials_from_goal_and_analysis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "tvly-report-secret-token"
    monkeypatch.setenv("TAVILY_API_KEY", secret)
    state = _state()
    state["goal"] = f"Assess this result using key={secret}"
    analyzer = FakeAnalysisModel(
        _analysis(
            summary=f"Analysis result mentions {secret}.",
        )
    )
    generator = ResearchReportGenerator(analysis_model=analyzer)

    report = generator.generate(state)
    serialized = generator.to_json(report)

    assert secret not in serialized
    assert "[REDACTED]" in report.original_user_goal
    assert "[REDACTED]" in report.executive_summary


def test_report_model_requires_valid_cited_urls_and_accurate_status() -> None:
    generator = ResearchReportGenerator(
        analysis_model=FakeAnalysisModel(_analysis())
    )
    report = generator.generate(_state())
    invalid_data = report.model_dump(mode="python")
    invalid_data["final_execution_status"] = "partial"

    with pytest.raises(ValidationError, match="status"):
        StructuredResearchReport.model_validate(invalid_data)

    invalid_url_data = report.model_dump(mode="python")
    invalid_url_data["source_urls"] = ["http://127.0.0.1/private"]
    with pytest.raises(ValidationError, match="private IP"):
        StructuredResearchReport.model_validate(invalid_url_data)
