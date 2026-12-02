"""Offline tests for the independently callable research tools."""

from typing import Any
from unittest.mock import Mock

import pytest
import requests
from requests import Response

from researchpilot.tools.calculator import (
    CalculationError,
    InvalidExpressionError,
    SafeCalculator,
)
from researchpilot.tools.web_reader import (
    InvalidWebURL,
    WebReaderHTTPError,
    WebReaderOutput,
    WebReaderResponseError,
    WebReaderTimeoutError,
    WebReaderTool,
)
from researchpilot.tools.web_search import (
    WebSearchAPIError,
    WebSearchOutput,
    WebSearchTimeoutError,
    WebSearchTool,
)


class FakeTavilyClient:
    """Return a configured Tavily payload or raise a configured exception."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append({"query": query, **kwargs})
        if self.error is not None:
            raise self.error
        return self.response


def _response(
    *,
    status_code: int = 200,
    text: str = "",
    content_type: str = "text/html; charset=utf-8",
) -> Response:
    response = Response()
    response.status_code = status_code
    response._content = text.encode("utf-8")
    response.headers["Content-Type"] = content_type
    response.url = "https://example.com/research"
    return response


def test_web_search_returns_normalized_tavily_sources() -> None:
    client = FakeTavilyClient(
        {
            "results": [
                {
                    "title": "Research source",
                    "url": "https://example.com/source",
                    "content": "Relevant source text.",
                    "score": 0.91,
                }
            ]
        }
    )
    tool = WebSearchTool(client=client, max_results=3, timeout_seconds=4)

    result = tool.search("a dynamic research query")

    assert isinstance(result, WebSearchOutput)
    assert result.query == "a dynamic research query"
    assert result.results[0].title == "Research source"
    assert str(result.results[0].url) == "https://example.com/source"
    assert result.results[0].source == "Tavily"
    assert client.calls == [
        {
            "query": "a dynamic research query",
            "max_results": 3,
            "timeout": 4,
        }
    ]


def test_web_search_returns_structured_empty_result_list() -> None:
    tool = WebSearchTool(client=FakeTavilyClient({"results": []}))

    result = tool.search("a query with no matches")

    assert result.results == []


def test_web_search_reports_timeout_without_leaking_client_error() -> None:
    tool = WebSearchTool(
        client=FakeTavilyClient(error=requests.Timeout("sensitive detail"))
    )

    with pytest.raises(WebSearchTimeoutError, match="timed out") as error:
        tool.search("query")

    assert "sensitive detail" not in str(error.value)


def test_web_search_reports_api_error_without_exposing_credentials() -> None:
    tool = WebSearchTool(
        client=FakeTavilyClient(error=RuntimeError("api-key-secret"))
    )

    with pytest.raises(WebSearchAPIError, match="RuntimeError") as error:
        tool.search("query")

    assert "api-key-secret" not in str(error.value)


def test_web_search_rejects_malformed_results() -> None:
    tool = WebSearchTool(
        client=FakeTavilyClient(
            {"results": [{"title": "Missing URL", "content": "No source URL."}]}
        )
    )

    with pytest.raises(WebSearchAPIError, match="malformed"):
        tool.search("query")


def test_web_reader_extracts_title_text_and_respects_content_limit() -> None:
    response = _response(
        text=(
            "<html><head><title>Research Page</title>"
            "<style>hidden styles</style></head>"
            "<body><nav>Navigation</nav><main>Alpha beta gamma delta "
            "with research evidence and additional contextual details for "
            "meaningful extraction.</main>"
            "<script>hidden script</script></body></html>"
        )
    )
    session = Mock()
    session.get.return_value = response
    tool = WebReaderTool(
        max_content_length=10,
        timeout_seconds=3,
        session=session,
    )

    result = tool.read("https://example.com/research")

    assert isinstance(result, WebReaderOutput)
    assert result.title == "Research Page"
    assert result.content == "Alpha beta"
    session.get.assert_called_once_with(
        "https://example.com/research",
        timeout=3,
        allow_redirects=False,
        headers={"User-Agent": "ResearchPilotAI/1.0"},
    )


@pytest.mark.parametrize(
    ("title", "body", "message"),
    [
        ("Login", "Sign in with your account to continue.", "login page"),
        (
            "Research portal",
            '<form action="/login"><input type="password"></form>',
            "login form",
        ),
        (
            "Access denied",
            "You are not allowed to access this page.",
            "access denied",
        ),
        (
            "Checking your browser",
            "Verify you are human before continuing.",
            "bot challenge",
        ),
    ],
)
def test_web_reader_rejects_login_and_access_gate_pages(
    title: str,
    body: str,
    message: str,
) -> None:
    response = _response(
        text=f"<html><head><title>{title}</title></head><body><main>{body}</main></body></html>"
    )
    session = Mock()
    session.get.return_value = response

    with pytest.raises(WebReaderResponseError, match=message):
        WebReaderTool(session=session).read("https://example.com/restricted")


def test_web_reader_rejects_http_200_page_with_insufficient_content() -> None:
    session = Mock()
    session.get.return_value = _response(
        text="<html><body><nav>Home About Contact</nav><main>OK.</main></body></html>"
    )

    with pytest.raises(WebReaderResponseError, match="too little meaningful text"):
        WebReaderTool(session=session).read("https://example.com/empty")


@pytest.mark.parametrize(
    "url",
    [
        "not a URL",
        "ftp://example.com/file",
        "http://localhost/private",
        "http://127.0.0.1/admin",
        "https://user:password@example.com/",
    ],
)
def test_web_reader_rejects_invalid_or_non_public_urls(url: str) -> None:
    session = Mock()
    tool = WebReaderTool(session=session)

    with pytest.raises(InvalidWebURL):
        tool.read(url)

    session.get.assert_not_called()


def test_web_reader_converts_request_timeout_to_typed_error() -> None:
    session = Mock()
    session.get.side_effect = requests.Timeout("private diagnostic")
    tool = WebReaderTool(session=session)

    with pytest.raises(WebReaderTimeoutError, match="timed out") as error:
        tool.read("https://example.com")

    assert "private diagnostic" not in str(error.value)


def test_web_reader_reports_http_status() -> None:
    session = Mock()
    session.get.return_value = _response(status_code=404)
    tool = WebReaderTool(session=session)

    with pytest.raises(WebReaderHTTPError, match="404"):
        tool.read("https://example.com/missing")


def test_web_reader_validates_redirect_targets() -> None:
    redirect = _response(status_code=302)
    redirect.headers["Location"] = "http://127.0.0.1/internal"
    session = Mock()
    session.get.return_value = redirect
    tool = WebReaderTool(session=session)

    with pytest.raises(InvalidWebURL):
        tool.read("https://example.com/redirect")

    session.get.assert_called_once()


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("(2 + 3) * 4", 20),
        ("7 / 2", 3.5),
        ("2 ** 8", 256),
        ("-3 + +5", 2),
    ],
)
def test_calculator_supports_basic_arithmetic(
    expression: str,
    expected: int | float,
) -> None:
    result = SafeCalculator().calculate(expression)

    assert result.expression == expression
    assert result.result == expected


@pytest.mark.parametrize(
    "expression",
    [
        "",
        "abc",
        "__import__('os').system('whoami')",
        "2 ** 1000",
        "True + 1",
        "1 +",
    ],
)
def test_calculator_rejects_invalid_or_unsafe_expressions(
    expression: str,
) -> None:
    with pytest.raises(InvalidExpressionError):
        SafeCalculator().calculate(expression)


@pytest.mark.parametrize("expression", ["1 / 0", "4 % 0", "0 ** -1"])
def test_calculator_reports_arithmetic_failures(expression: str) -> None:
    with pytest.raises(CalculationError):
        SafeCalculator().calculate(expression)
