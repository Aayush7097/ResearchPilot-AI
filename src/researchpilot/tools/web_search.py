"""Tavily-backed live web search tool."""

import os
from typing import Any, Protocol

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError
from requests import Timeout as RequestsTimeout
from tavily import TavilyClient


class WebSearchError(Exception):
    """Base exception for web search failures."""


class WebSearchConfigurationError(WebSearchError):
    """Raised when search configuration is missing or invalid."""


class WebSearchTimeoutError(WebSearchError):
    """Raised when Tavily does not respond before the configured timeout."""


class WebSearchAPIError(WebSearchError):
    """Raised when the Tavily API request fails or returns invalid data."""


class WebSearchInput(BaseModel):
    """Validated input for a live web search."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1000)


class WebSearchResult(BaseModel):
    """A normalized source returned by Tavily."""

    model_config = ConfigDict(extra="ignore")

    title: str
    url: HttpUrl
    content: str
    source: str = "Tavily"
    score: float | None = None


class WebSearchOutput(BaseModel):
    """Structured output containing the query and its sources."""

    query: str
    results: list[WebSearchResult]
    source: str = "Tavily"


class TavilySearchClient(Protocol):
    """Small interface implemented by Tavily and test doubles."""

    def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        """Search the web and return Tavily's result payload."""


class WebSearchTool:
    """Search the live web using the Tavily Search API.

    Args:
        api_key: Optional key override. If omitted, ``TAVILY_API_KEY`` is read
            from the environment or a local ``.env`` file.
        client: Optional Tavily-compatible client, useful for offline testing.
        max_results: Maximum number of sources requested per query.
        timeout_seconds: Request timeout passed to the Tavily client.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client: TavilySearchClient | None = None,
        max_results: int = 5,
        timeout_seconds: float = 15.0,
    ) -> None:
        if not 1 <= max_results <= 20:
            raise WebSearchConfigurationError(
                "max_results must be between 1 and 20."
            )
        if timeout_seconds <= 0:
            raise WebSearchConfigurationError(
                "timeout_seconds must be greater than zero."
            )

        self._max_results = max_results
        self._timeout_seconds = timeout_seconds
        if client is not None:
            self._client = client
            return

        load_dotenv()
        resolved_api_key = (api_key or os.getenv("TAVILY_API_KEY", "")).strip()
        if not resolved_api_key:
            raise WebSearchConfigurationError(
                "TAVILY_API_KEY is required to initialize web search."
            )
        self._client = TavilyClient(api_key=resolved_api_key)

    def search(self, query: str) -> WebSearchOutput:
        """Search Tavily for ``query`` and return normalized source results.

        An empty Tavily result list is returned as an empty ``results`` list.
        API and timeout failures raise typed exceptions rather than looking
        like successful searches.
        """
        search_input = WebSearchInput(query=query)
        try:
            response = self._client.search(
                query=search_input.query,
                max_results=self._max_results,
                timeout=self._timeout_seconds,
            )
        except (TimeoutError, RequestsTimeout) as exc:
            raise WebSearchTimeoutError(
                "Tavily search timed out."
            ) from exc
        except Exception as exc:
            raise WebSearchAPIError(
                f"Tavily search failed ({type(exc).__name__})."
            ) from exc

        if not isinstance(response, dict):
            raise WebSearchAPIError("Tavily returned an invalid response.")

        raw_results = response.get("results", [])
        if not isinstance(raw_results, list):
            raise WebSearchAPIError(
                "Tavily returned an invalid results collection."
            )

        normalized_results: list[WebSearchResult] = []
        try:
            for result in raw_results:
                if not isinstance(result, dict):
                    raise ValueError("A result is not an object.")
                normalized_results.append(
                    WebSearchResult(
                        title=result.get("title", ""),
                        url=result.get("url", ""),
                        content=result.get("content", ""),
                        score=result.get("score"),
                    )
                )
        except (TypeError, ValueError, ValidationError) as exc:
            raise WebSearchAPIError(
                "Tavily returned a malformed search result."
            ) from exc

        return WebSearchOutput(
            query=search_input.query,
            results=normalized_results,
        )
