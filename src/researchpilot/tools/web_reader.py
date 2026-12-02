"""HTTP webpage retrieval and readable text extraction."""

from ipaddress import ip_address
import re
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, ConfigDict, HttpUrl, ValidationError
from requests import Response, Session


DEFAULT_MAX_CONTENT_LENGTH = 10_000
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_REDIRECTS = 5
MIN_MEANINGFUL_WORDS = 10
MIN_MEANINGFUL_CHARACTERS = 80

_BLOCK_PAGE_PATTERNS = (
    re.compile(r"\baccess denied\b|\b403 forbidden\b|\brequest blocked\b", re.I),
    re.compile(
        r"\bverify (?:that )?you are human\b|\bchecking your browser\b|"
        r"\bunusual traffic\b|\bcomplete the captcha\b|\bbot challenge\b",
        re.I,
    ),
)
_LOGIN_PATTERN = re.compile(
    r"\b(?:log[ -]?in|sign[ -]?in|authentication required)\b", re.I
)


def normalize_source_url(url: str) -> str:
    """Normalize common tracking and trailing-slash variants for identity checks."""
    parsed = urlsplit(url)
    query = sorted(
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.casefold().startswith("utm_")
        and key.casefold() not in {"gclid", "fbclid"}
    )
    return urlunsplit(
        (
            parsed.scheme.casefold(),
            parsed.netloc.casefold(),
            parsed.path.rstrip("/") or "/",
            urlencode(query),
            "",
        )
    )


def validate_readable_content(title: str, content: str) -> str | None:
    """Return a reason when extracted text is a gate page or not meaningful."""
    normalized = " ".join(content.split())
    if any(pattern.search(f"{title} {normalized}") for pattern in _BLOCK_PAGE_PATTERNS):
        return "The page appears to be access denied or a bot challenge."
    if _LOGIN_PATTERN.search(title):
        return "The page appears to be a login page."
    if (
        _LOGIN_PATTERN.search(normalized)
        and re.search(r"\bpassword\b|\baccount\b|\bcontinue\b", normalized, re.I)
        and len(normalized) < 1200
    ):
        return "The page appears to require login before its content is available."

    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]*", normalized)
    if (
        len(normalized) < MIN_MEANINGFUL_CHARACTERS
        or len(words) < MIN_MEANINGFUL_WORDS
    ):
        return "The page contains too little meaningful text to analyze."
    return None


class WebReaderError(Exception):
    """Base exception for webpage reading failures."""


class InvalidWebURL(WebReaderError):
    """Raised when an input URL is not a valid HTTP(S) URL."""


class WebReaderTimeoutError(WebReaderError):
    """Raised when a webpage request times out."""


class WebReaderHTTPError(WebReaderError):
    """Raised when the webpage responds with an unsuccessful HTTP status."""


class WebReaderRequestError(WebReaderError):
    """Raised when the webpage cannot be fetched."""


class WebReaderResponseError(WebReaderError):
    """Raised when the webpage response cannot be decoded or extracted."""


class WebReaderInput(BaseModel):
    """Validated URL input for webpage extraction."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    url: HttpUrl


class WebReaderOutput(BaseModel):
    """Normalized page title, canonical request URL, and extracted content."""

    title: str
    url: HttpUrl
    content: str
    source: str = "web_reader"


class WebReaderTool:
    """Fetch a webpage and extract its readable text.

    Args:
        max_content_length: Maximum number of extracted characters returned.
        timeout_seconds: Per-request timeout in seconds.
        session: Optional Requests session, useful for tests and reuse.
    """

    def __init__(
        self,
        *,
        max_content_length: int = DEFAULT_MAX_CONTENT_LENGTH,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        session: Session | None = None,
    ) -> None:
        if max_content_length < 1:
            raise ValueError("max_content_length must be at least 1.")
        if max_content_length > 1_000_000:
            raise ValueError("max_content_length cannot exceed 1,000,000.")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero.")

        self._max_content_length = max_content_length
        self._timeout_seconds = timeout_seconds
        self._session = session or requests.Session()

    def read(self, url: str) -> WebReaderOutput:
        """Fetch and extract readable page text from an HTTP(S) URL."""
        try:
            reader_input = WebReaderInput(url=url)
        except ValidationError as exc:
            raise InvalidWebURL("A valid HTTP or HTTPS URL is required.") from exc

        normalized_url = str(reader_input.url)
        self._validate_public_http_url(normalized_url)
        response = self._fetch(normalized_url)

        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            status_code = response.status_code
            raise WebReaderHTTPError(
                f"The webpage returned HTTP status {status_code}."
            ) from exc

        content_type = response.headers.get("Content-Type", "").casefold()
        if content_type and not any(
            media_type in content_type
            for media_type in ("text/html", "application/xhtml+xml")
        ):
            raise WebReaderResponseError(
                "The requested URL did not return an HTML page."
            )

        try:
            soup = BeautifulSoup(response.text, "html.parser")
        except (UnicodeError, ValueError) as exc:
            raise WebReaderResponseError(
                "The webpage content could not be parsed."
            ) from exc

        title_element = soup.title
        title = title_element.get_text(" ", strip=True) if title_element else ""
        password_field = soup.find(
            "input",
            attrs={"type": re.compile(r"^password$", re.I)},
        )
        login_form = any(
            marker in str(form.get("action", "")).casefold()
            for form in soup.find_all("form")
            for marker in ("login", "log-in", "signin", "sign-in", "auth")
        )
        if password_field or login_form:
            raise WebReaderResponseError("The page appears to be a login form.")
        for element in soup(
            [
                "script",
                "style",
                "noscript",
                "svg",
                "template",
                "iframe",
                "head",
                "header",
                "nav",
                "footer",
                "aside",
            ]
        ):
            element.decompose()

        content = " ".join(soup.stripped_strings)
        invalid_reason = validate_readable_content(title, content)
        if invalid_reason:
            raise WebReaderResponseError(
                invalid_reason
            )

        return WebReaderOutput(
            title=title[:500],
            url=response.url or reader_input.url,
            content=content[: self._max_content_length],
        )

    def _fetch(self, url: str) -> Response:
        """Fetch a URL while validating every redirect destination."""
        current_url = url
        for redirect_count in range(MAX_REDIRECTS + 1):
            self._validate_public_http_url(current_url)
            try:
                response = self._session.get(
                    current_url,
                    timeout=self._timeout_seconds,
                    allow_redirects=False,
                    headers={"User-Agent": "ResearchPilotAI/1.0"},
                )
            except requests.Timeout as exc:
                raise WebReaderTimeoutError(
                    "The webpage request timed out."
                ) from exc
            except requests.RequestException as exc:
                raise WebReaderRequestError(
                    f"The webpage request failed ({type(exc).__name__})."
                ) from exc

            if response.is_redirect or response.is_permanent_redirect:
                location = response.headers.get("Location")
                if not location:
                    raise WebReaderResponseError(
                        "The webpage redirected without a destination."
                    )
                if redirect_count >= MAX_REDIRECTS:
                    raise WebReaderResponseError(
                        "The webpage exceeded the redirect limit."
                    )
                current_url = urljoin(current_url, location)
                continue
            return response

        raise WebReaderResponseError("The webpage exceeded the redirect limit.")

    @staticmethod
    def _validate_public_http_url(url: str) -> None:
        """Reject invalid schemes and loopback or private literal IP hosts."""
        parsed = urlsplit(url)
        hostname = parsed.hostname
        if parsed.scheme not in {"http", "https"} or not hostname:
            raise InvalidWebURL("Only HTTP and HTTPS URLs are supported.")
        if parsed.username is not None or parsed.password is not None:
            raise InvalidWebURL("URLs containing credentials are not supported.")

        lowered_hostname = hostname.casefold().rstrip(".")
        if lowered_hostname == "localhost" or lowered_hostname.endswith(
            ".localhost"
        ):
            raise InvalidWebURL("Localhost URLs are not supported.")
        try:
            address = ip_address(lowered_hostname)
        except ValueError:
            return
        if not address.is_global:
            raise InvalidWebURL("Private or non-public IP URLs are not supported.")
