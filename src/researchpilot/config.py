"""Application configuration loaded from environment variables."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for ResearchPilot AI."""

    groq_api_key: str = field(repr=False)
    tavily_api_key: str = field(repr=False)
    database_path: Path
    max_tool_retries: int

    @classmethod
    def from_env(cls) -> "Settings":
        """Load and validate settings from the process environment and `.env`.

        Raises:
            ConfigurationError: If a required API key is missing or a setting
                has an invalid value.
        """
        load_dotenv()

        groq_api_key = cls._required_value("GROQ_API_KEY")
        tavily_api_key = cls._required_value("TAVILY_API_KEY")
        database_path = Path(os.getenv("DATABASE_PATH", "researchpilot.db"))

        retries_value = os.getenv("MAX_TOOL_RETRIES", "2")
        try:
            max_tool_retries = int(retries_value)
        except ValueError as exc:
            raise ConfigurationError(
                "MAX_TOOL_RETRIES must be an integer."
            ) from exc

        if not 0 <= max_tool_retries <= 5:
            raise ConfigurationError(
                "MAX_TOOL_RETRIES must be between 0 and 5."
            )

        return cls(
            groq_api_key=groq_api_key,
            tavily_api_key=tavily_api_key,
            database_path=database_path,
            max_tool_retries=max_tool_retries,
        )

    @staticmethod
    def _required_value(name: str) -> str:
        """Return a non-empty environment value without exposing it in errors."""
        value = os.getenv(name, "").strip()
        if not value:
            raise ConfigurationError(
                f"{name} is required. Set it in the environment or `.env`."
            )
        return value
