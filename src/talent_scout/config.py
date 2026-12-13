"""Application configuration.

Settings come from environment variables, optionally populated from a local
``.env`` file (real environment variables take precedence over ``.env``).

Importing this module never reads the environment and never requires
credentials. Credentials are checked only when the application actually needs
them, by calling ``settings.require_anthropic()`` / ``require_adzuna()``.
"""

import os
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from dotenv import find_dotenv, load_dotenv
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationError,
    field_validator,
)

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_COUNTRY = "gb"
DEFAULT_OUTPUT_DIR = Path("outputs")

# Settings field name -> environment variable name.
ENV_VARS: dict[str, str] = {
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "anthropic_model": "ANTHROPIC_MODEL",
    "adzuna_app_id": "ADZUNA_APP_ID",
    "adzuna_app_key": "ADZUNA_APP_KEY",
    "adzuna_country": "ADZUNA_COUNTRY",
    "output_dir": "OUTPUT_DIR",
}

# Values copied from .env.example, e.g. "your-adzuna-app-id-here", are not real credentials.
_PLACEHOLDER = re.compile(r"^your[-_].*[-_]here$", re.IGNORECASE)

# Adzuna uses two-letter country codes in its URLs (gb, us, ...).
CountryCode = Annotated[
    str, StringConstraints(strip_whitespace=True, to_lower=True, pattern=r"^[A-Za-z]{2}$")
]


class ConfigError(Exception):
    """Configuration is missing or invalid. The message says what to fix."""


class Settings(BaseModel):
    """Validated application settings. Secrets are ``SecretStr`` so they never leak into logs."""

    model_config = ConfigDict(frozen=True)

    anthropic_api_key: SecretStr | None = Field(
        default=None, description="Anthropic API key (ANTHROPIC_API_KEY)."
    )
    anthropic_model: str = Field(
        default=DEFAULT_MODEL, min_length=1, description="Claude model ID (ANTHROPIC_MODEL)."
    )
    adzuna_app_id: str | None = Field(
        default=None, description="Adzuna application ID (ADZUNA_APP_ID)."
    )
    adzuna_app_key: SecretStr | None = Field(
        default=None, description="Adzuna application key (ADZUNA_APP_KEY)."
    )
    adzuna_country: CountryCode = Field(
        default=DEFAULT_COUNTRY,
        description="Default Adzuna market as a two-letter code, e.g. gb, us (ADZUNA_COUNTRY).",
    )
    output_dir: Path = Field(
        default=DEFAULT_OUTPUT_DIR,
        description="Directory where briefs are written (OUTPUT_DIR).",
    )

    @field_validator("anthropic_api_key", "adzuna_app_id", "adzuna_app_key", mode="before")
    @classmethod
    def _blank_or_placeholder_is_missing(cls, value: object) -> object:
        """Treat empty values and .env.example placeholders as 'not provided'."""
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped or _PLACEHOLDER.match(stripped):
                return None
            return stripped
        return value

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """Build settings from environment variables.

        With no argument, loads a ``.env`` file (searched upward from the current
        directory) and reads ``os.environ``. Pass a mapping to skip both, e.g. in tests.
        Missing credentials do not raise here; malformed values do.
        """
        if environ is None:
            dotenv_path = find_dotenv(usecwd=True)
            if dotenv_path:
                load_dotenv(dotenv_path, override=False)
            environ = os.environ

        values = {
            field: environ[env_name]
            for field, env_name in ENV_VARS.items()
            if environ.get(env_name, "").strip()
        }
        try:
            return cls(**values)
        except ValidationError as exc:
            problems = "; ".join(
                f"{ENV_VARS.get(str(err['loc'][0]), err['loc'][0])}: {err['msg']}"
                for err in exc.errors()
            )
            raise ConfigError(f"Invalid configuration: {problems}") from exc

    # --- Credential checks: call these where the credentials are actually needed ---

    def require_anthropic(self) -> None:
        """Raise ConfigError unless the Anthropic API key is set."""
        self._require("Anthropic (Claude)", "anthropic_api_key")

    def require_adzuna(self) -> None:
        """Raise ConfigError unless the Adzuna app ID and key are set."""
        self._require("Adzuna", "adzuna_app_id", "adzuna_app_key")

    def require_all(self) -> None:
        """Raise ConfigError listing every missing credential for both services."""
        self._require(
            "Anthropic (Claude) and Adzuna",
            "anthropic_api_key",
            "adzuna_app_id",
            "adzuna_app_key",
        )

    def _require(self, service: str, *fields: str) -> None:
        missing = [ENV_VARS[f] for f in fields if getattr(self, f) is None]
        if missing:
            raise ConfigError(
                f"Missing configuration for {service}: {', '.join(missing)}. "
                "Set it in your environment or in a .env file "
                "(copy .env.example to .env and replace the placeholder values)."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process. Call ``get_settings.cache_clear()`` to reload."""
    return Settings.from_env()
