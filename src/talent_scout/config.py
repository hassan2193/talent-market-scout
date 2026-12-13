"""Application configuration.

Settings come from environment variables, optionally populated from a local
``.env`` file (real environment variables take precedence over ``.env``).

Importing this module never reads the environment and never requires
credentials. Credentials are checked only when the application actually needs
them: ``settings.require_llm()`` for the chosen language-model provider,
``settings.require_adzuna()`` for the jobs API, or ``settings.require_all()`` for both.

The language model is chosen with ``LLM_PROVIDER``: ``google`` (Gemini, the default) or
``anthropic`` (Claude). Only the chosen provider's key is ever required.
"""

import os
import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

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

LLMProvider = Literal["google", "anthropic"]
DEFAULT_PROVIDER: LLMProvider = "google"

# Checked against Google's model and deprecation pages (see README/commit notes): gemini-3.8-flash is
# the newest Stable Flash model, supports function calling and structured outputs, and is free of
# charge on the free tier. gemini-2.5-flash/pro are listed as deprecated, so they are NOT used.
DEFAULT_GOOGLE_MODEL = "gemini-3.8-flash"
DEFAULT_MODEL = "claude-sonnet-5-5"  # the Anthropic default (kept under its original name)
DEFAULT_THINKING_LEVEL = "low"  # gemini-3.8-flash cannot turn thinking off; "minimal" is an error

# How long one Gemini request may take. A first live call to gemini-3.8-flash took 67s for a tiny
# request, so the earlier 120s left too little room for the larger skill-extraction and brief calls.
DEFAULT_GEMINI_TIMEOUT_SECONDS = 180.0
MIN_GEMINI_TIMEOUT_SECONDS = 10.0
MAX_GEMINI_TIMEOUT_SECONDS = 900.0

# Adzuna's test keys allow few calls, so each run may make at most this many HTTP requests
# (retries and failed requests included). The ceiling cannot be raised by configuration.
ADZUNA_MAX_REQUESTS_CEILING = 8

DEFAULT_COUNTRY = "gb"
DEFAULT_OUTPUT_DIR = Path("outputs")

# Settings field name -> environment variable name.
ENV_VARS: dict[str, str] = {
    "llm_provider": "LLM_PROVIDER",
    "google_api_key": "GOOGLE_API_KEY",
    "google_model": "GOOGLE_MODEL",
    "google_thinking_level": "GOOGLE_THINKING_LEVEL",
    "gemini_timeout_seconds": "GEMINI_TIMEOUT_SECONDS",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "anthropic_model": "ANTHROPIC_MODEL",
    "adzuna_app_id": "ADZUNA_APP_ID",
    "adzuna_app_key": "ADZUNA_APP_KEY",
    "adzuna_country": "ADZUNA_COUNTRY",
    "adzuna_max_requests": "ADZUNA_MAX_REQUESTS",
    "output_dir": "OUTPUT_DIR",
}

# Per provider: the label shown to people and the settings field holding its API key.
PROVIDERS: dict[str, tuple[str, str]] = {
    "google": ("Google (Gemini)", "google_api_key"),
    "anthropic": ("Anthropic (Claude)", "anthropic_api_key"),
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

    llm_provider: LLMProvider = Field(
        default=DEFAULT_PROVIDER, description="Which language model to use: google or anthropic (LLM_PROVIDER)."
    )

    google_api_key: SecretStr | None = Field(
        default=None, description="Google AI Studio API key (GOOGLE_API_KEY)."
    )
    google_model: str = Field(
        default=DEFAULT_GOOGLE_MODEL, min_length=1, description="Gemini model ID (GOOGLE_MODEL)."
    )
    google_thinking_level: Literal["low", "medium", "high", "off"] = Field(
        default=DEFAULT_THINKING_LEVEL,
        description="Gemini thinking effort (GOOGLE_THINKING_LEVEL). 'off' sends no setting, for "
        "models that do not accept one.",
    )
    gemini_timeout_seconds: float = Field(
        default=DEFAULT_GEMINI_TIMEOUT_SECONDS,
        ge=MIN_GEMINI_TIMEOUT_SECONDS,
        le=MAX_GEMINI_TIMEOUT_SECONDS,
        allow_inf_nan=False,
        description="Seconds one Gemini request may take before it is abandoned (GEMINI_TIMEOUT_SECONDS).",
    )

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
    adzuna_max_requests: int = Field(
        default=ADZUNA_MAX_REQUESTS_CEILING,
        ge=1,
        le=ADZUNA_MAX_REQUESTS_CEILING,
        description="Most Adzuna HTTP requests one run may make, retries and failures included. "
        f"Cannot exceed {ADZUNA_MAX_REQUESTS_CEILING} (ADZUNA_MAX_REQUESTS).",
    )
    output_dir: Path = Field(
        default=DEFAULT_OUTPUT_DIR,
        description="Directory where briefs are written (OUTPUT_DIR).",
    )

    @field_validator("llm_provider", "google_thinking_level", mode="before")
    @classmethod
    def _normalise_choice(cls, value: object) -> object:
        """Accept 'Google', ' GOOGLE ' and so on."""
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("google_api_key", "anthropic_api_key", "adzuna_app_id", "adzuna_app_key", mode="before")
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

    # --- The chosen language model --------------------------------------------------

    @property
    def llm_label(self) -> str:
        """Human-readable name of the chosen provider."""
        return PROVIDERS[self.llm_provider][0]

    @property
    def llm_model(self) -> str:
        """Model ID for the chosen provider."""
        return self.google_model if self.llm_provider == "google" else self.anthropic_model

    # --- Credential checks: call these where the credentials are actually needed ---

    def require_llm(self) -> None:
        """Raise ConfigError unless the chosen provider's API key is set (and only that key)."""
        label, field = PROVIDERS[self.llm_provider]
        self._require(label, field)

    def require_google(self) -> None:
        """Raise ConfigError unless the Google API key is set."""
        self._require(PROVIDERS["google"][0], "google_api_key")

    def require_anthropic(self) -> None:
        """Raise ConfigError unless the Anthropic API key is set."""
        self._require(PROVIDERS["anthropic"][0], "anthropic_api_key")

    def require_adzuna(self) -> None:
        """Raise ConfigError unless the Adzuna app ID and key are set."""
        self._require("Adzuna", "adzuna_app_id", "adzuna_app_key")

    def require_all(self) -> None:
        """Raise ConfigError listing every missing credential: the chosen provider's key and Adzuna's."""
        label, field = PROVIDERS[self.llm_provider]
        self._require(f"{label} and Adzuna", field, "adzuna_app_id", "adzuna_app_key")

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
