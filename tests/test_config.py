import os
import subprocess
import sys
from pathlib import Path

import pytest

from talent_scout.config import DEFAULT_COUNTRY, DEFAULT_MODEL, ConfigError, Settings

FAKE = {
    "GOOGLE_API_KEY": "fake-google-key-not-real",
    "ANTHROPIC_API_KEY": "sk-test-not-a-real-key",
    "ADZUNA_APP_ID": "test-id",
    "ADZUNA_APP_KEY": "test-key-not-real",
}


def test_empty_environment_does_not_raise_and_uses_defaults():
    s = Settings.from_env({})
    assert s.anthropic_api_key is None
    assert s.adzuna_app_id is None and s.adzuna_app_key is None
    assert s.anthropic_model == DEFAULT_MODEL
    assert s.adzuna_country == DEFAULT_COUNTRY
    assert s.output_dir == Path("outputs")


def test_values_are_read_and_normalised():
    s = Settings.from_env({**FAKE, "ADZUNA_COUNTRY": " US ", "OUTPUT_DIR": "briefs", "ANTHROPIC_MODEL": "m-1"})
    assert s.adzuna_country == "us"
    assert s.output_dir == Path("briefs")
    assert s.anthropic_model == "m-1"
    s.require_all()  # does not raise


def test_blank_values_fall_back_to_defaults():
    s = Settings.from_env({"ADZUNA_COUNTRY": "  ", "ANTHROPIC_MODEL": "", "ANTHROPIC_API_KEY": ""})
    assert s.adzuna_country == DEFAULT_COUNTRY
    assert s.anthropic_model == DEFAULT_MODEL
    assert s.anthropic_api_key is None


def test_require_anthropic_names_the_missing_variable():
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY") as exc:
        Settings.from_env({}).require_anthropic()
    assert ".env" in str(exc.value)


def test_require_adzuna_lists_only_what_is_missing():
    s = Settings.from_env({"ADZUNA_APP_ID": "abc"})
    with pytest.raises(ConfigError) as exc:
        s.require_adzuna()
    assert "ADZUNA_APP_KEY" in str(exc.value)
    assert "ADZUNA_APP_ID" not in str(exc.value)


def test_require_all_lists_everything_missing_for_the_default_provider():
    with pytest.raises(ConfigError) as exc:
        Settings.from_env({}).require_all()  # the default provider is Google
    for name in ("GOOGLE_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        assert name in str(exc.value)
    assert "ANTHROPIC_API_KEY" not in str(exc.value)


@pytest.mark.parametrize("provider", ["google", "anthropic"])
def test_env_example_placeholders_count_as_missing(provider):
    s = Settings.from_env(
        {
            "LLM_PROVIDER": provider,
            "GOOGLE_API_KEY": "your-google-api-key-here",
            "ANTHROPIC_API_KEY": "your-anthropic-api-key-here",
            "ADZUNA_APP_ID": "your-adzuna-app-id-here",
            "ADZUNA_APP_KEY": "your-adzuna-app-key-here",
        }
    )
    with pytest.raises(ConfigError):
        s.require_all()


@pytest.mark.parametrize("bad", ["gbr", "g", "12", "g!"])
def test_invalid_country_is_a_clear_error(bad):
    with pytest.raises(ConfigError, match="ADZUNA_COUNTRY"):
        Settings.from_env({"ADZUNA_COUNTRY": bad})


def test_secrets_are_not_leaked_in_repr():
    s = Settings.from_env(FAKE)
    assert "sk-test-not-a-real-key" not in repr(s)
    assert "test-key-not-real" not in str(s)
    assert s.anthropic_api_key.get_secret_value() == "sk-test-not-a-real-key"


def test_settings_are_immutable():
    with pytest.raises(Exception):
        Settings.from_env({}).anthropic_model = "other"


def test_import_succeeds_with_no_credentials_in_environment():
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ANTHROPIC_", "ADZUNA_"))}
    result = subprocess.run(
        [sys.executable, "-c", "import talent_scout.config"],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
