import pytest
from langchain_anthropic import ChatAnthropic

from talent_scout.config import ConfigError, Settings
from talent_scout.llm import build_chat_model

FAKE_KEY = "sk-ant-test-not-a-real-key"


def test_build_chat_model_requires_the_key_and_names_it():
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        build_chat_model(Settings.from_env({}))


def test_build_chat_model_uses_the_configured_model_and_hides_the_key():
    model = build_chat_model(Settings.from_env({"ANTHROPIC_API_KEY": FAKE_KEY, "ANTHROPIC_MODEL": "model-x"}))
    assert isinstance(model, ChatAnthropic)  # built offline: no request is made
    assert model.model == "model-x"
    assert FAKE_KEY not in repr(model) and FAKE_KEY not in str(model)


def test_chat_anthropic_provides_the_interface_the_nodes_use():
    assert callable(ChatAnthropic.with_structured_output)
