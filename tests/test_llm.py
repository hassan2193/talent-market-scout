import pytest
from langchain_anthropic import ChatAnthropic

from talent_scout.config import ConfigError, Settings
from talent_scout.llm import MAX_OUTPUT_TOKENS, STRUCTURED_OUTPUT_METHOD, build_chat_model, structured_output
from talent_scout.nodes.analyze import SkillExtraction
from talent_scout.nodes.brief import BriefDraft
from talent_scout.nodes.broaden_search import BroadeningDraft
from talent_scout.nodes.clarify import ClarificationResult
from talent_scout.nodes.intake import IntakeAssessment
from talent_scout.nodes.plan_search import SearchPlanDraft
from tests.fakes import FakeLLM

FAKE_KEY = "sk-ant-test-not-a-real-key"


def real_model() -> ChatAnthropic:
    """The Claude client (this file's Anthropic-specific tests; Gemini is covered in test_providers.py)."""
    return build_chat_model(Settings.from_env({"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": FAKE_KEY}))


def test_the_anthropic_provider_requires_its_key_and_names_it():
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        build_chat_model(Settings.from_env({"LLM_PROVIDER": "anthropic"}))


def test_build_chat_model_uses_the_configured_model_and_hides_the_key():
    model = build_chat_model(
        Settings.from_env({"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": FAKE_KEY, "ANTHROPIC_MODEL": "model-x"})
    )
    assert isinstance(model, ChatAnthropic)  # built offline: no request is made
    assert model.model == "model-x"
    assert FAKE_KEY not in repr(model) and FAKE_KEY not in str(model)


def test_chat_anthropic_provides_the_interface_the_nodes_use():
    assert callable(ChatAnthropic.with_structured_output) and callable(ChatAnthropic.bind_tools)


def test_every_node_asks_for_structured_output_the_same_supported_way():
    assert STRUCTURED_OUTPUT_METHOD == "json_schema"
    llm = FakeLLM()
    structured_output(llm, IntakeAssessment)
    assert llm.structured_kwargs[IntakeAssessment] == {"method": "json_schema"}


def test_the_output_budget_fits_a_whole_batch_of_extracted_skills():
    model = real_model()
    assert model.max_tokens == MAX_OUTPUT_TOKENS == 8192  # 1024 would cut a skills answer off mid-JSON


@pytest.mark.parametrize(
    "schema",
    [IntakeAssessment, ClarificationResult, SearchPlanDraft, BroadeningDraft, SkillExtraction, BriefDraft],
)
def test_each_llm_schema_converts_for_claude_offline_without_the_forced_tool_warning(schema):
    """The default method warns on the default model (it cannot be forced to call a tool). The
    json_schema method must not: pytest runs with -W error, so a warning here would fail."""
    runnable = structured_output(real_model(), schema)  # builds the request format; sends nothing
    assert runnable is not None
