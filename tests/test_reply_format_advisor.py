import asyncio

import pytest

from app.intelligence import reply_format_advisor as adv
from app.intelligence.reply_format import candidate_items, format_reply, FormatAdvice
from app.intelligence.reply_format_advisor import format_reply_smart

LONG = (
    "Nav helps companies turn unclear strategy into measurable execution. "
    "He works with leadership teams on maturity, alignment and delivery. "
    "TNT4 is the framework he uses to diagnose where things break down."
)
LEAD = "**Nav helps companies turn unclear strategy into measurable execution.**"
LEAD_LAYOUT = LEAD + "\n\n- He works with leadership teams on maturity, alignment and delivery."
WITH_LINK = (
    "You can take the assessment at https://nav.ac/dma7t. "
    "It scores maturity across five pillars. "
    "Most leaders finish it in about ten minutes and get a full report afterwards."
)


def words(s):
    return "".join(c for c in s if c.isalnum())


def run(coro):
    return asyncio.run(coro)


def fake(answer, calls=None):
    async def _call(system_prompt, payload):
        if calls is not None:
            calls.append(payload)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return _call


def test_llm_decides_bullets_and_main_point():
    out = run(format_reply_smart(LONG, user_message="Who is Nav?", llm_call=fake('{"use_bullets": true, "main_point": 2}')))
    lines = out.split("\n")
    assert all(line.startswith("- ") for line in lines)
    assert lines[1] == "- **He works with leadership teams on maturity, alignment and delivery.**"
    assert out.count("**") == 2
    assert words(out) == words(LONG)


def test_llm_can_keep_reply_plain_even_when_long():
    out = run(format_reply_smart(LONG, llm_call=fake('{"use_bullets": false, "main_point": null}')))
    assert out == LONG


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("provider down"),
        "not json at all",
        '{"use_bullets": "yes"}',
        "[]",
        "{}",
        '{"use_bullets": true, "main_point": "two"}',
    ],
)
def test_failures_fall_back_to_the_rules(failure):
    out = run(format_reply_smart(LONG, llm_call=fake(failure)))
    # Long prose is bulleted by the rule-based fallback, words unchanged, first suitable point in bold.
    assert out.startswith(LEAD_LAYOUT)
    assert words(out) == words(LONG)


def test_failure_on_short_reply_keeps_it_plain():
    short = "Got it. What is your email address?"
    assert run(format_reply_smart(short, llm_call=fake(RuntimeError("down")))) == short


def test_timeout_falls_back_to_the_rules():
    async def slow(system_prompt, payload):
        await asyncio.sleep(5)
        return '{"use_bullets": false}'

    out = run(format_reply_smart(LONG, llm_call=slow, timeout_seconds=0.05))
    assert out.startswith(LEAD_LAYOUT)


def test_out_of_range_main_point_uses_rule_based_bold():
    out = run(format_reply_smart(LONG, llm_call=fake('{"use_bullets": true, "main_point": 9}')))
    assert out.startswith(LEAD_LAYOUT)
    assert out.count("**") == 2


def test_main_point_on_a_link_item_falls_back_to_rule_based_bold():
    out = run(format_reply_smart(WITH_LINK, llm_call=fake('{"use_bullets": true, "main_point": 1}')))
    assert "**You can take" not in out
    assert out.count("**") == 2
    assert "https://nav.ac/dma7t" in out
    assert words(out) == words(WITH_LINK)


def test_short_or_single_item_replies_never_call_the_llm():
    calls = []
    for text in ["Hello! How can I help you today?", "Got it.", "One sentence only."]:
        assert run(format_reply_smart(text, llm_call=fake('{"use_bullets": true}', calls))) == text
    assert calls == []


def test_already_bulleted_and_bold_never_calls_the_llm():
    text = "- **Nav is a strategist.**\n- He writes about TNT4."
    calls = []
    assert run(format_reply_smart(text, llm_call=fake('{"use_bullets": false}', calls))) == text
    assert calls == []


def test_sensitive_skip_and_modes(monkeypatch):
    calls = []
    llm = fake('{"use_bullets": true, "main_point": 1}', calls)
    assert run(format_reply_smart(LONG, skip=True, llm_call=llm)) == LONG
    monkeypatch.setenv("IVAN_REPLY_FORMAT", "0")
    assert run(format_reply_smart(LONG, llm_call=llm)) == LONG
    monkeypatch.setenv("IVAN_REPLY_FORMAT", "code")
    out = run(format_reply_smart(LONG, llm_call=llm))
    assert out.startswith(LEAD_LAYOUT)
    assert calls == []


def test_payload_carries_numbered_items_and_user_message():
    calls = []
    run(format_reply_smart(LONG, user_message="Tell me about Nav", llm_call=fake('{"use_bullets": false}', calls)))
    assert len(calls) == 1
    assert '"user_message": "Tell me about Nav"' in calls[0]
    assert '"n": 3' in calls[0]


def test_intro_line_is_not_a_candidate_item():
    text = (
        "Here is what Nav covers:\n\n- TNT4 is the framework used for diagnosis.\n"
        "- SMAF is the maturity scoring assessment."
    )
    assert candidate_items(text) == ["TNT4 is the framework used for diagnosis.", "SMAF is the maturity scoring assessment."]
    out = run(format_reply_smart(text, llm_call=fake('{"use_bullets": true, "main_point": 2}')))
    assert out.startswith("Here is what Nav covers:")
    assert "- **SMAF is the maturity scoring assessment.**" in out
    assert "- TNT4 is the framework used for diagnosis." in out


def test_advice_never_changes_words():
    for answer in ('{"use_bullets": true, "main_point": 1}', '{"use_bullets": true, "main_point": 3}', '{"use_bullets": false}'):
        out = run(format_reply_smart(WITH_LINK, llm_call=fake(answer)))
        assert words(out) == words(WITH_LINK)


def test_never_raises_on_bad_input():
    for bad in [None, "", "   ", 123]:
        assert run(format_reply_smart(bad, llm_call=fake('{"use_bullets": true}'))) == bad


def test_default_call_uses_litellm_json_mode(monkeypatch):
    import sys
    import types

    seen = {}

    class _Msg:
        content = '{"use_bullets": true, "main_point": 2}'

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    def fake_completion(**kwargs):
        seen.update(kwargs)
        return _Resp()

    module = types.ModuleType("litellm")
    module.completion = fake_completion
    monkeypatch.setitem(sys.modules, "litellm", module)
    monkeypatch.setenv("IVAN_REPLY_FORMAT_MODEL", "openrouter/test-model")

    out = run(format_reply_smart(LONG, user_message="Who is Nav?"))
    assert seen["model"] == "openrouter/test-model"
    assert seen["response_format"] == {"type": "json_object"}
    assert seen["temperature"] == 0
    assert seen["messages"][0]["role"] == "system"
    assert "Who is Nav?" in seen["messages"][1]["content"]
    assert "- **He works with leadership teams on maturity, alignment and delivery.**" in out


def test_missing_litellm_falls_back_to_rules(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "litellm", None)  # import raises ImportError
    out = run(format_reply_smart(LONG))
    assert out.startswith(LEAD_LAYOUT)


def _install_fake_settings(monkeypatch, **values):
    import sys
    import types

    class _Secret:
        def __init__(self, value):
            self._value = value

        def get_secret_value(self):
            return self._value

    settings = types.SimpleNamespace(**values)
    if "OPENROUTER_API_KEY" in values:
        settings.OPENROUTER_API_KEY = _Secret(values["OPENROUTER_API_KEY"])
    config = types.ModuleType("app.core.config")
    config.settings = settings
    core = types.ModuleType("app.core")
    monkeypatch.setitem(sys.modules, "app.core", core)
    monkeypatch.setitem(sys.modules, "app.core.config", config)


def test_mode_is_read_from_app_settings_when_env_is_missing(monkeypatch):
    monkeypatch.delenv("IVAN_REPLY_FORMAT", raising=False)
    _install_fake_settings(monkeypatch, IVAN_REPLY_FORMAT="0")
    assert run(format_reply_smart(LONG, llm_call=fake('{"use_bullets": true}'))) == LONG
    _install_fake_settings(monkeypatch, IVAN_REPLY_FORMAT="code")
    assert run(format_reply_smart(LONG, llm_call=fake("not called"))).startswith(LEAD_LAYOUT)


def test_environment_overrides_app_settings(monkeypatch):
    _install_fake_settings(monkeypatch, IVAN_REPLY_FORMAT="0")
    monkeypatch.setenv("IVAN_REPLY_FORMAT", "1")
    out = run(format_reply_smart(LONG, llm_call=fake('{"use_bullets": true, "main_point": 3}')))
    assert "- **TNT4 is the framework he uses to diagnose where things break down.**" in out


def test_model_timeout_and_openrouter_key_come_from_app_settings(monkeypatch):
    import sys
    import types

    seen = {}

    class _Msg:
        content = '{"use_bullets": false}'

    class _Choice:
        message = _Msg()

    class _Resp:
        choices = [_Choice()]

    module = types.ModuleType("litellm")
    module.completion = lambda **kwargs: (seen.update(kwargs), _Resp())[1]
    monkeypatch.setitem(sys.modules, "litellm", module)
    monkeypatch.delenv("IVAN_REPLY_FORMAT", raising=False)
    monkeypatch.delenv("IVAN_REPLY_FORMAT_MODEL", raising=False)
    monkeypatch.delenv("IVAN_REPLY_FORMAT_TIMEOUT", raising=False)
    _install_fake_settings(
        monkeypatch,
        IVAN_REPLY_FORMAT_MODEL="openrouter/google/gemini-2.5-flash-lite",
        IVAN_REPLY_FORMAT_TIMEOUT=1.5,
        OPENROUTER_API_KEY="sk-test",
        OPENROUTER_BASE_URL="https://openrouter.ai/api/v1",
    )
    run(format_reply_smart(LONG))
    assert seen["model"] == "openrouter/google/gemini-2.5-flash-lite"
    assert seen["timeout"] == 1.5
    assert seen["api_key"] == "sk-test"
    assert seen["api_base"] == "https://openrouter.ai/api/v1"


def test_non_openrouter_model_gets_no_openrouter_credentials(monkeypatch):
    _install_fake_settings(monkeypatch, OPENROUTER_API_KEY="sk-test", OPENROUTER_BASE_URL="https://openrouter.ai/api/v1")
    assert adv._provider_kwargs("gemini/gemini-2.5-flash") == {}


def test_advisor_main_point_one_gives_the_lead_layout():
    out = run(format_reply_smart(LONG, llm_call=fake('{"use_bullets": true, "main_point": 1}')))
    assert out.startswith(LEAD_LAYOUT)
    assert words(out) == words(LONG)


def test_advisor_main_point_elsewhere_keeps_order_and_bolds_that_bullet():
    out = run(format_reply_smart(LONG, llm_call=fake('{"use_bullets": true, "main_point": 3}')))
    assert out.split("\n")[0] == "- Nav helps companies turn unclear strategy into measurable execution."
    assert "- **TNT4 is the framework he uses to diagnose where things break down.**" in out


def test_links_and_closing_question_become_plain_lines_after_the_bullets():
    text = (
        "SMAF is the maturity framework TNT4 uses to diagnose organizations. "
        "It scores technology, data, customer experience, talent and leadership. "
        "It shows where the alignment gaps are and where to focus first. "
        "Take the assessment at https://nav.ac/dma7t today. "
        "What are you working on right now?"
    )
    out = run(format_reply_smart(text, llm_call=fake('{"use_bullets": true, "main_point": 1}')))
    blocks = out.split("\n\n")
    assert blocks[0].startswith("**SMAF is the maturity framework")
    assert [line.startswith("- ") for line in blocks[1].split("\n")] == [True, True]
    assert blocks[2] == "Take the assessment at https://nav.ac/dma7t today."
    assert blocks[3] == "What are you working on right now?"
    assert words(out) == words(text)


def test_advisor_prompt_keeps_bullets_for_real_lists_only():
    from app.intelligence.reply_format_advisor import ADVISOR_SYSTEM_PROMPT

    prompt = ADVISOR_SYSTEM_PROMPT.lower()
    assert "only when the reply is a list of separate, parallel points" in prompt
    assert "sentences build on each other" in prompt
    assert "when unsure, choose false" in prompt
    assert '"use_bullets": true or false' in prompt