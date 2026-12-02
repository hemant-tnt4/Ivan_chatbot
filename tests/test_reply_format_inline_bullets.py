"""Inline bullets written on one line are split into one bullet per line (markers and line breaks only)."""

from app.intelligence.reply_format import _letters_and_digits, format_reply

BROKEN = (
    "As of our current conversation, I have the following details for you:\n\n"
    "- **Name:** Hemant * **Company:** Acme Pvt Ltd * **Focus Department:** Customer Experience (CX)"
)


def test_transcript_line_becomes_three_bullets():
    result = format_reply(BROKEN)
    lines = [line for line in result.split("\n") if line.strip()]
    assert lines[1:] == [
        "- **Name:** Hemant",
        "- **Company:** Acme Pvt Ltd",
        "- **Focus Department:** Customer Experience (CX)",
    ]


def test_words_never_change():
    assert _letters_and_digits(format_reply(BROKEN)) == _letters_and_digits(BROKEN)


def test_intro_text_before_inline_bullets_stays_a_line():
    result = format_reply("Details: * **Name:** Hemant * **Company:** Acme")
    assert result.split("\n") == ["Details:", "- **Name:** Hemant", "- **Company:** Acme"]


def test_multiplication_is_not_split():
    text = "The result of 2 * 3 is 6 and that is fine."
    assert format_reply(text) == text


def test_code_is_not_touched():
    text = "Use this:\n```\n- **a** x * **b** y\n```"
    assert format_reply(text) == text


def test_inline_code_is_not_touched():
    text = "- Run `a * b` now * then wait"
    assert "\n" not in format_reply(text)


def test_already_separate_bullets_are_unchanged():
    text = "Here is the plan:\n\n- **One:** first\n- **Two:** second"
    assert format_reply(text) == text


def test_bullet_dot_separator():
    result = format_reply("- **Name:** Hemant • **Company:** Acme")
    assert result.split("\n") == ["- **Name:** Hemant", "- **Company:** Acme"]
