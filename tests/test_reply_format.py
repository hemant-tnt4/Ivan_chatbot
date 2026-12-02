import os
import pytest
from app.intelligence import reply_format as rf
from app.intelligence.reply_format import format_reply, split_sentences

SMAF = ("SMAF stands for the Strategic Maturity Assessment Framework. It's TNT4's diagnostic lens, designed to replace subjective guesswork with quantifiable intelligence. "
        "It evaluates maturity across five pillars.\n\nYou can access the Strategic Maturity Assessment tool at https://nav.ac/dma7t and view a sample report at https://nav.ac/dmars.\n\n"
        "What problem or challenge are you solving today?")

def words(s): return "".join(c for c in s if c.isalnum())

def test_prose_gets_bold_lead_bullets_and_closing_lines():
    out = format_reply(SMAF)
    blocks = out.split("\n\n")
    assert blocks[0] == "**SMAF stands for the Strategic Maturity Assessment Framework.**"
    assert all(line.startswith("- ") for line in blocks[1].split("\n"))
    assert not any(block.startswith("- ") for block in blocks[2:])  # links and question are plain closing lines
    assert "https://nav.ac/dma7t" in blocks[2]
    assert blocks[-1] == "What problem or challenge are you solving today?"
    assert out.count("**") == 2
    assert words(out) == words(SMAF)

def test_links_stay_intact():
    out = format_reply(SMAF)
    assert "https://nav.ac/dma7t" in out and "https://nav.ac/dmars" in out

def test_idempotent():
    once = format_reply(SMAF)
    assert format_reply(once) == once

def test_already_bulleted_with_bold_unchanged():
    t = "- **Main point here.**\n- Second point.\n- Third point."
    assert format_reply(t) == t

def test_star_bullets_are_normalised_and_bold_added():
    out = format_reply("* First point.\n* Second point.")
    assert out.startswith("- **First point.**")
    assert "- Second point." in out

def test_numbered_list_untouched():
    t = "Here are the times:\n\n1. Wed, Dec 16 at 09:00 AM PT\n2. Thu, Dec 17 at 09:00 AM PT\n\nPlease reply with the number."
    assert format_reply(t) == t

def test_table_code_heading_untouched():
    for t in ["| a | b |\n|---|---|\n| 1 | 2 |", "```\ncode. here. now.\n```", "# Title\n\nSome text. More text."]:
        assert format_reply(t) == t

def test_single_sentence_untouched():
    t = "Please share your company name."
    assert format_reply(t) == t

def test_abbreviations_decimals_and_initials_do_not_split():
    t = "Dr. Sam Khoze joined the show. The score was 4.5 out of 5. J. Smith agreed, e.g. in 2025."
    s = split_sentences(t)
    assert s == ["Dr. Sam Khoze joined the show.", "The score was 4.5 out of 5.", "J. Smith agreed, e.g. in 2025."]

def test_question_and_exclamation_split():
    assert split_sentences("Great! What now? Let us see.") == ["Great!", "What now?", "Let us see."]

def test_intro_line_before_list_stays_plain():
    t = "Here is what I found:\n\n- **Website:** navthethi.com\n- Channel: The Nav Thethi Show"
    out = format_reply(t)
    assert out.startswith("Here is what I found:\n\n- ")
    assert words(out) == words(t)

def test_skip_flag_and_kill_switch(monkeypatch):
    assert format_reply(SMAF, skip=True) == SMAF
    monkeypatch.setenv("IVAN_REPLY_FORMAT", "0")
    assert format_reply(SMAF) == SMAF

def test_never_raises_on_bad_input():
    assert format_reply(None) is None
    assert format_reply("") == ""
    assert format_reply("   ") == "   "

def test_long_first_sentence_gets_lead_highlight_or_none():
    t = "x" * 10 + ": " + "word " * 60 + "end. Second sentence here."
    out = format_reply(t)
    assert words(out) == words(t)

def test_link_first_sentence_is_not_bolded_but_next_is():
    t = ("Watch it here: https://youtu.be/abc. Nav discusses CX failure in this episode. "
         "He explains why customer experience programs stall after the first year and what leaders can do about it.")
    out = format_reply(t)
    assert "**Nav discusses CX failure in this episode.**" in out
    assert "https://youtu.be/abc" in out

def test_real_ivan_reply_nav_bio_inline_bullets():
    t = ("Nav Thethi is a digital economist. He founded TNT4 Inc.\n\nYou can explore his work here:\n\n"
         "* **Website:** [navthethi.com](https://www.navthethi.com/) * **YouTube Channels:** [The Nav Thethi Show](https://www.youtube.com/@TheNavThethiShow)")
    out = format_reply(t)
    assert words(out) == words(t)
    assert "[navthethi.com](https://www.navthethi.com/)" in out

def test_words_never_change_on_varied_input():
    samples = [
        "I'm sorry to hear that. I hope Nav feels better soon.",
        "Thanks, I've saved your name (Hemant Kumar Sah). Please share your company name so we can show available times.",
        "Yes! Episode 14 (June 19, 2025) is out. Watch: [Title. Part 2](https://nav.ac/x). Anything else?",
        "A.M. and P.M. times: 9 a.m. to 5 p.m. Pacific. Ready?",
    ]
    for s in samples:
        assert words(format_reply(s)) == words(s)

def test_lone_emoji_stays_with_previous_sentence():
    out = format_reply("Why did the algorithm cross the road? To optimize the loss function. \U0001F604\n\nHow can I help today?")
    assert "- \U0001F604" not in out
    assert "To optimize the loss function. \U0001F604" in out


# --- Short replies must stay plain prose -------------------------------------------------------

@pytest.mark.parametrize(
    "short_reply",
    [
        "Got it. What is your email address?",
        "Thanks, Hemant! What time works best for you?",
        "Happy to help. Could you share your company name?",
        "Sure thing. Tuesday at 3 PM is available.",
        "Hello! How can I help you today?",
    ],
)
def test_short_replies_stay_plain(short_reply):
    assert format_reply(short_reply) == short_reply


def test_three_short_sentences_still_plain():
    text = "Got it. Thanks. What is your email?"
    assert format_reply(text) == text


def test_long_prose_is_still_bulleted():
    text = (
        "Nav helps companies turn unclear strategy into measurable execution. "
        "He works with leadership teams on maturity, alignment and delivery. "
        "TNT4 is the framework he uses to diagnose where things break down."
    )
    out = format_reply(text)
    assert out.startswith("**Nav helps companies turn unclear strategy into measurable execution.**\n\n- He works")
    assert out.count("\n") >= 2


def test_model_written_house_layout_is_left_alone():
    text = "**Main answer here.**\n\n- Supporting point one.\n- Supporting point two.\n\nSee https://nav.ac/dma7t for more."
    assert format_reply(text) == text


def test_two_sentence_answer_stays_plain_without_advisor_advice():
    text = "SMAF is the maturity framework TNT4 uses to diagnose organizations. It scores five areas and shows the alignment gaps clearly."
    assert format_reply(text) == text


def test_two_sentence_answer_gets_lead_layout_when_advisor_asks_for_it():
    from app.intelligence.reply_format import FormatAdvice

    text = "SMAF is the maturity framework TNT4 uses to diagnose organizations. It scores five areas and shows the alignment gaps clearly."
    out = format_reply(text, advice=FormatAdvice(use_bullets=True, main_point=1))
    assert out == "**SMAF is the maturity framework TNT4 uses to diagnose organizations.**\n\nIt scores five areas and shows the alignment gaps clearly."


# --- Numbered items the model wrote on one line ------------------------------------------------

PILLARS = (
    "SMAF stands for the **Strategic Maturity Assessment Framework**. It scores five capability pillars:\n\n"
    "1. **Technology & Infrastructure** 2. **Data & Analytics** 3. **Customer Experience** "
    "4. **Talent & Culture** 5. **Leadership & Strategy**\n\n"
    "You can access the tool here: https://nav.ac/dma7t"
)


def test_inline_numbered_items_are_put_on_separate_lines():
    out = format_reply(PILLARS)
    assert "\n1. **Technology & Infrastructure**\n2. **Data & Analytics**\n3. **Customer Experience**\n4." in out
    assert out.endswith("5. **Leadership & Strategy**\n\nYou can access the tool here: https://nav.ac/dma7t")
    assert words(out) == words(PILLARS)


def test_inline_list_after_a_colon_on_the_same_line():
    assert format_reply("Pillars: 1. A 2. B 3. C") == "Pillars:\n\n1. A\n2. B\n3. C"


@pytest.mark.parametrize(
    "text",
    [
        "Step 1. Do this 2. Do that",
        "In 2026. We 3. x",
        "1. Only one item here",
        "5 key pillars and a 0-100 score. Next.",
        "```\n1. a 2. b\n```",
        "1. First\n2. Second\n3. Third",
    ],
)
def test_not_a_collapsed_list_is_left_untouched(text):
    assert format_reply(text) == text


def test_collapsed_list_repair_does_not_need_the_llm():
    import asyncio

    from app.intelligence.reply_format_advisor import format_reply_smart

    async def must_not_be_called(system_prompt, payload):
        raise AssertionError("advisor must not be called for a reply with a numbered list")

    out = asyncio.run(format_reply_smart(PILLARS, llm_call=must_not_be_called))
    assert "\n2. **Data & Analytics**\n" in out