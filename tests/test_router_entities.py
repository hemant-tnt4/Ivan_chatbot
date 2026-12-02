"""Tests for the structured company check on router entities (fake router payloads, no LLM calls)."""

import ast
import logging
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pytest

from app.intelligence.router_entities import (
    ORGANIZATION_KIND,
    check_company,
    parse_entity,
)
from app.intelligence import router_entities as re_mod

ORCH = Path(__file__).resolve().parents[1] / "app" / "orchestration" / "qa_orchestrator.py"


def _load_parser():
    """Load the real `_parse_router_entities` from the orchestrator source without importing the whole app."""
    if not ORCH.exists():
        pytest.skip("orchestrator source not found")
    tree = ast.parse(ORCH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_parse_router_entities":
            node.decorator_list = []
            module = ast.Module(body=[node], type_ignores=[])
            ns = {
                "Any": Any, "Dict": Dict, "List": List, "Set": Set, "Tuple": Tuple,
                "logger": logging.getLogger("ai_engine"),
                "parse_router_entity": parse_entity,
                "check_router_company": check_company,
            }
            exec(compile(module, str(ORCH), "exec"), ns)
            return ns["_parse_router_entities"]
    pytest.fail("_parse_router_entities not found")


parse = _load_parser()


def _payload(*entities):
    return {"entities": list(entities)}


def _company(value, kind="organization", evidence="", owner="user"):
    return {"field": "company", "value": value, "owner": owner, "kind": kind, "evidence": evidence}


# ---- module level ----

def test_organization_with_quote_is_accepted():
    e = parse_entity(_company("Acme", evidence="I work at Acme"))
    assert check_company(e, "Hi, I work at Acme and need help") == (True, "")


def test_department_is_rejected():
    e = parse_entity(_company("CX department", kind="department_or_team", evidence="I work in the CX department"))
    ok, reason = check_company(e, "I work in the CX department")
    assert not ok and reason == "kind=department_or_team"


def test_missing_kind_is_rejected():
    e = parse_entity({"field": "company", "value": "Acme", "owner": "user", "evidence": "at Acme"})
    ok, reason = check_company(e, "I am at Acme")
    assert not ok and reason == "kind=unknown"


def test_unknown_kind_text_becomes_unknown():
    e = parse_entity(_company("Acme", kind="Company-ish", evidence="Acme"))
    assert e.kind == "unknown"


def test_missing_evidence_is_rejected():
    e = parse_entity(_company("Acme", evidence=""))
    assert check_company(e, "I work at Acme") == (False, "no_evidence")


def test_invented_quote_is_rejected():
    e = parse_entity(_company("Acme", evidence="I am the CEO of Acme"))
    assert check_company(e, "I work at Acme") == (False, "evidence_not_in_message")


def test_value_must_be_inside_quote():
    e = parse_entity(_company("Acme", evidence="I work at"))
    assert check_company(e, "I work at Acme") == (False, "value_not_in_evidence")


def test_case_and_spacing_do_not_matter():
    e = parse_entity(_company("acme  pvt ltd", evidence="WORK AT ACME PVT LTD"))
    assert check_company(e, "i work at   Acme Pvt Ltd") == (True, "")


def test_bad_items_are_ignored():
    assert parse_entity("x") is None
    assert parse_entity({"field": "company"}) is None
    assert parse_entity({"field": "company", "value": 5}) is None
    assert parse_entity({"field": "", "value": "Acme"}) is None


# ---- real parser ----

def test_cx_department_is_dropped_and_blocked():
    msg = "I work in the CX department and want to talk about AI"
    profile, blocked, uncertain = parse(
        _payload(_company("CX department", kind="department_or_team", evidence="CX department")), msg
    )
    assert "company" not in profile
    assert "cx department" in blocked["company"] and "cx department" in blocked["company_name"]


def test_organization_is_kept():
    msg = "I work at Acme Pvt Ltd"
    profile, blocked, _ = parse(_payload(_company("Acme Pvt Ltd", evidence="work at Acme Pvt Ltd")), msg)
    assert profile["company"] == "Acme Pvt Ltd" and not blocked


def test_company_without_kind_or_evidence_is_dropped():
    msg = "I work at Acme"
    profile, _, _ = parse(_payload({"field": "company", "value": "Acme", "owner": "user"}), msg)
    assert "company" not in profile


def test_company_without_message_is_dropped():
    profile, _, _ = parse(_payload(_company("Acme", evidence="work at Acme")))
    assert "company" not in profile


def test_company_name_alias_is_checked_too():
    item = {"field": "company_name", "value": "CX", "owner": "user", "kind": "topic", "evidence": "CX"}
    profile, _, _ = parse(_payload(item), "my focus is CX")
    assert "company" not in profile and "company_name" not in profile


def test_other_fields_need_no_kind_or_evidence():
    msg = "I'm Hemant, CEO, hemant@xyz.com, 555 0100"
    profile, _, _ = parse(
        _payload(
            {"field": "name", "value": "Hemant", "owner": "user"},
            {"field": "role", "value": "CEO", "owner": "user"},
            {"field": "email", "value": "hemant@xyz.com", "owner": "user"},
            {"field": "phone", "value": "555 0100", "owner": "user"},
        ),
        msg,
    )
    assert profile == {"name": "Hemant", "role": "CEO", "email": "hemant@xyz.com", "phone": "555 0100"}


def test_mixed_message_keeps_company_drops_department():
    msg = "I work in CX at Acme"
    profile, blocked, _ = parse(
        _payload(
            _company("CX", kind="department_or_team", evidence="CX"),
            _company("Acme", evidence="CX at Acme"),
        ),
        msg,
    )
    assert profile["company"] == "Acme" and "cx" in blocked["company"]


def test_third_party_and_tnt4_company_still_blocked():
    profile, blocked, _ = parse(
        _payload(
            {"field": "company", "value": "TNT4 Inc.", "owner": "nav_or_tnt4"},
            {"field": "company", "value": "Globex", "owner": "third_party"},
        ),
        "does akshat work at TNT4 Inc. or Globex",
    )
    assert "company" not in profile
    assert {"tnt4 inc.", "globex"} <= blocked["company"]


def test_uncertain_company_is_blocked_not_saved():
    profile, blocked, uncertain = parse(
        _payload({"field": "company", "value": "Initech", "owner": "uncertain"}), "Initech"
    )
    assert "company" not in profile and uncertain == [{"field": "company", "value": "Initech"}]


def test_rejection_is_logged(caplog):
    with caplog.at_level(logging.INFO, logger="ai_engine"):
        parse(_payload(_company("CX department", kind="department_or_team", evidence="CX department")),
              "CX department")
    assert any("booking_router_company_rejected" in r.getMessage() for r in caplog.records)


def test_router_prompt_accepts_bare_company_reply():
    """A bare reply such as 'Acme Pvt Ltd' to a company question must be labelled organization, not unknown."""
    source = ORCH.read_text(encoding="utf-8")
    assert "when the whole message is the name" in source
    assert 'kind "organization", evidence "Acme Pvt Ltd"' in source
    assert "Use \"unknown\" only when you genuinely cannot tell" in source


def test_bare_company_reply_with_full_evidence_is_kept():
    profile, _, _ = parse(_payload(_company("Acme Pvt Ltd", evidence="Acme Pvt Ltd")), "Acme Pvt Ltd")
    assert profile["company"] == "Acme Pvt Ltd"