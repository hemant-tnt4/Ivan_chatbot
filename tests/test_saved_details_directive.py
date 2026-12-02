"""The reply model gets the real saved booking fields, so it never invents labels like "Focus Department"."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest

ORCH = Path(__file__).resolve().parents[1] / "app" / "orchestration" / "qa_orchestrator.py"
REQUIRED = ("issue", "name", "email", "company_name", "phone")


class _FakeBookingService:
    @staticmethod
    def _missing_fields(booking):
        return [field for field in REQUIRED if not getattr(booking, field, None)]


def _load():
    if not ORCH.exists():
        pytest.skip("orchestrator source not found")
    tree = ast.parse(ORCH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_saved_details_directive":
            node.decorator_list = []
            ns = {"Optional": Optional, "AppointmentModel": object, "AppointmentBookingService": _FakeBookingService}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(ORCH), "exec"), ns)
            return ns["_saved_details_directive"]
    pytest.fail("_saved_details_directive not found")


directive = _load()


def _booking(**fields):
    base = {"issue": None, "name": None, "email": None, "company_name": None, "phone": None}
    base.update(fields)
    return SimpleNamespace(**base)


def test_lists_saved_and_missing_fields():
    text = directive(_booking(name="Hemant", company_name="Acme Pvt Ltd"))
    assert "name: Hemant" in text and "company: Acme Pvt Ltd" in text
    assert "STILL NEEDED: meeting topic, email, phone" in text


def test_nothing_saved_yet():
    text = directive(_booking())
    assert "nothing saved yet" in text and "STILL NEEDED: meeting topic, name, email, company, phone" in text


def test_everything_saved():
    text = directive(_booking(issue="AI strategy", name="H", email="h@x.com", company_name="Acme", phone="+911"))
    assert "STILL NEEDED: nothing" in text and "meeting topic: AI strategy" in text


def test_tells_model_not_to_invent_labels():
    text = directive(_booking(name="Hemant"))
    assert "ONLY" in text and "never invent a field" in text and "department" in text


def test_no_booking_gives_empty_text():
    assert directive(None) == ""


def test_long_topic_is_cut():
    text = directive(_booking(issue="x" * 500))
    assert "x" * 200 in text and "x" * 201 not in text
