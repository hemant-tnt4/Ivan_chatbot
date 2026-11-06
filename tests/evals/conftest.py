import pytest

def pytest_addoption(parser):
    parser.addoption(
        "--run-llm-eval",
        action="store_true",
        default=False,
        help="Run real-model LLM evaluation tests for conversational humor and guardrails."
    )

def pytest_configure(config):
    config.addinivalue_line("markers", "llm_eval: mark test as requiring real LLM model evaluation")

def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-llm-eval"):
        return
    skip_eval = pytest.mark.skip(reason="Need --run-llm-eval option to run real LLM evaluations")
    for item in items:
        if "llm_eval" in item.keywords:
            item.add_marker(skip_eval)

