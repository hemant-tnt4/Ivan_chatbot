"""Self-contained behavioural verification of the Step 1/Step 2 edits.

The app package this project ships is not present in the chat workspace, so the
modules cannot be imported normally (they pull in litellm, sqlalchemy and app.*).
This harness instead extracts the *actual edited source nodes* with `ast`, compiles
and executes them, and asserts on real behaviour. It is not a substitute for the
project's pytest suite; `tests/test_issue1_*.py` and `tests/test_issue2_*.py` hold
the repo-style tests.

Run: python3 tests/verify_edited_logic.py
"""
import ast
import re
import sys
from pathlib import Path
from types import SimpleNamespace

QA = Path("files/qa_orchestrator.py")
PB = Path("files/prompt_builder.py")

failures = []


def check(name, condition, detail=""):
    if condition:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        failures.append(name)


def class_func(tree, cls_name, fn_name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls_name:
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == fn_name:
                    return item
    raise SystemExit(f"not found: {cls_name}.{fn_name}")


def exec_nodes(nodes, namespace):
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "<extracted>", "exec"), namespace)
    return namespace


qa_tree = ast.parse(QA.read_text(encoding="utf-8"))

# ---------------------------------------------------------------- Step 2.3
print("\n[Step 2] _strip_contextual_offers preserves paragraphs")
fn = class_func(qa_tree, "ConversationQAOrchestrator", "_strip_contextual_offers")
fn.decorator_list = []
ns = exec_nodes([fn], {"re": re})
strip = ns["_strip_contextual_offers"]

offer = "Would you like to take the Strategic Maturity Assessment?"
two_para = f"First insight stays.\n\nSecond paragraph stays. {offer}"
out = strip(None, two_para, assessment=True)
paras = out.split("\n\n")
check("two paragraphs preserved", len(paras) == 2, repr(out))
check("offer sentence removed", "Strategic Maturity Assessment" not in out, repr(out))
check("both paragraphs retained",
      "First insight stays." in paras[0] and "Second paragraph stays" in paras[1], repr(paras))

three = "A one.\n\nB two.\n\nC three."
check("three paragraphs preserved", strip(None, three).count("\n\n") == 2,
      repr(strip(None, three)))
check("no suppression is a no-op on structure", strip(None, "Only one paragraph.") == "Only one paragraph.")
check("single paragraph sentences still space-joined",
      strip(None, "One. Two.") == "One. Two.", repr(strip(None, "One. Two.")))

# ---------------------------------------------------------------- Step 1.2
print("\n[Step 1] canonical entity pinning in _retrieve")
retrieve = class_func(qa_tree, "ConversationQAOrchestrator", "_retrieve")
target_assign = next(
    n for n in retrieve.body
    if isinstance(n, ast.Assign)
    and getattr(n.targets[0], "id", None) == "_CANONICAL_ENTITY_TARGETS"
)
# extract the contiguous region from the targets tuple through the pinning If
start = retrieve.body.index(target_assign)
pin_nodes = []
for node in retrieve.body[start:]:
    pin_nodes.append(node)
    if isinstance(node, ast.If) and "_CANONICAL_ENTITY_TARGETS" in ast.dump(node):
        break
else:
    raise SystemExit("pin block not found")



def run_pin(query, filters, question=None):
    routing = SimpleNamespace(knowledge_base_filters=filters)
    scope = {
        "re": re,
        "question": query if question is None else question,
        "effective_query": query,
        "routing_decision": routing,
    }
    exec_nodes(pin_nodes, scope)
    return scope["effective_query"], routing.knowledge_base_filters


q, filt = run_pin("what is TNT4 Inc?", [])
check("cold-turn TNT4 routes to Company KB", "Company" in filt, str(filt))
check("cold-turn TNT4 query enriched", "tnt4 inc" in q.lower(), q)

q2, filt2 = run_pin("what is TNT4 Inc?", [])
check("turn-index independent (same result)", (q, filt) == (q2, filt2), f"{q,filt} vs {q2,filt2}")

q3, filt3 = run_pin("what is TNT4 Inc?", ["Company"])
check("no duplicate KB entry", filt3.count("Company") == 1, str(filt3))

q4, filt4 = run_pin("who is Nav Thethi", [])
check("Nav lookup routes to Nav Persona", "Nav Persona" in filt4, str(filt4))

q5, filt5 = run_pin("what is SMAF", None)
check("None filter list initialised", isinstance(filt5, list) and "SMAF Framework" in filt5, str(filt5))

q6, filt6 = run_pin("how do I improve customer retention", [])
check("non-definitional query untouched",
      q6 == "how do I improve customer retention" and filt6 == [], f"{q6} / {filt6}")

q7, filt7 = run_pin("what is your refund policy", [])
check("unknown entity untouched", q7 == "what is your refund policy" and filt7 == [], f"{q7} / {filt7}")

# normalized cold turn: intent rewrote the query, raw question is the only stable signal
q8, filt8 = run_pin("TNT4 company information", [], question="what is TNT4 Inc?")
check("normalized cold turn still routes to Company KB", "Company" in filt8, str(filt8))

# ---------------------------------------------------------------- Step 1.1
print("\n[Step 1] company-tnt4-canonical injection sites")
qa_text = QA.read_text(encoding="utf-8")
check("canonical evidence injected in both transports",
      qa_text.count('chunk_id="company-tnt4-canonical"') == 2,
      str(qa_text.count('chunk_id="company-tnt4-canonical"')))
check("Company knowledge_base metadata present",
      qa_text.count('"knowledge_base": "Company"') >= 2)
check("similarity_score pinned to 1.0 for canonical chunk", "similarity_score=1.0" in qa_text)
check("dedup guard by chunk_id present",
      "not any(" in qa_text and 'e.chunk_id == "company-tnt4-canonical"' in qa_text)

# ---------------------------------------------------------------- Step 2.1 / 2.2
print("\n[Step 2] prompt directives")
pb_text = PB.read_text(encoding="utf-8")
check("old 'DO NOT ask any more diagnostic questions' removed",
      "DO NOT ask any more diagnostic questions" not in pb_text)
check("new focus directive present",
      "end with exactly one specific decision or next-step question" in pb_text)
check("consent guard retained in focus directive",
      "do not output the assessment URL unless explicitly requested" in pb_text)
check("termination directive present", "RESPONSE TERMINATION & ANTI-REPETITION" in pb_text)
check("system message no longer interpolates termination directive",
      "{termination_directive}" not in pb_text)
check("anti-repetition rule present",
      "do not paraphrase them again as a closing frame" in pb_text)

# ---------------------------------------------------------------- F1
print("\n[Commit 1] F1 _collapse_interior_spaces")
fn = class_func(qa_tree, "ConversationQAOrchestrator", "_collapse_interior_spaces")
fn.decorator_list = []
collapse = exec_nodes([fn], {"re": re})["_collapse_interior_spaces"]

nested = "- Understanding AI Concepts:\n  - Foundational Knowledge: basics\n    - Deeper item: detail"
out = collapse(nested)
check("nested list indentation preserved", out == nested, repr(out))
check("two-space child stays nested", out.split("\n")[1].startswith("  - "), repr(out.split("\n")[1]))
check("interior runs still collapsed", collapse("a   b") == "a b", repr(collapse("a   b")))
check("tabs preserved as leading whitespace", collapse("\t- x") == "\t- x", repr(collapse("\t- x")))
check("empty string safe", collapse("") == "")

# ---------------------------------------------------------------- F5
print("\n[Commit 1] F5 _scrub_program_catalog_ids")
fn = class_func(qa_tree, "ConversationQAOrchestrator", "_scrub_program_catalog_ids")
fn.decorator_list = []
scrub_pid = exec_nodes([fn], {"re": re})["_scrub_program_catalog_ids"]

src = "Programs like P10 AI-Native Workflow Engineering and P13 Workforce Fluency are designed to address these gaps."
out = scrub_pid(src)
check("P10 removed before title", "P10" not in out, repr(out))
check("P13 removed before title", "P13" not in out, repr(out))
check("descriptive names retained",
      "AI-Native Workflow Engineering" in out and "Workforce Fluency" in out, repr(out))
check("standalone reference untouched", scrub_pid("Track P10.") == "Track P10.",
      repr(scrub_pid("Track P10.")))
check("lowercase follower untouched", scrub_pid("P10 tooling") == "P10 tooling",
      repr(scrub_pid("P10 tooling")))

# ---------------------------------------------------------------- F4
print("\n[Commit 1] F4 _ensure_forward_move")
fn = class_func(qa_tree, "ConversationQAOrchestrator", "_ensure_forward_move")
fn.decorator_list = []
question_const = next(
    n for n in qa_tree.body
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "_FORWARD_MOVE_QUESTION"
)
ns = exec_nodes([question_const, fn], {"re": re})
fwd = ns["_ensure_forward_move"]
QUESTION = ns["_FORWARD_MOVE_QUESTION"]

passive = "Gaps exist.\n\nIdentifying these gaps can inform training programs and strategic hiring."
out = fwd(passive, is_advisory=True, has_objection=False)
check("question appended to passive advisory tail", out.endswith(QUESTION), repr(out))
check("original body preserved", out.startswith("Gaps exist.\n\n"), repr(out))
check("single blank line separator", out.count("\n\n") == 2, repr(out))

asked = "Options below.\n\nWhich area matters most?"
check("existing question respected", fwd(asked, is_advisory=True, has_objection=False) == asked)
linked = "Read more at https://nav.ac/dma7t"
check("URL tail respected", fwd(linked, is_advisory=True, has_objection=False) == linked)
check("objection suppresses append", fwd(passive, is_advisory=True, has_objection=True) == passive)
check("non-advisory suppresses append", fwd(passive, is_advisory=False, has_objection=False) == passive)
check("empty text safe", fwd("", is_advisory=True, has_objection=False) == "")
check("question in earlier paragraph does not stop append",
      fwd("What is your goal?\n\nThat is the view.", is_advisory=True, has_objection=False).endswith(QUESTION))

check("forward-move wired into both transports",
      qa_text.count("self._ensure_forward_move(") == 2,
      str(qa_text.count("self._ensure_forward_move(")))

# ---------------------------------------------------------------- F2
print("\n[Commit 2] F2 eligibility gating")
org = class_func(qa_tree, "ConversationQAOrchestrator", "_evaluate_org_context")
veto_assign = next(
    n for n in ast.walk(org)
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "is_tactical_tooling_query"
)

def tactical(query):
    scope = {"re": re, "question": query}
    exec_nodes([veto_assign], scope)
    return scope["is_tactical_tooling_query"]

check("turn-2 model selection flagged tactical",
      tactical("what do you suggest on picking models when it comes to automate workflows "
               "that involves research, copywriting, and images creation") is True)
check("explicit 'which model' flagged tactical", tactical("which model should I use for research?") is True)
check("prompt engineering flagged tactical", tactical("tips for prompt engineering") is True)
check("org problem NOT flagged tactical",
      tactical("our CX and logistics teams are struggling with data silos") is False)
check("budget/security concern NOT flagged tactical",
      tactical("how do I safeguard confidential data across departments") is False)
check("bypass no longer forces eligibility",
      "assessment_eligible = True\n" not in qa_text)
check("bypass counts user turns",
      'if getattr(m, "role", None) in (MessageRole.USER, "user", "USER")' in qa_text)
check("user wording preferred for problem anchor",
      "problem_statement = question.strip() or (" in qa_text)

# ---------------------------------------------------------------- F3
print("\n[Commit 2] F3 prompt recency")
sys_fn = class_func(
    ast.parse(PB.read_text(encoding="utf-8")), "ResponsePromptBuilder", "_build_system_message"
)
user_fn = class_func(
    ast.parse(PB.read_text(encoding="utf-8")), "ResponsePromptBuilder", "_build_current_user_message"
)
pb_text = PB.read_text(encoding="utf-8")
sys_src = ast.get_source_segment(pb_text, sys_fn) or ""
user_src = ast.get_source_segment(pb_text, user_fn) or ""
check("termination directive removed from system message",
      "RESPONSE TERMINATION & ANTI-REPETITION" not in sys_src)
check("termination directive present in user message",
      "RESPONSE TERMINATION & ANTI-REPETITION" in user_src)
check("directive sits after CURRENT USER MESSAGE",
      user_src.index("CURRENT USER MESSAGE") < user_src.index("RESPONSE TERMINATION & ANTI-REPETITION"))
check("narrowed-question rule present",
      "answer only that narrowed question" in pb_text
      and "Do not re-list the categories or structure of your previous answer" in pb_text)
check("program catalog codes forbidden in evidence rule",
      "program catalog codes (e.g., P10, P13)" in pb_text)
check("helpers used by sanitizer",
      "cls._collapse_interior_spaces(cleaned)" in qa_text
      and "cls._scrub_program_catalog_ids(cleaned)" in qa_text)
check("blanket whitespace collapse removed",
      're.sub(r"[ \\t]{2,}", " ", cleaned)' not in qa_text)

print()
if failures:
    print(f"FAILED: {len(failures)} -> {failures}")
    sys.exit(1)
print("ALL CHECKS PASSED")
