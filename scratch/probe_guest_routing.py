import sys
sys.path.insert(0, ".")
from app.intelligence import kb_router as router

q = "Can you provide me a list of guests who appeared on Nav's podcast?"
topics = router._infer_topics_from_query(q)
print("topics:", topics)
bases = set()
for topic in topics:
    bases.update(router.TOPIC_TO_KNOWLEDGE_BASES.get(topic, []))
print("KBs:", bases)

for probe in [
    "List all podcast guests.",
    "Who has Nav interviewed?",
    "Has Scott Brinker appeared on the podcast?",
    "Find episodes featuring Bill Schmarzo.",
    "Show episodes about CX.",
]:
    tp = router._infer_topics_from_query(probe)
    kb = set()
    for topic in tp:
        kb.update(router.TOPIC_TO_KNOWLEDGE_BASES.get(topic, []))
    print(repr(probe), "->", tp, kb)
