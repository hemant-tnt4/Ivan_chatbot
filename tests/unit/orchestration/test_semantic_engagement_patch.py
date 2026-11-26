from types import SimpleNamespace

from app.conversation.semantic_engagement import (
    SemanticEngagementTracker as Tracker
)

def intent(topic='operations', relation='continuation', relevance='strong', *, progress=True, problem=False, impact=False, outcome=False, repeated=False, intent_type='diagnostic'):
    return SimpleNamespace(
        topics=[topic],
        assessment_relevance=relevance,
        intent_type=intent_type,
        metadata={},
        engagement_signals={
            'topic': topic,
            'topic_relation': relation,
            'meaningful_progress': progress,
            'problem_understood': problem,
            'impact_understood': impact,
            'desired_outcome_understood': outcome,
            'repeated_information': repeated,
        },
    )


def update(metadata, message, analysis):
    return Tracker.update(metadata, analysis, message, None, is_org_business_problem=True)


def test_question_classification():
    assert Tracker._is_diagnostic_question('Would you like to explain how this affects your team?')
    assert Tracker._is_diagnostic_question('What would a better outcome look like for your team?')
    assert Tracker._is_diagnostic_question('Can you describe your current approval process?')
    assert not Tracker._is_diagnostic_question('Would you like to take the assessment?')
    assert not Tracker._is_diagnostic_question('Would you like me to schedule an appointment?')
    assert not Tracker._is_diagnostic_question('Does that help?')
    assert not Tracker._is_diagnostic_question('What do you think?')


def test_one_response_with_multiple_questions_counts_as_one_exchange():
    metadata = {}
    state = update(metadata, 'Our managers depend on me for routine decisions.', intent(relation='new_topic', problem=True))
    Tracker.record_assistant_response(metadata, 'How does this affect delivery? What happens when you are unavailable?')
    assert state['awaiting_diagnostic_answer'] is True
    state = update(metadata, 'Decisions wait for my approval and projects are delayed.', intent(impact=True))
    assert state['diagnostic_exchanges'] == 1
    assert state['awaiting_diagnostic_answer'] is False


def test_early_readiness_requires_two_exchanges_and_all_context():
    metadata = {}
    state = update(metadata, 'Managers depend on me for routine decisions.', intent(relation='new_topic', problem=True))
    Tracker.record_assistant_response(metadata, 'What decisions are waiting for your approval?')
    state = update(metadata, 'Projects are delayed because every decision comes to me.', intent(impact=True))
    assert state['diagnostic_exchanges'] == 1
    assert state['readiness'] is False
    Tracker.record_assistant_response(metadata, 'What would a better outcome look like for your team?')
    state = update(metadata, 'I want managers to decide independently so we can scale.', intent(impact=True, outcome=True))
    assert state['diagnostic_exchanges'] == 2
    assert state['readiness'] is True
    assert state['readiness_basis'] == 'rich_context'


def test_standard_readiness_requires_three_exchanges_when_outcome_unknown():
    metadata = {}
    state = update(metadata, 'Our approval process depends on the founder.', intent(relation='new_topic', problem=True))
    for answer in [
        'That creates delays across the operations team.',
        'Customer requests remain pending until I approve them.',
        'The backlog grows during busy periods and deadlines slip.',
    ]:
        Tracker.record_assistant_response(metadata, 'How does this affect your team and delivery?')
        state = update(metadata, answer, intent(impact=True, outcome=False))
    assert state['diagnostic_exchanges'] == 3
    assert state['readiness'] is True
    assert state['readiness_basis'] == 'discovery_complete'


def test_unrelated_or_repeated_turn_does_not_consume_pending_question():
    metadata = {}
    state = update(metadata, 'Our service handoffs are inconsistent.', intent(relation='new_topic', problem=True))
    Tracker.record_assistant_response(metadata, 'What happens when a customer is handed to another team?')
    state = update(metadata, 'Our service handoffs are inconsistent.', intent(repeated=True))
    assert state['diagnostic_exchanges'] == 0
    assert state['awaiting_diagnostic_answer'] is True
    state = update(metadata, 'What is the weather tomorrow?', intent(relevance='none', progress=False))
    assert state['diagnostic_exchanges'] == 0
    assert state['awaiting_diagnostic_answer'] is True


def test_new_topic_resets_pending_exchange_and_readiness():
    metadata = {}
    state = update(metadata, 'Our customer onboarding is slow.', intent(relation='new_topic', problem=True))
    Tracker.record_assistant_response(metadata, 'What causes the onboarding delays?')
    state = update(metadata, 'A separate issue is our hiring process.', intent(topic='hiring', relation='new_topic', problem=True))
    assert state['diagnostic_exchanges'] == 0
    assert state['pending_diagnostic_question'] is None
    assert state['active_topic'] == 'hiring'


def test_generic_question_clears_pending_question():
    metadata = {}
    state = update(metadata, 'Our team misses delivery deadlines.', intent(relation='new_topic', problem=True))
    Tracker.record_assistant_response(metadata, 'What causes those delays?')
    Tracker.record_assistant_response(metadata, 'Does that help?')
    assert state['awaiting_diagnostic_answer'] is False
    assert state['pending_diagnostic_question'] is None
