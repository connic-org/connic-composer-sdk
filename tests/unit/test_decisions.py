import asyncio

import pytest

from connic import decide
from connic.decisions import bind_decision_runner, resolve_decision


def test_decisions_preserve_question_types_and_uncertainty_across_runner_binding():
    async def gateway(*, name, input, model, questions, min_confidence):
        assert input == {"subject": "Refund pending"}
        if name is not None:
            assert name == "triage" and model == "connic/decision-1"
            assert questions is None
            return {
                "answers": {"priority": {"value": "high", "confidence": 0.81}},
                "min_confidence": {"priority": 0.9},
            }
        examples = {
            "check": {"value": False, "probability": 0.4, "confidence": 0.6},
            "classify": {"value": "billing", "confidence": 0.8, "probabilities": {"billing": 0.8, "other": 0.2}},
            "score": {"value": 1.75, "confidence": 0.75, "probabilities": {"1": 0.25, "2": 0.75}},
        }
        return {key: examples[next(kind for kind in examples if kind in question)] for key, question in questions.items()}

    async def evaluate():
        payload = {"subject": "Refund pending"}
        named = await decide("triage", input=payload, model="connic/decision-1")
        assert named.priority.uncertain and named["priority"].value == "high"
        answer = await decide.check("Spam?", input=payload, min_confidence=0.6)
        assert answer.value is False and answer.probability == 0.4 and not answer.uncertain
        with pytest.raises(TypeError):
            bool(answer)
        topic = await decide.classify("Topic?", options=["billing", "other"], input=payload)
        assert topic.value == "billing" and topic.probabilities["billing"] == topic.confidence
        score = await decide.score("Priority?", levels=["low", "high"], input=payload)
        assert score.value == 1.75
        result = await decide.batch(
            questions={"spam": {"check": "Spam?"}, "urgency": {"score": "Urgency?", "levels": ["low", "high"]}},
            input=payload, min_confidence={"spam": 0.7},
        )
        assert result.spam.uncertain and result.urgency.value == score.value
        with pytest.raises(TypeError):
            bool(result)

    bind_decision_runner(gateway)
    try:
        asyncio.run(evaluate())
    finally:
        bind_decision_runner(None)


@pytest.mark.parametrize("spec", [
    pytest.param({"check": "Valid?", "score": "Urgency?"}, id="ambiguous-question"),
    pytest.param({"classify": "Team?", "options": ["billing", "billing"]}, id="duplicate-options"),
    pytest.param({"classify": "Team?", "options": {"sales": "", "other": "Other requests"}}, id="empty-description"),
    pytest.param({"questions": {"risk": {"check": "Risk?"}}, "min_confidence": {"typo": 0.5}}, id="threshold-typo"),
    pytest.param({"questions": {"risk": {"check": "Risk?"}}, "min_confidence": {"risk": 1.1}}, id="invalid-threshold"),
])
def test_invalid_decisions_cannot_silently_change_the_answer_type_or_threshold(spec):
    with pytest.raises(ValueError):
        resolve_decision(spec, {})
