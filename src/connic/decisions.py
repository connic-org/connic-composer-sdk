"""Reusable decisions, workflow questions and the typed SDK entry point."""

import json
from collections.abc import Awaitable, Callable
from typing import Annotated, Generic, Literal, TypedDict, TypeVar

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator

Key = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")]
DECISION_MODEL = "connic/decision-1"
Text = Annotated[str, Field(pattern=r"\S")]
Confidence = Annotated[float, Field(strict=True, ge=0, le=1)]
Options = list[str] | dict[str, str]
Thresholds = dict[Key, Confidence]
UncertainActions = dict[Key, Literal["review"]]


class Check(TypedDict):
    check: str


class Classification(TypedDict):
    classify: str
    options: Options


class Score(TypedDict):
    score: str
    levels: list[str]


Question = Check | Classification | Score


class DecisionQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    check: Text | None = None
    classify: Text | None = None
    options: Options | None = Field(default=None, min_length=2, max_length=255)
    score: Text | None = None
    levels: list[Text] | None = Field(default=None, min_length=2, max_length=255)

    @model_validator(mode="after")
    def _question_kind(self):
        if sum(x is not None for x in (self.check, self.classify, self.score)) != 1:
            raise ValueError("A question requires exactly one of check, classify or score")
        if (self.classify is None) != (self.options is None):
            raise ValueError("classify requires options and only classify accepts options")
        if (self.score is None) != (self.levels is None):
            raise ValueError("score requires levels and only score accepts levels")
        if self.options is not None:
            if len(set(self.options)) != len(self.options) or any(not x.strip() or len(x) > 128 for x in self.options):
                raise ValueError("options must have unique nonblank names of at most 128 characters")
            if isinstance(self.options, dict) and any(not x.strip() for x in self.options.values()):
                raise ValueError("option descriptions must not be blank")
        return self


def _longest_review_value(question: DecisionQuestion) -> bool | str | int:
    if question.options:
        return max(question.options, key=lambda value: len(json.dumps(value, ensure_ascii=False)))
    if question.levels:
        return len(question.levels)
    return False


class DecisionDefinition(BaseModel):
    """The contents of a decisions/<name>.yaml file, or a set of inline questions."""

    model_config = ConfigDict(extra="forbid", strict=True)

    questions: dict[Key, DecisionQuestion] = Field(min_length=1, max_length=1000)
    model: Text | None = None
    by: Literal["human"] | None = None
    min_confidence: Thresholds | None = None
    on_uncertain: UncertainActions | None = None

    @model_validator(mode="after")
    def _settings(self):
        thresholds = self.min_confidence or {}
        actions = self.on_uncertain or {}
        if self.by == "human" and (self.model or thresholds or actions):
            raise ValueError("Human questions do not take a model or confidence settings")
        for key in thresholds.keys() | actions.keys():
            if key not in self.questions:
                raise ValueError(f"Unknown decision question '{key}'")
            if key in actions and key not in thresholds:
                raise ValueError(f"on_uncertain requires min_confidence for '{key}'")
        # A reviewer submits all unresolved answers in one approval response.
        if self.by == "human" or actions:
            largest = {
                key: _longest_review_value(question) for key, question in self.questions.items()
                if self.by == "human" or (key in actions and thresholds[key] > 0)
            }
            if len(json.dumps(largest, ensure_ascii=False, separators=(",", ":"))) > 16384:
                raise ValueError("Human answers can exceed 16,384 JSON characters. Split the decision into smaller steps.")
        return self


def resolve_decision(spec: str | dict, definitions: dict[str, dict]) -> dict:
    """Resolve a file name, one referenced question or an inline decision without mutating the project."""
    if isinstance(spec, str):
        if spec not in definitions:
            raise ValueError(f"Unknown decision '{spec}' in decisions/")
        data = definitions[spec]
    elif not isinstance(spec, dict):
        raise ValueError("decide requires a name or question mapping")
    elif "use" in spec:
        if not isinstance(spec["use"], str) or spec.keys() - {"use", "model"}:
            raise ValueError("use requires a decision-name.question reference")
        name, _, key = spec["use"].partition(".")
        source = resolve_decision(name, definitions)
        if key not in source["questions"]:
            raise ValueError(f"Unknown decision question '{spec['use']}'")
        data = {**source, "questions": {"answer": source["questions"][key]}}
        for field in ("min_confidence", "on_uncertain"):
            settings = data.pop(field, {})
            if key in settings:
                data[field] = {"answer": settings[key]}
        if "model" in spec:
            data["model"] = spec["model"]
    elif "questions" in spec:
        data = spec
    else:
        question = {field: value for field, value in spec.items() if field != "model"}
        data = {"questions": {"answer": question}, "model": spec.get("model")}
    return DecisionDefinition.model_validate(data).model_dump(exclude_none=True)


T = TypeVar("T")


class DecisionAnswer(BaseModel, Generic[T]):
    """Use .value explicitly. A negative answer is still a successfully evaluated question."""

    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    value: T
    confidence: Confidence
    uncertain: bool = False
    probability: Confidence | None = None
    probabilities: dict[str, Confidence] | None = None

    def __bool__(self):
        raise TypeError("Use answer.value or answer.uncertain explicitly")


class DecisionAnswers(dict[str, DecisionAnswer]):
    """Answers keyed by question name. Use brackets for names containing hyphens."""

    def __getattr__(self, key: str) -> DecisionAnswer:
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key) from None

    def __bool__(self):
        raise TypeError("Use the value of an individual decision answer explicitly")


_answers = TypeAdapter(dict[Key, DecisionAnswer[bool | str | float]])
_thresholds = TypeAdapter(Thresholds)


def parse_answers(answers: dict, min_confidence: Thresholds | None = None) -> DecisionAnswers:
    """Apply per-question confidence thresholds to gateway answers."""
    result = DecisionAnswers(_answers.validate_python(answers))
    for key, threshold in _thresholds.validate_python(min_confidence or {}).items():
        if key not in result:
            raise ValueError(f"Missing decision answer for '{key}'")
        result[key].uncertain = result[key].confidence < threshold
    return result


_runner: Callable[..., Awaitable[dict]] | None = None


def bind_decision_runner(runner: Callable[..., Awaitable[dict]] | None) -> None:
    """Bind the host's run-aware implementation, including for previously imported helpers."""
    global _runner
    _runner = runner


class _Decide:
    async def _run(
        self, *, name: str | None, questions: dict[str, Question] | None, input: JsonValue,
        model: str | None, min_confidence: Thresholds | None,
    ) -> DecisionAnswers:
        if _runner is None:
            raise RuntimeError("Run decisions with connic test, connic dev or a deployed agent")
        if questions is not None:
            DecisionDefinition.model_validate({"questions": questions, "model": model, "min_confidence": min_confidence})
        elif min_confidence is not None:
            _thresholds.validate_python(min_confidence)
        response = await _runner(name=name, questions=questions, input=input, model=model, min_confidence=min_confidence)
        answers = response
        if isinstance(response.get("answers"), dict) and all(isinstance(item, dict) for item in response["answers"].values()):
            answers = response["answers"]
            min_confidence = {**(response.get("min_confidence") or {}), **(min_confidence or {})}
        if questions is not None and answers.keys() != questions.keys():
            raise ValueError("Decision answers do not match the requested questions")
        return parse_answers(answers, min_confidence)

    async def __call__(
        self, name: str, *, input: JsonValue, model: str | None = None, min_confidence: Thresholds | None = None,
    ) -> DecisionAnswers:
        """Evaluate the questions in decisions/<name>.yaml."""
        return await self._run(name=name, questions=None, input=input, model=model, min_confidence=min_confidence)

    async def batch(
        self, *, questions: dict[str, Question], input: JsonValue, model: str | None = None,
        min_confidence: Thresholds | None = None,
    ) -> DecisionAnswers:
        return await self._run(name=None, questions=questions, input=input, model=model, min_confidence=min_confidence)

    async def _single(
        self, question: Question, input: JsonValue, model: str | None, min_confidence: float | None,
    ) -> DecisionAnswer:
        thresholds = {"answer": min_confidence} if min_confidence is not None else None
        result = await self.batch(questions={"answer": question}, input=input, model=model, min_confidence=thresholds)
        return result["answer"]

    async def check(
        self, question: str, *, input: JsonValue, model: str | None = None, min_confidence: float | None = None,
    ) -> DecisionAnswer[bool]:
        return await self._single({"check": question}, input, model, min_confidence)

    async def classify(
        self, question: str, *, options: Options, input: JsonValue, model: str | None = None, min_confidence: float | None = None,
    ) -> DecisionAnswer[str]:
        return await self._single({"classify": question, "options": options}, input, model, min_confidence)

    async def score(
        self, question: str, *, levels: list[str], input: JsonValue, model: str | None = None, min_confidence: float | None = None,
    ) -> DecisionAnswer[float]:
        return await self._single({"score": question, "levels": levels}, input, model, min_confidence)


decide = _Decide()
