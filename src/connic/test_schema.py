"""Pydantic models for the test framework.

Test suites are ``.yaml`` files discovered recursively under ``tests/``. A
suite declares one or more test cases that run the named agent N times with a
payload, then assert on output and tool-call traces. When ``agent`` is omitted,
the filename stem is used, including for nested suites.

Example::

    version: "1.0"
    agent: stress-tester               # optional, defaults to filename stem
    defaults:
      runs: 1
      success_threshold: 100
      timeout_s: 60

    tests:
      - name: returns_id_10
        payload: '{"a": 4, "b": 6}'
        runs: 10
        success_threshold: 90
        expected_result: output.id == 10
        expected_tool_calls:
          - math.calculator.add                      # bare → called >= 1
          - math.calculator.add: invocations >= 5    # mapping → expression
        expected_tool_call_order:
          - math.calculator.add
          - email.send
        expected_no_tool_calls:
          - email.send

      # Attach files (located under tests/files/). The runner base64-encodes
      # them and delivers a multimodal payload to the agent.
      - name: extract_invoice_total
        payload: "extract the total amount"
        files:
          - invoice_a.pdf
          - invoice_b.pdf
        expected_result: output.total > 0

      # Build a dynamic payload at run time. tests/builders/<name>.py
      # exposes:
      #   build(context, builder_args, test_name, payload, files)
      #     -> str | dict                                     (required)
      #   cleanup(run, context, builder_args) -> bool | None  (optional)
      # build() produces the agent input and may stash state in
      # ``context`` for cleanup() to read back. The same ``context``
      # dict is also bound as ``context`` in ``expected_result`` and
      # ``expected_tool_calls`` expressions, so a builder can stash a
      # freshly minted uuid (or any other fixture id) and the
      # assertions can compare agent output / tool params against it.
      # cleanup() additionally receives ``run`` -- a dict with
      # ``input``, ``output``, and ``context`` (the real run_context
      # the runner produced, the same dict middleware/hooks see) --
      # and runs after the agent finishes (pass or fail) so fixtures
      # get torn down. May return False to mark the case as failed in
      # addition to the yaml-defined checks.
      - name: refunds_a_real_charge
        builder: create_charge_then_refund
        builder_args:
          amount_cents: 4200
        expected_result: output.status == "refunded"
        expected_tool_calls:
          - billing.refund: params.charge_id == context.charge_id

      # Match pending approvals by canonical tool ref and, optionally, their
      # parameters using the builder ``context`` binding available to assertions.
      - name: approves_refund_then_rejects_notification
        builder: create_charge_then_refund
        approval_decisions:
          - tool: billing.refund
            params: params.charge_id == context.charge_id
            decision: approve
          - tool: notifications.send
            decision: reject
            reason: Do not send notifications in this scenario

      # Mock custom code instead of letting it really run.
      # tests/mocks/<name>.py exposes hierarchical mock_* functions for tools.
      # For the ref data.customer.add_customer the runner tries, in order:
      #   mock_data_customer_add_customer  (exact function)
      #   mock_data_customer              (everything in data/customer.py)
      #   mock_data                       (everything under data/)
      #   mock                            (every custom file tool)
      # Each is called as mock(tool_name, params, context) and its return
      # value replaces the real tool result. Calls are recorded for
      # expected_tool_calls assertions.
      # The same module can replace middleware_before/middleware_after/
      # middleware_cleanup; tool hooks such as
      # mock_data_customer_add_customer_hook_before (falling
      # back by tool prefix to mock_hook_before, with an equivalent after
      # ladder); and custom guardrails such as guardrail_input_domain_check
      # (then guardrail_input, then guardrail). A matching function replaces
      # that phase. Without one, the real lifecycle function runs unless its
      # independent strict lifecycle flag is enabled.
      # Predefined tools (db_find, web_search, trigger_agent, ...) and api:
      # tool implementations always run for real, and built-in guardrails are
      # never mocked.
      # strict_mocks remains tool-only. The three lifecycle strictness flags
      # independently fail before a configured eligible real phase executes
      # without a matching replacement. Missing phases and built-in
      # guardrails are exempt.
      - name: handles_add_without_touching_the_db
        payload: '{"name": "Ada"}'
        mocks: customer_mocks
        strict_mocks: true
        strict_hook_mocks: true
        strict_middleware_mocks: true
        strict_guardrail_mocks: true
        expected_tool_calls:
          - data.customer.add_customer

      # Assert on agents triggered via the ``trigger_agent`` tool. In the
      # deploy-gate test container, ``trigger_agent`` runs the child agent
      # in-process, so its output and tool calls are captured for assertions.
      # The map is keyed by triggered agent name and stacks recursively for
      # deeper trigger chains (parent → child → grandchild → …).
      - name: dispatches_summarizer_then_publisher
        payload: '{"text": "..."}'
        expected_child_agents:
          summarizer:
            expected_result: output.summary != ""
            expected_tool_calls:
              - llm.complete
            expected_child_agents:
              publisher:
                expected_tool_calls:
                  - kafka.publish: params.topic == "summaries"
          # Fire-and-forget trigger (wait_for_response=False): assert only
          # that the call happened, optionally with a minimum count.
          telemetry:
            expected_triggered: 1

      # Run as a visitor of one of the project's apps (apps/portal.yaml), like
      # a request the app sent: ``context["app"]`` and ``context["end_user"]``
      # are set, and access rules see the visitor as ``user``.
      - name: answers_a_signed_in_customer
        payload: "Where is my order?"
        app: portal
        end_user:
          id: customer-42
          email: ada@example.com
          groups: [customers]

The ``expected_result`` and ``expected_tool_calls`` mapping expressions are
evaluated server-side with bindings ``output``, ``error``, ``status``,
``context`` (in ``expected_result``) and ``params``, ``result``, ``invocations``,
``context`` (in ``expected_tool_calls``). An ``approval_decisions.params``
expression receives ``params`` and ``context``. ``context`` is the builder's
mutable dict; for tests with no builder it is empty. ``result`` is the tool's
returned value after its after hook; calls without a recorded return do not
match result predicates. MCP results expose ``is_error`` and ``parts``.
Discoverable calls use the actual tool name or canonical ref in every tool
assertion, with that tool's parameters and result.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional, Union

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, field_validator, model_validator

from .app_schema import APP_KEY_PATTERN
from .decisions import Key

# Tool-call expectation: either a bare tool name (= called at least once) or
# a one-key mapping ``{tool_name: <expression>}`` (mirrors the YAML pattern
# used by ``approval.tools``). YAML parses the mapping form into a dict.
ToolCallExpectation = Union[str, Dict[str, str]]


class SuiteLoader(yaml.SafeLoader):
    """Bound the work of expanding aliases before PyYAML flattens merge keys."""

    def __init__(self, stream):
        super().__init__(stream)
        self._anchor_sizes = {}
        self._nodes = 0
        self._alias_nodes = 0

    def compose_node(self, parent, index):
        event = self.peek_event()
        start = self._nodes
        node = super().compose_node(parent, index)
        if isinstance(event, yaml.AliasEvent):
            if event.anchor not in self._anchor_sizes:
                raise yaml.YAMLError("Recursive YAML aliases are not allowed in test suites")
            size = self._anchor_sizes[event.anchor]
            self._alias_nodes += size
            if self._alias_nodes > 100_000:
                raise yaml.YAMLError("YAML aliases expand to more than 100,000 nodes in the test suite")
            self._nodes += size
        else:
            self._nodes += 1
            if event.anchor is not None:
                self._anchor_sizes[event.anchor] = self._nodes - start
        return node


class TestApprovalDecision(BaseModel):
    """A scripted response to one approval request during a test invocation."""

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(description="Canonical tool ref of the approval to match.")
    params: Optional[str] = Field(
        default=None,
        description=(
            "Optional expression matched against the approval's tool parameters. "
            "Bindings: params and the builder context."
        ),
    )
    decision: Literal["approve", "reject", "timeout"]
    reason: Optional[str] = None
    response: Optional[str] = Field(default=None, max_length=16384)
    answers: dict[Key, StrictBool | StrictInt | str] | None = Field(default=None, min_length=1, max_length=1000)

    @field_validator("tool")
    @classmethod
    def _validate_tool(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("approval decision tool must be a non-empty string")
        return v

    @field_validator("params")
    @classmethod
    def _validate_params(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not v.strip():
            raise ValueError("approval decision params must be a non-empty expression")
        return v

    @model_validator(mode="after")
    def _validate_response(self) -> "TestApprovalDecision":
        if self.answers is not None:
            if self.decision != "approve" or self.response is not None:
                raise ValueError("answers require an approve decision without a text response")
            for value in self.answers.values():
                if type(value) is int and not 1 <= value <= 255:
                    raise ValueError("Score answers use level numbers starting at one")
                if isinstance(value, str) and not value.strip():
                    raise ValueError("Classification answers require a nonblank option")
        if self.response is not None:
            if self.decision != "approve":
                raise ValueError("approval response is only allowed for approve decisions")
            if not self.response.strip():
                raise ValueError("approval response must be a non-empty string")
        return self


# Filenames referenced by ``files:`` and ``builder:`` are resolved relative
# to ``tests/files/`` and ``tests/builders/`` respectively. Reject anything
# that looks like a path so a malicious yaml can't escape those directories.
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9._-]+(?:\.[A-Za-z0-9]+)?$")


def _validate_safe_ref(value: str, field_label: str) -> str:
    if "/" in value or "\\" in value or ".." in value:
        raise ValueError(
            f"{field_label} '{value}' must be a bare filename (no path separators)"
        )
    if not _SAFE_REF_RE.fullmatch(value):
        raise ValueError(
            f"{field_label} '{value}' contains disallowed characters; "
            "only letters, digits, dot, dash, underscore are allowed"
        )
    return value


class TestDefaults(BaseModel):
    """Defaults applied to every test case in the file."""

    runs: int = Field(default=1, ge=1, le=100, description="Number of agent runs per test case.")
    success_threshold: int = Field(
        default=100,
        ge=1,
        le=100,
        description="Percent of runs that must pass for the test to pass.",
    )
    timeout_s: int = Field(
        default=120,
        ge=1,
        le=3600,
        description="Per-run wall-clock timeout in seconds.",
    )
    mocks: Optional[str] = Field(
        default=None,
        description=(
            "Default custom-code mocks module for every case in the file "
            "(same meaning as the case-level ``mocks`` field). Per-case "
            "``mocks`` overrides it."
        ),
    )
    strict_mocks: bool = Field(
        default=False,
        description=(
            "When true, a case fails before an unmocked custom file tool's real "
            "implementation executes (see the case-level ``mocks`` field). "
            "Predefined and ``api:`` tools are exempt because they are not "
            "mockable. This check is tool-only and does not govern lifecycle "
            "phases; use the independent lifecycle strictness flags for those. "
            "Per-case ``strict_mocks`` overrides this default."
        ),
    )
    strict_hook_mocks: bool = Field(
        default=False,
        description=(
            "When true, a case fails before a configured tool-hook phase "
            "eligible for replacement executes without a matching hook mock. "
            "Hook phases that are not configured are exempt. This flag is "
            "independent of the other strict mock flags. Per-case "
            "``strict_hook_mocks`` overrides this default."
        ),
    )
    strict_middleware_mocks: bool = Field(
        default=False,
        description=(
            "When true, a case fails before a configured middleware phase "
            "executes without a matching middleware mock. Middleware phases "
            "that are not configured are exempt. This flag is independent of "
            "the other strict mock flags. Per-case "
            "``strict_middleware_mocks`` overrides this default."
        ),
    )
    strict_guardrail_mocks: bool = Field(
        default=False,
        description=(
            "When true, a case fails before a configured custom guardrail "
            "executes without a matching guardrail mock. Built-in guardrails "
            "and guardrail phases that are not configured are exempt. This "
            "flag is independent of the other strict mock flags. Per-case "
            "``strict_guardrail_mocks`` overrides this default."
        ),
    )
    strict_approval_decisions: bool = Field(
        default=False,
        description=(
            "When true, a case fails if a pending approval has no matching "
            "scripted decision or execution finishes with unused decisions. "
            "Per-case ``strict_approval_decisions`` overrides this default."
        ),
    )

    @field_validator("mocks")
    @classmethod
    def _validate_mocks(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        _validate_safe_ref(v, "mocks")
        return v[:-3] if v.endswith(".py") else v


class ChildAgentExpectation(BaseModel):
    """Assertions for an agent triggered via the ``trigger_agent`` tool.

    Use under ``expected_child_agents`` (a map keyed by triggered agent name)
    on either a top-level test case or another ``ChildAgentExpectation``
    (assertions stack to whatever depth ``trigger_agent`` chains build).

    Two evaluation paths, matching ``trigger_agent``'s call modes:

    * ``wait_for_response=True``: the test container runs the child agent
      in-process, so ``expected_result``, ``expected_tool_calls``,
      ``expected_no_tool_calls`` and nested ``expected_child_agents`` apply
      to the child's captured output and tool calls.
    * ``wait_for_response=False`` (fire-and-forget): the framework can only
      assert that the trigger happened. Use ``expected_triggered`` to assert
      the count. If you set any deeper assertion the test fails with a clear
      reason -- you have to ``wait_for_response=True`` for them.
    """

    expected_triggered: int = Field(
        default=1,
        ge=1,
        description=(
            "Minimum number of times the named agent must be triggered "
            "(across both wait_for_response modes)."
        ),
    )
    expected_payload: Optional[str] = Field(
        default=None,
        description=(
            "Expression evaluated against the payload the parent passed to "
            "``trigger_agent``. Bindings: ``payload`` (JSON-parsed when the "
            "parent supplied a JSON string, else the raw value -- so both "
            "``payload.charge_id == context.charge_id`` and "
            "``\"refund\" in payload_raw`` work depending on shape), "
            "``payload_raw`` (the string form when applicable, else \"\"), "
            "and ``context`` (same builder dict as other assertions). Unlike "
            "``expected_result``, this works for fire-and-forget triggers "
            "too, since the payload is captured at call time."
        ),
    )
    expected_result: Optional[str] = Field(
        default=None,
        description=(
            "Expression evaluated against the child run's output/error/status/"
            "context bindings. Requires at least one wait_for_response=True "
            "trigger; same expression grammar as TestCase.expected_result."
        ),
    )
    expected_tool_calls: List[ToolCallExpectation] = Field(default_factory=list)
    expected_tool_call_order: List[str] = Field(
        default_factory=list,
        description=(
            "Tool names that must appear in this relative order in the "
            "child agent's tool-call trace."
        ),
    )
    expected_no_tool_calls: List[str] = Field(
        default_factory=list,
        description="Tools the child agent must NOT call.",
    )
    expected_child_agents: Optional[Dict[str, "ChildAgentExpectation"]] = Field(
        default=None,
        description=(
            "Recursive: assertions for agents that this child triggers in "
            "turn. Same shape as the parent ``expected_child_agents`` field."
        ),
    )

    @field_validator("expected_tool_calls")
    @classmethod
    def _validate_tool_call_mappings(
        cls, v: List[ToolCallExpectation]
    ) -> List[ToolCallExpectation]:
        for entry in v:
            if isinstance(entry, dict):
                if len(entry) != 1:
                    raise ValueError(
                        "expected_tool_calls mapping entries must have exactly "
                        f"one key, got {len(entry)}: {list(entry.keys())}"
                    )
                ((tool_name, expr),) = entry.items()
                if not isinstance(tool_name, str) or not tool_name:
                    raise ValueError("Tool name must be a non-empty string.")
                if not isinstance(expr, str) or not expr.strip():
                    raise ValueError(
                        f"Expression for '{tool_name}' must be a non-empty string."
                    )
            elif not isinstance(entry, str) or not entry:
                raise ValueError(
                    "expected_tool_calls entries must be a string or a single-key mapping."
                )
        return v

    @field_validator("expected_tool_call_order")
    @classmethod
    def _validate_tool_call_order(cls, v: List[str]) -> List[str]:
        for entry in v:
            if not isinstance(entry, str) or not entry:
                raise ValueError("expected_tool_call_order entries must be non-empty strings.")
        return v


ChildAgentExpectation.model_rebuild()


def _dump_child_agents(
    spec: Optional[Dict[str, "ChildAgentExpectation"]],
) -> Optional[Dict[str, Any]]:
    """Convert a ``Dict[str, ChildAgentExpectation]`` into the plain-dict wire
    form the in-container runner consumes via the deploy-gate plan."""
    if not spec:
        return None
    return {name: child.model_dump(exclude_none=False) for name, child in spec.items()}


class TestEndUser(BaseModel):
    """The app visitor a test case runs as: ``context["end_user"]`` and ``user`` in access rules."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, max_length=255)
    email: Optional[str] = Field(default=None, max_length=320)
    name: Optional[str] = Field(default=None, max_length=200)
    groups: List[str] = Field(default_factory=list, max_length=100)
    signed_in: bool = Field(default=True, description="False for visitors of public apps.")


class TestCase(BaseModel):
    """A single test case."""

    name: str = Field(..., min_length=1, max_length=120, description="Stable identifier within the file.")
    payload: Optional[str] = Field(
        default=None,
        description=(
            "Static agent input. If parseable as JSON, the runner converts it "
            "before binding `output`/`input`. May be omitted when `builder` is "
            "set; may be combined with `files` to attach binary content."
        ),
    )
    files: List[str] = Field(
        default_factory=list,
        description=(
            "Filenames (no path separators) located in ``tests/files/``. "
            "The runner reads each file, base64-encodes it, and attaches it "
            "under ``files``. If ``payload`` is a JSON object (or comes from "
            "a ``builder`` returning a dict), its keys sit at the top level "
            "of ``context['payload']`` next to ``files``; otherwise the "
            "string is delivered as ``{message: <payload>}``."
        ),
    )
    builder: Optional[str] = Field(
        default=None,
        description=(
            "Name of a Python module under ``tests/builders/`` (with or "
            "without the ``.py`` suffix). Must expose "
            "``build(context, builder_args, test_name, payload, files)``; "
            "may expose ``cleanup(run, context, builder_args)``. "
            "build()'s return value replaces any static `payload`."
        ),
    )
    builder_args: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Arbitrary kwargs forwarded to the builder via ``test_details['builder_args']``.",
    )
    app: Optional[str] = Field(
        default=None,
        description=(
            "Key of an ``apps/<key>.yaml``. The case runs like a request from "
            "that app, as the visitor in ``end_user``: ``context['app']`` and "
            "``context['end_user']`` are set. Requires ``end_user``."
        ),
    )
    end_user: Optional[TestEndUser] = Field(
        default=None,
        description="The app visitor the case runs as. Requires ``app``.",
    )
    mocks: Optional[str] = Field(
        default=None,
        description=(
            "Name of a Python module under ``tests/mocks/`` (with or without "
            "the ``.py`` suffix) holding replacement functions for custom file "
            "tools and lifecycle phases. For a tool ref like "
            "``data.customer.add_customer`` the runner picks the most specific "
            "function defined, trying ``mock_data_customer_add_customer``, then "
            "``mock_data_customer``, ``mock_data``, and finally ``mock``. Each is "
            "called as ``mock(tool_name, params, context)`` and its return value "
            "is substituted for the real tool result. Mocked calls are "
            "validated against the real tool's signature (required args, types, "
            "unknown args), so a malformed call fails the case. Middleware uses "
            "``middleware_before(content, context)``, "
            "``middleware_after(response, context)`` and "
            "``middleware_cleanup(run, context)``. Tool hooks append "
            "``_hook_before`` or ``_hook_after`` to the tool hierarchy and fall "
            "back to ``mock_hook_before`` or ``mock_hook_after``; non-alphanumeric "
            "runs in each tool-ref segment normalize to ``_``. Hooks use the real "
            "signatures. Custom guardrails resolve the specific "
            "``guardrail_<direction>_<name>`` function, then "
            "``guardrail_<direction>``, then ``guardrail``, each with the real "
            "``(content, context)`` contract. A match replaces that phase. With "
            "no match, the real lifecycle function runs unless the corresponding "
            "strict lifecycle flag is enabled. Predefined and ``api:`` tool "
            "implementations and all built-in guardrails run for real."
        ),
    )
    strict_mocks: Optional[bool] = Field(
        default=None,
        description=(
            "Per-case override for ``defaults.strict_mocks``. When true, the "
            "case fails before an unmocked custom file tool executes. This is "
            "tool-only and does not govern lifecycle replacements."
        ),
    )
    strict_hook_mocks: Optional[bool] = Field(
        default=None,
        description=(
            "Per-case override for ``defaults.strict_hook_mocks``. When true, "
            "the case fails before a configured eligible real hook phase "
            "executes without a matching replacement. Missing hook phases are "
            "exempt."
        ),
    )
    strict_middleware_mocks: Optional[bool] = Field(
        default=None,
        description=(
            "Per-case override for ``defaults.strict_middleware_mocks``. When "
            "true, the case fails before a configured real middleware phase "
            "executes without a matching replacement. Missing middleware "
            "phases are exempt."
        ),
    )
    strict_guardrail_mocks: Optional[bool] = Field(
        default=None,
        description=(
            "Per-case override for ``defaults.strict_guardrail_mocks``. When "
            "true, the case fails before a configured real custom guardrail "
            "executes without a matching replacement. Missing phases and "
            "built-in guardrails are exempt."
        ),
    )
    approval_decisions: List[TestApprovalDecision] = Field(
        default_factory=list,
        description=(
            "Scripted approve, reject, or timeout responses for HITL approval "
            "requests raised during each invocation of this case."
        ),
    )
    strict_approval_decisions: Optional[bool] = Field(
        default=None,
        description=(
            "Per-case override for ``defaults.strict_approval_decisions``. "
            "When true, unmatched pending approvals and unused scripted "
            "decisions fail the case."
        ),
    )
    runs: Optional[int] = Field(default=None, ge=1, le=100)
    success_threshold: Optional[int] = Field(default=None, ge=1, le=100)
    timeout_s: Optional[int] = Field(default=None, ge=1, le=3600)

    expected_result: Optional[str] = Field(
        default=None,
        description=(
            "Expression evaluated against bindings: output, error, status, "
            "context. ``context`` is the builder's mutable dict (empty when "
            "no builder is set), so assertions can reference fixture state "
            "stashed by ``build()`` (e.g. ``output.id == context.row_uuid``). "
            "If omitted, only the run's terminal status (`completed`) is "
            "checked."
        ),
    )
    expected_tool_calls: List[ToolCallExpectation] = Field(default_factory=list)
    expected_tool_call_order: List[str] = Field(
        default_factory=list,
        description=(
            "Tool names that must appear in this relative order in the "
            "run's tool-call trace."
        ),
    )
    expected_no_tool_calls: List[str] = Field(
        default_factory=list,
        description="Tools that must NOT be called during the run.",
    )
    expected_child_agents: Optional[Dict[str, ChildAgentExpectation]] = Field(
        default=None,
        description=(
            "Map of triggered agent name → assertions for that child run. "
            "Each entry is a ``ChildAgentExpectation`` and nests its own "
            "``expected_child_agents`` for deeper trigger chains. See the "
            "``ChildAgentExpectation`` docstring for the two evaluation paths."
        ),
    )

    @field_validator("expected_tool_calls")
    @classmethod
    def _validate_tool_call_mappings(cls, v: List[ToolCallExpectation]) -> List[ToolCallExpectation]:
        for entry in v:
            if isinstance(entry, dict):
                if len(entry) != 1:
                    raise ValueError(
                        "expected_tool_calls mapping entries must have exactly one key, "
                        f"got {len(entry)}: {list(entry.keys())}"
                    )
                ((tool_name, expr),) = entry.items()
                if not isinstance(tool_name, str) or not tool_name:
                    raise ValueError("Tool name must be a non-empty string.")
                if not isinstance(expr, str) or not expr.strip():
                    raise ValueError(f"Expression for '{tool_name}' must be a non-empty string.")
            elif not isinstance(entry, str) or not entry:
                raise ValueError("expected_tool_calls entries must be a string or a single-key mapping.")
        return v

    @field_validator("expected_tool_call_order")
    @classmethod
    def _validate_tool_call_order(cls, v: List[str]) -> List[str]:
        for entry in v:
            if not isinstance(entry, str) or not entry:
                raise ValueError("expected_tool_call_order entries must be non-empty strings.")
        return v

    @field_validator("app")
    @classmethod
    def _validate_app(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not APP_KEY_PATTERN.fullmatch(v):
            raise ValueError("app must be an app key")
        return v

    @field_validator("files")
    @classmethod
    def _validate_files(cls, v: List[str]) -> List[str]:
        seen: set[str] = set()
        for entry in v:
            _validate_safe_ref(entry, "files entry")
            if entry in seen:
                raise ValueError(f"duplicate file '{entry}' in files list")
            seen.add(entry)
        return v

    @field_validator("builder")
    @classmethod
    def _validate_builder(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        _validate_safe_ref(v, "builder")
        # Strip a trailing .py so the runner can look up the module name.
        return v[:-3] if v.endswith(".py") else v

    @field_validator("mocks")
    @classmethod
    def _validate_mocks(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        _validate_safe_ref(v, "mocks")
        return v[:-3] if v.endswith(".py") else v

    @model_validator(mode="after")
    def _payload_or_builder(self) -> "TestCase":
        if self.payload is None and self.builder is None:
            raise ValueError(
                f"test '{self.name}': must specify either `payload` or `builder`."
            )
        if (self.app is None) != (self.end_user is None):
            raise ValueError(f"test '{self.name}': `app` and `end_user` must be set together.")
        return self


class TestFile(BaseModel):
    """Parsed contents of one ``tests/*.yaml`` file."""

    version: str = Field(default="1.0")
    agent: Optional[str] = Field(
        default=None,
        pattern=r"\S",
        description="Agent name. Defaults to the filename stem (e.g. tests/foo.yaml → foo).",
    )
    defaults: TestDefaults = Field(default_factory=TestDefaults)
    tests: List[TestCase] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _names_are_unique(self) -> "TestFile":
        seen: set[str] = set()
        for case in self.tests:
            if case.name in seen:
                raise ValueError(f"Duplicate test name '{case.name}' in file.")
            seen.add(case.name)
        return self

    def resolved(self, case: TestCase) -> Dict[str, Any]:
        """Merge defaults into a single test case for execution."""
        return {
            "name": case.name,
            "payload": case.payload,
            "files": list(case.files),
            "builder": case.builder,
            "builder_args": dict(case.builder_args) if case.builder_args else None,
            # Only when set, so cases without a visitor keep their fingerprints.
            **({"app": case.app, "end_user": case.end_user.model_dump()} if case.app else {}),
            "mocks": case.mocks if case.mocks is not None else self.defaults.mocks,
            "strict_mocks": (
                case.strict_mocks if case.strict_mocks is not None else self.defaults.strict_mocks
            ),
            "strict_hook_mocks": (
                case.strict_hook_mocks
                if case.strict_hook_mocks is not None
                else self.defaults.strict_hook_mocks
            ),
            "strict_middleware_mocks": (
                case.strict_middleware_mocks
                if case.strict_middleware_mocks is not None
                else self.defaults.strict_middleware_mocks
            ),
            "strict_guardrail_mocks": (
                case.strict_guardrail_mocks
                if case.strict_guardrail_mocks is not None
                else self.defaults.strict_guardrail_mocks
            ),
            "approval_decisions": [
                decision.model_dump(exclude={"answers"} if decision.answers is None else set())
                for decision in case.approval_decisions
            ],
            "strict_approval_decisions": (
                case.strict_approval_decisions
                if case.strict_approval_decisions is not None
                else self.defaults.strict_approval_decisions
            ),
            "runs": case.runs if case.runs is not None else self.defaults.runs,
            "success_threshold": (
                case.success_threshold if case.success_threshold is not None else self.defaults.success_threshold
            ),
            "timeout_s": case.timeout_s if case.timeout_s is not None else self.defaults.timeout_s,
            "expected_result": case.expected_result,
            "expected_tool_calls": case.expected_tool_calls,
            "expected_tool_call_order": case.expected_tool_call_order,
            "expected_no_tool_calls": case.expected_no_tool_calls,
            "expected_child_agents": _dump_child_agents(case.expected_child_agents),
        }
