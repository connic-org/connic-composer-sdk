"""Tests for connic.core – models, validators, and tool execution."""
import asyncio
import warnings

import pytest

from connic._prompt_cache import MANAGED_PROMPT_CACHES
from connic.core import (
    Agent,
    AgentConfig,
    ApprovalConfig,
    ApprovalInput,
    ConcurrencyConfig,
    GuardrailRule,
    McpServerConfig,
    RetryOptions,
    SessionConfig,
    Tool,
    model_choices,
)

# ---------------------------------------------------------------------------
# SessionConfig validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [True, {}])
def test_agent_session_without_key_normalizes_to_shared_persistence(value):
    cfg = AgentConfig(**_llm_agent(session=value))

    assert isinstance(cfg.session, SessionConfig)
    assert cfg.model_dump()["session"] == {"key": None, "ttl": None, "history": True, "files": True, "browser": True}
    assert AgentConfig.model_validate_json(cfg.model_dump_json()).session == cfg.session


@pytest.mark.parametrize("value", [False])
def test_agent_session_can_be_disabled(value):
    cfg = AgentConfig(**_llm_agent(session=value))

    assert cfg.session is None
    assert cfg.model_dump()["session"] is None
    assert AgentConfig(**_llm_agent()).session is None


@pytest.mark.parametrize("key", ["context.chat_id", "input.user_id"])
def test_keyed_session_keeps_key_and_ttl_with_optional_persistence(key):
    cfg = AgentConfig(**_llm_agent(session={"key": key, "ttl": 86400, "history": False}))

    assert cfg.model_dump()["session"] == {"key": key, "ttl": 86400, "history": False, "files": True, "browser": True}


@pytest.mark.parametrize("value", ["false"])
def test_agent_session_rejects_non_boolean_shorthand(value):
    with pytest.raises(ValueError):
        AgentConfig(**_llm_agent(session=value))


def test_session_config_rejects_invalid_prefix():
    with pytest.raises(ValueError, match="Must start with 'context.' or 'input.'"):
        SessionConfig(key="payload.chat_id")


def test_session_config_rejects_empty_field_after_prefix():
    with pytest.raises(ValueError, match="Must specify a field after the prefix"):
        SessionConfig(key="context.")


# ---------------------------------------------------------------------------
# GuardrailRule / GuardrailsConfig validation
# ---------------------------------------------------------------------------


def test_guardrail_rule_rejects_invalid_mode():
    with pytest.raises(ValueError, match="Invalid guardrail mode"):
        GuardrailRule(type="pii", mode="ignore")


# ---------------------------------------------------------------------------
# AgentConfig validation
# ---------------------------------------------------------------------------


def _llm_agent(**overrides) -> dict:
    base = {
        "version": "1.0",
        "name": "test-agent",
        "description": "test",
        "type": "llm",
        "model": "openai/gpt-4o",
        "system_prompt": "You are helpful.",
    }
    base.update(overrides)
    return base


def test_agent_config_rejects_unsupported_version():
    with pytest.raises(ValueError, match="Unsupported version"):
        AgentConfig(**_llm_agent(version="2.0"))


def test_agent_config_rejects_invalid_name():
    with pytest.raises(ValueError, match="Invalid agent name"):
        AgentConfig(**_llm_agent(name="My Agent"))


def test_agent_config_rejects_name_starting_with_hyphen():
    with pytest.raises(ValueError, match="Invalid agent name"):
        AgentConfig(**_llm_agent(name="-invalid"))


def test_agent_config_allows_single_char_name():
    cfg = AgentConfig(**_llm_agent(name="a"))
    assert cfg.name == "a"


def test_agent_config_llm_requires_model():
    with pytest.raises(ValueError, match="LLM agents require 'model'"):
        AgentConfig(**_llm_agent(model=None))
    with pytest.raises(ValueError, match="require a generative model"):
        AgentConfig(**_llm_agent(
            type="workflow", model=None, steps=["billing"],
            guardrails={"output": [{"mode": "review", "on_rejection": "rewrite"}]},
        ))


def test_agent_config_model_list_keeps_order_and_default():
    cfg = AgentConfig(**_llm_agent(model=[
        {"connic/claude-opus-5.5": "context.is_premium"},
        {"connic/gemini-3.8-flash": "input.fast"},
        "connic/claude-sonnet-5.5",
    ]))
    assert model_choices(cfg.model) == [
        ("connic/claude-opus-5.5", "context.is_premium"),
        ("connic/gemini-3.8-flash", "input.fast"),
        ("connic/claude-sonnet-5.5", None),
    ]
    assert model_choices("connic/claude-sonnet-5.5") == [("connic/claude-sonnet-5.5", None)]


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ([], "ends with the default model"),
        ([{"connic/claude-opus-5.5": "context.is_premium"}], "ends with the default model"),
        (["connic/claude-opus-5.5", "connic/claude-sonnet-5.5"], "needs a condition"),
        ([{"connic/claude-opus-5.5": "context.is_premium ?"}, "connic/claude-sonnet-5.5"], "Invalid condition syntax"),
    ],
)
def test_agent_config_rejects_invalid_model_list(model, message):
    with pytest.raises(ValueError, match=message):
        AgentConfig(**_llm_agent(model=model))


@pytest.mark.parametrize(("overrides", "cache"), [
    pytest.param({"model": [{"connic/gemini-3.8-flash": "input.fast"}, "connic/claude-sonnet-5.5"]}, {"boundary": "none"}, id="conditional"),
    pytest.param({"fallback_model": "openai/gpt-5.6-sol"}, {"duration": "1h"}, id="fallback-duration"),
    pytest.param({"model": "bedrock/anthropic.claude-sonnet-4-20250514-v1:0"}, {"duration": "1h"}, id="bedrock-short-only"),
    pytest.param({"model": "connic/claude-not-in-catalog"}, {"boundary": "system"}, id="unknown-managed"),
    pytest.param({}, {"duration": "0m"}, id="zero-duration"),
    pytest.param({}, {"boundary": "none", "duration": "5m"}, id="disabled-duration"),
    pytest.param({}, {"ttl": "1h"}, id="unknown-setting"),
    pytest.param({"type": "tool", "tool_name": "lookup"}, {"boundary": "system"}, id="tool-agent"),
])
def test_agent_config_rejects_unavailable_prompt_cache_policies(overrides, cache):
    with pytest.raises(ValueError, match="prompt_cache"):
        AgentConfig(**_llm_agent(**{"model": "connic/claude-sonnet-5.5", **overrides}, prompt_cache=cache))


def test_agent_config_uses_advertised_cache_durations_and_boundaries(monkeypatch):
    model = "connic/claude-test"
    monkeypatch.setitem(MANAGED_PROMPT_CACHES, model, {
        "default_duration": "1h", "durations": ["5m", "1h", "73s"], "boundaries": ["auto", "system"],
    })
    config = AgentConfig(**_llm_agent(model=model, prompt_cache={"duration": "73s"}))
    assert config.prompt_cache.effective(model) == {"boundary": "auto", "duration": "73s"}
    default = AgentConfig(**_llm_agent(model=model, prompt_cache={"boundary": "system"}))
    assert default.prompt_cache.effective(model) == {"boundary": "system", "duration": "1h"}
    with pytest.raises(ValueError, match="prompt_cache.boundary"):
        AgentConfig(**_llm_agent(model=model, prompt_cache={"boundary": "conversation"}))


def test_agent_config_llm_requires_system_prompt():
    with pytest.raises(ValueError, match="LLM agents require 'system_prompt'"):
        AgentConfig(**_llm_agent(system_prompt=None))


def test_agent_config_sequential_requires_agents():
    with pytest.raises(ValueError, match="Sequential agents require 'agents'"):
        AgentConfig(
            version="1.0", name="seq", description="seq", type="sequential",
        )


def test_agent_config_workflow_keeps_definitions_and_child_dispatch_order():
    steps = [
        "lookup-customer",
        {"decide": "support-triage", "id": "triage", "input": "original_input", "min_confidence": {"spam": 0.9}},
        {"decide": {"check": "Is this urgent?"}, "id": "urgent", "condition": "not steps.triage.output.spam.value"},
        {"decide": {"by": "human", "questions": {"close": {"check": "Close now?"}}}, "id": "reviewer"},
        {"stop": {"condition": "steps.reviewer.output.close.value and not steps.urgent.output.value", "status": "skipped"}},
        {"stop": False},
        {"choose": [
            {"agent": "review", "id": "premium", "condition": "input.is_premium is true and context.blocked is not true"},
            {"agent": "review", "id": "standard"},
        ]},
        {"stop": {"condition": "context.dry_run", "output": "steps['lookup-customer'].output"}},
        {"enrich": "steps.standard.status == 'skipped'"},
        {"agent": "send", "input": {"data": ["steps.premium.output", "original_input.items[0]", None, False]}},
        {"audit": False},
        "audit",
    ]
    config = AgentConfig(version="1.0", name="support", description="Support", type="workflow", steps=steps)

    reloaded = Agent.model_validate_json(Agent(config=config).model_dump_json()).config
    assert reloaded.steps == steps
    assert reloaded.agents == ["lookup-customer", "review", "review", "enrich", "send", "audit", "audit"]


@pytest.mark.parametrize("steps", [
    pytest.param([], id="empty-workflow"),
    pytest.param([{"condition": "input.premium"}], id="missing-agent"),
    pytest.param([{"agent": "review", "conditon": "input.premium"}], id="misspelled-condition"),
    pytest.param([{"stop": {"output": "input"}}], id="stop-without-condition"),
    pytest.param([{"stop": {"condition": True, "status": "failed"}}], id="unsupported-stop-status"),
    pytest.param([{"decide": "triage"}], id="decision-without-id"),
    pytest.param([{"decide": {"score": "Risk?", "levels": ["low"]}, "id": "risk"}], id="one-level-score"),
    pytest.param([{"decide": {"check": "Skip?"}, "id": "skip", "on_uncertain": {"answer": "review"}}], id="no-threshold"),
    pytest.param([{"decide": {"by": "human", "questions": {"ok": {"check": "Valid?"}}}, "id": "ok",
                   "min_confidence": {"ok": 0.7}}], id="human-confidence"),
    pytest.param([{"choose": []}], id="empty-choice"),
    pytest.param([{"choose": [{"review": "context.premium"}]}], id="missing-fallback"),
    pytest.param([{"choose": ["review", "audit"]}], id="early-fallback"),
    pytest.param([{"review": "context.premium ?"}], id="invalid-syntax"),
    pytest.param([{"review": "input.get('premium')"}], id="unsupported-call"),
    pytest.param([{"review": "output.valid"}], id="unknown-root"),
    pytest.param(["review", {"choose": [{"agent": "audit", "id": "review"}]}], id="duplicate-id"),
    pytest.param(["review", "review", {"stop": "steps.review.output.valid"}], id="ambiguous-result"),
    pytest.param([{"stop": {"condition": "input.valid", "output": {"a": ["steps.missing.output"]}}}], id="unknown-result"),
    pytest.param([{"review": "steps.later.output.valid"}, "later"], id="forward-reference"),
    pytest.param([{"choose": [{"review": "input.valid"}, {"agent": "audit", "input": "steps.review.output"}]}], id="sibling-result"),
    pytest.param(["review", {"stop": "steps.review.score"}], id="unknown-result-field"),
    pytest.param([{"agent": "review", "input": "input.value > 1"}], id="input-expression"),
    pytest.param([{"agent": "review", "input": "input[context.key]"}], id="dynamic-input-path"),
])
def test_agent_config_rejects_invalid_workflow(steps):
    with pytest.raises(ValueError):
        AgentConfig(version="1.0", name="support", description="Support", type="workflow", steps=steps)


def test_agent_config_tool_requires_tool_name():
    with pytest.raises(ValueError, match="Tool agents require 'tool_name'"):
        AgentConfig(
            version="1.0", name="t", description="t", type="tool",
        )


def test_agent_config_mcp_servers_limit():
    with pytest.raises(ValueError, match="Too many MCP servers"):
        AgentConfig(**_llm_agent(
            mcp_servers=[
                {"name": f"srv-{i}", "url": f"http://localhost:{8000+i}"}
                for i in range(51)
            ],
        ))


@pytest.mark.parametrize(("reasoning", "expected_effort"), [(True, "auto"), (False, "off")])
def test_agent_config_migrates_legacy_reasoning_flag(reasoning, expected_effort):
    with pytest.warns(DeprecationWarning, match="AgentConfig.reasoning is deprecated"):
        cfg = AgentConfig(**_llm_agent(reasoning=reasoning))

    assert cfg.reasoning_effort == expected_effort
    assert cfg.reasoning is None


def test_agent_config_reasoning_effort_takes_precedence_over_legacy_reasoning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = AgentConfig(**_llm_agent(reasoning=False, reasoning_effort="high"))

    assert caught == []
    assert cfg.reasoning_effort == "high"
    assert cfg.reasoning is None


def test_mcp_server_config_condition_and_optional():
    default = McpServerConfig(name="srv", url="https://mcp.example.com/mcp")
    assert default.condition is None
    assert default.optional is False

    cfg = McpServerConfig(
        name="analytics",
        url="https://mcp.example.com/mcp",
        condition="context.analytics_token != null",
        optional=True,
    )
    assert cfg.condition == "context.analytics_token != null"
    assert cfg.optional is True

    with pytest.raises(ValueError, match="Invalid condition syntax"):
        McpServerConfig(name="bad", url="https://mcp.example.com/mcp", condition="context.token !=")


def test_mcp_server_config_credential():
    cfg = McpServerConfig(
        name="sisense",
        url="https://sisense.example.com/mcp",
        headers={"X-Tenant": "${TENANT}"},
        credential={"name": "sisense", "user": "context.user.id", "connect_tool": True},
    )
    assert (cfg.credential.name, cfg.credential.user, cfg.credential.connect_tool) == ("sisense", "context.user.id", True)
    assert McpServerConfig(name="srv", url="https://mcp.example.com/mcp").credential is None
    assert McpServerConfig(
        name="srv", url="https://mcp.example.com/mcp", credential={"name": "srv", "user": "context.user_id"},
    ).credential.connect_tool is False


def test_mcp_server_config_deprecated_oauth_becomes_credential():
    cfg = McpServerConfig(
        name="sisense", url="https://sisense.example.com/mcp",
        oauth={"app": "sisense", "user": "context.user.id", "connect_tool": True},
    )

    assert (cfg.credential.name, cfg.credential.user, cfg.credential.connect_tool) == ("sisense", "context.user.id", True)
    assert McpServerConfig.model_validate(cfg.model_dump()).credential == cfg.credential
    with pytest.raises(ValueError, match="sets both credential and the deprecated oauth"):
        McpServerConfig(
            name="srv", url="https://mcp.example.com/mcp",
            oauth={"app": "srv", "user": "context.user_id"}, credential={"name": "other", "user": "context.user_id"},
        )


@pytest.mark.parametrize(
    "apps, message",
    [
        ([{"app": "reports"}, {"app": "reports"}], "app 'reports' is listed twice"),
        ([{"app": "reports", "user": "user.id"}], "apps\\[\\].user must be a context"),
        ([{"app": "reports", "condition": "context.role =="}], "Invalid condition syntax"),
        ([{"app": "reports", "max_age_days": 0}], "max_age_days"),
        ([{"app": "../reports"}], "isn't an app key"),
    ],
)
def test_agent_apps_entries_are_checked(apps, message):
    with pytest.raises(ValueError, match=message):
        AgentConfig(**_llm_agent(apps=apps))


def test_agent_apps_need_an_llm_agent():
    with pytest.raises(ValueError, match="apps is only supported for LLM agents"):
        AgentConfig(
            version="1.0", name="pipeline", description="Runs steps", type="sequential",
            agents=["a"], apps=[{"app": "reports"}],
        )


def test_agent_sandbox_block_enables_run_code_without_tool_code_mode():
    sandbox = AgentConfig(**_llm_agent(sandbox={})).sandbox

    assert sandbox.enabled is True
    assert sandbox.tool_code_mode is False


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"sandbox": {"enabled": False, "tool_code_mode": True}}, "requires the sandbox to be enabled"),
        (
            {"sandbox": {"tool_code_mode": True}, "model": "openai/gpt-realtime", "voice_config": {}},
            "tool_code_mode is not supported for voice agents",
        ),
        ({"type": "sequential", "agents": ["a"], "sandbox": {}}, "sandbox is only supported for LLM agents"),
    ],
)
def test_agent_sandbox_settings_are_checked(overrides, message):
    with pytest.raises(ValueError, match=message):
        AgentConfig(**_llm_agent(**overrides))


@pytest.mark.parametrize("user", ["input.user_id", "context.", "context._system"])
def test_mcp_server_config_credential_rejects_invalid_user_path(user):
    with pytest.raises(ValueError, match="credential.user must be a context"):
        McpServerConfig(name="srv", url="https://mcp.example.com/mcp", credential={"name": "srv", "user": user})


@pytest.mark.parametrize("credential", [
    {"name": "Sisense", "user": "context.user_id"},
    {"name": "sisense", "user": "context.user_id", "scopes": "read"},
])
def test_mcp_server_config_credential_rejects_invalid_fields(credential):
    with pytest.raises(ValueError):
        McpServerConfig(name="srv", url="https://mcp.example.com/mcp", credential=credential)


def test_mcp_server_config_credential_rejects_authorization_header():
    with pytest.raises(ValueError, match="cannot set an Authorization header together with credential"):
        McpServerConfig(
            name="srv",
            url="https://mcp.example.com/mcp",
            headers={"authorization": "Bearer ${TOKEN}"},
            credential={"name": "srv", "user": "context.user_id"},
        )


@pytest.mark.parametrize("browser,error", [
    ({"passkeys": ["Insurer"]}, "Invalid passkey name 'Insurer'"),
    ({"passkeys": ["insurer", "insurer"]}, "more than once"),
    ({"passkeys": [f"p{index}" for index in range(11)]}, "at most 10"),
])
def test_agent_config_browser_rejects_invalid_passkeys(browser, error):
    with pytest.raises(ValueError, match=error):
        AgentConfig(**_llm_agent(browser=browser))


# ---------------------------------------------------------------------------
# Tool.execute / execute_sync
# ---------------------------------------------------------------------------


def test_tool_execute_sync_function():
    def add(a: int, b: int) -> int:
        return a + b

    tool = Tool(name="add", func=add)
    result = asyncio.run(tool.execute(a=2, b=3))
    assert result == 5


def test_tool_execute_async_function():
    async def greet(name: str) -> str:
        return f"Hello, {name}"

    tool = Tool(name="greet", func=greet, is_async=True)
    result = asyncio.run(tool.execute(name="World"))
    assert result == "Hello, World"


# ---------------------------------------------------------------------------
# Other model instantiation smoke tests
# ---------------------------------------------------------------------------


def test_retry_options_defaults():
    opts = RetryOptions()
    assert opts.attempts == 3
    assert opts.attempt_timeout == 120
    assert opts.initial_delay == 10
    assert opts.max_delay == 30
    assert opts.rerun_middleware is False


@pytest.mark.parametrize("attempt_timeout", [0, -1, float("inf"), float("nan")])
def test_retry_options_reject_nonpositive_or_nonfinite_attempt_timeout(attempt_timeout):
    with pytest.raises(ValueError):
        RetryOptions(attempt_timeout=attempt_timeout)


def test_concurrency_config_defaults():
    cfg = ConcurrencyConfig(key="user_id")
    assert cfg.on_conflict == "queue"


def test_approval_config_defaults():
    cfg = ApprovalConfig(tools=["db_delete"])
    assert cfg.timeout == 3600
    assert cfg.on_rejection == "fail"
    assert cfg.inputs == []


def test_approval_config_accepts_conditions_and_human_input():
    cfg = ApprovalConfig(
        tools=["auth.just_needs_approval", {"billing.refund": "param.amount > 50"}],
        inputs=[
            {"get_mfa": {"prompt": "Request an MFA code.", "label": "MFA code", "sensitive": True}},
            {"get_details": {"prompt": "Ask for missing details.", "label": "Additional details"}},
        ],
    )

    assert cfg.tools[1] == {"billing.refund": "param.amount > 50"}
    assert cfg.inputs[0]["get_mfa"] == ApprovalInput(prompt="Request an MFA code.", label="MFA code", sensitive=True)
    assert cfg.inputs[1]["get_details"].sensitive is False
    assert cfg.model_dump()["inputs"][0] == {
        "get_mfa": {"prompt": "Request an MFA code.", "label": "MFA code", "sensitive": True, "params": []},
    }


def test_approval_input_without_params_has_no_arguments():
    config = ApprovalInput(prompt="Request an MFA code.", label="MFA code")

    assert config.params == []
    assert config.parameters_schema() == {
        "type": "object", "properties": {}, "additionalProperties": False,
    }


def test_approval_input_params_generate_required_scalar_schema():
    params = [{"reason": "str"}, {"attempt": "int"}, {"amount": "float"}, {"urgent": "bool"}]
    config = ApprovalInput(prompt="Request a code.", label="Code", params=params)

    assert config.params == params
    assert config.model_dump()["params"] == params
    assert config.parameters_schema() == {
        "type": "object",
        "properties": {
            "reason": {"type": "string"},
            "attempt": {"type": "integer"},
            "amount": {"type": "number"},
            "urgent": {"type": "boolean"},
        },
        "required": ["reason", "attempt", "amount", "urgent"],
        "additionalProperties": False,
    }


@pytest.mark.parametrize("params", [
    [{"reason": "str", "account_email": "str"}],
    [{"reason": "str"}, {"reason": "int"}],
    [{"reason": "string"}],
])
def test_approval_input_rejects_invalid_params(params):
    with pytest.raises(ValueError):
        ApprovalInput(prompt="Request a code.", label="Code", params=params)


@pytest.mark.parametrize("name", ["auth.reason", "réason", "class", "context"])
def test_approval_input_rejects_invalid_param_names(name):
    with pytest.raises(ValueError):
        ApprovalInput(prompt="Request a code.", label="Code", params=[{name: "str"}])


@pytest.mark.parametrize("entry", [
    {"auth.get_mfa": "True", "auth.other": "True"},
])
def test_approval_tools_reject_invalid_entries(entry):
    with pytest.raises(ValueError):
        ApprovalConfig(tools=[entry])


@pytest.mark.parametrize("entry", [
    {"get_mfa": {"prompt": "   ", "label": "MFA code"}},
    {"get_mfa": {"prompt": "Request an MFA code.", "label": "a" * 201}},
    {
        "get_mfa": {"prompt": "Request an MFA code.", "label": "MFA code"},
        "auth.other": {"prompt": "Request another code.", "label": "Other code"},
    },
])
def test_approval_config_rejects_invalid_input(entry):
    with pytest.raises(ValueError):
        ApprovalConfig(inputs=[entry])


@pytest.mark.parametrize("name", ["auth.get_mfa", "gét_mfa"])
def test_approval_inputs_reject_invalid_names(name):
    with pytest.raises(ValueError, match="identifiers without dots"):
        ApprovalConfig(inputs=[{name: {"prompt": "Request a code.", "label": "Code"}}])


def test_approval_inputs_reject_duplicate_names():
    entry = {"get_mfa": {"prompt": "Request a code.", "label": "Code"}}
    with pytest.raises(ValueError, match="Duplicate approval input name"):
        ApprovalConfig(inputs=[entry, entry])


@pytest.mark.parametrize("name", ["search_tools"])
def test_approval_inputs_reject_discovery_helper_names(name):
    with pytest.raises(ValueError, match="reserved for tool discovery"):
        ApprovalConfig(inputs=[{name: {"prompt": "Request input.", "label": "Input"}}])


def test_approval_inputs_limit_model_tool_name_length():
    input_config = {"prompt": "Request input.", "label": "Input"}
    ApprovalConfig(inputs=[{"a" * 64: input_config}])
    with pytest.raises(ValueError, match="at most 64 characters"):
        ApprovalConfig(inputs=[{"a" * 65: input_config}])


@pytest.mark.parametrize("tool", ["get_mfa", {"get_mfa": "param.enabled"}])
def test_approval_inputs_cannot_also_be_tool_approvals(tool):
    with pytest.raises(ValueError, match="both approval.tools and approval.inputs"):
        ApprovalConfig(tools=[tool], inputs=[{"get_mfa": {"prompt": "Request a code.", "label": "Code"}}])


@pytest.mark.parametrize("agent_type", ["tool"])
def test_approval_inputs_require_an_llm_agent(agent_type):
    with pytest.raises(ValueError, match="approval.inputs is only supported for LLM agents"):
        AgentConfig(
            version="1.0", name="assistant", description="Collect input.", type=agent_type,
            tool_name="auth.authenticate", agents=["auth"],
            approval={"inputs": [{"get_mfa": {"prompt": "Request a code.", "label": "Code"}}]},
        )


def test_agent_access_rules_see_user_context_session_and_lookups():
    cfg = AgentConfig(**_llm_agent(
        apps=[{"app": "reports"}],
        access={
            "apps": {"reports": {
                "read": "instance.metadata.team in teams", "insert": True,
                "update": "instance.metadata.owner == user.id and new.size < 1000",
                "set": {"owner": "user.id"},
            }},
            "database": {
                "*": {"read": True},
                "notes": {
                    "read": "doc.team in teams and context.role == 'admin'",
                    "update": "doc.session == session.id",
                    "set": {"by": {"value": "user.id", "writes": ["update"]}},
                    "fields": {"internal": "doc.author == user.id"},
                },
            },
            "retrieval": {"help": {"search": True, "store": "session.id != null", "delete": False}},
        },
        lookups={"teams": {"collection": "memberships", "where": "doc.user == user.id and doc.org == context.org", "values": "team"}},
    ))

    assert cfg.access_rules() == {
        "apps": {"reports": {
            "read": "instance.metadata.team in teams", "insert": "true",
            "update": "instance.metadata.owner == user.id and new.size < 1000",
            "set": {"owner": "user.id"},
        }},
        "database": {
            "*": {"read": "true"},
            "notes": {
                "read": "doc.team in teams and context.role == 'admin'",
                "update": "doc.session == session.id",
                "set": {"by": {"value": "user.id", "writes": ["update"]}},
                "fields": {"internal": "doc.author == user.id"},
            },
        },
        "retrieval": {"help": {"search": "true", "store": "session.id != null", "delete": "false"}},
    }
    assert AgentConfig(**_llm_agent()).access_rules() is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"access": {"runs": {"read": True}}}, "Extra inputs are not permitted"),
        ({"access": {"apps": {"reports": {"read": True}}}}, "access.apps.reports"),
        ({"access": {"database": {"notes": {"read": "member.role == 'x'"}}}}, "access.database.notes.read: unknown name 'member'"),
        ({"access": {"files": {"uploads": {"write": "file.size < 1"}}}}, "access.files.uploads.write: 'file' isn't available here"),
        ({"access": {"database": {}}, "database": {"prevent_write": True}}, "Use access or the deprecated database, retrieval and files, not both"),
        ({"lookups": {"teams": {"collection": "memberships", "where": "doc.user == user.id"}}}, "lookups need access"),
        ({"access": {}, "lookups": {"context": {"collection": "members", "where": "true"}}}, "lookups: 'context' is reserved"),
    ],
)
def test_agent_access_rules_are_checked(changes, message):
    with pytest.raises(ValueError, match=message):
        AgentConfig(**_llm_agent(**changes))


SESSION_FILE = "file.session_id == session.id"
EVERYTHING = {
    "database": {"*": {"read": "true", "insert": "true", "update": "true", "delete": "true"}},
    "files": {"*": {"read": "true", "write": "true", "update": "true", "delete": "true"}},
    "retrieval": {"*": {"search": "true", "store": "true", "delete": "true"}},
}


@pytest.mark.parametrize(
    ("legacy", "rules"),
    [
        (
            {
                "session": True,
                "database": {"prevent_delete": True, "collections": {"orders": {"prevent_write": True}, "logs": {}}},
                "knowledge": {"namespaces": {"faq": {"prevent_delete": True}}},
                "files": {"session_only": True, "folders": {"uploads": {}, "templates": {"session_only": False, "prevent_write": True}}},
            },
            {
                "database": {"orders": {"read": "true"}, "logs": {"read": "true", "insert": "true", "update": "true"}},
                "files": {
                    "uploads": {"read": SESSION_FILE, "write": "session.id != null", "update": SESSION_FILE, "delete": SESSION_FILE},
                    "templates": {"read": "true", "delete": "true"},
                },
                "retrieval": {"faq": {"search": "true", "store": "true"}},
            },
        ),
        (
            {"database": {"prevent_write": True}, "retrieval": {"prevent_write": True, "prevent_delete": True}},
            {**EVERYTHING, "database": {"*": {"read": "true", "delete": "true"}}, "retrieval": {"*": {"search": "true"}}},
        ),
        ({"database": {"collections": {}}}, {**EVERYTHING, "database": {}}),
    ],
    ids=["entries-and-overrides", "flags-without-entries", "no-collections"],
)
def test_deprecated_access_settings_become_the_same_access_rules(legacy, rules):
    assert AgentConfig(**_llm_agent(**legacy)).access_rules() == rules
