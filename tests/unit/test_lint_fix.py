from textwrap import dedent

import pytest
import yaml
from click.testing import CliRunner

from connic import cli
from connic.connector_fields import TOOL_OPERATIONS
from connic.connector_schema import ConnectorFile
from connic.lint_fix import SEND_TOOLS, fix_deprecations
from connic.loader import ProjectLoader


def write_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(content).strip() + "\n")


def write_agent(project, name, extra=""):
    agent = f"""
        version: "1.0"
        name: {name}
        description: Handles orders
        model: openai/gpt-4o
        system_prompt: Process the order, then call send_summary.
        """
    write_file(project / "agents" / f"{name}.yaml", dedent(agent) + dedent(extra))


def read_connector(project, key):
    data = yaml.safe_load((project / "connectors" / f"{key}.yaml").read_text())
    return ConnectorFile.model_validate({**data, "key": key})


def test_old_connector_files_are_rewritten_to_deploy_the_same_with_their_comments(tmp_path):
    write_agent(tmp_path, "order-processor")
    write_agent(tmp_path, "audit-logger")
    old = """
        # The support bot
        type: telegram
        mode: inbound  # receives messages
        connection: support-bot
        config:
            allowed_user_ids: ["123456789"]  # the support team
        # Who handles it
        agents:
            - order-processor  # first responder
            - name: audit-logger  # keeps the log
              files_required: true
        environments:
            Staging: {}
            Production:
                config:
                    allowed_user_ids: ["987654321"]
        """
    write_file(tmp_path / "connectors" / "support-bot.yaml", old)

    report = fix_deprecations(str(tmp_path))

    assert report.changed == ["connectors/support-bot.yaml"]
    text = (tmp_path / "connectors" / "support-bot.yaml").read_text()
    for comment in ("# The support bot", "# receives messages", "# the support team", "# first responder", "# keeps the log"):
        assert comment in text
    assert text.index("# Who handles it") < text.index("triggers:")
    assert "\n    Staging: {}\n" in text
    rewritten = read_connector(tmp_path, "support-bot")
    assert rewritten.deprecations() == []
    assert rewritten.specs() == ConnectorFile.model_validate({**yaml.safe_load(dedent(old)), "key": "support-bot"}).specs()
    assert [entry["allowed_user_ids"] for entry in yaml.safe_load(text)["environments"]["Production"]["triggers"]] == [
        ["987654321"], ["987654321"],
    ]
    assert fix_deprecations(str(tmp_path)).changed == []


LINK = "  - name: order-processor\n    outbound:\n      usage: {usage}\n      action_name: send_summary\n"


@pytest.mark.parametrize(
    ("key", "connector", "expected"),
    [
        (
            "inbox",
            "type: email\nmode: outbound\nconnection: support-mailbox\nconfig:\n  from_address: agent@example.com\n"
            "  default_to: ops@example.com\nagents:\n" + LINK.format(usage="agent_tool"),
            "pass it to connector:inbox.send_email as to",
        ),
        (
            "support",
            'type: telegram\nmode: outbound\nconnection: support-bot\nconfig:\n  chat_id: "-100"\nagents:\n'
            + LINK.format(usage="middleware"),
            'call connector("support").send_message() instead',
        ),
        # A tool only one environment had
        (
            "tickets",
            "type: jira\nmode: outbound\nconnection: acme-jira\nconfig:\n  project_key: OPS\nagents:\n  - order-processor\n"
            "environments:\n  Production: {}\n  Staging:\n    agents:\n" + "".join(
                f"    {line}\n" for line in LINK.format(usage="agent_tool").splitlines()
            ),
            "replace its send_summary tool (only in Staging) with connector:tickets.<tool>",
        ),
    ],
    ids=["agent-tool", "middleware", "agent-tool-in-one-environment"],
)
def test_files_whose_agents_use_them_as_tools_stay_unchanged_with_a_note(tmp_path, key, connector, expected):
    write_agent(tmp_path, "order-processor", "tools:\n  - web_search\n")
    write_file(tmp_path / "connectors" / f"{key}.yaml", connector)
    before = {path: path.read_text() for path in tmp_path.rglob("*.yaml")}

    report = fix_deprecations(str(tmp_path))

    assert report.changed == []
    assert {path: path.read_text() for path in tmp_path.rglob("*.yaml")} == before
    assert any(note.startswith("agents/order-processor.yaml: ") and expected in note for note in report.notes)


def test_connic_files_with_mode_and_agents_are_left_for_lint_to_reject(tmp_path):
    write_agent(tmp_path, "order-processor")
    write_file(
        tmp_path / "connectors" / "ops-watch.yaml",
        "type: connic\nmode: inbound\nconnection: ops-watch\nagents:\n  - order-processor\n",
    )
    before = (tmp_path / "connectors" / "ops-watch.yaml").read_text()

    report = fix_deprecations(str(tmp_path))

    assert (report.changed, report.notes) == ([], [])
    assert (tmp_path / "connectors" / "ops-watch.yaml").read_text() == before


def test_voice_files_on_the_same_number_are_named_for_merging(tmp_path):
    write_file(
        tmp_path / "agents" / "phone-agent.yaml",
        """
        version: "1.0"
        name: phone-agent
        description: Answers calls
        model: gemini/gemini-3.1-flash-live-preview
        system_prompt: Help the caller.
        voice_config:
          voice: Kore
        """,
    )
    number = 'connection: twilio-main\nconfig:\n  phone_number: "+4930123456"\nagents:\n  - phone-agent\n'
    write_file(tmp_path / "connectors" / "hotline.yaml", "type: twilio\nmode: sync\n" + number)
    write_file(tmp_path / "connectors" / "calls-out.yaml", "type: twilio\nmode: outbound\n" + number)

    report = fix_deprecations(str(tmp_path))

    assert report.notes == [
        "connectors/calls-out.yaml, connectors/hotline.yaml use the same line; one connector can hold its triggers and calls"
    ]


def test_lint_fix_replaces_deprecated_agent_settings(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "print_update_hint", lambda: None)
    write_agent(
        tmp_path,
        "order-processor",
        """
        database:
          collections:
            orders:
              prevent_delete: true
        approval:
          tools:
            - billing.refund: param.amount > 100 and not context.manager
            - connector:mail.send_email
          timeout: 600
          message: Check the refund
          on_rejection: continue
          inputs:
            - get_code:
                prompt: Request the approval code.
                label: Code
        guardrails:
          input:
            - type: pii
              mode: redact
              config:
                entities: [phone]
          tools:
            billing.refund:
              - check: Is this a duplicate request?
                mode: warn
        mcp_servers:
          - name: bi
            url: https://bi.example.com/mcp
            oauth:
              app: sisense
              user: context.user_id
        """,
    )

    with pytest.warns(DeprecationWarning, match="approval.tools"):
        before = ProjectLoader(str(tmp_path)).load_agent("order-processor").config
    result = CliRunner().invoke(cli.main, ["lint", "--fix"])

    assert result.exit_code == 0, result.output
    assert "Rewrote agents/order-processor.yaml" in result.output
    assert "deprecated;" not in result.output
    agent = yaml.safe_load((tmp_path / "agents" / "order-processor.yaml").read_text())
    assert agent["mcp_servers"][0]["credential"] == {"name": "sisense", "user": "context.user_id"}
    assert agent["access"]["database"]["orders"] == {"read": True, "insert": True, "update": True}
    assert "database" not in agent and "oauth" not in agent["mcp_servers"][0]
    assert "tools" not in agent["approval"]
    assert agent["guardrails"]["input"][0] == {"type": "pii", "mode": "redact", "entities": ["phone"]}
    after = ProjectLoader(str(tmp_path)).load_agent("order-processor").config
    assert after.guardrails == before.guardrails
    assert after.approval.inputs == before.approval.inputs
    assert fix_deprecations(str(tmp_path)).changed == []


def test_lint_fix_leaves_overridden_approval_conditions_in_place(tmp_path):
    write_file(tmp_path / "agents" / "_defaults.yaml", "approval:\n  tools:\n    - billing.refund")
    write_agent(tmp_path, "order-processor", "approval:\n  tools:\n    - billing.refund: param.amount > 100")
    report = fix_deprecations(str(tmp_path))
    assert report.changed == [] and report.notes
    rules = ProjectLoader(str(tmp_path)).load_agent("order-processor").config.guardrails.tools["billing.refund"]
    assert [rule.condition for rule in rules] == ["param.amount > 100"]


def test_lint_fix_refuses_an_external_agents_directory(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    write_agent(tmp_path, "order-processor", "database: {collections: {orders: {prevent_delete: true}}}")
    agent = tmp_path / "agents" / "order-processor.yaml"
    before = agent.read_bytes()
    (project / "agents").symlink_to(agent.parent, target_is_directory=True)
    monkeypatch.chdir(project)
    monkeypatch.setenv("CONNIC_NO_UPDATE_CHECK", "1")

    result = CliRunner().invoke(cli.main, ["lint", "--fix"])

    assert agent.read_bytes() == before
    assert result.exit_code == 1


def test_send_tools_are_tools_of_their_type():
    assert {kind: tool for kind, tool in SEND_TOOLS.items() if tool not in TOOL_OPERATIONS.get(kind, ())} == {}
