from textwrap import dedent

import pytest
import yaml
from click.testing import CliRunner

from connic import cli
from connic.connector_fields import TOOL_OPERATIONS
from connic.connector_schema import ConnectorFile
from connic.lint_fix import SEND_TOOLS, fix_deprecations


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
        mode: inbound
        connection: support-bot
        config:
          allowed_user_ids: ["123456789"]  # the support team
        agents:
          - order-processor
          - name: audit-logger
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
    assert "# The support bot" in text and "# the support team" in text
    rewritten = read_connector(tmp_path, "support-bot")
    assert rewritten.deprecations() == []
    assert rewritten.specs() == ConnectorFile.model_validate({**yaml.safe_load(dedent(old)), "key": "support-bot"}).specs()
    assert [entry["allowed_user_ids"] for entry in yaml.safe_load(text)["environments"]["Production"]["triggers"]] == [
        ["987654321"], ["987654321"],
    ]
    assert fix_deprecations(str(tmp_path)).changed == []


@pytest.mark.parametrize(
    ("key", "connector", "tool", "settings_note"),
    [
        ("results", "type: webhook\nconfig:\n  outbound_url: https://example.com/results\n", "send", None),
        (
            "inbox",
            "type: email\nconnection: support-mailbox\nconfig:\n  from_address: agent@example.com\n  default_to: ops@example.com\n",
            "send_email",
            "send_summary sent with default_to from connectors/inbox.yaml; pass it to connector:inbox.send_email as to",
        ),
        (
            "ops", "type: teams\nconnection: ops-bot\nconfig:\n  channel: General\n", "send_message",
            "connector:ops.send_message replies in the conversation that started the run; use "
            "connector:ops.post_message to post to a channel",
        ),
    ],
    ids=["webhook", "email-default-to", "teams-channel"],
)
def test_agent_tool_links_become_connector_tools_of_the_agent(tmp_path, key, connector, tool, settings_note):
    write_agent(tmp_path, "order-processor", "tools:\n  - web_search\n")
    write_file(
        tmp_path / "connectors" / f"{key}.yaml",
        connector + dedent(
            """
            mode: outbound
            agents:
              - name: order-processor
                outbound:
                  usage: agent_tool
                  action_name: send_summary
            """
        ),
    )

    report = fix_deprecations(str(tmp_path))

    agent = yaml.safe_load((tmp_path / "agents" / "order-processor.yaml").read_text())
    assert agent["tools"] == ["web_search", f"connector:{key}.{tool}"]
    assert read_connector(tmp_path, key).deprecations() == []
    assert report.notes == [
        f"agents/order-processor.yaml: the prompt names send_summary; the model sees this tool as {key}__{tool}",
        *([f"agents/order-processor.yaml: {settings_note}"] if settings_note else []),
    ]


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
        mcp_servers:
          - name: bi
            url: https://bi.example.com/mcp
            oauth:
              app: sisense
              user: context.user_id
        """,
    )

    result = CliRunner().invoke(cli.main, ["lint", "--fix"])

    assert result.exit_code == 0, result.output
    assert "Rewrote agents/order-processor.yaml" in result.output
    assert "deprecated;" not in result.output
    agent = yaml.safe_load((tmp_path / "agents" / "order-processor.yaml").read_text())
    assert agent["mcp_servers"][0]["credential"] == {"name": "sisense", "user": "context.user_id"}
    assert agent["access"]["database"]["orders"] == {"read": True, "insert": True, "update": True}
    assert "database" not in agent and "oauth" not in agent["mcp_servers"][0]


def test_send_tools_are_tools_of_their_type():
    assert {kind: tool for kind, tool in SEND_TOOLS.items() if tool not in TOOL_OPERATIONS.get(kind, ())} == {}
