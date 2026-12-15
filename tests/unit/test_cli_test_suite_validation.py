"""Tests for local test-suite validation in `connic lint` and `connic test`."""

import json
from pathlib import Path
from textwrap import dedent

import pytest
from click.testing import CliRunner

from connic import cli


@pytest.fixture(autouse=True)
def disable_update_checks(monkeypatch):
    monkeypatch.setenv("CONNIC_NO_UPDATE_CHECK", "1")


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(content).strip() + "\n")


def _write_agent(project: Path, name: str) -> None:
    _write(
        project / "agents" / f"{name}.yaml",
        f"""
        version: "1.0"
        name: {name}
        type: llm
        model: openai/gpt-5.2
        description: "Test agent"
        system_prompt: "Help the user."
        """,
    )


def _write_suite(path: Path, agent: str | None = None, case: str = "answers") -> None:
    lines = ['version: "1.0"']
    if agent:
        lines.append(f"agent: {agent}")
    lines += ["tests:", f"  - name: {case}", '    payload: "hello"']
    _write(path, "\n".join(lines))


def test_lint_passes_when_every_suite_targets_a_loaded_agent(tmp_path, capsys):
    _write_agent(tmp_path, "order-agent")
    _write_suite(tmp_path / "tests" / "order-agent.yaml")
    _write_suite(tmp_path / "tests" / "nested" / "refunds.yaml", agent="order-agent", case="refunds")

    assert cli._run_lint(project_root=str(tmp_path)) is True
    assert "2 test suite(s) found" in capsys.readouterr().out


def test_lint_reports_suite_whose_file_name_matches_no_agent(tmp_path, capsys):
    _write_agent(tmp_path, "order-agent")
    _write_suite(tmp_path / "tests" / "order-agnet.yaml")

    assert cli._run_lint(project_root=str(tmp_path)) is False
    err = capsys.readouterr().err
    assert "tests/order-agnet.yaml: unknown agent 'order-agnet' (from the file name" in err
    assert "Did you mean 'order-agent'?" in err


def test_lint_reports_suite_whose_agent_field_matches_no_agent(tmp_path, capsys):
    _write_agent(tmp_path, "order-agent")
    _write_suite(tmp_path / "tests" / "nested" / "refunds.yaml", agent="order_agent")

    assert cli._run_lint(quiet=True, project_root=str(tmp_path)) is False
    err = capsys.readouterr().err
    assert "tests/nested/refunds.yaml: unknown agent 'order_agent'. Did you mean 'order-agent'?" in err
    assert "from the file name" not in err


def test_lint_reports_case_that_runs_as_visitor_of_unknown_app(tmp_path, capsys):
    _write_agent(tmp_path, "order-agent")
    _write(
        tmp_path / "tests" / "order-agent.yaml",
        """
        version: "1.0"
        tests:
          - name: answers_customer
            payload: "hello"
            app: portal
            end_user:
              id: customer-42
        """,
    )

    assert cli._run_lint(quiet=True, project_root=str(tmp_path)) is False
    assert "tests/order-agent.yaml: test 'answers_customer' runs as a visitor of unknown app 'portal'" in capsys.readouterr().err


def test_lint_reports_suite_schema_errors(tmp_path, capsys):
    _write_agent(tmp_path, "order-agent")
    _write(
        tmp_path / "tests" / "order-agent.yaml",
        """
        version: "1.0"
        tests: []
        """,
    )

    assert cli._run_lint(project_root=str(tmp_path)) is False
    err = capsys.readouterr().err
    assert "tests/order-agent.yaml:" in err
    assert "at least 1 item" in err


def test_lint_bounds_yaml_alias_expansion_in_suites(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_agent(tmp_path, "order-agent")
    suite = tmp_path / "tests" / "order-agent.yaml"
    fields = ", ".join(f"field{i}: value" for i in range(100))
    template = (
        f"tests:\n  - name: base\n    payload: read\n    builder_args: &fields {{{fields}}}\n"
        "  - name: orders\n    payload: lookup\n    builder_args:\n      <<: "
    )
    _write(suite, template + "*fields")
    assert CliRunner().invoke(cli.main, ["lint"]).exit_code == 0

    _write(suite, template + "[" + ", ".join(["*fields"] * 600) + "]")
    assert CliRunner().invoke(cli.main, ["lint"]).exit_code == 1


def test_lint_skips_files_the_test_runner_never_reads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_agent(tmp_path, "order-agent")
    _write_suite(tmp_path / "tests" / "unknown.yml")
    _write_suite(tmp_path / "tests" / ".drafts" / "unknown.yaml")
    _write(tmp_path / "tests" / "files" / "example.yaml", "title: attachment")
    _write_suite(tmp_path / "tests" / "__pycache__" / "unknown.yaml")
    (tmp_path / "tests" / "empty.yaml").write_text("")

    assert CliRunner().invoke(cli.main, ["lint"]).exit_code == 0


@pytest.mark.parametrize(
    ("suite", "missing"),
    [
        ("tests: [{name: a, payload: hi, files: [invoice.pdf]}]", "files/invoice.pdf"),
        ("tests: [{name: a, builder: invoice}]", "builders/invoice.py"),
        ("defaults: {mocks: payments}\ntests: [{name: a, payload: hi}]", "mocks/payments.py"),
        ("defaults: {mocks: shared}\ntests: [{name: a, payload: hi, mocks: custom.py}]", "mocks/custom.py"),
        ("tests: [{name: a, payload: hi, files: [.local]}]", "files/.local"),
    ],
    ids=["fixture", "builder", "default-mocks", "case-mocks", "excluded-fixture"],
)
def test_lint_rejects_unavailable_test_assets(tmp_path, monkeypatch, suite, missing):
    monkeypatch.chdir(tmp_path)
    _write_agent(tmp_path, "order-agent")
    _write(tmp_path / "tests" / "order-agent.yaml", suite)
    _write(tmp_path / "tests" / "mocks" / "shared.py", "")
    _write(tmp_path / "tests" / "files" / ".local", "not uploaded")
    result = CliRunner().invoke(cli.main, ["lint"])
    assert result.exit_code == 1
    assert missing in result.stderr


def test_plan_rejects_duplicate_cases_across_split_suites(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_agent(tmp_path, "order-agent")
    _write_suite(tmp_path / "tests" / "order-agent.yaml")
    _write_suite(tmp_path / "tests" / "nested" / "duplicate.yaml", agent="order-agent")
    result = CliRunner().invoke(cli.main, ["plan", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.output)["source"] == "project"


def test_lint_rejects_suite_linked_outside_tests(tmp_path, capsys):
    project = tmp_path / "project"
    _write_agent(project, "order-agent")
    outside = tmp_path / "outside.yaml"
    _write_suite(outside, agent="order-agent")
    (project / "tests").mkdir()
    (project / "tests" / "order-agent.yaml").symlink_to(outside)

    assert cli._run_lint(quiet=True, project_root=str(project)) is False
    assert "is outside" in capsys.readouterr().err


@pytest.mark.parametrize("suite", ["orders.yaml", "files/payload.yaml"], ids=["unknown-agent", "fixtures-only"])
def test_test_command_stops_on_invalid_or_missing_suite_before_upload(tmp_path, monkeypatch, suite):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".connic").write_text(json.dumps({"api_key": "cnc_test_secret", "project_id": "proj_123"}))
    _write_agent(tmp_path, "order-agent")
    _write_suite(tmp_path / "tests" / suite)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("test should not package or upload a project with an invalid suite")

    monkeypatch.setattr(cli, "_package_project_for_tests", fail_if_called)
    monkeypatch.setattr(cli.httpx, "Client", fail_if_called)

    result = CliRunner().invoke(cli.main, ["test"])

    assert result.exit_code == 1, result.output
    if suite == "orders.yaml":
        assert "tests/orders.yaml: unknown agent 'orders'" in result.stderr
        assert "`connic lint` checks the whole project" in result.stderr
    else:
        assert "payload" not in result.stderr
