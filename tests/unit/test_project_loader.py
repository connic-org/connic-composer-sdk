import asyncio
import sys
from pathlib import Path
from textwrap import dedent
from typing import Any, Dict, List, Optional, Union

import pytest
from pydantic import BaseModel, Field

from connic import tools as connic_tools
from connic.core import ApprovalInput
from connic.loader import PREDEFINED_TOOL_NAMES, ProjectLoader
from connic.workflow import resolve_decision_step

DOCUMENTED_PREDEFINED_TOOLS = [
    "trigger_agent",
    "trigger_agent_at",
    "retrieval_query",
    "retrieval_store",
    "retrieval_delete",
    "retrieval_list_namespaces",
    "web_search",
    "web_read_page",
    "web_browser_open",
    "web_browser_observe",
    "web_browser_read",
    "web_browser_act",
    "web_browser_close",
    "web_browser_screenshot",
    "web_browser_mouse",
    "web_browser_tabs",
    "web_browser_dialog",
    "web_browser_eval",
    "web_browser_console",
    "web_browser_network",
    "web_browser_upload",
    "web_browser_download",
    "web_browser_pdf",
    "db_find",
    "db_insert",
    "db_update",
    "db_delete",
    "db_count",
    "db_list_collections",
    "file_list",
    "file_read",
    "file_read_text",
    "file_search",
    "file_patch",
    "file_write",
    "file_update",
    "file_delete",
]


def write_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dedent(content).strip() + "\n")


def test_documented_predefined_tools_can_be_referenced_from_agent_yaml(tmp_path):
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        type: llm
        model: openai/gpt-5.2
        description: "Assistant using connic-managed tools"
        system_prompt: "Use the managed tools when they are relevant."
        tools:
          - trigger_agent
          - trigger_agent_at
          - retrieval_query
          - retrieval_store
          - retrieval_delete
          - retrieval_list_namespaces
          - web_search
          - web_read_page
          - web_browser_open
          - web_browser_observe
          - web_browser_read
          - web_browser_act
          - web_browser_close
          - web_browser_screenshot
          - web_browser_mouse
          - web_browser_tabs
          - web_browser_dialog
          - web_browser_eval
          - web_browser_console
          - web_browser_network
          - web_browser_upload
          - web_browser_download
          - web_browser_pdf
          - db_find
          - db_insert
          - db_update
          - db_delete
          - db_count
          - db_list_collections
          - file_list
          - file_read
          - file_read_text
          - file_search
          - file_patch
          - file_write
          - file_update
          - file_delete
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("assistant")

    assert {tool.name for tool in agent.tools} == set(DOCUMENTED_PREDEFINED_TOOLS)
    assert all(tool.is_predefined for tool in agent.tools)
    assert set(DOCUMENTED_PREDEFINED_TOOLS).issubset(set(connic_tools.__all__))


def test_legacy_retrieval_tool_names_are_hidden_yaml_aliases(tmp_path):
    aliases = ["query_knowledge", "store_knowledge", "delete_knowledge", "kb_list_namespaces"]
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        f"""
        version: "1.0"
        name: assistant
        type: llm
        model: openai/gpt-5.2
        description: "Assistant using compatibility aliases"
        system_prompt: "Use the configured tools when relevant."
        tools: {aliases}
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("assistant")

    assert [tool.name for tool in agent.tools] == aliases
    assert [tool.ref for tool in agent.tools] == aliases
    assert all(tool.is_predefined for tool in agent.tools)
    assert not set(aliases) & PREDEFINED_TOOL_NAMES
    assert not set(aliases) & set(connic_tools.__all__)


def test_loads_realistic_support_agent_config(tmp_path):
    write_file(
        tmp_path / "schemas" / "support-response.json",
        """
        {
          "type": "object",
          "properties": {
            "answer": {"type": "string"},
            "needs_follow_up": {"type": "boolean"}
          },
          "required": ["answer"]
        }
        """,
    )
    write_file(
        tmp_path / "tools" / "support.py",
        '''
        from typing import Any, Dict, Optional


        def lookup_customer(
            customer_id: str,
            include_orders: bool = False,
            context: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            """Look up a customer profile for support triage.

            Args:
                customer_id: Stable customer identifier from the support ticket.
                include_orders: Include recent order history when useful.
                context: Runtime context injected by connic.
            """
            return {"customer_id": customer_id, "include_orders": include_orders}


        async def issue_refund(order_id: str, amount: float, reason: str = "customer_request") -> Dict[str, Any]:
            """Issue a customer refund after policy checks.

            Args:
                order_id: Order identifier to refund.
                amount: Refund amount in the order currency.
                reason: Internal reason code for the refund.
            """
            return {"order_id": order_id, "amount": amount, "reason": reason}


        def search_policy(query: str, limit: int = 3) -> Dict[str, Any]:
            """Search support policies without loading every policy tool upfront.

            Args:
                query: Plain-language policy search query.
                limit: Maximum policy snippets to return.
            """
            return {"query": query, "limit": limit, "results": []}
        ''',
    )
    refund_condition = "context.account_tier == 'enterprise' and input.refund_amount > 0"
    approval_condition = "param.amount > 100 and not context.manager_approved"
    write_file(
        tmp_path / "agents" / "support" / "support-agent.yaml",
        f"""
        version: "1.0"
        name: support-agent
        type: llm
        model: openai/gpt-5.2
        description: "Customer support agent with policy and refund tools"
        system_prompt: |
          Answer support tickets using customer context and policy data.
          Escalate refund work when approval is required.
        tools:
          - support.lookup_customer
          - support.issue_refund: {refund_condition}
          - retrieval_query
          - web_read_page
        discoverable_tools:
          - support.search_policy
        database:
          prevent_delete: true
          prevent_write: false
          collections:
            tickets:
              prevent_write: true
            audit_log: {{}}
        retrieval:
          prevent_delete: true
          namespaces:
            - policies
            - support.faq
        approval:
          tools:
            - support.issue_refund: {approval_condition}
            - db_delete
          timeout: 600
          message: "Approve refund before executing."
          on_rejection: continue
        mcp_servers:
          - name: internal-docs
            url: https://mcp.example.com/sse
            discoverable: true
        output_schema: support-response
        session:
          key: input.user_id
          ttl: 86400
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agent = loader.load_agent("support-agent")

    assert loader._load_errors == []
    assert agent.config.source_path == "agents/support/support-agent.yaml"
    assert agent.config.output_schema_dict["required"] == ["answer"]
    assert agent.config.session.key == "input.user_id"
    assert agent.config.approval.timeout == 600
    assert agent.config.approval.on_rejection == "continue"
    assert agent.config.approval.tools == [
        {"support.issue_refund": approval_condition},
        "db_delete",
    ]
    refund, = agent.config.guardrails.tools["support.issue_refund"]
    assert (refund.mode, refund.condition, refund.timeout, refund.on_rejection) == ("review", approval_condition, 600, "continue")
    assert agent.config.guardrails.tools["db_delete"][0].condition is None

    assert agent.config.database.prevent_delete is True
    assert agent.config.database.collections["tickets"].prevent_write is True
    assert agent.config.database.collections["audit_log"].prevent_write is None
    assert agent.config.retrieval.prevent_delete is True
    assert sorted(agent.config.retrieval.namespaces) == ["policies", "support.faq"]

    tools_by_name = {tool.name: tool for tool in agent.tools}
    assert {
        "lookup_customer",
        "issue_refund",
        "retrieval_query",
        "web_read_page",
        "search_tools",
        "use_tool",
    }.issubset(tools_by_name)
    assert tools_by_name["issue_refund"].condition == refund_condition
    assert tools_by_name["web_read_page"].is_predefined is True

    lookup_schema = tools_by_name["lookup_customer"].parameters
    assert lookup_schema["required"] == ["customer_id"]
    assert lookup_schema["properties"]["customer_id"]["type"] == "string"
    assert lookup_schema["properties"]["include_orders"]["type"] == "boolean"
    assert "context" not in lookup_schema["properties"]

    assert [tool.name for tool in agent.discoverable_tools] == ["search_policy"]
    assert agent.discoverable_tools[0].parameters["required"] == ["query"]


def test_project_loaders_isolate_runtime_and_validation_tool_modules(tmp_path):
    def write_project(project_root, project_name):
        write_file(
            project_root / "tools" / "shared.py",
            f'''
            PROJECT_NAME = "{project_name}"


            def project_marker() -> str:
                return PROJECT_NAME
            ''',
        )
        write_file(
            project_root / "tools" / "identity.py",
            '''
            from tools.shared import PROJECT_NAME


            def current_project() -> str:
                return PROJECT_NAME
            ''',
        )
        write_file(
            project_root / "tools" / "reporter.py",
            '''
            from tools.shared import PROJECT_NAME


            def report_project() -> str:
                return PROJECT_NAME
            ''',
        )
        write_file(
            project_root / "agents" / "assistant.yaml",
            '''
            version: "1.0"
            name: assistant
            type: llm
            model: openai/gpt-5.2
            description: "Reports which project supplied its tools."
            system_prompt: "Report the active project."
            tools:
              - identity.current_project
              - shared.project_marker
            ''',
        )
        write_file(
            project_root / "agents" / "reporter.yaml",
            '''
            version: "1.0"
            name: reporter
            type: llm
            model: openai/gpt-5.2
            description: "Reports the project after another loader becomes active."
            system_prompt: "Report the active project."
            tools:
              - reporter.report_project
            ''',
        )

    first_project = tmp_path / "first-project"
    second_project = tmp_path / "second-project"
    third_project = tmp_path / "third-project"
    write_project(first_project, "first")
    write_project(second_project, "second")
    write_project(third_project, "third")

    first_loader = ProjectLoader(str(first_project))
    first_agent = first_loader.load_agent("assistant")
    second_agent = ProjectLoader(str(second_project)).load_agent("assistant")
    ProjectLoader(str(first_project), validation_only=True).load_agent("assistant")
    third_agent = ProjectLoader(str(third_project)).load_agent("assistant")
    first_reporter = first_loader.load_agent("reporter")

    assert {tool.func() for tool in first_agent.tools} == {"first"}
    assert {tool.func() for tool in second_agent.tools} == {"second"}
    assert {tool.func() for tool in third_agent.tools} == {"third"}
    assert first_reporter.tools[0].func() == "first"
    assert sys.path[0] == str(first_project.resolve())
    assert str(second_project.resolve()) not in sys.path
    assert str(third_project.resolve()) not in sys.path


def test_tool_imports_do_not_fall_back_to_another_project(tmp_path, monkeypatch):
    other_project = tmp_path / "other-project"
    active_project = tmp_path / "active-project"
    write_file(
        other_project / "tools" / "shared.py",
        '''PROJECT_NAME = "other"''',
    )
    write_file(
        active_project / "tools" / "identity.py",
        '''
        from tools.shared import PROJECT_NAME


        def current_project() -> str:
            return PROJECT_NAME
        ''',
    )
    write_file(
        active_project / "agents" / "assistant.yaml",
        '''
        version: "1.0"
        name: assistant
        type: llm
        model: openai/gpt-5.2
        description: "Uses only dependencies from its own project."
        system_prompt: "Report the active project."
        tools:
          - identity.current_project
        ''',
    )
    monkeypatch.syspath_prepend(str(other_project))

    loader = ProjectLoader(str(active_project))
    agent = loader.load_agent("assistant")

    assert agent.tools == []
    assert "No module named 'tools.shared'" in loader._load_errors[0]


def test_tool_module_can_import_from_project_package_init(tmp_path):
    write_file(
        tmp_path / "tools" / "__init__.py",
        '''PROJECT_NAME = "package-init"''',
    )
    write_file(
        tmp_path / "tools" / "identity.py",
        '''
        from tools import PROJECT_NAME


        def current_project() -> str:
            return PROJECT_NAME
        ''',
    )
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        '''
        version: "1.0"
        name: assistant
        type: llm
        model: openai/gpt-5.2
        description: "Uses configuration from its tools package."
        system_prompt: "Report the active project."
        tools:
          - identity.current_project
        ''',
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("assistant")

    assert agent.tools[0].func() == "package-init"


def test_broken_tool_package_does_not_poison_next_project(tmp_path):
    broken_project = tmp_path / "broken-project"
    healthy_project = tmp_path / "healthy-project"
    write_file(
        broken_project / "tools" / "__init__.py",
        '''raise RuntimeError("broken tools package")''',
    )
    write_file(
        broken_project / "tools" / "identity.py",
        '''
        def current_project() -> str:
            return "broken"
        ''',
    )
    write_file(
        healthy_project / "tools" / "identity.py",
        '''
        def current_project() -> str:
            return "healthy"
        ''',
    )
    for project_root in (broken_project, healthy_project):
        write_file(
            project_root / "agents" / "assistant.yaml",
            '''
            version: "1.0"
            name: assistant
            type: llm
            model: openai/gpt-5.2
            description: "Reports which project supplied its tools."
            system_prompt: "Report the active project."
            tools:
              - identity.current_project
            ''',
        )

    healthy_loader = ProjectLoader(str(healthy_project))
    healthy_agent = healthy_loader.load_agent("assistant")
    broken_loader = ProjectLoader(str(broken_project))
    broken_agent = broken_loader.load_agent("assistant")
    reloaded_healthy_agent = healthy_loader.load_agent("assistant")

    assert broken_agent.tools == []
    assert "broken tools package" in broken_loader._load_errors[0]
    assert healthy_agent.tools[0].func() == "healthy"
    assert reloaded_healthy_agent.tools[0].func() == "healthy"
    assert str(broken_project.resolve()) not in sys.path
    assert sys.path[0] == str(healthy_project.resolve())


@pytest.mark.parametrize("session_yaml,expected", [
    ("true", {"key": None, "ttl": None, "history": True, "files": True, "browser": True}),
    ("false", None),
])
def test_loads_session_shorthand_and_independent_persistence(tmp_path, session_yaml, expected):
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        f"""
        version: "1.0"
        name: assistant
        model: openai/gpt-5.2
        description: "Assistant"
        system_prompt: "Answer the request."
        session: {session_yaml}
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agent = loader.load_agent("assistant")

    assert loader._load_errors == []
    assert agent.config.model_dump()["session"] == expected


def test_context_compression_is_llm_only(tmp_path):
    write_file(
        tmp_path / "agents" / "tool-agent.yaml",
        """
        version: "1.0"
        name: tool-agent
        type: tool
        description: "Invalid compression config"
        tool_name: helper.run
        context_compression:
          enabled: true
          session_history:
            interval: 4
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    assert loader.load_agents() == []
    assert "context_compression is only supported for LLM agents" in loader._load_errors[0]


def test_context_compression_is_rejected_for_sequential_agent(tmp_path):
    write_file(
        tmp_path / "agents" / "document-pipeline.yaml",
        """
        version: "1.0"
        name: document-pipeline
        type: sequential
        description: "Extract and validate a document in order"
        agents:
          - extract-document
          - validate-document
        context_compression:
          enabled: true
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    assert loader.load_agents() == []
    assert "context_compression is only supported for LLM agents" in loader._load_errors[0]


def test_validation_only_builds_tool_schema_without_importing_module(tmp_path):
    write_file(
        tmp_path / "tools" / "inventory.py",
        '''
        from typing import Dict, Optional
        import dependency_that_is_not_installed


        def reserve_item(
            sku: str,
            quantity: int,
            metadata: Optional[Dict[str, str]] = None,
            context: dict = {},
        ) -> dict:
            """Reserve stock for an order.

            Args:
                sku: Stock keeping unit to reserve.
                quantity: Number of units to reserve.
                metadata: Optional request metadata for auditing.
                context: Runtime context injected by connic.
            """
            client = dependency_that_is_not_installed.Client()
            return client.reserve(sku, quantity, metadata)
        ''',
    )
    write_file(
        tmp_path / "agents" / "inventory-agent.yaml",
        """
        version: "1.0"
        name: inventory-agent
        type: llm
        model: openai/gpt-5.2
        description: "Reserves stock for paid orders"
        system_prompt: "Reserve stock only after payment is confirmed."
        tools:
          - inventory.reserve_item
        """,
    )

    agent = ProjectLoader(str(tmp_path), validation_only=True).load_agent("inventory-agent")

    reserve_item = agent.get_tool("reserve_item")
    assert reserve_item is not None
    assert reserve_item.description.startswith("Reserve stock for an order.")
    assert reserve_item.parameters["required"] == ["sku", "quantity"]
    assert reserve_item.parameters["properties"]["sku"]["type"] == "string"
    assert reserve_item.parameters["properties"]["quantity"]["type"] == "integer"
    assert reserve_item.parameters["properties"]["metadata"]["type"] == "object"
    assert "context" not in reserve_item.parameters["properties"]


def test_validation_only_preserves_keyword_only_tool_parameters(tmp_path):
    write_file(
        tmp_path / "tools" / "catalog.py",
        '''
        import dependency_that_is_not_installed


        def search_catalog(
            *,
            query: str,
            limit: int = 10,
            context: dict = {},
        ) -> list:
            """Search the product catalog.

            Args:
                query: Customer search terms.
                limit: Maximum number of products to return.
                context: Runtime context injected by connic.
            """
            return dependency_that_is_not_installed.search(query, limit)
        ''',
    )
    write_file(
        tmp_path / "agents" / "catalog-assistant.yaml",
        """
        version: "1.0"
        name: catalog-assistant
        type: llm
        model: openai/gpt-5.2
        description: "Finds products for customers"
        system_prompt: "Search the catalog before recommending a product."
        tools:
          - catalog.search_catalog
        """,
    )

    agent = ProjectLoader(str(tmp_path), validation_only=True).load_agent("catalog-assistant")

    search_catalog = agent.get_tool("search_catalog")
    assert search_catalog is not None
    assert search_catalog.parameters["required"] == ["query"]
    assert search_catalog.parameters["properties"]["query"]["type"] == "string"
    assert search_catalog.parameters["properties"]["limit"]["type"] == "integer"
    assert "context" not in search_catalog.parameters["properties"]


@pytest.mark.parametrize("validation_only", [True])
@pytest.mark.parametrize(
    ("signature", "unsupported_parameter"),
    [
        ("query: str, /", "query (positional-only)"),
        ("*queries: str", "queries (*args)"),
        ("**filters: str", "filters (**kwargs)"),
    ],
)
def test_custom_tools_reject_parameters_that_cannot_be_called_from_json(
    tmp_path,
    validation_only,
    signature,
    unsupported_parameter,
):
    write_file(
        tmp_path / "tools" / "catalog.py",
        f'''
        def search_catalog({signature}) -> list:
            """Search the product catalog."""
            return []
        ''',
    )
    write_file(
        tmp_path / "agents" / "catalog-assistant.yaml",
        """
        version: "1.0"
        name: catalog-assistant
        type: llm
        model: openai/gpt-5.2
        description: "Finds products for customers"
        system_prompt: "Search the catalog before recommending a product."
        tools:
          - catalog.search_catalog
        """,
    )

    loader = ProjectLoader(str(tmp_path), validation_only=validation_only)
    agents = loader.load_agents()

    assert len(agents) == 1
    assert agents[0].tools == []
    assert any(
        "must use named parameters" in error and unsupported_parameter in error
        for error in loader._load_errors
    )


def test_validation_only_infers_schema_from_ast_annotations_and_literal_defaults(tmp_path):
    write_file(
        tmp_path / "tools" / "support" / "enrichment.py",
        '''
        import dependency_that_is_not_installed
        from datetime import datetime


        async def enrich_ticket(
            ticket_id: "str",
            tags: list[str] = [],
            attributes: dict[str, int] = {},
            scheduled_for: datetime | None = None,
            context: dict = {},
        ) -> dict:
            """Enrich a support ticket before routing.

            Args:
                ticket_id: External ticket identifier from the helpdesk.
                tags: Routing tags already attached by upstream automation.
                attributes: Numeric attributes used for queue selection.
                scheduled_for: Optional follow-up time from the helpdesk.
                context: Runtime context injected by connic.
            """
            client = dependency_that_is_not_installed.Client()
            return await client.enrich(ticket_id, tags, attributes, scheduled_for)
        ''',
    )
    write_file(
        tmp_path / "agents" / "support-router.yaml",
        """
        version: "1.0"
        name: support-router
        type: llm
        model: openai/gpt-5.2
        description: "Routes enriched support tickets"
        system_prompt: "Use ticket metadata to choose the right support queue."
        tools:
          - support.enrichment.enrich_ticket
        """,
    )

    agent = ProjectLoader(str(tmp_path), validation_only=True).load_agent("support-router")

    tool = agent.get_tool("enrich_ticket")
    assert tool is not None
    assert tool.is_async is True
    assert tool.parameters["required"] == ["ticket_id"]
    assert tool.parameters["properties"]["ticket_id"]["type"] == "string"
    assert tool.parameters["properties"]["tags"]["type"] == "array"
    assert tool.parameters["properties"]["attributes"]["type"] == "object"
    assert tool.parameters["properties"]["scheduled_for"]["type"] == "string"
    assert "context" not in tool.parameters["properties"]


def test_validation_only_resolves_pep604_union_annotations(tmp_path):
    write_file(
        tmp_path / "tools" / "audit.py",
        '''
        import dependency_that_is_not_installed


        async def log_event(
            table: str,
            affected_ids: list[str] | None = None,
            attempts: int | None = None,
            metadata: dict[str, str] | None = None,
            extra_metadata: None | dict[str, int] = None,
            category: str | int = "audit",
        ) -> dict:
            """Record an audit event.

            Args:
                table: Table the change occurred on.
                affected_ids: IDs of affected records.
                attempts: Retry attempts so far.
                metadata: Extra key/value context.
            """
            return await dependency_that_is_not_installed.log(table, affected_ids)
        ''',
    )
    write_file(
        tmp_path / "agents" / "auditor.yaml",
        """
        version: "1.0"
        name: auditor
        type: llm
        model: openai/gpt-5.2
        description: "Logs audit events"
        system_prompt: "Log significant changes."
        tools:
          - audit.log_event
        """,
    )

    agent = ProjectLoader(str(tmp_path), validation_only=True).load_agent("auditor")
    props = agent.get_tool("log_event").parameters["properties"]
    assert props["affected_ids"]["type"] == "array"
    assert props["attempts"]["type"] == "integer"
    assert props["metadata"]["type"] == "object"
    assert props["extra_metadata"]["type"] == "object"
    assert props["category"]["type"] == "string"


def test_duplicate_tool_function_names_are_reported_with_resolved_refs(tmp_path):
    write_file(
        tmp_path / "tools" / "billing" / "notifications.py",
        """
        def send_receipt(invoice_id: str) -> dict:
            return {"invoice_id": invoice_id}
        """,
    )
    write_file(
        tmp_path / "tools" / "crm" / "notifications.py",
        """
        def send_receipt(customer_id: str) -> dict:
            return {"customer_id": customer_id}
        """,
    )
    write_file(
        tmp_path / "agents" / "billing-agent.yaml",
        """
        version: "1.0"
        name: billing-agent
        type: llm
        model: openai/gpt-5.2
        description: "Sends customer billing updates"
        system_prompt: "Send the right notification for the billing workflow."
        tools:
          - billing.notifications.send_receipt
          - crm.notifications.send_receipt
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    assert loader.load_agents() == []
    assert len(loader._load_errors) == 1
    assert "Agent exposes duplicate tool names" in loader._load_errors[0]
    assert "billing.notifications.send_receipt" in loader._load_errors[0]
    assert "crm.notifications.send_receipt" in loader._load_errors[0]


@pytest.mark.parametrize("tool_list", ["tools", "discoverable_tools"])
@pytest.mark.parametrize("validation_only", [False])
def test_approval_inputs_reject_collisions_with_existing_tool_names(tmp_path, tool_list, validation_only):
    write_file(tmp_path / "tools" / "account.py", 'def get_mfa() -> str:\n    return "existing tool"')
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        f"""
        version: "1.0"
        name: assistant
        model: openai/gpt-5.2
        description: Collect human input.
        system_prompt: Collect human input when needed.
        {tool_list}:
          - account.get_mfa
        approval:
          inputs:
            - get_mfa:
                prompt: Request an MFA code.
                label: MFA code
        """,
    )

    loader = ProjectLoader(str(tmp_path), validation_only=validation_only)
    assert loader.load_agents() == []
    assert len(loader._load_errors) == 1
    assert "Agent exposes duplicate tool names" in loader._load_errors[0]
    assert "account.get_mfa" in loader._load_errors[0]
    assert "get_mfa" in loader._load_errors[0]


def test_sandbox_rejects_a_tool_named_run_code(tmp_path):
    write_file(tmp_path / "tools" / "code.py", "def run_code(code: str) -> str:\n    return code")
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        model: openai/gpt-5.2
        description: Runs code.
        system_prompt: Run code when needed.
        tools:
          - code.run_code
        sandbox:
          enabled: true
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    assert loader.load_agents() == []
    assert "Agent exposes duplicate tool names" in loader._load_errors[0]
    assert "'run_code' via code.run_code, sandbox" in loader._load_errors[0]


def test_approval_inputs_reject_dotted_names(tmp_path):
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        model: openai/gpt-5.2
        description: Collect human input.
        system_prompt: Collect human input when needed.
        approval:
          inputs:
            - auth.get_mfa:
                prompt: Request an MFA code.
                label: MFA code
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    assert loader.load_agents() == []
    assert len(loader._load_errors) == 1
    assert "approval input names must be identifiers without dots" in loader._load_errors[0]


def test_api_spec_tools_can_be_referenced_exactly_and_with_wildcards(tmp_path):
    billing_condition = "input.billing_enabled and context.account_tier == 'enterprise'"
    write_file(
        tmp_path / "agents" / "billing-assistant.yaml",
        f"""
        version: "1.0"
        name: billing-assistant
        type: llm
        model: openai/gpt-5.2
        description: "Uses generated API tools for billing support."
        system_prompt: "Use the billing API when customer context is available."
        tools:
          - api:stripe.customers_create
          - "api:stripe.invoices_*": {billing_condition}
        discoverable_tools:
          - api:internal.support_*
        """,
    )
    api_spec_tools = {
        "stripe": {
            "customers_create": {
                "description": "Create a customer in Stripe.",
                "method": "POST",
                "path": "/v1/customers",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "email": {"type": "string"},
                        "metadata": {"type": "object"},
                    },
                    "required": ["email"],
                },
            },
            "invoices_get": {
                "method": "GET",
                "path": "/v1/invoices/{invoice_id}",
                "parameters": {
                    "type": "object",
                    "properties": {"invoice_id": {"type": "string"}},
                    "required": ["invoice_id"],
                },
            },
            "invoices_void": {
                "description": "Void a draft invoice.",
                "method": "POST",
                "path": "/v1/invoices/{invoice_id}/void",
            },
            "payment_methods_list": {
                "method": "GET",
                "path": "/v1/payment_methods",
            },
        },
        "internal": {
            "support_ticket_get": {
                "description": "Fetch the support ticket that triggered this run.",
                "parameters": {
                    "type": "object",
                    "properties": {"ticket_id": {"type": "string"}},
                    "required": ["ticket_id"],
                },
            },
            "users_get": {
                "description": "Fetch an internal user profile.",
            },
        },
    }

    agent = ProjectLoader(str(tmp_path), api_spec_tools=api_spec_tools).load_agent("billing-assistant")

    tools_by_name = {tool.name: tool for tool in agent.tools}
    assert set(tools_by_name) == {
        "customers_create",
        "invoices_get",
        "invoices_void",
        "search_tools",
        "use_tool",
    }

    customer_tool = tools_by_name["customers_create"]
    assert customer_tool.is_predefined is True
    assert customer_tool.func is None
    assert customer_tool.ref == "api:stripe.customers_create"
    assert customer_tool.description == "Create a customer in Stripe."
    assert customer_tool.parameters["required"] == ["email"]

    assert tools_by_name["invoices_get"].description == "GET /v1/invoices/{invoice_id}"
    assert tools_by_name["invoices_get"].condition == billing_condition
    assert tools_by_name["invoices_void"].condition == billing_condition
    assert "payment_methods_list" not in tools_by_name

    assert [tool.name for tool in agent.discoverable_tools] == ["support_ticket_get"]
    assert agent.discoverable_tools[0].ref == "api:internal.support_ticket_get"
    assert agent.discoverable_tools[0].parameters["required"] == ["ticket_id"]


def test_api_spec_tools_without_local_registry_are_recorded_as_warnings(tmp_path):
    write_file(
        tmp_path / "agents" / "billing-assistant.yaml",
        """
        version: "1.0"
        name: billing-assistant
        type: llm
        model: openai/gpt-5.2
        description: "References cloud-managed API spec tools during local validation."
        system_prompt: "Use the generated API tools when available."
        tools:
          - api:stripe.customers_get
          - api:internal.users_*
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agent = loader.load_agent("billing-assistant")

    assert agent.tools == []
    assert loader._load_errors == []
    assert loader._api_spec_warnings == [
        "api:stripe.customers_get",
        "api:internal.users_*",
    ]


@pytest.mark.parametrize(
    ("tool_ref", "expected_error"),
    [
        ("api:stripe.refunds_*", "Wildcard 'api:stripe.refunds_*' matched no tools"),
    ],
)
def test_api_spec_tool_reference_errors_are_reported_with_actionable_messages(tmp_path, tool_ref, expected_error):
    write_file(
        tmp_path / "agents" / "billing-assistant.yaml",
        f"""
        version: "1.0"
        name: billing-assistant
        type: llm
        model: openai/gpt-5.2
        description: "Uses generated API tools for billing support."
        system_prompt: "Use the billing API when customer context is available."
        tools:
          - {tool_ref}
        """,
    )
    api_spec_tools = {
        "stripe": {
            "customers_get": {
                "method": "GET",
                "path": "/v1/customers/{{customer_id}}",
            },
            "invoices_get": {
                "method": "GET",
                "path": "/v1/invoices/{{invoice_id}}",
            },
        }
    }

    loader = ProjectLoader(str(tmp_path), api_spec_tools=api_spec_tools)
    agents = loader.load_agents()

    assert len(agents) == 1
    assert agents[0].config.name == "billing-assistant"
    assert agents[0].tools == []
    assert len(loader._load_errors) == 1
    assert expected_error in loader._load_errors[0]
    assert "billing-assistant" in loader._load_errors[0]


def test_connector_tool_refs_resolve_against_the_connector_type(tmp_path):
    write_file(tmp_path / "connectors" / "support-bot.yaml", "type: telegram\nconnection: support-bot\n")
    write_file(
        tmp_path / "agents" / "moderator.yaml",
        """
        version: "1.0"
        name: moderator
        model: openai/gpt-5.2
        description: Moderates the support chat.
        system_prompt: Keep the chat friendly.
        tools:
          - connector:support-bot.get_chat
          - connector:support-bot.delete_message: context.user.role == 'admin'
          - connector:helpdesk.get_issue
          - connector:ops-watch.rerun_run
        discoverable_tools:
          - connector:support-bot.get_chat_*
        approval:
          tools:
            - connector:support-bot.delete_message
        """,
    )

    loader = ProjectLoader(str(tmp_path), connector_types={"helpdesk": "jira", "ops-watch": "connic"})
    agent = loader.load_agent("moderator")

    assert loader._load_errors == []
    assert loader._connector_tool_warnings == []
    assert [(tool.name, tool.ref, tool.condition) for tool in agent.tools if tool.ref.startswith("connector:")] == [
        ("support-bot__get_chat", "connector:support-bot.get_chat", None),
        ("support-bot__delete_message", "connector:support-bot.delete_message", "context.user.role == 'admin'"),
        ("helpdesk__get_issue", "connector:helpdesk.get_issue", None),
        ("ops-watch__rerun_run", "connector:ops-watch.rerun_run", None),
    ]
    assert all(tool.is_predefined and tool.func is None for tool in agent.tools)
    assert [(tool.name, tool.ref) for tool in agent.discoverable_tools] == [
        ("support-bot__get_chat_administrators", "connector:support-bot.get_chat_administrators"),
        ("support-bot__get_chat_member", "connector:support-bot.get_chat_member"),
    ]
    assert agent.config.approval.tools == ["connector:support-bot.delete_message"]


def test_connector_tool_refs_to_keys_outside_connectors_are_kept_with_warnings(tmp_path):
    write_file(tmp_path / "connectors" / "alerts.yaml", "type: telegram\n")
    write_file(
        tmp_path / "agents" / "triage.yaml",
        """
        version: "1.0"
        name: triage
        model: openai/gpt-5.2
        description: Triages tickets from a dashboard connector.
        system_prompt: Triage the ticket.
        tools:
          - connector:helpdesk.any_operation
          - connector:helpdesk.get_*
          - connector:alerts.get_chat
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agent = loader.load_agent("triage")

    assert loader._load_errors == []
    assert [(tool.name, tool.ref) for tool in agent.tools] == [
        ("helpdesk__any_operation", "connector:helpdesk.any_operation"),
        ("helpdesk__get_*", "connector:helpdesk.get_*"),
        ("alerts__get_chat", "connector:alerts.get_chat"),
    ]
    assert loader._connector_tool_warnings == [
        "connector:helpdesk.any_operation: connector 'helpdesk' isn't in connectors/; the deploy checks it",
        "connector:helpdesk.get_*: connector 'helpdesk' isn't in connectors/; the deploy checks it",
    ]
    loader.load_connectors([agent])
    assert len(loader._load_errors) == 1
    assert loader._load_errors[0].startswith("Failed to load connector: connectors/alerts.yaml:")
    assert "telegram connectors need a connection" in loader._load_errors[0]


@pytest.mark.parametrize(
    ("environment", "dev", "deployed"),
    [("Production", False, True), ("Staging", False, False), ("dev-alice", True, True), (None, False, True)],
    ids=["listed", "not-listed", "dev-rules", "local-lint"],
)
def test_connector_tool_refs_resolve_only_to_files_deployed_to_the_environment(tmp_path, environment, dev, deployed):
    write_file(
        tmp_path / "connectors" / "support-bot.yaml",
        "type: telegram\nconnection: support-bot\nenvironments:\n  Production: {}\ndev: {}\n",
    )
    write_file(
        tmp_path / "agents" / "moderator.yaml",
        """
        version: "1.0"
        name: moderator
        model: openai/gpt-5.2
        description: Moderates the support chat.
        system_prompt: Keep the chat friendly.
        tools:
          - connector:support-bot.get_chat
        """,
    )

    loader = ProjectLoader(str(tmp_path), connector_types={}, environment=environment, dev=dev)
    agents = loader.load_agents()

    if deployed:
        assert loader._load_errors == []
        assert [tool.ref for tool in agents[0].tools] == ["connector:support-bot.get_chat"]
    else:
        assert agents[0].tools == []
        assert len(loader._load_errors) == 1
        assert "Connector 'support-bot' in connectors/support-bot.yaml isn't deployed to this environment" in (
            loader._load_errors[0]
        )


@pytest.mark.parametrize(
    ("tool_ref", "expected_error"),
    [
        ("connector:support-bot.send_invoice", "Tool 'send_invoice' not found in telegram connector 'support-bot'"),
        ("connector:support-bot.refund_*", "Wildcard 'connector:support-bot.refund_*' matched no tools"),
        ("connector:missing.get_chat", "Connector 'missing' not found in connectors/ or the environment"),
        (f"connector:{'a' * 56}.get_chat", f"The model sees this tool as '{'a' * 56}__get_chat', 66 characters (max: 64)"),
        # connic tools act in the connector's environment, so project-wide ones aren't among them.
        ("connector:ops-watch.list_budget_alerts", "Tool 'list_budget_alerts' not found in connic connector 'ops-watch'"),
    ],
)
def test_connector_tool_reference_errors_are_reported(tmp_path, tool_ref, expected_error):
    write_file(tmp_path / "connectors" / "support-bot.yaml", "type: telegram\nconnection: support-bot\n")
    write_file(
        tmp_path / "agents" / "moderator.yaml",
        f"""
        version: "1.0"
        name: moderator
        model: openai/gpt-5.2
        description: Moderates the support chat.
        system_prompt: Keep the chat friendly.
        tools:
          - {tool_ref}
        """,
    )

    loader = ProjectLoader(str(tmp_path), connector_types={"a" * 56: "telegram", "ops-watch": "connic"})
    agents = loader.load_agents()

    assert [agent.tools for agent in agents] == [[]]
    assert len(loader._load_errors) == 1
    assert expected_error in loader._load_errors[0]


def test_guardrail_config_loads_documented_support_baseline(tmp_path):
    write_file(
        tmp_path / "decisions" / "support-triage.yaml",
        """
        model: connic/decision-1
        questions:
          topic:
            classify: Which team owns this?
            options: {billing: Payment questions, product: Product questions}
          sensitive:
            check: Is there personal information?
        min_confidence: {sensitive: 0.75}
        on_uncertain: {sensitive: review}
        """,
    )
    write_file(
        tmp_path / "agents" / "support-agent.yaml",
        """
        version: "1.0"
        name: support-agent
        type: llm
        model: openai/gpt-5.2
        description: "Protects customer support conversations."
        system_prompt: "Answer account questions without exposing private data."
        tool_search: {rerank_model: connic/decision-1}
        guardrails:
          input:
            - type: prompt_injection
              mode: block
            - type: pii
              mode: redact
              config:
                entities: [email, phone, ssn]
            - type: custom
              name: validate-ticket-id
              mode: block
          output:
            - type: moderation
              mode: block
            - type: pii_leakage
              mode: redact
              config:
                entities: [ssn, credit_card, api_key]
            - type: system_prompt_leakage
              mode: warn
            - use: support-triage.sensitive
              mode: block
              on_rejection: rewrite
          tools:
            connector:mail.send_email:
              - use: support-triage.topic
                condition: param.recipient != context.owner
                when: value == 'billing'
                mode: review
        """,
    )

    write_file(
        tmp_path / "agents" / "route.yaml",
        """
        version: "1.0"
        name: route
        type: workflow
        description: Route support requests.
        steps:
          - decide: support-triage
            id: triage
            min_confidence: {topic: 0.9}
            on_uncertain: {topic: review}
          - agent: support-agent
            input: {request: original_input, topic: steps.triage.output.topic.value}
        """,
    )
    loader = ProjectLoader(str(tmp_path))
    agents = {agent.config.name: agent for agent in loader.load_agents()}
    assert loader._load_errors == []
    agent = agents["support-agent"]

    assert [(rule.type, rule.mode) for rule in agent.config.guardrails.input] == [
        ("prompt_injection", "block"),
        ("pii", "redact"),
        ("custom", "block"),
    ]
    assert agent.config.guardrails.input[1].config == {"entities": ["email", "phone", "ssn"]}
    assert agent.config.guardrails.input[2].name == "validate-ticket-id"
    assert [(rule.type, rule.mode) for rule in agent.config.guardrails.output] == [
        ("moderation", "block"),
        ("pii_leakage", "redact"),
        ("system_prompt_leakage", "warn"),
        ("decision", "block"),
    ]
    assert agent.config.tool_search.rerank_model == "connic/decision-1"
    sensitive = agent.config.guardrails.output[-1]
    assert (sensitive.min_confidence, sensitive.on_uncertain, sensitive.on_rejection) == (0.75, "review", "rewrite")
    assert agent.config.approval is not None
    definitions = loader.load_decisions()
    rule, = agent.config.guardrails.tools["connector:mail.send_email"]
    assert rule.on_rejection == "fail"
    assert rule.resolve_decision(definitions) == {
        "model": "connic/decision-1", "questions": {"answer": definitions["support-triage"]["questions"]["topic"]},
    }
    spec = resolve_decision_step(agents["route"].config.steps[0], definitions)
    assert spec["min_confidence"] == {"topic": 0.9, "sensitive": 0.75}
    assert spec["on_uncertain"] == {"topic": "review", "sensitive": "review"}
    assert definitions["support-triage"]["min_confidence"] == {"sensitive": 0.75}


def test_custom_guardrail_with_documented_hyphenated_name_is_loaded_and_cached(tmp_path):
    write_file(
        tmp_path / "guardrails" / "validate-ticket-id.py",
        r'''
        import re
        from connic import GuardrailResult


        def check(content: str, context: dict) -> GuardrailResult:
            """Require a support ticket identifier before account data is used."""
            prefix = context.get("ticket_prefix", "TICKET")
            if re.search(rf"{prefix}-\d{{4,8}}", content):
                return GuardrailResult(passed=True)
            return GuardrailResult(
                passed=False,
                message=f"Please include a valid {prefix} ticket ID.",
                details={"prefix": prefix},
            )
        ''',
    )
    write_file(
        tmp_path / "guardrails" / "_draft.py",
        """
        def check(content: str, context: dict) -> bool:
            return False
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    guardrail = loader.load_guardrail("validate-ticket-id")

    assert loader.discover_guardrails() == ["validate-ticket-id"]
    assert loader.load_guardrail("validate-ticket-id") is guardrail
    assert guardrail.name == "validate-ticket-id"
    assert guardrail.is_async is False

    passed = guardrail.check("Customer references CASE-12345", {"ticket_prefix": "CASE"})
    failed = guardrail.check("Customer cannot find their invoice.", {"ticket_prefix": "CASE"})

    assert passed.passed is True
    assert failed.passed is False
    assert failed.message == "Please include a valid CASE ticket ID."
    assert failed.details == {"prefix": "CASE"}


def test_async_custom_guardrail_is_detected_and_executable(tmp_path):
    write_file(
        tmp_path / "guardrails" / "check-user-permissions.py",
        """
        from connic import GuardrailResult


        async def check(content: str, context: dict) -> GuardrailResult:
            if context.get("plan") == "enterprise":
                return GuardrailResult(passed=True)
            return GuardrailResult(passed=False, message="Enterprise plan required.")
        """,
    )

    guardrail = ProjectLoader(str(tmp_path)).load_guardrail("check-user-permissions")

    assert guardrail.is_async is True
    result = asyncio.run(guardrail.check("Show restricted account data.", {"plan": "free"}))
    assert result.passed is False
    assert result.message == "Enterprise plan required."


@pytest.mark.parametrize(
    "name",
    ["../outside", r"nested\policy", "C:policy"],
)
def test_custom_guardrail_rejects_path_names_before_executing_module(tmp_path, name):
    if sys.platform == "win32" and ":" in name:
        pytest.skip("Windows drive syntax is exercised as a literal filename on POSIX")
    project_root = tmp_path / "project"
    (project_root / "guardrails").mkdir(parents=True)
    marker = tmp_path / "executed"
    if name == "absolute":
        name = str(tmp_path / "outside")
    write_file(
        project_root / "guardrails" / f"{name}.py",
        f"""
        from pathlib import Path

        Path({str(marker)!r}).write_text("executed")

        def check(content: str, context: dict) -> bool:
            return True
        """,
    )
    loader = ProjectLoader(str(project_root))

    guardrail = loader.load_guardrail(name)

    assert not marker.exists()
    assert guardrail is None
    assert loader.load_guardrail(name) is None
    assert len(loader._load_errors) == 1
    assert "must be a bare filename" in loader._load_errors[0]


@pytest.mark.parametrize("symlink_kind", ["file", "directory-inside-project"])
def test_custom_guardrail_rejects_symlinks_outside_guardrails_before_execution(tmp_path, symlink_kind):
    project_root = tmp_path / "project"
    project_root.mkdir()
    external_directory = project_root / "tools" if symlink_kind == "directory-inside-project" else tmp_path / "outside"
    external_file = external_directory / "policy.py"
    marker = tmp_path / "executed"
    write_file(
        external_file,
        f"""
        from pathlib import Path

        Path({str(marker)!r}).write_text("executed")

        def check(content: str, context: dict) -> bool:
            return True
        """,
    )
    guardrails_directory = project_root / "guardrails"
    try:
        if symlink_kind.startswith("directory"):
            guardrails_directory.symlink_to(external_directory, target_is_directory=True)
        else:
            guardrails_directory.mkdir()
            (guardrails_directory / "policy.py").symlink_to(external_file)
    except OSError:
        pytest.skip("symlinks not available in this environment")
    loader = ProjectLoader(str(project_root))

    guardrail = loader.load_guardrail("policy")

    assert not marker.exists()
    assert guardrail is None
    assert loader.load_guardrail("policy") is None
    assert len(loader._load_errors) == 1
    assert "must stay within" in loader._load_errors[0]


def test_invalid_guardrail_configuration_is_reported_with_agent_context(tmp_path):
    write_file(
        tmp_path / "agents" / "unsafe-agent.yaml",
        """
        version: "1.0"
        name: unsafe-agent
        type: llm
        model: openai/gpt-5.2
        description: "Invalid safety configuration."
        system_prompt: "Answer customer questions."
        guardrails:
          input:
            - type: prompt_injection
              mode: redact
          output:
            - type: custom
              mode: block
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    assert loader.load_agents() == []
    assert len(loader._load_errors) == 1
    assert "agents/unsafe-agent.yaml" in loader._load_errors[0]
    assert "Mode 'redact' is only supported for 'pii' and 'pii_leakage'" in loader._load_errors[0]


@pytest.mark.parametrize(
    ("guardrail_yaml", "expected_message"),
    [
        (
            """
            input:
              - type: custom
                mode: block
            """,
            "Custom guardrails require a 'name' field pointing to the guardrail file",
        ),
        (
            """
            output:
              - type: account_takeover
                mode: block
            """,
            "Unknown guardrail type 'account_takeover'",
        ),
        ("  input: [{use: missing.spam}]", "Unknown decision 'missing'"),
        ("  input: [{type: pii, check: Is it private}]", "Use a decision or a guardrail type"),
        ("  output: [{score: Safety, levels: [low, high]}]", "require a 'when' expression"),
        ("  tools: {billing.refund: [{mode: review, on_rejection: rewrite}]}", "guardrails.tools.on_rejection"),
        ("  output: [{check: Safety, when: result.valid}]", "unknown name 'result'"),
        ("  tools: {billing.refund: [{type: pii, mode: redact}]}", "cannot redact tool parameters"),
        ("  input: [{type: regex, model: connic/decision-1}]", "does not support a decision model"),
        ("  input: [{type: relevance, min_confidence: 0.9}]", "Confidence settings require a decision model"),
        ("  input: [{type: topic_restriction, model: connic/decision-1}]", "needs allowed_topics or blocked_topics"),
        ("  output: [{type: pii, mode: block, on_rejection: rewrite}]", "on_rejection requires a review"),
    ],
)
def test_invalid_custom_guardrail_rules_are_reported_with_agent_context(
    tmp_path,
    guardrail_yaml,
    expected_message,
):
    write_file(
        tmp_path / "agents" / "support-agent.yaml",
        f"""
        version: "1.0"
        name: support-agent
        type: llm
        model: openai/gpt-5.2
        description: "Invalid custom guardrail configuration."
        system_prompt: "Answer customer questions."
        guardrails:
        {guardrail_yaml}
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    assert loader.load_agents() == []
    assert len(loader._load_errors) == 1
    assert "agents/support-agent.yaml" in loader._load_errors[0]
    assert expected_message in loader._load_errors[0]


def test_guardrail_without_callable_check_is_reported(tmp_path):
    write_file(
        tmp_path / "guardrails" / "broken-policy.py",
        """
        check = "not callable"
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    assert loader.load_guardrail("broken-policy") is None
    assert loader._load_errors == [
        "Custom guardrail 'broken-policy': missing or non-callable 'check' function"
    ]


def test_missing_or_crashing_custom_guardrail_returns_none_without_poisoning_discovery(tmp_path):
    write_file(
        tmp_path / "guardrails" / "crashing-policy.py",
        """
        raise RuntimeError("missing vendor SDK")
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    assert loader.load_guardrail("missing-policy") is None
    assert loader.load_guardrail("crashing-policy") is None
    assert loader.discover_guardrails() == ["crashing-policy"]


# ---------------------------------------------------------------------------
# A/B test variant detection
# ---------------------------------------------------------------------------

def test_ab_test_variant_is_detected_when_base_agent_exists(tmp_path):
    write_file(
        tmp_path / "agents" / "support.yaml",
        """
        version: "1.0"
        name: support
        type: llm
        model: openai/gpt-5.2
        description: "Base support agent"
        system_prompt: "Help customers."
        """,
    )
    write_file(
        tmp_path / "agents" / "support-test-fast.yaml",
        """
        version: "1.0"
        name: support-test-fast
        type: llm
        model: openai/gpt-5.2
        description: "Fast variant of support"
        system_prompt: "Help customers quickly."
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agents = loader.load_agents()
    by_name = {a.config.name: a for a in agents}

    assert "support" in by_name
    assert "support-test-fast" in by_name
    assert by_name["support-test-fast"].config.is_test_variant is True
    assert by_name["support-test-fast"].config.base_agent_name == "support"
    assert by_name["support-test-fast"].config.test_name == "fast"
    assert by_name["support"].config.is_test_variant is False


def test_ab_test_variant_without_base_agent_is_a_load_error(tmp_path):
    write_file(
        tmp_path / "agents" / "orphan-test-v2.yaml",
        """
        version: "1.0"
        name: orphan-test-v2
        type: llm
        model: openai/gpt-5.2
        description: "Orphan variant"
        system_prompt: "No base."
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    loader.load_agents()
    assert any("orphan-test-v2" in e and "no matching base agent" in e for e in loader._load_errors)


# ---------------------------------------------------------------------------
# Tool agent type
# ---------------------------------------------------------------------------

def test_tool_agent_resolves_single_tool(tmp_path):
    write_file(
        tmp_path / "tools" / "notifier.py",
        """
        def send_email(payload: dict, context: dict | None = None) -> dict:
            \"\"\"Send an email notification.

            Args:
                payload: Trigger payload with to/subject/body fields.
                context: Run context.
            \"\"\"
            return {"to": payload["to"], "subject": payload["subject"], "body": payload["body"]}
        """,
    )
    write_file(
        tmp_path / "agents" / "email-sender.yaml",
        """
        version: "1.0"
        name: email-sender
        type: tool
        tool_name: notifier.send_email
        description: "Send an email"
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agent = loader.load_agent("email-sender")
    assert loader._load_errors == []
    assert len(agent.tools) == 1
    assert agent.tools[0].name == "send_email"
    assert agent.tools[0].is_async is False


@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        ("trigger_agent", "Predefined tool 'trigger_agent' is not allowed"),
    ],
)
def test_tool_agent_rejects_non_custom_tool_name(tmp_path, tool_name, expected):
    write_file(
        tmp_path / "agents" / "invalid-tool-agent.yaml",
        f"""
        version: "1.0"
        name: invalid-tool-agent
        type: tool
        tool_name: {tool_name}
        description: "Invalid tool agent"
        """,
    )

    loader = ProjectLoader(str(tmp_path), api_spec_tools={"billing": {"create_invoice": {}}})
    agents = loader.load_agents()

    assert len(agents) == 1
    assert any(expected in error for error in loader._load_errors)


@pytest.mark.parametrize("validation_only", [True])
@pytest.mark.parametrize(
    ("signature", "expected"),
    [
        ("to: str, subject: str", "must declare a 'payload' parameter"),
        ("payload: dict, to: str", "remove these parameters: to"),
    ],
)
def test_tool_agent_rejects_invalid_function_signature(
    tmp_path,
    signature,
    expected,
    validation_only,
):
    write_file(
        tmp_path / "tools" / "notifier.py",
        f"""
        def send_email({signature}) -> dict:
            return {{}}
        """,
    )
    write_file(
        tmp_path / "agents" / "email-sender.yaml",
        """
        version: "1.0"
        name: email-sender
        type: tool
        tool_name: notifier.send_email
        description: "Send an email"
        """,
    )

    loader = ProjectLoader(str(tmp_path), validation_only=validation_only)
    loader.load_agents()
    assert any(expected in error for error in loader._load_errors)


# ---------------------------------------------------------------------------
# Sequential agent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("workflow", [False, True])
def test_sequential_agents_reject_indirect_dependency_cycle(tmp_path, workflow):
    for name, dependency in (
        ("collect-order", "price-order"),
        ("price-order", "confirm-order"),
        ("confirm-order", "collect-order"),
    ):
        conditional = workflow and name == "confirm-order"
        chain = f"steps: [{{{dependency}: input.retry}}]" if conditional else f"agents: [{dependency}]"
        write_file(
            tmp_path / "agents" / f"{name}.yaml",
            f"""
            version: "1.0"
            name: {name}
            type: {"workflow" if conditional else "sequential"}
            description: "Run the {name} stage"
            {chain}
            """,
        )

    loader = ProjectLoader(str(tmp_path))
    loader.load_agents()

    kind = "Workflow" if workflow else "Sequential"
    assert loader._load_errors == [
        f"{kind} agent dependency cycle detected: collect-order -> price-order -> confirm-order -> collect-order"
    ]


@pytest.mark.parametrize("validation_only", [False])
def test_sequential_agents_allow_shared_dependency_dag(tmp_path, validation_only):
    for name in ("billing-workflow", "support-workflow"):
        write_file(
            tmp_path / "agents" / f"{name}.yaml",
            f"""
            version: "1.0"
            name: {name}
            type: sequential
            description: "Run the {name}"
            agents:
              - shared-enrichment
            """,
        )
    write_file(
        tmp_path / "agents" / "shared-enrichment.yaml",
        """
        version: "1.0"
        name: shared-enrichment
        type: sequential
        description: "Enrich data for multiple workflows"
        agents:
          - format-response
        """,
    )
    write_file(
        tmp_path / "agents" / "format-response.yaml",
        """
        version: "1.0"
        name: format-response
        type: llm
        model: openai/gpt-5.2
        description: "Format the final response"
        system_prompt: "Format the enriched data."
        """,
    )

    loader = ProjectLoader(str(tmp_path), validation_only=validation_only)
    agents = loader.load_agents()

    assert {agent.config.name for agent in agents} == {
        "billing-workflow",
        "support-workflow",
        "shared-enrichment",
        "format-response",
    }
    assert loader._load_errors == []


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------

def test_load_agents_raises_when_agents_dir_missing(tmp_path):
    loader = ProjectLoader(str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Agents directory not found"):
        loader.load_agents()


def test_duplicate_agent_names_across_files_are_reported(tmp_path):
    for subdir in ("a", "b"):
        write_file(
            tmp_path / "agents" / subdir / "agent.yaml",
            """
            version: "1.0"
            name: shared-name
            type: llm
            model: openai/gpt-5.2
            description: "Duplicate"
            system_prompt: "Hello."
            """,
        )

    loader = ProjectLoader(str(tmp_path))
    agents = loader.load_agents()
    assert len(agents) == 1
    assert any("duplicate agent name" in e for e in loader._load_errors)


def test_agent_discovery_skips_yaml_under_hidden_directory_segments(tmp_path):
    write_file(
        tmp_path / "agents" / "prod" / "agent.yaml",
        """
        version: "1.0"
        name: prod-agent
        type: llm
        model: openai/gpt-5.2
        description: "Production"
        system_prompt: "Hello."
        """,
    )
    write_file(
        tmp_path / "agents" / ".scratch" / "draft.yaml",
        """
        version: "1.0"
        name: should-not-load
        type: llm
        model: openai/gpt-5.2
        description: "Draft"
        system_prompt: "Hello."
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agents = loader.load_agents()

    assert len(agents) == 1
    assert agents[0].config.name == "prod-agent"
    assert not any("should-not-load" in e for e in loader._load_errors)


# ---------------------------------------------------------------------------
# Wildcard tool resolution
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("validation_only", [False])
@pytest.mark.parametrize("pattern,expected", [
    ("*_delete", {"db_delete", "retrieval_delete", "file_delete"}),
])
def test_predefined_wildcards_match_names(tmp_path, validation_only, pattern, expected):
    loader = ProjectLoader(str(tmp_path), validation_only=validation_only)

    tools = loader._resolve_tools(pattern)

    assert [tool.name for tool in tools] == sorted(expected)
    assert all(tool.is_predefined and tool.ref == tool.name for tool in tools)
    assert not loader._load_errors


def test_wildcard_no_matches_is_a_load_error(tmp_path):
    write_file(
        tmp_path / "tools" / "billing.py",
        """
        def create_invoice(customer: str) -> dict:
            return {}
        """,
    )
    write_file(
        tmp_path / "agents" / "biller.yaml",
        """
        version: "1.0"
        name: biller
        type: llm
        model: openai/gpt-5.2
        description: "Billing agent"
        system_prompt: "Handle billing."
        tools:
          - "billing.zzz_*"
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    loader.load_agents()
    assert any("matched no tools" in e for e in loader._load_errors)


def test_unmatched_predefined_wildcard_is_a_load_error(tmp_path):
    write_file(
        tmp_path / "agents" / "biller.yaml",
        """
        version: "1.0"
        name: biller
        type: llm
        model: openai/gpt-5.2
        description: "Billing agent"
        system_prompt: "Handle billing."
        tools:
          - "missing_predefined_*"
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agents = loader.load_agents()

    assert len(agents) == 1
    assert agents[0].tools == []
    assert any("Wildcard 'missing_predefined_*' matched no tools" in e for e in loader._load_errors)


# ---------------------------------------------------------------------------
# Invalid tool references
# ---------------------------------------------------------------------------

def test_imported_helper_function_is_not_exposed_as_project_tool(tmp_path):
    write_file(
        tmp_path / "tools" / "billing.py",
        """
        from math import sqrt


        def calculate_total(amount: float) -> float:
            return amount
        """,
    )
    write_file(
        tmp_path / "agents" / "bad.yaml",
        """
        version: "1.0"
        name: bad
        type: llm
        model: openai/gpt-5.2
        description: "Invalid imported tool reference"
        system_prompt: "Hello."
        tools:
          - billing.sqrt
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agents = loader.load_agents()
    assert len(agents) == 1
    assert agents[0].tools == []
    assert any("is not defined in module" in e for e in loader._load_errors)


# ---------------------------------------------------------------------------
# Conditional tool with bad syntax
# ---------------------------------------------------------------------------

def test_conditional_tool_with_invalid_syntax_raises(tmp_path):
    write_file(
        tmp_path / "agents" / "bad-cond.yaml",
        """
        version: "1.0"
        name: bad-cond
        type: llm
        model: openai/gpt-5.2
        description: "Bad condition"
        system_prompt: "Hello."
        tools:
          - trigger_agent: "context. == "
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agents = loader.load_agents()
    assert agents == []
    assert any("Invalid condition syntax" in e or "SyntaxError" in e for e in loader._load_errors)


# ---------------------------------------------------------------------------
# Schema loading and discovery
# ---------------------------------------------------------------------------

def test_load_schema_missing_type(tmp_path):
    write_file(tmp_path / "schemas" / "notype.json", '{"properties": {}}')
    loader = ProjectLoader(str(tmp_path))
    with pytest.raises(ValueError, match="must have a 'type' field"):
        loader._load_schema("notype")


@pytest.mark.parametrize(
    "name",
    ["../outside", r"nested\order", "C:order"],
)
def test_load_schema_rejects_path_names(tmp_path, name):
    if sys.platform == "win32" and ":" in name:
        pytest.skip("Windows drive syntax is exercised as a literal filename on POSIX")
    project_root = tmp_path / "project"
    if name == "absolute":
        name = str(tmp_path / "outside")
    write_file(project_root / "schemas" / f"{name}.json", '{"type": "object"}')
    loader = ProjectLoader(str(project_root))

    with pytest.raises(ValueError, match="must be a bare identifier"):
        loader._load_schema(name)


@pytest.mark.parametrize("symlink_kind", ["file", "directory-inside-project"])
def test_load_schema_rejects_symlink_escape(tmp_path, symlink_kind):
    project_root = tmp_path / "project"
    project_root.mkdir()
    external_directory = project_root / "schemas-sibling" if symlink_kind != "directory" else tmp_path / "outside"
    external_file = external_directory / "order.json"
    write_file(external_file, '{"type": "object"}')
    schemas_directory = project_root / "schemas"
    try:
        if symlink_kind.startswith("directory"):
            schemas_directory.symlink_to(external_directory, target_is_directory=True)
        else:
            schemas_directory.mkdir()
            (schemas_directory / "order.json").symlink_to(external_file)
    except OSError:
        pytest.skip("symlinks not available in this environment")
    loader = ProjectLoader(str(project_root))

    with pytest.raises(ValueError, match="outside|must stay within"):
        loader._load_schema("order")


@pytest.mark.parametrize(
    ("name", "schema"),
    [
        ("support-summary", None),
        ("support-summary", "{"),
        ("support-summary", '{"type": "object", "properties": {"reply": {"type": "text"}}}'),
        (".draft", '{"type": "object"}'),
    ],
    ids=["missing", "malformed-json", "invalid-property-type", "excluded-file"],
)
def test_invalid_output_schema_prevents_loading_an_unstructured_agent(tmp_path, name, schema):
    if schema is not None:
        write_file(tmp_path / "schemas" / f"{name}.json", schema)
    write_file(
        tmp_path / "agents" / "structured-agent.yaml",
        f"""
        version: "1.0"
        name: structured-agent
        type: llm
        model: openai/gpt-5.2
        description: "Agent intended to return structured data."
        system_prompt: "Return a structured support summary."
        output_schema: {name}
        """,
    )

    assert ProjectLoader(str(tmp_path)).load_agents() == []


# ---------------------------------------------------------------------------
# Middleware loading and discovery
# ---------------------------------------------------------------------------

def test_load_middleware_ignores_non_callable_hook_attributes(tmp_path):
    write_file(
        tmp_path / "middleware" / "support.py",
        """
        before = "disabled by configuration"

        def after(response, context):
            return response
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    middleware = loader.load_middleware("support")

    assert middleware is not None
    assert middleware.before is None
    assert middleware.after is not None
    assert loader.discover_middlewares() == {"support": ["after"]}


@pytest.mark.parametrize("validation_only", [True])
def test_load_middleware_with_only_cleanup(tmp_path, validation_only):
    write_file(
        tmp_path / "middleware" / "support.py",
        """
        async def cleanup(run, context):
            context["cleaned_up"] = run["status"]
        """,
    )

    loader = ProjectLoader(str(tmp_path), validation_only=validation_only)
    middleware = loader.load_middleware("support")

    assert middleware is not None
    assert middleware.before is None
    assert middleware.after is None
    assert middleware.cleanup is not None
    assert loader.discover_middlewares() == {"support": ["cleanup"]}


def test_load_middleware_import_failure_raises_and_discovery_logs_warning(tmp_path, capsys):
    write_file(
        tmp_path / "middleware" / "support.py",
        """
        raise RuntimeError("missing CRM SDK")
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    with pytest.raises(RuntimeError, match="missing CRM SDK"):
        loader.load_middleware("support")
    assert loader.discover_middlewares() == {}
    assert "Failed to load middleware for support" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Tool hooks loading and discovery
# ---------------------------------------------------------------------------

def test_load_tool_hooks_ignores_non_callable_hook_attributes(tmp_path):
    write_file(
        tmp_path / "hooks" / "billing.py",
        """
        before = {"disabled": True}

        def after(tool_name, params, result, context):
            return result
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    hook = loader.load_tool_hooks("billing")

    assert hook is not None
    assert hook.before is None
    assert hook.after is not None
    assert loader.discover_tool_hooks() == {"billing": ["after"]}


def test_load_tool_hooks_import_failure_raises_and_discovery_logs_warning(tmp_path, capsys):
    write_file(
        tmp_path / "hooks" / "billing.py",
        """
        raise RuntimeError("missing audit SDK")
        """,
    )

    loader = ProjectLoader(str(tmp_path))

    with pytest.raises(RuntimeError, match="missing audit SDK"):
        loader.load_tool_hooks("billing")
    assert loader.discover_tool_hooks() == {}
    assert "Failed to load tool hooks for billing" in capsys.readouterr().out


def test_middleware_hooks_and_guardrails_import_project_helpers_without_tools(tmp_path, capsys):
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        type: llm
        model: openai/gpt-5.2
        description: "Answers support questions without Python tools."
        system_prompt: "Answer the customer."
        """,
    )
    write_file(tmp_path / "hooks" / "_shared.py", '''REDACTED = "[redacted]"''')
    write_file(tmp_path / "middleware" / "_common.py", '''GREETING = "Hello"''')
    write_file(tmp_path / "tools" / "_helpers.py", '''SIGNATURE = "-- support"''')
    write_file(
        tmp_path / "middleware" / "assistant.py",
        """
        from hooks._shared import REDACTED
        from middleware._common import GREETING
        from tools._helpers import SIGNATURE


        def after(response, context):
            return f"{GREETING} {response} {REDACTED} {SIGNATURE}"
        """,
    )
    write_file(
        tmp_path / "hooks" / "assistant.py",
        """
        from hooks._shared import REDACTED
        from middleware._common import GREETING
        from tools._helpers import SIGNATURE


        def after(tool_name, params, result, context):
            return [GREETING, REDACTED, SIGNATURE]
        """,
    )
    write_file(
        tmp_path / "guardrails" / "policy.py",
        """
        from hooks._shared import REDACTED


        def check(content: str, context: dict) -> bool:
            return REDACTED not in content
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    loader.load_agents()
    middleware = loader.load_middleware("assistant")
    hook = loader.load_tool_hooks("assistant")
    guardrail = loader.load_guardrail("policy")

    assert "Warning" not in capsys.readouterr().out
    assert middleware.after("hi", {}) == "Hello hi [redacted] -- support"
    assert hook.after("lookup", {}, None, {}) == ["Hello", "[redacted]", "-- support"]
    assert guardrail.check("[redacted]", {}) is False


def test_middleware_and_hook_helpers_stay_isolated_between_projects(tmp_path):
    loaders = {}
    for project_name in ("first", "second"):
        project_root = tmp_path / f"{project_name}-project"
        write_file(project_root / "middleware" / "_common.py", f'''PROJECT_NAME = "{project_name}"''')
        write_file(project_root / "hooks" / "_shared.py", f'''PROJECT_NAME = "{project_name}"''')
        write_file(
            project_root / "middleware" / "assistant.py",
            """
            from middleware._common import PROJECT_NAME


            def after(response, context):
                return PROJECT_NAME
            """,
        )
        write_file(
            project_root / "hooks" / "assistant.py",
            """
            from hooks._shared import PROJECT_NAME


            def after(tool_name, params, result, context):
                return PROJECT_NAME
            """,
        )
        loaders[project_name] = ProjectLoader(str(project_root))

    first_middleware = loaders["first"].load_middleware("assistant")
    second_middleware = loaders["second"].load_middleware("assistant")
    second_hook = loaders["second"].load_tool_hooks("assistant")
    first_hook = loaders["first"].load_tool_hooks("assistant")

    assert first_middleware.after("", {}) == "first"
    assert second_middleware.after("", {}) == "second"
    assert second_hook.after("lookup", {}, None, {}) == "second"
    assert first_hook.after("lookup", {}, None, {}) == "first"


# ---------------------------------------------------------------------------
# discover_tools
# ---------------------------------------------------------------------------

def test_discover_tools_skips_hidden_directories_and_private_modules(tmp_path):
    write_file(
        tmp_path / "tools" / "public.py",
        """
        def lookup_customer(customer_id: str) -> dict:
            return {"customer_id": customer_id}
        """,
    )
    write_file(
        tmp_path / "tools" / "_draft.py",
        """
        def should_not_load() -> dict:
            return {}
        """,
    )
    write_file(
        tmp_path / "tools" / ".scratch" / "debug.py",
        """
        def should_not_load() -> dict:
            return {}
        """,
    )

    tools = ProjectLoader(str(tmp_path)).discover_tools()

    assert tools == {"public": ["lookup_customer"]}


def test_load_agents_scans_tools_directory_once(tmp_path, monkeypatch):
    write_file(
        tmp_path / "tools" / "billing.py",
        """
        def create_invoice(amount: int) -> dict:
            return {"amount": amount}

        def refund(invoice_id: str) -> dict:
            return {"invoice_id": invoice_id}
        """,
    )
    write_file(
        tmp_path / "tools" / "crm" / "contacts.py",
        """
        def find_contact(email: str) -> dict:
            return {"email": email}
        """,
    )
    for name in ("sales", "support"):
        write_file(
            tmp_path / "agents" / f"{name}.yaml",
            f"""
            version: "1.0"
            name: {name}
            type: llm
            model: openai/gpt-5.2
            description: "Customer agent"
            system_prompt: "Help the customer."
            tools:
              - billing.create_invoice
              - billing.refund
              - crm.contacts.find_contact
            """,
        )
    scans = []
    rglob = Path.rglob

    def counting_rglob(self, *args, **kwargs):
        scans.append(self)
        return rglob(self, *args, **kwargs)

    monkeypatch.setattr(Path, "rglob", counting_rglob)
    loader = ProjectLoader(str(tmp_path), validation_only=True)

    agents = loader.load_agents()

    assert loader._load_errors == []
    assert [[tool.name for tool in agent.tools] for agent in agents] == [
        ["create_invoice", "refund", "find_contact"],
        ["create_invoice", "refund", "find_contact"],
    ]
    assert scans.count(loader.tools_dir) == 1


# ---------------------------------------------------------------------------
# _type_to_schema – generic types
# ---------------------------------------------------------------------------

def test_type_to_schema_optional():
    loader = ProjectLoader("/tmp")
    schema = loader._type_to_schema(Optional[str])
    assert schema["type"] == "string"


def test_type_to_schema_union_non_optional():
    loader = ProjectLoader("/tmp")
    schema = loader._type_to_schema(Union[str, int, None])
    assert schema == {"anyOf": [{"type": "string"}, {"type": "integer"}]}


def test_type_to_schema_unknown_type():
    class Connection:
        pass

    loader = ProjectLoader("/tmp")
    schema = loader._type_to_schema(Connection)
    assert schema["type"] == "string"


class _PartnerOrigin(BaseModel):
    address: str = Field(description="Street address")
    latitude: Optional[float] = None


class _PartnerFilters(BaseModel):
    origin: _PartnerOrigin
    max_results: int = 5


class _TreeNode(BaseModel):
    name: str
    children: List["_TreeNode"] = []


_ORIGIN_SCHEMA = {
    "type": "object",
    "title": "_PartnerOrigin",
    "properties": {
        "address": {"type": "string", "title": "Address", "description": "Street address"},
        "latitude": {"anyOf": [{"type": "number"}, {"type": "null"}], "default": None, "title": "Latitude"},
    },
    "required": ["address"],
}


@pytest.mark.parametrize(
    ("annotation", "expected"),
    [
        (
            _PartnerFilters,
            {
                "type": "object",
                "title": "_PartnerFilters",
                "properties": {
                    "origin": _ORIGIN_SCHEMA,
                    "max_results": {"type": "integer", "default": 5, "title": "Max Results"},
                },
                "required": ["origin"],
            },
        ),
        (List[_PartnerOrigin], {"type": "array", "items": _ORIGIN_SCHEMA}),
        (
            _TreeNode,
            {
                "type": "object",
                "title": "_TreeNode",
                "properties": {
                    "name": {"type": "string", "title": "Name"},
                    "children": {"type": "array", "items": {"type": "object"}, "default": [], "title": "Children"},
                },
                "required": ["name"],
            },
        ),
        (Dict[str, Any], {"type": "object", "additionalProperties": {}}),
    ],
    ids=["nested-model", "list-of-models", "recursive-model", "dict-of-any"],
)
def test_type_to_schema_describes_structured_types(annotation, expected):
    assert ProjectLoader("/tmp")._type_to_schema(annotation) == expected


# ---------------------------------------------------------------------------
# _parse_docstring_params
# ---------------------------------------------------------------------------

def test_parse_docstring_params_google_style():
    loader = ProjectLoader("/tmp")
    doc = """Do something.

    Args:
        name: The user's name.
        age (int): User age in years.
            This is a multi-line description.

    Returns:
        dict: result
    """
    params = loader._parse_docstring_params(doc)
    assert params["name"] == "The user's name."
    assert "User age" in params["age"]
    assert "multi-line" in params["age"]


# ---------------------------------------------------------------------------
# output_schema for non-LLM agent prints warning
# ---------------------------------------------------------------------------

def test_output_schema_on_tool_agent_prints_warning(tmp_path, capsys):
    write_file(
        tmp_path / "schemas" / "out.json",
        '{"type": "object", "properties": {}}',
    )
    write_file(
        tmp_path / "tools" / "echo.py",
        """
        def echo(payload: dict) -> dict:
            return payload
        """,
    )
    write_file(
        tmp_path / "agents" / "tool-with-schema.yaml",
        """
        version: "1.0"
        name: tool-with-schema
        type: tool
        tool_name: echo.echo
        description: "Tool agent with output schema"
        output_schema: out
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("tool-with-schema")
    assert agent.config.output_schema_dict is None
    captured = capsys.readouterr()
    assert "only supported for LLM agents" in captured.out


# ---------------------------------------------------------------------------
# Database config – advanced dict format with per-collection overrides
# ---------------------------------------------------------------------------

def test_database_advanced_dict_format(tmp_path):
    write_file(
        tmp_path / "agents" / "db-agent.yaml",
        """
        version: "1.0"
        name: db-agent
        type: llm
        model: openai/gpt-5.2
        description: "Agent with advanced DB config"
        system_prompt: "Query data."
        database:
          prevent_delete: true
          collections:
            orders:
              prevent_write: true
            logs:
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("db-agent")
    assert agent.config.database.collections["orders"].prevent_write is True
    assert agent.config.database.collections["logs"].prevent_write is None


# ---------------------------------------------------------------------------
# Retrieval config – advanced dict format
# ---------------------------------------------------------------------------

def test_retrieval_advanced_dict_format(tmp_path):
    write_file(
        tmp_path / "agents" / "retrieval-agent.yaml",
        """
        version: "1.0"
        name: retrieval-agent
        type: llm
        model: openai/gpt-5.2
        description: "Agent with advanced retrieval config"
        system_prompt: "Search indexed content."
        retrieval:
          prevent_delete: true
          namespaces:
            policies:
              prevent_write: true
            faq:
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("retrieval-agent")
    assert agent.config.retrieval.namespaces["policies"].prevent_write is True
    assert agent.config.retrieval.namespaces["faq"].prevent_write is None


def test_files_access_config_accepts_lists_and_per_folder_overrides(tmp_path):
    write_file(
        tmp_path / "agents" / "files-agent.yaml",
        """
        version: "1.0"
        name: files-agent
        type: llm
        model: openai/gpt-5.2
        description: "Agent with file access config"
        system_prompt: "Work with files."
        session:
          key: context.user_id
        tools:
          - file_list
          - file_read
          - file_write
          - file_update
          - file_delete
        files:
          session_only: true
          prevent_delete: true
          folders:
            /uploads/: {}
            templates:
              session_only: false
              prevent_write: true
        """,
    )
    write_file(
        tmp_path / "agents" / "list-agent.yaml",
        """
        version: "1.0"
        name: list-agent
        type: llm
        model: openai/gpt-5.2
        description: "Agent with flat folder list"
        system_prompt: "Work with files."
        files:
          folders: [exports]
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    files = loader.load_agent("files-agent").config.files
    assert files.session_only is True and files.prevent_delete is True
    assert list(files.folders) == ["uploads", "templates"]
    assert files.folders["templates"].session_only is False
    assert files.folders["templates"].prevent_write is True
    assert files.folders["uploads"].prevent_write is None
    assert list(loader.load_agent("list-agent").config.files.folders) == ["exports"]


@pytest.mark.parametrize("files_yaml", [
    "files:\n  session_only: true",
    "files:\n  folders:\n    uploads:\n      session_only: true",
])
def test_files_session_only_requires_session(tmp_path, files_yaml):
    write_file(
        tmp_path / "agents" / "files-agent.yaml",
        """
        version: "1.0"
        name: files-agent
        type: llm
        model: openai/gpt-5.2
        description: "Agent with file access config"
        system_prompt: "Work with files."
        """ + files_yaml.replace("\n", "\n        "),
    )

    loader = ProjectLoader(str(tmp_path))
    assert loader.load_agents() == []
    assert any("files.session_only requires session" in error for error in loader._load_errors)


def test_files_access_config_rejects_parent_folder_references(tmp_path):
    write_file(
        tmp_path / "agents" / "files-agent.yaml",
        """
        version: "1.0"
        name: files-agent
        type: llm
        model: openai/gpt-5.2
        description: "Agent with file access config"
        system_prompt: "Work with files."
        files:
          folders: ["../secrets"]
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    assert loader.load_agents() == []
    assert any("Invalid files folder" in error for error in loader._load_errors)


def test_legacy_knowledge_access_key_loads_into_retrieval_config(tmp_path):
    write_file(
        tmp_path / "agents" / "legacy-agent.yaml",
        """
        version: "1.0"
        name: legacy-agent
        type: llm
        model: openai/gpt-5.2
        description: "Agent using an existing access config"
        system_prompt: "Search indexed content."
        knowledge:
          prevent_delete: true
          namespaces:
            - policies
        """,
    )

    config = ProjectLoader(str(tmp_path)).load_agent("legacy-agent").config

    assert config.retrieval.prevent_delete is True
    assert list(config.retrieval.namespaces) == ["policies"]
    assert "knowledge" not in config.model_dump()


# ---------------------------------------------------------------------------
# _parse_tool_entry edge cases
# ---------------------------------------------------------------------------

def test_parse_tool_entry_dict_with_multiple_keys_raises(tmp_path):
    loader = ProjectLoader(str(tmp_path))
    with pytest.raises(ValueError, match="exactly one key"):
        loader._parse_tool_entry({"a": "cond1", "b": "cond2"}, "tool")


# ---------------------------------------------------------------------------
# Cascading _defaults.yaml
# ---------------------------------------------------------------------------

def test_deeper_defaults_override_shallower_scalars(tmp_path):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        version: "1.0"
        type: llm
        model: openai/gpt-5.2
        temperature: 0.4
        system_prompt: "Inherited prompt."
        """,
    )
    write_file(
        tmp_path / "agents" / "process" / "_defaults.yaml",
        """
        version: "1.0"
        model: anthropic/claude-sonnet-4-6
        """,
    )
    write_file(
        tmp_path / "agents" / "process" / "ingest" / "loader.yaml",
        """
        version: "1.0"
        name: loader
        description: "Inherits root temperature and process model."
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("loader")

    assert agent.config.model == "anthropic/claude-sonnet-4-6"
    assert agent.config.temperature == 0.4


def test_runtime_control_defaults_are_inherited(tmp_path):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        version: "1.0"
        type: llm
        model: openai/gpt-5.2
        system_prompt: "Default support prompt."
        retry_options:
          attempts: 4
          attempt_timeout: 90.5
          initial_delay: 2
          max_delay: 20
          rerun_middleware: true
        guardrails:
          run_after_on_block: false
          input:
            - type: prompt_injection
              mode: block
        database:
          prevent_delete: true
          collections:
            - customers
            - invoices
        """,
    )
    write_file(
        tmp_path / "agents" / "support-agent.yaml",
        """
        version: "1.0"
        name: support-agent
        description: "Inherits runtime controls used by every support agent."
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("support-agent")

    assert agent.config.retry_options.attempts == 4
    assert agent.config.retry_options.attempt_timeout == 90.5
    assert agent.config.retry_options.initial_delay == 2
    assert agent.config.retry_options.max_delay == 20
    assert agent.config.retry_options.rerun_middleware is True
    assert agent.config.guardrails.run_after_on_block is False
    assert [rule.type for rule in agent.config.guardrails.input] == ["prompt_injection"]
    assert set(agent.config.database.collections) == {"customers", "invoices"}
    assert agent.config.database.collections["customers"].prevent_delete is None


def test_agent_retry_override_preserves_sibling_defaults(tmp_path):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        version: "1.0"
        type: llm
        model: openai/gpt-5.2
        system_prompt: "Default prompt."
        retry_options:
          attempts: 5
          attempt_timeout: 60
          initial_delay: 2
          max_delay: 30
        """,
    )
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        description: "Overrides one nested retry field."
        retry_options:
          attempt_timeout: 90
          max_delay: 45
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("assistant")

    assert agent.config.retry_options.attempts == 5
    assert agent.config.retry_options.attempt_timeout == 90
    assert agent.config.retry_options.initial_delay == 2
    assert agent.config.retry_options.max_delay == 45


def test_tool_list_concat_with_dedup_by_ref(tmp_path):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        version: "1.0"
        type: llm
        model: openai/gpt-5.2
        system_prompt: "Default prompt."
        tools:
          - web_search
          - db_find
        """,
    )
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        description: "Adds and re-declares tools."
        tools:
          - db_insert
          - db_find: param.collection == "public"
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("assistant")

    tool_names = [t.name for t in agent.tools]
    # web_search inherited; db_find re-declared (so dropped from base, added by overlay with condition);
    # db_insert added by overlay.
    assert tool_names == ["web_search", "db_insert", "db_find"]
    db_find = next(t for t in agent.tools if t.name == "db_find")
    assert db_find.condition == 'param.collection == "public"'


def test_approval_inputs_load_and_override_defaults_by_tool_ref(tmp_path):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        approval:
          tools:
            - auth.just_needs_approval
            - billing.refund: param.amount > 50
          inputs:
            - get_mfa:
                prompt: Request an MFA code.
                label: Default MFA label
                sensitive: true
                params:
                  - reason: str
            - get_details:
                prompt: Request missing details.
                label: Additional details
                params:
                  - account_email: str
          timeout: 300
        """,
    )
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        description: Collect human input.
        model: openai/gpt-5.2
        system_prompt: Collect human input when needed.
        approval:
          inputs:
            - get_mfa:
                prompt: Request the current MFA code.
                label: MFA code
                sensitive: true
                params:
                  - account_email: str
            - get_name:
                prompt: Ask for the customer name.
                label: Customer name
        """,
    )

    approval = ProjectLoader(str(tmp_path)).load_agent("assistant").config.approval

    assert approval.timeout == 300
    assert approval.tools == [
        "auth.just_needs_approval",
        {"billing.refund": "param.amount > 50"},
    ]
    assert approval.inputs == [
        {"get_details": ApprovalInput(prompt="Request missing details.", label="Additional details", params=[{"account_email": "str"}])},
        {"get_mfa": ApprovalInput(prompt="Request the current MFA code.", label="MFA code", sensitive=True, params=[{"account_email": "str"}])},
        {"get_name": ApprovalInput(prompt="Ask for the customer name.", label="Customer name")},
    ]


def test_mcp_servers_dedup_by_name(tmp_path):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        version: "1.0"
        type: llm
        model: openai/gpt-5.2
        system_prompt: "Default prompt."
        mcp_servers:
          - name: shared
            url: https://mcp.example.com/shared
          - name: kept
            url: https://mcp.example.com/kept
        """,
    )
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        description: "Overrides shared MCP server URL."
        mcp_servers:
          - name: shared
            url: https://mcp.example.com/shared-override
          - name: extra
            url: https://mcp.example.com/extra
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("assistant")

    by_name = {s.name: s for s in agent.config.mcp_servers}
    assert set(by_name) == {"shared", "kept", "extra"}
    assert by_name["shared"].url == "https://mcp.example.com/shared-override"


def test_guardrail_defaults_preserve_unnamed_rules_and_override_named_rules(tmp_path):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        version: "1.0"
        type: llm
        model:
          - openai/gpt-5.2: context.premium
          - openai/gpt-4o
        system_prompt: "Default support prompt."
        guardrails:
          input:
            - type: prompt_injection
              mode: block
            - type: custom
              name: validate-ticket-id
              mode: block
          tools:
            billing.refund:
              - condition: param.amount > 500
                mode: review
        """,
    )
    write_file(
        tmp_path / "agents" / "support-agent.yaml",
        """
        version: "1.0"
        name: support-agent
        description: "Handles customer support requests."
        guardrails:
          input:
            - type: custom
              name: validate-ticket-id
              mode: warn
            - type: pii
              mode: redact
              entities: [phone]
          tools:
            billing.refund:
              - check: Is the refund outside the return period?
                mode: warn
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("support-agent")

    assert [(rule.type, rule.name, rule.mode) for rule in agent.config.guardrails.input] == [
        ("prompt_injection", None, "block"),
        ("custom", "validate-ticket-id", "warn"),
        ("pii", None, "redact"),
    ]
    assert agent.config.guardrails.input[-1].config == {"entities": ["phone"]}
    assert agent.config.model == [{"openai/gpt-5.2": "context.premium"}, "openai/gpt-4o"]
    assert [rule.mode for rule in agent.config.guardrails.tools["billing.refund"]] == ["review", "warn"]


def test_defaults_with_agent_identity_fields_is_load_error(tmp_path):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        version: "1.0"
        name: should-not-be-here
        type: llm
        model: openai/gpt-5.2
        """,
    )
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        description: "Defaults file is broken."
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agents = loader.load_agents()

    assert agents == []
    assert len(loader._load_errors) == 1
    err = loader._load_errors[0]
    assert "agents/_defaults.yaml" in err
    assert "agent-identity fields" in err
    assert "name" in err


def test_defaults_apply_across_multiple_agents_in_same_dir(tmp_path):
    write_file(
        tmp_path / "agents" / "process" / "_defaults.yaml",
        """
        version: "1.0"
        type: llm
        model: openai/gpt-5.2
        system_prompt: "Default prompt."
        """,
    )
    write_file(
        tmp_path / "agents" / "process" / "a.yaml",
        """
        version: "1.0"
        name: process-a
        description: "Agent A."
        """,
    )
    write_file(
        tmp_path / "agents" / "process" / "b.yaml",
        """
        version: "1.0"
        name: process-b
        description: "Agent B."
        """,
    )

    loader = ProjectLoader(str(tmp_path))
    agents = {a.config.name: a for a in loader.load_agents()}

    assert agents["process-a"].config.model == "openai/gpt-5.2"
    assert agents["process-b"].config.model == "openai/gpt-5.2"
    assert loader._load_errors == []


@pytest.mark.parametrize(
    ("agent_type", "list_key", "expected"),
    [("sequential", "agents", ["first", "shared", "last"]), ("workflow", "steps", ["shared", "last"])],
)
def test_inherited_agents_list_extends_sequential_agents_and_not_workflow_steps(tmp_path, agent_type, list_key, expected):
    write_file(
        tmp_path / "agents" / "_defaults.yaml",
        """
        version: "1.0"
        type: sequential
        agents:
          - first
          - shared
        """,
    )
    write_file(
        tmp_path / "agents" / "pipeline.yaml",
        f"""
        version: "1.0"
        name: pipeline
        type: {agent_type}
        description: "Pipeline appends to defaults."
        {list_key}:
          - shared
          - last
        """,
    )

    agent = ProjectLoader(str(tmp_path)).load_agent("pipeline")

    assert agent.config.agents == expected


@pytest.mark.parametrize("validation_only", [False, True])
@pytest.mark.parametrize("function_count", [199, 200])
def test_tool_limit_counts_module_functions_and_approval_inputs(tmp_path, validation_only, function_count):
    functions = "\n".join(
        f"{'async ' if index % 2 else ''}def tool_{index}():\n    return {index}\n"
        for index in range(function_count)
    )
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "bulk.py").write_text(
        f"from json import dumps\n\n\ndef _private():\n    return None\n\n\n{functions}"
    )
    write_file(
        tmp_path / "agents" / "assistant.yaml",
        """
        version: "1.0"
        name: assistant
        model: openai/gpt-5.2
        description: Uses many tools.
        system_prompt: Use the tools.
        tools:
          - bulk.*
        approval:
          inputs:
            - get_mfa:
                prompt: Request an MFA code.
                label: MFA code
        """,
    )

    loader = ProjectLoader(str(tmp_path), validation_only=validation_only)
    loader.load_agents()

    if function_count == 199:
        assert loader._load_errors == []
    else:
        assert loader._load_errors == [
            "Agent 'assistant' exceeds tools limit: 201 tools configured (max: 200)"
        ]


@pytest.mark.parametrize(
    ("extra_yaml", "expected_error"),
    [
        (
            "database:\n  collections: [orders, Invoices]\n",
            "Agent 'assistant' database.collections: invalid collection name 'Invoices'",
        ),
        (
            "database:\n  collections: [" + ", ".join(f"c{index}" for index in range(101)) + "]\n",
            "Agent 'assistant' database.collections has too many entries: 101 (max: 100)",
        ),
        (
            "retrieval:\n  namespaces: [" + ", ".join(f"n{index}" for index in range(101)) + "]\n",
            "Agent 'assistant' retrieval.namespaces has too many entries: 101 (max: 100)",
        ),
        (
            "retrieval:\n  namespaces: [faq, ' ']\n",
            "Agent 'assistant' retrieval.namespaces contains an invalid entry",
        ),
        (
            "access:\n  database:\n" + "".join(f"    c{index}: {{read: true}}\n" for index in range(101)),
            "Agent 'assistant' access.database has too many entries: 101 (max: 100)",
        ),
        (
            "tools: [db_find]\naccess:\n  files:\n    '*': {read: true}\n",
            "Agent 'assistant' uses db_find, but access has no database rules, so every call would be denied",
        ),
        (
            "tools: [query_knowledge]\naccess:\n  database:\n    '*': {read: true}\n",
            "Agent 'assistant' uses query_knowledge, but access has no retrieval rules",
        ),
        (
            "tools: [web_browser_download]\naccess:\n  database:\n    '*': {read: true}\n",
            "Agent 'assistant' uses web_browser_download, but access has no files rules",
        ),
    ],
)
def test_agent_limits_are_load_errors(tmp_path, extra_yaml, expected_error):
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents" / "assistant.yaml").write_text(
        'version: "1.0"\n'
        "name: assistant\n"
        "model: openai/gpt-5.2\n"
        "description: Checks limits.\n"
        "system_prompt: Answer.\n"
        + extra_yaml
    )

    loader = ProjectLoader(str(tmp_path), validation_only=True)
    loader.load_agents()

    assert len(loader._load_errors) == 1
    assert loader._load_errors[0].startswith(expected_error)


def test_concurrency_on_sequential_agent_is_a_load_error(tmp_path):
    write_file(
        tmp_path / "agents" / "step.yaml",
        """
        version: "1.0"
        name: step
        model: openai/gpt-5.2
        description: One step.
        system_prompt: Answer.
        """,
    )
    write_file(
        tmp_path / "agents" / "pipeline.yaml",
        """
        version: "1.0"
        name: pipeline
        type: sequential
        description: Runs the step.
        agents:
          - step
        concurrency:
          key: customer_id
        """,
    )

    loader = ProjectLoader(str(tmp_path), validation_only=True)
    loader.load_agents()

    assert loader._load_errors == ["Agent 'pipeline' concurrency rules are not supported on sequential agents"]
