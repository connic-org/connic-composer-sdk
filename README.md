# connic composer SDK

<div align="center">

Build connic agents in code.

Define agents in YAML, extend them with Python, test them with hot reload against connic cloud, and deploy them to connic-managed environments.

[![PyPI version](https://img.shields.io/pypi/v/connic-composer-sdk.svg)](https://pypi.org/project/connic-composer-sdk/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Documentation](https://connic.co/docs/v1/build/project-structure) • [Quickstart](https://connic.co/docs/v1/quickstart) • [Coding Agent Setup](https://connic.co/docs/v1/ai-agent-setup) • [Agent Templates](https://connic.co/marketplace/agent-templates) • [Dashboard](https://connic.co/projects)

</div>

---

## What It Is

`connic-composer-sdk` is the Python SDK and CLI for connic's code-first agent workflow.

Use it to:

- define agents in YAML
- write custom tools as plain Python functions
- add middleware, schemas, sessions, retries, concurrency, and guardrails
- connect MCP servers and use connic's predefined tools
- validate projects locally before uploading anything
- run hot-reload test sessions in isolated cloud environments
- deploy to connic from the CLI or through a connected Git repository

## Installation

```bash
pip install connic-composer-sdk
```

Requires Python 3.11 or newer.

## Quick Start

```bash
# Create a new project
connic init my-agents --skill
cd my-agents

# Authenticate this project with connic
connic login

# Validate the project locally
connic lint

# Start a hot-reload dev session in connic cloud
connic dev

# Run declarative test suites against an environment
connic test
```

The default scaffold is intentionally minimal. If you want a starter project with working examples, use templates:

```bash
connic init my-agents --templates=invoice,customer-support --skill
```

Browse available templates at [connic.co/marketplace/agent-templates](https://connic.co/marketplace/agent-templates).

The optional `--skill` flag installs the connic AI coding-agent skill into both `.agents/skills/connic` and `.claude/skills/connic` so supported coding agents can use the connic project layout, YAML fields, CLI flags, connector patterns, and best practices while editing your repo. For an existing project, run:

```bash
connic skill
```

In an interactive terminal, both commands detect Codex and Claude Code and ask whether to install the full connic plugin for each detected client. The plugin bundles the same skill with connic MCP. Declining leaves the project-local skill installation unchanged. See [Coding agent setup](https://connic.co/docs/v1/ai-agent-setup) for manual and client-specific paths.

The CLI checks for SDK, project skill, Codex plugin, and Claude Code plugin updates when commands run. It checks every installed Claude Code scope separately. To check without updating, including from an AI coding-agent session, run:

```bash
connic update --check
```

`connic update --skill` updates only the project skill copies and client plugins that are already installed; it does not add missing integrations.

## Example Project

```text
my-agents/
├── agents/
│   ├── _defaults.yaml          # optional — shared defaults for every agent
│   └── support-assistant.yaml
├── tools/
│   └── billing.py
├── middleware/
│   └── support-assistant.py
├── connectors/
│   └── support-bot.yaml        # optional — connectors declared in code
├── decisions/
│   └── support-triage.yaml     # optional shared questions
├── schemas/
└── requirements.txt
```

`_defaults.yaml` can live at any depth under `agents/`. Agents inherit defaults from parent directories. Settings closer to the agent override earlier ones. Tool lists merge by reference, `approval.inputs` by input name and `mcp_servers` by server name. Guardrails merge by rule name within each direction or tool. Unnamed rules accumulate. Each agent file must define `version`, `name` and `description`. Defaults cannot set `name` or `description`.

### `agents/support-assistant.yaml`

```yaml
version: "1.0"

name: support-assistant
type: llm
model: connic/glm-5.2-fast
description: "Customer support agent with billing and retrieval access"
system_prompt: |
  You are a concise support agent.
  Use tools when they help produce a more accurate answer.

tools:
  - billing.lookup_invoice
  - retrieval_query

session:
  key: input.user_id
  ttl: 86400

guardrails:
  input:
    - type: prompt_injection
      mode: block
  output:
    - type: system_prompt_leakage
      mode: block
```

Set `session: true` to share one persistent session across all runs of an agent. An object without `key` does the same; use `key: input.user_id` or `key: context.chat_id` to keep separate sessions by value. `history` and `browser` both default to `true`: set either to `false` to disable saving conversation history or browser cookies and local storage across runs. `ttl` is optional; without it, the session does not expire. `session: false` disables persistence.

### `tools/billing.py`

```python
def lookup_invoice(invoice_id: str) -> dict:
    """Look up invoice status by invoice ID.

    Args:
        invoice_id: The invoice identifier

    Returns:
        Invoice details for the requested invoice
    """
    return {
        "invoice_id": invoice_id,
        "status": "paid",
        "amount": 199.0,
        "currency": "USD",
    }
```

Run:

```bash
connic lint
connic tools
connic test
```

## Core Concepts

### Agent Types

See [Agent Configuration](https://connic.co/docs/v1/build/agent-configuration) for the full YAML reference.

- `llm`: an LLM-driven agent with prompts, tools, MCP servers, schemas, and guardrails
- `tool`: a direct wrapper around a Python tool
- `workflow`: a series of steps that can skip agents, select a branch or return a result early

### Workflows

`original_input` holds the request after the workflow's input guardrails run. Unless a step defines its own `input`, it receives the last completed agent's output or `original_input` if no agent has run. A skipped step leaves the current input unchanged.

```yaml
version: "1.0"
name: support
type: workflow
description: "Route a ticket and draft a reply"
steps:
  - agent: classify-ticket
    id: ticket
  - stop: input.is_spam is true
  - account-lookup: context.is_premium is true
  - choose:
      - billing: steps.ticket.output.category == 'billing'
      - general-support
  - agent: draft-reply
    input:
      request: original_input
      classification: steps.ticket.output
      analysis: input
```

`stop` returns the current input when the classifier flags spam. For other tickets, the workflow checks the premium flag in its own `context`. The branch uses the classifier's saved result even when the account lookup ran. `choose` runs the first matching agent and requires an unconditional fallback at the end.

An agent step uses the agent name as its ID by default. Set an `id` to distinguish repeated calls. For names with hyphens, use bracket notation such as `steps['account-lookup'].status`. A skipped step has status `skipped` and a null output.

Existing `type: sequential` agents with `agents:` still run. To use workflow conditions, change the type to `workflow` and rename `agents:` to `steps:`. A workflow's `steps` list replaces any list inherited from `_defaults.yaml`. Run `connic lint` to check the agent names, conditions and step references.

### Decisions

Save shared questions in `decisions/support-triage.yaml`. The filename gives the decision its name.

```yaml
questions:
  spam:
    check: Is this an unsolicited sales pitch?
  topic:
    classify: Which team handles this ticket?
    options: [billing, support]
  urgency:
    score: How quickly does this need attention?
    levels: [Routine question, Work is delayed, Service is down]
```

In a workflow, a decision saves its answers under the step ID and leaves the current input available to the next agent. Here a reviewer resolves the topic if confidence falls below 0.8.

```yaml
steps:
  - decide: support-triage
    id: ticket
    min_confidence: {topic: 0.8}
    on_uncertain: {topic: review}
  - stop:
      condition: steps.ticket.output.spam.value
      status: skipped
  - agent: support-assistant
    input:
      request: original_input
      topic: steps.ticket.output.topic.value
      urgency: steps.ticket.output.urgency.value
```

The child receives those fields in `input`. In `agents/support-assistant.yaml`, select a model by urgency and expose the invoice tool only for billing requests. The last model in the list is the default.

```yaml
model:
  - connic/glm-5.3: input.urgency >= 2.5
  - connic/glm-5.3-flash
tools:
  - billing.lookup_invoice: input.topic == 'billing'
```

For a single inline question, set `decide: {check: "Is this a refund request?"}` and `id: ticket` on the step. Read `steps.ticket.output.value` for the answer. To ask a person directly, put `by: human` and a `questions` mapping under `decide`.

Tools and middleware can call the same questions. Read `.value` explicitly. A score is the expected level number, starting at 1, so it can be fractional.

```python
from connic import decide

async def route_ticket(text: str) -> dict:
    answers = await decide("support-triage", input=text, min_confidence={"topic": 0.8})
    return {
        "topic": answers.topic.value,
        "needs_review": answers.topic.uncertain,
        "urgency": answers.urgency.value,
    }
```

Use `decide.check(question, input=text)`, `decide.classify(question, options=teams, input=text)` or `decide.score(question, levels=levels, input=text)` for one question. `decide.batch(questions=questions, input=text)` accepts the same question mapping as the YAML file. Await each call.

### Tools

Custom tools are plain Python functions discovered from `tools/`, including nested modules. Type hints and docstrings are used to generate tool schemas automatically. Positional-only parameters, `*args`, and `**kwargs` are not supported. See [Writing Tools](https://connic.co/docs/v1/build/tools) for details.

To return a file from a tool, wrap one explicit source in `ToolFile`:

```python
from connic import ToolFile


def export_invoice(invoice_id: str) -> ToolFile:
    """Generate an invoice PDF."""
    pdf = build_invoice_pdf(invoice_id)
    return ToolFile(
        mime_type="application/pdf",
        name=f"invoice-{invoice_id}.pdf",
        data=pdf,
    )
```

`ToolFile` accepts exactly one of `data` (inline bytes) or `uri`. It also carries an optional `name` and `size_bytes`; inline byte size is inferred and an explicitly supplied size must match. A tool may return one `ToolFile` or include files alongside JSON and text values in a list or tuple. Raw `bytes` are rejected because they do not identify a MIME type; wrap them in `ToolFile(data=..., mime_type=...)`.

For [video analysis](https://connic.co/docs/v1/build/connic-models#video-input), return MP4, MOV or WebM bytes from a custom tool, for example `ToolFile(data=clip_bytes, mime_type="video/mp4")`. connic does not fetch video URLs. For a clip in project files, the agent can call `file_read(path)` directly.

Run attachments and files the agent reads directly with `file_read` support the same formats and share a limit of 50 files and 32 MiB per run. Videos from custom tools also count toward the 32 MiB limit. In custom code, `file_read` returns raw bytes for any file type.

Run attachments and tool results share a limit of three clips per turn. connic tracks motion and selects up to 24 timestamped frames across the clips, prioritizing sudden changes. The overview omits audio. The agent can call `inspect_video` up to twice per turn to check a shorter interval or zoom in. Session history excludes the videos and sampled frames.

The SDK also exposes predefined connic tools such as the ones documented in [Predefined Tools](https://connic.co/docs/v1/build/tools):

- `trigger_agent`
- `trigger_agent_at`
- `retrieval_query`
- `retrieval_store`
- `retrieval_delete`
- `retrieval_list_namespaces`
- `web_search`
- `web_read_page`
- `db_find`
- `db_insert`
- `db_update`
- `db_upsert`
- `db_delete`
- `db_count`
- `db_list_collections`

Enable the browser tools together:

```yaml
tools:
  - web_browser_*
```

This includes `web_browser_open`, `web_browser_observe`, `web_browser_read`, `web_browser_act`, `web_browser_screenshot`, `web_browser_mouse`, `web_browser_tabs`, `web_browser_dialog`, `web_browser_eval`, `web_browser_console`, `web_browser_network`, `web_browser_upload`, `web_browser_download`, `web_browser_pdf`, and `web_browser_close`. Individual tool names are also supported.

Each run uses one browser, selected automatically for every browser tool call. Calling `web_browser_open` again returns "Browser already open"; use `web_browser_tabs` for additional pages. The browser closes when its run ends. Runs attached to the same connic session reuse saved cookies and local storage when `session.browser` is enabled.

The agent can type into the focused field, hold and release keys, double-click, hover, check boxes, wait for text, URLs or elements, switch tabs and popups, and handle browser dialogs. `web_browser_observe` can limit the snapshot to interactive elements or a CSS selector. `web_browser_read()` returns the current page as Markdown. `web_browser_eval(script)` runs JavaScript in the current page and returns its JSON result; `script_path` runs a script of up to 8 MiB from project files and `save_to` stores the full result there. `web_browser_console()` returns recent console messages and JavaScript errors. `web_browser_network(action)` records the requests the page makes and returns their response bodies, or saves a body or a HAR file to project files, with `Authorization`, `Cookie`, `Set-Cookie`, and `Proxy-Authorization` header values redacted. For screenshots, check which [connic models accept images](https://connic.co/docs/v1/build/connic-models#available-models).

`web_browser_download(target, include_content=..., save_to=None)` keeps the downloaded file in the browser session and returns `download_id`, `name`, and `mime_type`. Set `include_content=True` to also return the file as an attachment, or `False` for metadata only. `web_browser_pdf(include_content=..., save_to=None)` saves the current page as a PDF the same way. Downloads and PDFs are limited to 25 MiB, or 100 MiB with `save_to`. Set `save_to` to also store the file in project files; the result includes `saved_path`. A path ending in `/` keeps the downloaded filename in that folder. Files over 25 MiB are saved without an attachment. Files remain available in the browser until the session closes.

`web_browser_upload(target, download_id=None, path=None)` selects a file for upload. Pass exactly one of `download_id` for a file in the same browser session or `path` for a project file of up to 100 MiB.

### Connectors

A connector links agents to a target such as a Telegram bot, mailbox, Kafka topic, or webhook endpoint. The `connic` connector targets the agent's own environment. Declare a connector in `connectors/<key>.yaml`. Its file name is its key, and deploys create, update, and retire it. See [Connectors in code](https://connic.co/docs/v1/connectors/in-code).

```yaml
# connectors/support-bot.yaml
type: telegram
connection: support-bot           # saved Connection, by name or ID
triggers:                         # agents the connector starts
  - agent: support-assistant
    allowed_user_ids: ["123456789"]
results:                          # agents whose results the connector sends
  - agent: support-assistant
    source: [support-bot]         # only runs this connector started
environments:                     # omit to deploy to every environment
  Staging: {}
  Production:
    connection: support-bot-prod
```

`config` holds the connector-level settings; the settings of each trigger, result, and call sit on its entry. `calls` lists the voice agents that place calls from a `twilio`, `telnyx`, or `sip` number. A connector without entries only offers its tools.

Agents get a connector's [tools](https://connic.co/docs/v1/connectors#agent-tools) by listing `connector:<key>.<tool>` in `tools` or `discoverable_tools`, such as `connector:support-bot.get_chat`. `connector:<key>.*` lists all of them, and `*` matches part of a name, as in `connector:support-bot.get_*`. `connic tools` lists the tools of each file in `connectors/`. Middleware, tools, and hooks call them with `connector`:

```python
from connic.tools import connector

async def after(response, context):
    await connector("ops-slack").post_message(channel_id="C0123456789", text=response)
    return response
```

For a connic connector, list the agents it starts under `triggers`. For other types, files with `mode:` and `agents:` deploy until April 30, 2027. `connic lint` prints the `triggers`, `results`, and `calls` that replace them.

For semantic search across `discoverable_tools`, set `tool_search: {rerank_model: connic/decision-1}`. The search uses the [decision model](https://connic.co/docs/v1/build/connic-models#decision-model) to rank available tools, including tools with no matching keywords. If the service is unavailable, the search uses keyword matches.

### Guardrails and human review

For topic and relevance checks, set `model: connic/decision-1` on each rule to use the [decision model](https://connic.co/docs/v1/build/connic-models#decision-model). Without this setting, the presets keep using the configured chat model.

```yaml
guardrails:
  input:
    - type: topic_restriction
      allowed_topics: [billing, product support]
      model: connic/decision-1
      mode: block
  output:
    - type: relevance
      model: connic/decision-1
      mode: warn
```

Decisions can also trigger a review before a tool runs or a reply goes out.

```yaml
guardrails:
  input:
    - use: support-triage.spam
      mode: block
    - type: pii
      entities: [phone]
      mode: redact
  tools:
    billing.refund:
      - condition: param.amount > 50
        mode: review
        message: Approve this refund over 50?
        timeout: 600
        on_rejection: continue
  output:
    - check: Does this draft promise a refund without confirmation?
      mode: review
      on_rejection: rewrite
      max_rewrites: 1
approval:
  inputs:
    - get_mfa:
        prompt: Use this tool when authentication requires an MFA code.
        label: MFA code
        sensitive: true
        params:
          - reason: str
          - account_email: str
  timeout: 300
```

`condition` runs before a question. A false condition skips the check. For a classification or score, set `when` to an expression such as `value >= 2.5` to select the answers that trigger the rule. Use `mode: review` alone to require approval on every call. Existing `approval.tools` entries still work. Run `connic lint --fix` to move them to `guardrails.tools` and check for shared settings that need a manual edit.

`approval.inputs` generates tools on LLM agents that collect required text and return it to the agent. No Python function or top-level `tools` entry is needed. `prompt` describes the tool to the agent; `label` names the human input field and accepts at most 200 characters. `sensitive` defaults to `false`; enable it to mask the input and protect the response in storage and logs.

Input names such as `get_mfa` are exposed unchanged. They must be unique ASCII identifiers of at most 64 characters, cannot be `search_tools` or `use_tool`, and cannot collide with `tools`, `discoverable_tools`, or `guardrails.tools`. Generated input tools count toward the 200-tool agent limit.

Optional `params` declares arguments the agent supplies with the request. Supported types are `str`, `int`, `float`, and `bool`; every declared argument is required, and extra arguments are rejected. Omit `params` for a tool with no arguments. Parameter names must be unique ASCII identifiers and cannot be Python keywords; `context` is reserved.

For scripted test approvals, pair `decision: approve` with `response: "012345"` for an input tool. For a human decision, match the step ID and answer each pending question.

```yaml
approval_decisions:
  - tool: __decision__
    params: params.step == 'ticket'
    decision: approve
    answers: {topic: billing}
```

### Middleware and Runtime Controls

Per-agent middleware lets you modify inputs, enrich context, attach files, stop execution early, and transform outputs. See [Middleware](https://connic.co/docs/v1/build/middleware).

The YAML model also supports:

- retries
- timeouts
- max iteration limits
- key-based concurrency control
- persistent sessions
- output schemas
- MCP server connections
- guardrails for inputs, tool calls and outputs

For LLM agents, configure each request's time limit separately from the whole run:

```yaml
retry_options:
  attempts: 3
  attempt_timeout: 120
  initial_delay: 10
  max_delay: 30
```

`attempt_timeout` is a positive number of seconds and defaults to 120. It limits the entire request, including a streamed response, and is capped by the remaining run time. Streaming progress does not reset it. Non-LLM agents ignore this field. `connic lint --verbose` shows the configured limit.

Without `fallback_model`, `attempts` includes the first primary request. With a fallback, the primary is tried once and the fallback gets up to `attempts` requests. Fallback switches and retries after `attempt_timeout` start immediately. Other retries use `Retry-After` or the configured backoff within the run deadline. If the model reaches its output limit without text or a tool call (`output_limit_without_text`), connic skips same-model retries and can use the fallback. Cancellation, run expiry, or already-emitted streaming output stops further attempts.

When `context_compression` is enabled, a context overflow first allows one compression recovery and one extra request to the same active model, before fallback. This repair request is outside the ordinary attempt count and is available once per logical model call. It never resets the run deadline or attempt counters, returns from fallback to primary, or recurses. Summary requests have their own bounded attempts and share the run deadline and per-request time limit.

Related docs:

- [MCP](https://connic.co/docs/v1/build/tools/mcp)
- [Guardrails](https://connic.co/docs/v1/build/guardrails)
- [Variables](https://connic.co/docs/v1/platform/environments#environment-variables)
- [Retrieval Tools](https://connic.co/docs/v1/build/tools/retrieval)
- [Database Tools](https://connic.co/docs/v1/build/tools/database)

## CLI Commands

| Command                              | Description                                                     |
| ------------------------------------ | --------------------------------------------------------------- |
| `connic init [name]`                  | Create a new project scaffold                                   |
| `connic init [name] --templates=...`  | Create a project from one or more starter templates             |
| `connic init [name] --skill`          | Create a project, install the skill, and offer detected client plugins |
| `connic skill`                        | Install the project skill and offer detected client plugins     |
| `connic update [--check|--sdk|--skill|--enable-reminders]` | Check for or install available SDK and skill updates, or enable reminders |
| `connic login`                        | Save project credentials in `.connic`                           |
| `connic lint`                         | Validate agents, tools, middleware, schemas, and connectors locally |
| `connic tools`                        | List custom Python tools and tools for connectors in `connectors/` |
| `connic dev`                          | Choose a reusable named cloud dev environment or a quick test   |
| `connic dev [name]`                   | Start or reconnect to a named dev environment directly          |
| `connic deploy --list`                | List available deployment environments by name                 |
| `connic test`                         | Run declarative test suites from `tests/` against an environment |
| `connic plan`                         | Preview a deployment locally without login, uploads, or running project code |
| `connic deploy`                       | Deploy from the CLI to a connic environment for projects without a connected Git repository |
| `connic migrate`                      | Migrate a LangChain or Google ADK project into a connic project |

Run `connic <command> --help` for flags and examples.

## Development Workflow

### Local Validation

`connic lint` loads your project locally and catches issues like:

- invalid YAML
- missing required agent fields
- unresolved tool references
- duplicate agent names
- invalid workflow conditions, branches or step references
- schema and middleware loading problems
- connector files in `connectors/` with invalid settings, settings at the wrong level, or entries for missing agents
- `connector:<key>.<tool>` references to tools the connector's type doesn't have
- test suites in `tests/` with schema errors or references to missing agents or apps

`connic lint --fix` first rewrites deprecated settings that have an exact replacement, such as connector files with `mode:` and `agents:`. Comments, key order, and indentation stay; comments on removed lines such as `mode:` stay where the line was. A connector file is written only when it deploys the same, so files with `usage: agent_tool` or `middleware` links stay unchanged: their agents change with them. It lists what is left to change by hand, with the `connector:<key>.<tool>` or `connector("<key>")` call that replaces each of those links.

### Hot-Reload Testing

`connic dev` opens a menu with a reusable development environment selected by default. Use Up/Down to move and Enter to select, then enter a name for a new reusable environment. The CLI saves the preferred reusable environment in `.connic`; when valid, it appears first and is selected by default on the next run. The CLI then syncs local changes while you iterate.

Quick tests are deleted when the session ends and leave the preferred reusable environment unchanged. Named environments retain their data, variables, and connectors. Use `connic dev --quick` or `connic dev my-feature` to select either mode directly; use one of these explicit choices for unattended runs.

Changes under the standard source directories hot-reload. Changes in [`retrieval/`](https://connic.co/docs/v1/platform/retrieval) sync to the dev environment's Retrieval. Dependencies are installed from `requirements.txt` when the session starts, so changing that file requires stopping and recreating the dev session.

This is the main development loop when you need real connectors, predefined tools, and environment-scoped services.

Use `connic test` for one-shot declarative test suites from `tests/`, including CI runs and deploy-gate parity.

### Deployment

Run `connic plan` from the project directory to preview its agents, connectors, apps, and files. Use `connic plan --against ../baseline --env staging --json` to compare with another local project directory and report additions, removals, and changes as JSON. Omit `--env` to include all declared environments. Environment resources, credentials, permissions, and plan limits are checked at deployment.

Deployment targets connic-managed environments.

- If your connic project is connected to a Git repository, push to the branch configured for the target environment.
- If the project has no connected Git repository, use `connic deploy`. Use Up/Down to choose an environment by name and Enter to select it, then confirm the deployment summary before uploading.

`connic deploy --list` lists available targets without deploying. Use `connic deploy --env staging` to select a target by name; environment IDs remain supported. For CI, pass both an explicit target and confirmation: `connic deploy --env staging --yes`.

## Documentation

| Topic               | Link                                                                                                     |
| ------------------- | -------------------------------------------------------------------------------------------------------- |
| Overview            | [connic.co/docs/v1/build/project-structure](https://connic.co/docs/v1/build/project-structure)                       |
| Quickstart          | [connic.co/docs/v1/quickstart](https://connic.co/docs/v1/quickstart)                                     |
| Agent Configuration | [connic.co/docs/v1/build/agent-configuration](https://connic.co/docs/v1/build/agent-configuration) |
| Writing Tools       | [connic.co/docs/v1/build/tools](https://connic.co/docs/v1/build/tools)                 |
| Middleware          | [connic.co/docs/v1/build/middleware](https://connic.co/docs/v1/build/middleware)                   |
| Predefined Tools    | [connic.co/docs/v1/build/tools](https://connic.co/docs/v1/build/tools)       |
| MCP                 | [connic.co/docs/v1/build/tools/mcp](https://connic.co/docs/v1/build/tools/mcp)                                 |
| Testing             | [connic.co/docs/v1/test](https://connic.co/docs/v1/test)                         |
| Variables           | [connic.co/docs/v1/platform/environments#environment-variables](https://connic.co/docs/v1/platform/environments#environment-variables)                     |
| Guardrails          | [connic.co/docs/v1/build/guardrails](https://connic.co/docs/v1/build/guardrails)                   |
| Retrieval Tools     | [connic.co/docs/v1/build/tools/retrieval](https://connic.co/docs/v1/build/tools/retrieval)         |
| Database Tools      | [connic.co/docs/v1/build/tools/database](https://connic.co/docs/v1/build/tools/database)           |

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Support

- Issues: [github.com/connic-org/connic-composer-sdk/issues](https://github.com/connic-org/connic-composer-sdk/issues)
- Email: [support@connic.co](mailto:support@connic.co)

## License

MIT. See [LICENSE](LICENSE).
