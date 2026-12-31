<p align="center">
  <picture>
    <source srcset="./.github/readme-header.svg">
    <img src="https://raw.githubusercontent.com/connic-org/connic-composer-sdk/main/.github/readme-header.svg" alt="connic composer SDK" width="364">
  </picture>
</p>

<p align="center">
  Write the rules for your AI agent in code.<br>
  The composer SDK lets you test them before you deploy to connic.
</p>

<p align="center">
  <a href="https://connic.co/docs/v1/quickstart">Quickstart</a> ·
  <a href="https://connic.co/docs/v1/reference/cli">CLI reference</a> ·
  <a href="https://github.com/connic-org/connic-awesome-agents">Templates</a> ·
  <a href="https://pypi.org/project/connic-composer-sdk/">PyPI</a>
</p>

## Get started with a coding agent

[Create a connic project](https://connic.co/projects) and paste this prompt into your coding agent. If you already have the plugin, skip the installation.

```text
Install the connic plugin from
connic-org/connic-skill and
instruct the user on how to
finish the MCP auth setup.
```

Choose your project and environment in the browser. Tell your coding agent what should start a run, what the agent should do and which actions need your approval.

## Use the CLI

The [invoice template](https://github.com/connic-org/connic-awesome-agents/tree/main/invoice) shows how an agent defined in YAML uses Python tools to check invoice totals. You can validate it locally with Python 3.11 or later, without a connic account.

```bash
pip install connic-composer-sdk
connic init my-agents --templates=invoice
cd my-agents
connic lint
```

Look for `invoice-pipeline` in the output. Run `connic plan` to preview the deployment without uploading your files.

## Test and deploy

Run `connic login` in the project folder and approve the connection in your browser. Then run `connic test`. These tests run on connic and can use project credit.

- If you connected a Git repository, push to the branch assigned to your target environment.
- Otherwise, run `connic deploy`, choose the environment and confirm.

If a deployment test fails, the current version stays live.

<details>
<summary><strong>Where to make changes</strong></summary>

- [`agents/`](https://connic.co/docs/v1/build/agent-configuration) defines the agent’s instructions, model and tools.
- [`tools/`](https://connic.co/docs/v1/build/tools) contains the Python functions an agent can call.
- [`tests/`](https://connic.co/docs/v1/test) holds inputs and expected results.

[Full project structure](https://connic.co/docs/v1/build/project-structure) · [Guardrails](https://connic.co/docs/v1/build/guardrails) · [Approvals](https://connic.co/docs/v1/platform/approvals)

</details>

<details>
<summary><strong>Try changes with hot reload</strong></summary>

After login, run `connic dev` and choose a reusable development environment to sync local changes. Use `connic dev --quick` for a temporary environment that connic deletes when the session ends.

</details>

---

[Contributing](https://github.com/connic-org/connic-composer-sdk/blob/main/CONTRIBUTING.md) · [Issues](https://github.com/connic-org/connic-composer-sdk/issues) · [Support](mailto:support@connic.co) · [MIT license](https://github.com/connic-org/connic-composer-sdk/blob/main/LICENSE)
