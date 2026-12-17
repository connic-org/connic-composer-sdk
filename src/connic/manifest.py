"""Compile validated definitions into a public change inventory."""

import hashlib
import json
from dataclasses import dataclass


def _digest(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _permissions(access) -> dict | None:
    if access is None:
        return None

    def summarize(rule):
        if isinstance(rule, dict):
            return {key: summarize(value) for key, value in rule.items()}
        # Access rules normalize YAML booleans to expression strings.
        return rule == "true" if rule in ("true", "false") else "conditional"

    rules = access.model_dump(mode="json", exclude_none=True)
    return {"rules": summarize(rules), "digest": _digest(rules)}


def _agent_summary(agent) -> dict:
    config = agent.config
    # Only explicitly public fields belong in a plan, even when new SDK
    # fields appear. Never serialize MCP configuration or policy expressions.
    summary = {
        "type": config.type.value,
        "source_path": config.source_path,
        "agents": config.agents,
        "tool_name": config.tool_name,
        "tools": [tool.ref or tool.name for tool in agent.tools if (tool.ref or tool.name) not in {"search_tools", "use_tool"}],
        "discoverable_tools": [tool.ref or tool.name for tool in agent.discoverable_tools],
        "model": config.model[-1] if isinstance(config.model, list) else config.model,
        "fallback_model": config.fallback_model,
        "max_concurrent_runs": config.max_concurrent_runs,
        "timeout": config.timeout,
    }
    if config.approval:
        summary["tools"].extend(ref for item in config.approval.inputs for ref in item)
    if config.guardrails:
        summary["guardrails"] = {
            direction: [{"type": rule.type, "mode": rule.mode} for rule in getattr(config.guardrails, direction)]
            for direction in ("input", "output")
        }
        if config.guardrails.tools:
            summary["guardrails"]["tools"] = {
                ref: [{"type": rule.type, "mode": rule.mode} for rule in rules]
                for ref, rules in config.guardrails.tools.items()
            }
    summary.update(
        variant_of=config.base_agent_name,
        apps=sorted(item.app for item in config.apps),
        mcp_servers=[{"name": server.name, "requires_credential": bool(server.credential)} for server in config.mcp_servers],
        approval_tools=[
            ref for ref, rules in config.guardrails.tools.items() if any(rule.requires_review for rule in rules)
        ] if config.guardrails else [],
        access=_permissions(config.access),
        config_digest=_digest(config.model_dump(mode="json")),
    )
    for resource in ("database", "retrieval", "files"):
        scope = getattr(config, resource)
        if scope is not None:
            summary[resource] = scope.model_dump(mode="json", exclude_none=True)
    return {key: value for key, value in summary.items() if value is not None}


def _variants(definitions, environment, dev):
    for key, definition in definitions.items():
        if environment is None:
            yield key, definition.specs()
        elif (spec := definition.for_environment(environment, dev)) is not None:
            yield key, [(environment, spec)]


@dataclass(frozen=True)
class DeploymentManifest:
    """A safe inventory of a deployment, independent of the runtime configuration."""

    inventory: dict

    @property
    def digest(self) -> str:
        return _digest(self.inventory)

    def preview(self, previous: "DeploymentManifest | None" = None) -> dict:
        result = {**self.inventory, "digest": self.digest}
        if previous is not None:
            changes = []
            for group in ("agents", "connectors", "apps", "files"):
                old, new = previous.inventory[group], self.inventory[group]
                for name in sorted(old.keys() | new.keys()):
                    if old.get(name) == new.get(name):
                        continue
                    action = "added" if name not in old else "removed" if name not in new else "changed"
                    change = {"resource": group, "name": name, "action": action}
                    if action == "changed" and group != "files":
                        before, after = old[name], new[name]
                        change["fields"] = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
                    changes.append(change)
            result.update(previous_digest=previous.digest, changes=changes)
        return result


def compile_manifest(agents, connectors, apps, file_hashes, *, environment, dev) -> DeploymentManifest:
    inventory = {
        "version": 1,
        "environment": environment,
        "dev": dev,
        "agents": {agent.config.name: _agent_summary(agent) for agent in agents},
        "connectors": {
            key: {
                "type": connectors[key].type,
                "routes": [
                    {
                        "environment": target,
                        "apps_only": spec["apps_only"],
                        **{kind: [entry["agent"] for entry in spec[kind]] for kind in ("triggers", "results", "calls", "actions")},
                    }
                    for target, spec in variants
                ],
            }
            for key, variants in _variants(connectors, environment, dev)
        },
        "apps": {
            key: {
                "instances_only": apps[key].instances_only,
                "routes": [
                    {
                        "environment": target,
                        "connectors": spec["connectors"],
                        "auth": spec["auth"].mode if spec["auth"] else None,
                        "access": _permissions(spec["access"]),
                    }
                    for target, spec in variants
                ],
            }
            for key, variants in _variants(apps, environment, dev)
        },
        "files": {path.as_posix(): digest.hex() for path, digest in file_hashes.items()},
    }
    return DeploymentManifest(inventory)
