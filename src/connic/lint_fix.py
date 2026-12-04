"""``connic lint --fix``: rewrite deprecated settings in agents/ and connectors/ to their replacements.

Files are edited in place with their comments, key order and quoting kept. A connector file is only written when the
rewritten file deploys exactly like the old one. What has no automatic replacement is returned as a note.
"""

from __future__ import annotations

import copy
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.util import load_yaml_guess_indent

from .connector_fields import split_config
from .connector_schema import CALL_TYPES, AgentLink, ConnectorFile
from .core import AgentConfig
from .loader import ProjectLoader
from .project_paths import contained_source

_LEGACY_ACCESS_FIELDS = ("database", "retrieval", "files")
# The tool each type sends results with, for the types where that's always the same one.
SEND_TOOLS = {
    "azure_service_bus": "send_message",
    "email": "send_email",
    "gitlab": "create_comment",
    "gmail": "send_email",
    "google_pubsub": "publish",
    "google_sheets": "append_row",
    "http": "send",
    "kafka": "publish",
    "mqtt": "publish",
    "outlook": "send_email",
    "pipedrive": "add_note",
    "rabbitmq": "publish",
    "shopify": "update_order_tags_and_note",
    "slack": "post_message",
    "sqs": "send_message",
    "teams": "send_message",
    "telegram": "send_message",
    "telnyx_messaging": "send_message",
    "twilio_messaging": "send_message",
    "whatsapp": "send_message",
}


@dataclass
class FixReport:
    changed: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class _Action:
    agent: str
    usage: str
    action_name: str
    settings: List[str]


def access_replacement(config: AgentConfig) -> Dict[str, Any]:
    """The access block that replaces an agent's deprecated database, retrieval and files settings."""
    # Rules that are always true print as YAML true, as people write them.
    return {
        resource: {scope: {op: rule == "true" or rule for op, rule in ops.items()} for scope, ops in scopes.items()}
        for resource, scopes in config.access_rules().items()
    }


class _Files:
    """YAML files loaded for round-trip editing, written back only when their text changed."""

    def __init__(self, root: Path):
        self.root = root
        self._loaded: Dict[Path, Tuple[YAML, Any, str]] = {}

    def load(self, path: Path, within: Path) -> Any:
        if path not in self._loaded:
            text = contained_source(path, within).read_text()
            _, _, sequence_offset = load_yaml_guess_indent(text)
            offset = 2 if sequence_offset is None else sequence_offset
            rt = YAML()
            rt.preserve_quotes = True
            rt.width = 4096
            rt.indent(mapping=2, sequence=offset + 2, offset=offset)
            self._loaded[path] = (rt, rt.load(text), text)
        return self._loaded[path][1]

    def render(self, path: Path) -> str:
        rt, data, _ = self._loaded[path]
        stream = io.StringIO()
        rt.dump(data, stream)
        return stream.getvalue()

    def forget(self, path: Path) -> None:
        self._loaded.pop(path, None)

    def write(self) -> List[str]:
        changed = []
        for path, (_, _, text) in self._loaded.items():
            rendered = self.render(path)
            if rendered != text:
                path.write_text(rendered)
                changed.append(path.relative_to(self.root).as_posix())
        return sorted(changed)


def _entry(agent: str, settings: Dict[str, Any]) -> Any:
    if not settings:
        return agent
    entry = CommentedMap(agent=agent)
    for name, value in settings.items():
        entry[name] = copy.deepcopy(value)
    return entry


def _entries(
    connector: ConnectorFile, links: List[AgentLink], raw_links: Any, settings: Dict[str, Any],
) -> Tuple[str, List[Any], List[_Action]]:
    """The section an old-shape file's agents move to, its entries, and the agent_tool and middleware links."""
    receives = connector.mode in ("inbound", "sync")
    section = "triggers" if receives else "calls" if connector.type in CALL_TYPES else "results"
    # The links as written, to keep how their source lists are written.
    written = {item["name"]: item for item in raw_links or [] if isinstance(item, dict)}
    entries, actions = [], []
    for link in links:
        extra = dict(settings)
        if link.files_required:
            extra["files_required"] = True
        if link.outbound is not None and link.outbound.usage != "automatic":
            actions.append(_Action(link.name, link.outbound.usage, link.outbound.action_name, sorted(settings)))
            continue
        if link.outbound is not None and link.outbound.source is not None:
            extra["source"] = written[link.name]["outbound"]["source"]
        entries.append(_entry(link.name, extra))
    return section, entries, actions


def _take(config: Any, names: set[str]) -> CommentedMap:
    """Remove ``names`` from a raw config, with the comments that follow them."""
    taken = CommentedMap()
    if not isinstance(config, CommentedMap):
        return taken
    for name in [name for name in config if name in names]:
        taken[name] = config.pop(name)
        if name in config.ca.items:
            taken.ca.items[name] = config.ca.items.pop(name)
    return taken


def _place(mapping: CommentedMap, at: str, items: List[Tuple[str, Any]]) -> None:
    """Put ``items`` where the key ``at`` is, replacing it, or at the end."""
    index = list(mapping).index(at) if at in mapping else len(mapping)
    mapping.pop(at, None)
    for offset, (name, value) in enumerate(items):
        mapping.insert(index + offset, name, value)


def _with_comments(entries: List[Any], settings: CommentedMap) -> None:
    """Keep the comments of moved settings on the first entry that has them."""
    for entry in entries:
        if isinstance(entry, CommentedMap):
            for name, comment in settings.ca.items.items():
                if name in entry:
                    entry.ca.items[name] = comment
            return


def _comparable(connector: ConnectorFile) -> List[Tuple[Optional[str], Dict[str, Any]]]:
    return [(environment, {**spec, "actions": []}) for environment, spec in connector.specs()]


def _convert_connector(files: _Files, path: Path, connectors_dir: Path, connector: ConnectorFile) -> List[_Action]:
    """Rewrite an old-shape connector file; raises ValueError when the result wouldn't deploy the same."""
    doc = files.load(path, connectors_dir)
    receives = connector.mode in ("inbound", "sync")
    level = "trigger" if receives else "call" if connector.type in CALL_TYPES else "result"

    def entry_settings(config: Any) -> set[str]:
        names = dict.fromkeys(config or {})
        return set(split_config(connector.type, names)[level])

    config = doc.get("config")
    moved = _take(config, entry_settings(config))
    top_settings = {name: value for name, value in moved.items() if value is not None}
    top_links = connector.agents or []
    top_raw_links = doc.get("agents")
    section, entries, actions = _entries(connector, top_links, top_raw_links, top_settings)
    _with_comments(entries, moved)

    if connector.type in ("http", "mcp") and receives:
        if not isinstance(config, CommentedMap):
            config = CommentedMap()
            _place(doc, "config" if "config" in doc else "mode", [("config", config)])
        config.insert(0, "sync", connector.mode == "sync")
    elif isinstance(config, CommentedMap) and not config:
        doc.pop("config")
    doc.pop("mode", None)
    _place(doc, "agents", [(section, CommentedSeq(entries))] if entries else [])

    overrides = [
        (doc["environments"][name], override)
        for name, override in (connector.environments or {}).items()
        if doc["environments"][name] is not None
    ]
    if connector.dev is not None and doc.get("dev") is not None:
        overrides.append((doc["dev"], connector.dev))
    for raw, override in overrides:
        override_config = raw.get("config")
        override_moved = _take(override_config, entry_settings(override_config))
        if override.agents is None and not override_moved:
            continue
        settings = {
            name: value for name, value in {**top_settings, **override_moved}.items() if value is not None
        }
        links, raw_links = (override.agents, raw.get("agents")) if override.agents is not None else (top_links, top_raw_links)
        override_section, override_entries, override_actions = _entries(connector, links, raw_links, settings)
        _with_comments(override_entries, override_moved)
        actions += override_actions
        if isinstance(override_config, CommentedMap) and not override_config:
            raw.pop("config")
        _place(raw, "agents", [(override_section, CommentedSeq(override_entries))])

    rewritten = yaml.safe_load(files.render(path))
    if _comparable(ConnectorFile.model_validate({**rewritten, "key": connector.key})) != _comparable(connector):
        raise ValueError("the new shape would deploy differently")
    return actions


def _agent_tool_notes(
    files: _Files, loader: ProjectLoader, connector: ConnectorFile, actions: List[_Action], agents: Dict[str, AgentConfig],
) -> List[str]:
    notes = []
    tool = SEND_TOOLS.get(connector.type)
    ref = f"connector:{connector.key}.{tool}" if tool else f"connector:{connector.key}.<tool>"
    for action in {(action.agent, action.usage, action.action_name): action for action in actions}.values():
        config = agents.get(action.agent)
        where = config.source_path if config is not None else f"agent '{action.agent}'"
        if action.usage == "middleware":
            notes.append(
                f"{where}: its middleware sends with send_connector(\"{action.action_name}\"); "
                f"call connector(\"{connector.key}\").{tool or '<tool>'}() instead"
            )
            continue
        if config is None or tool is None:
            notes.append(
                f"{where}: replace its {action.action_name} tool with {ref}; `connic tools` lists the tools of "
                f"connectors/{connector.key}.yaml"
            )
            continue
        listed = [item if isinstance(item, str) else next(iter(item)) for item in config.tools or []]
        if ref not in listed:
            doc = files.load(loader.project_root / config.source_path, loader.agents_dir)
            if doc.get("tools") is None:
                doc["tools"] = CommentedSeq()
            doc["tools"].append(ref)
        if action.action_name in str(config.system_prompt or ""):
            notes.append(
                f"{config.source_path}: the prompt names {action.action_name}; the model sees this tool as "
                f"{connector.key}__{tool}"
            )
        if action.settings and connector.type == "teams":
            notes.append(
                f"{config.source_path}: {ref} replies in the conversation that started the run; use "
                f"connector:{connector.key}.post_message to post to a channel"
            )
        elif action.settings:
            arguments = ", ".join("to" if name == "default_to" else name for name in action.settings)
            notes.append(
                f"{config.source_path}: {action.action_name} sent with {', '.join(action.settings)} from "
                f"connectors/{connector.key}.yaml; pass {'it' if len(action.settings) == 1 else 'them'} to {ref} "
                f"as {arguments}"
            )
    return notes


def _same_line_notes(converted: List[ConnectorFile], connectors: Dict[str, ConnectorFile]) -> List[str]:
    """Voice files that answer and call on the same number or line, which one connector can do."""
    def line(connector: ConnectorFile) -> Optional[Tuple[Any, ...]]:
        if connector.type not in CALL_TYPES:
            return None
        spec = connector.specs()[0][1]
        if connector.type == "sip":
            key = ("sip", spec["config"].get("server"), spec["config"].get("username"))
        else:
            key = (connector.type, spec["connection"], spec["config"].get("phone_number"))
        return None if None in key else key

    notes = []
    for key in dict.fromkeys(line(connector) for connector in converted):
        names = sorted(name for name, item in connectors.items() if key is not None and line(item) == key)
        if len(names) > 1:
            files = ", ".join(f"connectors/{name}.yaml" for name in names)
            notes.append(f"{files} use the same line; one connector can hold its triggers and calls")
    return notes


def fix_deprecations(project_root: str = ".") -> FixReport:
    """Rewrite deprecated settings that have an exact replacement; notes say what's left to do by hand."""
    loader = ProjectLoader(project_root, validation_only=True)
    project = loader.project_root
    files = _Files(project)
    report = FixReport()

    try:
        loader.discover_tools()
    except FileNotFoundError:
        pass
    try:
        loaded = loader.load_agents()
    except FileNotFoundError:
        loaded = []
    agents = {agent.config.name: agent.config for agent in loaded}

    for config in agents.values():
        if not config.uses_legacy_access():
            continue
        path = project / config.source_path
        inherited = any(set(_LEGACY_ACCESS_FIELDS) & set(defaults) for defaults in loader._load_defaults_chain(path))
        if inherited:
            report.notes.append(
                f"{config.source_path}: database, retrieval and files come from _defaults.yaml; replace them with "
                "access by hand"
            )
            continue
        doc = files.load(path, loader.agents_dir)
        first = next(name for name in doc if name in _LEGACY_ACCESS_FIELDS)
        _place(doc, first, [("access", access_replacement(config))])
        for name in _LEGACY_ACCESS_FIELDS:
            doc.pop(name, None)

    for path in sorted(loader.agents_dir.rglob("*.yaml")) if loader.agents_dir.is_dir() else []:
        try:
            raw = yaml.safe_load(contained_source(path, loader.agents_dir).read_text())
        except (OSError, ValueError, yaml.YAMLError):
            continue
        servers = raw.get("mcp_servers") if isinstance(raw, dict) else None
        if not isinstance(servers, list) or not any(isinstance(item, dict) and "oauth" in item for item in servers):
            continue
        doc = files.load(path, loader.agents_dir)
        for server in doc["mcp_servers"]:
            oauth = server.get("oauth") if isinstance(server, dict) else None
            if not isinstance(oauth, dict) or "app" not in oauth or "user" not in oauth:
                continue
            credential = CommentedMap(name=oauth["app"], user=oauth["user"])
            if oauth.get("connect_tool"):
                credential["connect_tool"] = True
            _place(server, "oauth", [("credential", credential)])

    connectors, _ = loader._read_connector_files()
    converted = []
    for key, connector in connectors.items():
        if connector.mode is None:
            continue
        path = loader.connectors_dir / f"{key}.yaml"
        try:
            actions = _convert_connector(files, path, loader.connectors_dir, connector)
        except ValueError:
            files.forget(path)
            report.notes.append(f"connectors/{key}.yaml: can't be rewritten automatically; lint shows the new shape")
            continue
        converted.append(connector)
        report.notes += _agent_tool_notes(files, loader, connector, actions, agents)
    report.notes += _same_line_notes(converted, connectors)

    report.changed = files.write()
    return report
