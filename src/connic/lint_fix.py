"""``connic lint --fix``: rewrite deprecated settings in agents/ and connectors/ to their replacements.

Files are edited in place with their comments, key order, indentation and quoting kept; comments on removed lines
stay where those lines were. A connector file is only written when the rewritten file deploys exactly like the old
one, so files with agent_tool or middleware links stay as they are. What has no automatic replacement is returned as
a note.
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
from ruamel.yaml.error import CommentMark
from ruamel.yaml.tokens import CommentToken
from ruamel.yaml.util import load_yaml_guess_indent

from .connector_fields import LEVEL_SECTIONS, split_config
from .connector_schema import CALL_TYPES, DEV, AgentLink, ConnectorFile
from .core import _GUARDRAIL_OPTIONS, AgentConfig, ApprovalConfig
from .loader import ProjectLoader
from .project_paths import contained_source, project_destination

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
    "instagram": "send_message",
}


@dataclass
class FixReport:
    changed: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def access_replacement(config: AgentConfig) -> Dict[str, Any]:
    """The access block that replaces an agent's deprecated database, retrieval and files settings."""
    # Rules that are always true print as YAML true, as people write them.
    return {
        resource: {scope: {op: rule == "true" or rule for op, rule in ops.items()} for scope, ops in scopes.items()}
        for resource, scopes in config.access_rules().items()
    }


def _mapping_indent(text: str) -> int:
    """How far the file indents nested mappings; 2 when it has none."""
    parent = None
    for line in text.splitlines():
        content = line.split(" #", 1)[0].rstrip()
        if not content.strip() or content.lstrip().startswith("#"):
            continue
        column = len(content) - len(content.lstrip(" "))
        item = content.lstrip().startswith("- ")
        if parent is not None and column > parent and not item:
            return column - parent
        parent = column if content.endswith(":") and not item else None
    return 2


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
            rt.indent(mapping=_mapping_indent(text), sequence=offset + 2, offset=offset)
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
                project_destination(path, self.root).write_text(rendered)
                changed.append(path.relative_to(self.root).as_posix())
        return sorted(changed)


def _keys(node: Any) -> List[Any]:
    return list(node) if isinstance(node, CommentedMap) else list(range(len(node)))


def _nested(node: Any) -> bool:
    return isinstance(node, (CommentedMap, CommentedSeq)) and not node.fa.flow_style()


def _leaf(node: Any, key: Any) -> Tuple[Any, Any]:
    """Where ruamel keeps the comment below ``node[key]``: on its last line, inside nested blocks."""
    value = node[key]
    return _leaf(value, _keys(value)[-1]) if _nested(value) and value else (node, key)


def _token(node: Any, key: Any, create: bool = False) -> Optional[CommentToken]:
    slot = 0 if isinstance(node, CommentedSeq) else 2
    item = node.ca.items.setdefault(key, [None, None, None, None]) if create else node.ca.items.get(key)
    if create and item[slot] is None:
        item[slot] = CommentToken("\n", CommentMark(0))
    return item[slot] if item else None


def _below(node: Any, key: Any) -> str:
    """Remove the comment lines below ``node[key]`` and return them; the comment on its line stays."""
    token = _token(*_leaf(node, key))
    if token is None:
        return ""
    line, _, below = token.value.partition("\n")
    token.value = line + "\n"
    return below


def _append(node: Any, key: Any, text: str) -> None:
    _token(*_leaf(node, key), create=True).value += text


class _Comments:
    """The comment lines between the items of a document, kept by the item below them while items are removed,
    renamed and added, then put back above that item or the next one left."""

    def __init__(self, doc: Any):
        self._doc = doc
        self._blocks: List[Tuple[Any, List[Any], Dict[Any, str]]] = []
        self._detach(doc)
        self._end = _below(doc, list(doc)[-1]) if doc else ""

    def _detach(self, node: Any) -> None:
        if not _nested(node):
            return
        keys = _keys(node)
        blocks = {}
        for previous, key in zip(keys, keys[1:]):
            below = _below(node, previous)
            if below:
                blocks[key] = below
        self._blocks.append((node, keys, blocks))
        for key in keys:
            self._detach(node[key])

    def _of(self, node: Any) -> Tuple[List[Any], Dict[Any, str]]:
        return next(((keys, blocks) for item, keys, blocks in self._blocks if item is node), ([], {}))

    def rename(self, mapping: CommentedMap, old: str, new: str) -> None:
        mapping.insert(list(mapping).index(old), new, mapping.pop(old))
        if old in mapping.ca.items:
            mapping.ca.items[new] = mapping.ca.items.pop(old)
        keys, blocks = self._of(mapping)
        if old in keys:
            keys[keys.index(old)] = new
        if old in blocks:
            blocks[new] = blocks.pop(old)

    def drop(self, mapping: CommentedMap, key: str) -> None:
        """Remove ``key``; the comments on its lines stay where it was."""
        keys, blocks = self._of(mapping)
        text = self._lines(mapping, key)
        mapping.pop(key)
        if text and key in keys:
            blocks[key] = blocks.get(key, "") + text

    def _lines(self, node: Any, key: Any) -> str:
        token, value = _token(node, key), node[key]
        if token is None:
            text = ""
        elif _nested(value):
            # The comment on a block's first line and the comment lines above its first item
            text = token.value.lstrip("\n")
        else:
            line = token.value.partition("\n")[0]
            text = line + "\n" if line else ""
        if _nested(value):
            keys, blocks = self._of(value)
            for child in keys:
                text += blocks.get(child, "") + (self._lines(value, child) if child in _keys(value) else "")
        return text

    def attach(self) -> None:
        # Inner blocks first, so text that shares a line with an outer block keeps its order.
        for node, keys, blocks in reversed(self._blocks):
            current = _keys(node)
            for index, key in enumerate(keys):
                if key not in blocks:
                    continue
                target = next((later for later in keys[index:] if later in current), None)
                if target is None:
                    if current:
                        _append(node, current[-1], blocks[key])
                elif current.index(target):
                    _append(node, current[current.index(target) - 1], blocks[key])
                elif isinstance(node, CommentedMap):
                    above = node.ca.items.setdefault(target, [None, None, None, None])
                    above[1] = [*(above[1] or []), CommentToken(blocks[key], CommentMark(0))]
        if self._end:
            _append(self._doc, list(self._doc)[-1], self._end)


def _copy(value: Any) -> Any:
    """A copy of a value for another entry, without the comment ruamel keeps on it."""
    value = copy.deepcopy(value)
    if isinstance(value, (CommentedMap, CommentedSeq)):
        value.ca.comment = None
    return value


def _add_settings(entry: CommentedMap, settings: Dict[str, Any], moved: CommentedMap) -> None:
    """Put entry settings after the agent, with the comments they had in config."""
    for offset, (name, value) in enumerate(settings.items(), 1):
        entry.insert(offset, name, _copy(value))
        if name in moved.ca.items:
            entry.ca.items[name] = copy.deepcopy(moved.ca.items[name])


def _convert_entries(comments: _Comments, agents: CommentedSeq, settings: Dict[str, Any], moved: CommentedMap) -> None:
    """Turn the agents of an old-shape file into entries of its new section, in place to keep their comments."""
    for index, item in enumerate(agents):
        if isinstance(item, str):
            if not settings:
                continue
            entry = CommentedMap(agent=item)
            line = agents.ca.items.pop(index, None)
            if line is not None:
                entry.ca.items["agent"] = [None, None, line[0], None]
            agents[index] = entry
        else:
            entry = item
            comments.rename(entry, "name", "agent")
            if "outbound" in entry:
                source = _take(entry["outbound"], {"source"})
                comments.drop(entry, "outbound")
                if "source" in source:
                    entry["source"] = source["source"]
                    if "source" in source.ca.items:
                        entry.ca.items["source"] = source.ca.items["source"]
        _add_settings(entry, settings, moved)


def _new_entries(links: List[AgentLink], raw_links: Any, settings: Dict[str, Any], moved: CommentedMap) -> List[Any]:
    """Entries for the file's agents with an environment's settings."""
    # The links as written, to keep how their source lists are written.
    written = {item["name"]: item for item in raw_links or [] if isinstance(item, dict)}
    entries = []
    for link in links:
        entry = CommentedMap(agent=link.name)
        _add_settings(entry, settings, moved)
        if link.files_required:
            entry["files_required"] = True
        if link.outbound is not None and link.outbound.source is not None:
            entry["source"] = _copy(written[link.name]["outbound"]["source"])
        entries.append(entry if len(entry) > 1 else link.name)
    return entries


def _take(config: Any, names: set[str]) -> CommentedMap:
    """Remove ``names`` from a raw config, with the comments on their lines."""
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


def _convert_connector(files: _Files, path: Path, connectors_dir: Path, connector: ConnectorFile) -> None:
    """Rewrite an old-shape connector file without agent_tool or middleware links; raises ValueError when the result
    wouldn't deploy the same."""
    doc = files.load(path, connectors_dir)
    comments = _Comments(doc)
    receives = connector.mode in ("inbound", "sync")
    level = "trigger" if receives else "call" if connector.type in CALL_TYPES else "result"
    section = LEVEL_SECTIONS[level]

    def entry_settings(config: Any) -> set[str]:
        names = dict.fromkeys(config or {})
        return set(split_config(connector.type, names)[level])

    config = doc.get("config")
    moved = _take(config, entry_settings(config))
    top_settings = {name: value for name, value in moved.items() if value is not None}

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
        if override.agents is None:
            # Built before the file's own agents become entries below.
            raw[section] = CommentedSeq(_new_entries(connector.agents or [], doc.get("agents"), settings, override_moved))
        else:
            _convert_entries(comments, raw["agents"], settings, override_moved)
            comments.rename(raw, "agents", section)
        if isinstance(override_config, CommentedMap) and not override_config:
            comments.drop(raw, "config")

    if doc.get("agents") is not None:
        _convert_entries(comments, doc["agents"], top_settings, moved)
        comments.rename(doc, "agents", section)
    if connector.type in ("http", "mcp") and receives:
        if not isinstance(config, CommentedMap):
            config = CommentedMap()
            doc.insert(list(doc).index("config" if "config" in doc else "mode"), "config", config)
        config.insert(0, "sync", connector.mode == "sync")
    elif isinstance(config, CommentedMap) and not config:
        comments.drop(doc, "config")
    comments.drop(doc, "mode")
    comments.attach()

    rewritten = yaml.safe_load(files.render(path))
    if ConnectorFile.model_validate({**rewritten, "key": connector.key}).specs() != connector.specs():
        raise ValueError("the new shape would deploy differently")


def _action_notes(connector: ConnectorFile, agents: Dict[str, AgentConfig]) -> List[str]:
    """What to change by hand for an old-shape file whose agents use it as a tool or from middleware."""
    key, tool = connector.key, SEND_TOOLS.get(connector.type)
    variants = connector.specs()
    actions: Dict[Tuple[str, str, str], Tuple[set[str], List[Optional[str]]]] = {}
    for environment, spec in variants:
        for action in spec["actions"]:
            outbound = action["outbound"]
            settings, environments = actions.setdefault((action["agent"], outbound["usage"], outbound["action_name"]), (set(), []))
            settings.update(action["settings"])
            environments.append(environment)

    notes = [
        f"connectors/{key}.yaml: not rewritten, since agents use it as a tool or from middleware; change them as noted, "
        "then replace mode and agents as lint shows"
    ]
    tools = "" if tool else f"; `connic tools` lists the tools of connectors/{key}.yaml"
    for (agent, usage, action_name), (settings, environments) in actions.items():
        config = agents.get(agent)
        where = config.source_path if config is not None else f"agent '{agent}'"
        if len(environments) == len(variants):
            only = ""
        elif None in environments:
            only = f" (not in {DEV})"
        else:
            only = f" (only in {', '.join(environments)})"
        if usage == "middleware":
            target, post = f'connector("{key}").{tool or "<tool>"}()', f'connector("{key}").post_message()'
            notes.append(f'{where}: its middleware sends with send_connector("{action_name}"){only}; call {target} instead{tools}')
        else:
            target, post = f"connector:{key}.{tool or '<tool>'}", f"connector:{key}.post_message"
            notes.append(f"{where}: replace its {action_name} tool{only} with {target}{tools}")
            if tool and config is not None and action_name in str(config.system_prompt or ""):
                notes.append(f"{where}: the prompt names {action_name}; the model sees this tool as {key}__{tool}")
        if settings and connector.type == "teams":
            notes.append(f"{where}: {target} replies in the conversation that started the run; use {post} to post to a channel")
        elif settings:
            names = sorted(settings)
            arguments = ", ".join("to" if name == "default_to" else name for name in names)
            notes.append(
                f"{where}: {action_name} sent with {', '.join(names)} from connectors/{key}.yaml; pass "
                f"{'it' if len(names) == 1 else 'them'} to {target} as {arguments}"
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


def _guardrail_entries(guardrails: dict):
    for direction in ("input", "output"):
        yield from guardrails.get(direction, [])
    for rules in guardrails.get("tools", {}).values():
        yield from rules


def _convert_guardrails(files: _Files, loader: ProjectLoader, path: Path, raw: dict, agents: dict, report: FixReport) -> None:
    """Keep declarations in place. A shared review can only move when all descendants agree."""
    relative = path.relative_to(files.root).as_posix()
    defaults = path.stem == "_defaults"
    configs = [
        config for config in agents.values()
        if config.source_path == relative or (defaults and (files.root / config.source_path).is_relative_to(path.parent))
    ]
    if not configs:
        return
    approval = raw.get("approval") or {}
    move = bool(approval.get("tools"))
    if move:
        original = ApprovalConfig.model_validate(approval).tool_rules()
        inherited = loader._load_defaults_chain(path)
        if defaults:
            inherited = inherited[:-1]
        parent_refs = {
            loader._tool_entry_ref(entry)
            for layer in inherited
            for entry in (layer.get("approval") or {}).get("tools", [])
        }
        rules = configs[0].approval.tool_rules() if configs[0].approval else {}
        overridden = bool(original.keys() & parent_refs)
        if defaults:
            for config in configs:
                effective = config.approval.tool_rules() if config.approval else {}
                if any(effective.get(ref) != rule for ref, rule in original.items()):
                    overridden = True
                    break
        if overridden or (defaults and loader._load_errors):
            report.notes.append(f"{relative}: approval.tools has overrides in other files. Move these together to guardrails.tools.")
            move = False

    def can_flatten(rule):
        config = rule.get("config") if isinstance(rule, dict) else None
        return (
            isinstance(config, dict) and config.keys() <= _GUARDRAIL_OPTIONS | {"model"}
            and not config.keys() & rule.keys()
        )

    if not move and not any(can_flatten(rule) for rule in _guardrail_entries(raw.get("guardrails") or {})):
        return
    doc = files.load(path, loader.agents_dir)
    comments = _Comments(doc)
    if doc.get("guardrails") is None:
        doc["guardrails"] = CommentedMap()
    guardrails = doc["guardrails"]
    for rule in _guardrail_entries(guardrails):
        if can_flatten(rule):
            options = rule["config"]
            values = _take(options, set(options))
            comments.drop(rule, "config")
            for key, value in values.items():
                rule[key] = value
                if key in values.ca.items:
                    rule.ca.items[key] = values.ca.items[key]
    if move:
        tools = guardrails.setdefault("tools", CommentedMap())
        for ref in original:
            rule = rules[ref]
            entry = rule.model_dump(include={"mode", "condition", "timeout", "message", "on_rejection"}, exclude_none=True)
            tools.setdefault(ref, CommentedSeq()).append(CommentedMap(entry))
        if not defaults and not inherited and not configs[0].approval.inputs and set(approval) <= {"tools", "timeout", "message", "on_rejection"}:
            comments.drop(doc, "approval")
        else:
            comments.drop(doc["approval"], "tools")
            if not doc["approval"]:
                comments.drop(doc, "approval")
    comments.attach()


def fix_deprecations(project_root: str = ".") -> FixReport:
    """Rewrite deprecated settings that have an exact replacement; notes say what's left to do by hand."""
    loader = ProjectLoader(project_root, validation_only=True)
    project = loader.project_root
    project_destination(loader.agents_dir, project)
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
        if not isinstance(raw, dict):
            continue
        if "guardrails" in raw or "approval" in raw:
            _convert_guardrails(files, loader, path, raw, agents, report)
        servers = raw.get("mcp_servers")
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
        # Agents that use the connector as a tool or from middleware change with it, which needs a person.
        if any(spec["actions"] for _, spec in connector.specs()):
            report.notes += _action_notes(connector, agents)
            continue
        path = loader.connectors_dir / f"{key}.yaml"
        try:
            _convert_connector(files, path, loader.connectors_dir, connector)
        except ValueError:
            files.forget(path)
            report.notes.append(f"connectors/{key}.yaml: can't be rewritten automatically; lint shows the new shape")
            continue
        converted.append(connector)
    report.notes += _same_line_notes(converted, connectors)

    report.changed = files.write()
    return report
