import ast
import asyncio
import fnmatch
import importlib.util
import inspect
import json
import re
import sys
import types
import warnings
from pathlib import Path, PurePosixPath
from threading import RLock
from typing import Any, Dict, List, Literal, Optional, Set, Union, get_args, get_origin, get_type_hints

import yaml
from pydantic import TypeAdapter
from pydantic.errors import PydanticUndefinedAnnotation, PydanticUserError

from .app_schema import APP_CONNECTOR_TYPES, LOCKFILES, AppFile
from .connector_fields import TOOL_OPERATIONS, textarea_items
from .connector_schema import CALL_TYPES, CONNECTOR_KEY_PATTERN, DEV, SECTIONS, ConnectorFile, waits_for_result
from .core import (
    Agent,
    AgentConfig,
    AgentType,
    CollectionPermissions,
    CustomGuardrail,
    DatabaseAccessConfig,
    FilesAccessConfig,
    FolderPermissions,
    McpServerConfig,
    Middleware,
    NamespacePermissions,
    RetrievalAccessConfig,
    RetryOptions,
    Tool,
    ToolHook,
)
from .decisions import DecisionDefinition, Key
from .manifest import DeploymentManifest, compile_manifest
from .project_paths import AUDIO_EXTENSIONS, PROJECT_DIRECTORIES, contained_source, excluded_project_path
from .terminal import escape_terminal_text
from .workflow import resolve_decision_step

MAX_CONNECTOR_WARNINGS = 100

# List of predefined tool names - SDK knows names only, not implementations
# Actual implementations are in the runner (backend/app/templates/predefined_tools/)
PREDEFINED_TOOL_NAMES = {
    "trigger_agent",
    "trigger_agent_at",
    "retrieval_query",
    "retrieval_store",
    "retrieval_delete",
    "retrieval_list_namespaces",
    "web_search",           # Search the web for real-time information (billed at your plan's web tool pricing)
    "web_read_page",        # Fetch a web page as markdown (billed at your plan's web tool pricing)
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
    # Database tools
    "db_find",              # Query documents with JSON filters
    "db_insert",            # Insert documents into a collection (auto-creates collection)
    "db_update",            # Update documents matching a filter
    "db_upsert",            # Update first matching document, or insert if none matches
    "db_delete",            # Delete documents matching a filter
    "db_count",             # Count documents matching a filter
    "db_list_collections",  # List all collections in the environment
    # File tools
    "file_list",            # List files and folders, with metadata filters
    "file_read",            # Read a file
    "file_read_text",       # Read line ranges from a UTF-8 file
    "file_search",          # Find literal text across files
    "file_patch",           # Apply exact replacements to a file version
    "file_write",           # Write a text file
    "file_update",          # Move or rename a file or folder, or update file metadata
    "file_delete",          # Delete a file or folder
    "file_share_link",      # Create links anyone can open to download files
}

PREDEFINED_TOOL_ALIASES = {
    "query_knowledge": "retrieval_query",
    "store_knowledge": "retrieval_store",
    "delete_knowledge": "retrieval_delete",
    "kb_list_namespaces": "retrieval_list_namespaces",
}

# Platform limits per agent; the backend enforces the same values at build time.
MAX_TOOLS_PER_AGENT = 200
MAX_ACCESS_ENTRIES = 100
_COLLECTION_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,49}$")
_RESERVED_COLLECTION_NAMES = frozenset({"id", "data", "created_at", "updated_at"})
_CONNECTOR_TOOL_RE = re.compile(r"^[a-z][a-z0-9_]*$")
# The model sees a connector tool as <key>__<tool>
MAX_CONNECTOR_TOOL_NAME_LENGTH = 64

_TOOL_IMPORT_LOCK = RLock()
_ACTIVE_TOOL_PROJECT_PATH: Optional[str] = None
_PROJECT_PACKAGES = ("tools", "middleware", "hooks", "guardrails")


def is_predefined_tool_name(name: str) -> bool:
    return name in PREDEFINED_TOOL_NAMES or name in PREDEFINED_TOOL_ALIASES


def _inline_schema_refs(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Replace Pydantic's $defs references with the definitions; a recursive one becomes a plain object."""
    definitions = schema.pop("$defs", {})

    def resolve(node: Any, expanding: frozenset) -> Any:
        if isinstance(node, list):
            return [resolve(item, expanding) for item in node]
        if not isinstance(node, dict):
            return node
        siblings = {key: resolve(value, expanding) for key, value in node.items() if key != "$ref"}
        ref = node.get("$ref")
        if not isinstance(ref, str):
            return siblings
        name = ref.removeprefix("#/$defs/")
        if name in expanding or name not in definitions:
            return {"type": "object", **siblings}
        return {**resolve(definitions[name], expanding | {name}), **siblings}

    return resolve(schema, frozenset())


def _tool_agent_signature_error(func) -> Optional[str]:
    """Tool agent functions are called as func(payload=<dict>) plus context if declared."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return None
    if "payload" not in params:
        return "must declare a 'payload' parameter (and optionally 'context')"
    extra_params = [
        name
        for name in params
        if name not in ("payload", "context")
    ]
    if extra_params:
        return (
            "may only declare 'payload' and optional 'context'; "
            f"remove these parameters: {', '.join(extra_params)}"
        )
    return None


def _agent_limit_errors(agent: Agent) -> List[str]:
    config = agent.config
    name = config.name
    errors = []
    tools_count = len(agent.tools) + (len(config.approval.inputs) if config.approval else 0)
    if tools_count > MAX_TOOLS_PER_AGENT:
        errors.append(
            f"Agent '{name}' exceeds tools limit: {tools_count} tools configured (max: {MAX_TOOLS_PER_AGENT})"
        )
    if config.concurrency and config.type in (AgentType.SEQUENTIAL, AgentType.WORKFLOW):
        errors.append(f"Agent '{name}' concurrency rules are not supported on {config.type.value} agents")
    if config.database and config.database.collections is not None:
        collections = config.database.collections
        if len(collections) > MAX_ACCESS_ENTRIES:
            errors.append(
                f"Agent '{name}' database.collections has too many entries: {len(collections)} (max: {MAX_ACCESS_ENTRIES})"
            )
        for collection in collections:
            if not _COLLECTION_NAME_RE.fullmatch(collection) or collection in _RESERVED_COLLECTION_NAMES:
                errors.append(
                    f"Agent '{name}' database.collections: invalid collection name '{collection}'. Use at most 50 "
                    "lowercase letters, digits, and underscores, starting with a letter; id, data, created_at, "
                    "and updated_at are reserved"
                )
    if config.retrieval and config.retrieval.namespaces is not None:
        namespaces = config.retrieval.namespaces
        if len(namespaces) > MAX_ACCESS_ENTRIES:
            errors.append(
                f"Agent '{name}' retrieval.namespaces has too many entries: {len(namespaces)} (max: {MAX_ACCESS_ENTRIES})"
            )
        if any(not namespace.strip() for namespace in namespaces):
            errors.append(
                f"Agent '{name}' retrieval.namespaces contains an invalid entry: namespace names must be non-empty strings"
            )
    return errors + _access_errors(config)


def _tool_resource(tool_name: str) -> Optional[str]:
    """The access resource a built-in tool reads or changes."""
    tool_name = PREDEFINED_TOOL_ALIASES.get(tool_name, tool_name)
    if tool_name not in PREDEFINED_TOOL_NAMES:
        return None
    if tool_name.startswith("db_"):
        return "database"
    if tool_name.startswith("retrieval_"):
        return "retrieval"
    if tool_name.startswith("file_") or tool_name in ("web_browser_upload", "web_browser_download"):
        return "files"
    return None


def _access_errors(config: AgentConfig) -> List[str]:
    """With access, every resource needs entries: in max size, and for each built-in tool that uses it."""
    access = config.access
    if access is None:
        return []
    errors = []
    for resource in ("database", "files", "retrieval", "apps"):
        entries = getattr(access, resource) or {}
        if len(entries) > MAX_ACCESS_ENTRIES:
            errors.append(
                f"Agent '{config.name}' access.{resource} has too many entries: {len(entries)} (max: {MAX_ACCESS_ENTRIES})"
            )
    for entry in [*config.tools, *config.discoverable_tools]:
        ref = next(iter(entry), None) if isinstance(entry, dict) else entry
        resource = _tool_resource(ref) if isinstance(ref, str) else None
        if resource and not getattr(access, resource):
            errors.append(
                f"Agent '{config.name}' uses {ref}, but access has no {resource} rules, so every call would be denied. "
                f"Add access.{resource} or remove the tool"
            )
    return errors


class ProjectLoader:
    """
    Loads a connic project from disk, discovering agents, tools, and middlewares.
    """
    
    def __init__(
        self,
        project_root: str = ".",
        api_spec_tools: Optional[Dict[str, Dict[str, Any]]] = None,
        validation_only: bool = False,
        connector_types: Optional[Dict[str, str]] = None,
        environment: Optional[str] = None,
        dev: bool = False,
    ):
        self.project_root = Path(project_root).resolve()
        self.agents_dir = self.project_root / "agents"
        self.tools_dir = self.project_root / "tools"
        self.middleware_dir = self.project_root / "middleware"
        self.schemas_dir = self.project_root / "schemas"
        self.guardrails_dir = self.project_root / "guardrails"
        self.decisions_dir = self.project_root / "decisions"
        self.hooks_dir = self.project_root / "hooks"
        self.connectors_dir = self.project_root / "connectors"
        self.apps_dir = self.project_root / "apps"

        # When True, use AST parsing instead of importing tool, middleware, or hook modules.
        # This avoids executing code and needing external dependencies at validation time.
        self._validation_only = validation_only

        # Cache for loaded modules to avoid reloading
        self._loaded_modules: Dict[str, Any] = {}
        self._runtime_tool_modules: Dict[str, Any] = {}
        # Index of tool module names to paths, built on first use
        self._tool_modules: Optional[Dict[str, Path]] = None
        # Cache for loaded middlewares
        self._loaded_middlewares: Dict[str, Optional[Middleware]] = {}
        # Cache for loaded schemas
        self._loaded_schemas: Dict[str, Dict[str, Any]] = {}
        # Cache for loaded custom guardrails
        self._loaded_guardrails: Dict[str, Optional[CustomGuardrail]] = {}
        # Cache for loaded tool hooks
        self._loaded_tool_hooks: Dict[str, Optional[ToolHook]] = {}
        # Cache for parsed _defaults.yaml files, keyed by their containing directory.
        # None means we've checked and the directory has no defaults file.
        self._defaults_cache: Dict[Path, Optional[Dict[str, Any]]] = {}
        # Errors accumulated during loading (checked by linter)
        self._load_errors: List[str] = []
        # Warnings for api: refs that can't be validated locally (no registry)
        self._api_spec_warnings: List[str] = []
        # Warnings for connector: refs to keys outside connectors/ (no connector_types given)
        self._connector_tool_warnings: List[str] = []
        # Warnings for connector files, such as watched agents that aren't in agents/
        self._connector_warnings: List[str] = []
        # Warnings for agents' apps entries whose app isn't deployed to the environment
        self._app_warnings: List[str] = []

        self._api_spec_tools: Dict[str, Dict[str, Any]] = api_spec_tools or {}
        # Types of the environment's connectors by key; None checks connector: refs against connectors/ only
        self._connector_types = connector_types
        # The environment connector: refs resolve for (dev: a connic dev environment); None takes every file in connectors/
        self._environment = environment
        self._dev = dev
        self._connector_file_types: Optional[Dict[str, str]] = None
        # Keys of files in connectors/ that aren't deployed to the environment
        self._connector_files_elsewhere: Set[str] = set()

    def compile_manifest(
        self,
        agents: List[Agent],
        connectors: Dict[str, ConnectorFile],
        apps: Dict[str, AppFile],
        file_hashes: Dict[Path, bytes],
    ) -> DeploymentManifest:
        """Compile a validated source snapshot, using this loader's environment selection."""
        if self._load_errors or not agents:
            raise ValueError("Cannot compile a project with invalid or missing agents")
        return compile_manifest(agents, connectors, apps, file_hashes, environment=self._environment, dev=self._dev)

    def _discover_agent_files(self) -> List[Path]:
        """Discover agent YAML files recursively under agents/."""
        agent_files: List[Path] = []
        seen_paths = set()

        for agent_file in self.agents_dir.rglob("*.yaml"):
            if excluded_project_path(agent_file.relative_to(self.agents_dir)):
                continue

            # _defaults.yaml files provide cascading defaults, not agents.
            if agent_file.stem == "_defaults":
                continue

            resolved_path = agent_file.resolve()
            if resolved_path in seen_paths:
                continue

            seen_paths.add(resolved_path)
            agent_files.append(agent_file)

        return sorted(agent_files, key=lambda path: path.relative_to(self.agents_dir).as_posix())

    def load_decisions(self) -> dict[str, dict]:
        """Validate all reusable decisions, including definitions called only by project code."""
        definitions = {}
        if self.decisions_dir.is_symlink():
            self._load_errors.append(f"Symbolic links are not allowed: {self.decisions_dir}")
            return definitions
        key = TypeAdapter(Key)
        for path in sorted(self.decisions_dir.rglob("*")):
            relative = path.relative_to(self.decisions_dir)
            if excluded_project_path(relative) or not path.is_file() or path.suffix not in {".yaml", ".yml"}:
                continue
            try:
                if path.suffix != ".yaml" or len(relative.parts) != 1:
                    raise ValueError("Decision files must use decisions/<name>.yaml")
                name = key.validate_python(path.stem)
                data = yaml.safe_load(contained_source(path, self.decisions_dir).read_text())
                definitions[name] = DecisionDefinition.model_validate(data).model_dump(exclude_none=True)
            except (OSError, ValueError, yaml.YAMLError) as exc:
                self._load_errors.append(f"Failed to load decision: decisions/{relative}: {exc}")
        return definitions

    def load_agents(self) -> List[Agent]:
        """
        Scans the agents directory and loads all defined agents.
        
        Returns:
            List of loaded Agent objects
        
        Raises:
            FileNotFoundError: If agents directory doesn't exist
        """
        if not self.agents_dir.exists():
            raise FileNotFoundError(f"Agents directory not found at {self.agents_dir}")

        agents = []
        errors = []
        
        loaded_names: Dict[str, Path] = {}
        decisions = self.load_decisions()

        for agent_file in self._discover_agent_files():
            try:
                agent = self._load_single_agent(agent_file, decisions)
                existing_file = loaded_names.get(agent.config.name)
                if existing_file:
                    existing_rel = existing_file.relative_to(self.project_root).as_posix()
                    current_rel = agent_file.relative_to(self.project_root).as_posix()
                    errors.append(
                        f"{current_rel}: duplicate agent name '{agent.config.name}' already defined in {existing_rel}"
                    )
                    continue

                loaded_names[agent.config.name] = agent_file
                agents.append(agent)
                self._load_errors.extend(_agent_limit_errors(agent))
            except Exception as e:
                errors.append(f"{agent_file.relative_to(self.project_root).as_posix()}: {e}")
        
        if errors:
            for error in errors:
                self._load_errors.append(f"Failed to load agent: {error}")

        # Detect A/B test variant agents by naming convention: {base-agent}-test-{name}
        base_agent_names = set(loaded_names.keys())
        for agent in agents:
            name = agent.config.name
            if "-test-" not in name:
                continue

            # Try all possible split points to find the longest matching base agent
            idx = 0
            matched_base = None
            while True:
                pos = name.find("-test-", idx)
                if pos == -1:
                    break
                candidate_base = name[:pos]
                candidate_test = name[pos + len("-test-"):]
                if candidate_base in base_agent_names and candidate_test:
                    matched_base = candidate_base
                    matched_test = candidate_test
                    # Keep looking for a longer base match
                idx = pos + 1

            if matched_base:
                agent.config.is_test_variant = True
                agent.config.base_agent_name = matched_base
                agent.config.test_name = matched_test
            else:
                # Name contains -test- but no base agent matches — load error
                self._load_errors.append(
                    f"Agent '{name}' looks like a test variant (contains '-test-') "
                    f"but no matching base agent was found. "
                    f"Expected a base agent named '{name.split('-test-')[0]}' to exist."
                )

        for agent in agents:
            config = agent.config
            if config.type in (AgentType.SEQUENTIAL, AgentType.WORKFLOW):
                for ref in config.agents:
                    if ref not in loaded_names:
                        location = f" ({config.source_path})" if config.source_path else ""
                        self._load_errors.append(
                            f"{config.type.value.capitalize()} agent '{config.name}'{location} references unknown agent '{ref}'"
                        )

        cycle = self._find_workflow_dependency_cycle(agents)
        if cycle:
            kind = "Workflow" if any(a.config.type == AgentType.WORKFLOW and a.config.name in cycle for a in agents) else "Sequential"
            self._load_errors.append(
                f"{kind} agent dependency cycle detected: " + " -> ".join(cycle)
            )

        return agents

    @staticmethod
    def _find_workflow_dependency_cycle(agents: List[Agent]) -> Optional[List[str]]:
        workflows = {
            agent.config.name: agent.config
            for agent in agents
            if agent.config.type in (AgentType.SEQUENTIAL, AgentType.WORKFLOW)
        }
        graph = {
            name: [ref for ref in config.agents if ref in workflows]
            for name, config in workflows.items()
        }
        states: Dict[str, int] = {}
        path: List[str] = []
        path_indices: Dict[str, int] = {}

        def visit(name: str) -> Optional[List[str]]:
            states[name] = 1
            path_indices[name] = len(path)
            path.append(name)

            for dependency in graph[name]:
                if states.get(dependency) == 1:
                    return path[path_indices[dependency]:] + [dependency]
                if states.get(dependency, 0) == 0:
                    cycle = visit(dependency)
                    if cycle:
                        return cycle

            path.pop()
            path_indices.pop(name)
            states[name] = 2
            return None

        for name in sorted(graph):
            if states.get(name, 0) == 0:
                cycle = visit(name)
                if cycle:
                    return cycle
        return None

    def load_agent(self, name: str) -> Agent:
        """
        Load a specific agent by name.
        
        Args:
            name: The agent name (filename without .yaml extension)
            
        Returns:
            The loaded Agent object
        """
        for agent in self.load_agents():
            if agent.config.name == name:
                return agent

        raise FileNotFoundError(f"Agent '{name}' not found under {self.agents_dir}")

    def _project_audio_error(self, path: str) -> Optional[str]:
        """Why ``path`` isn't an audio file that deploys with the project, or None."""
        parts = PurePosixPath(path.strip().strip("/")).parts
        if PurePosixPath(path.strip()).suffix.lower() not in AUDIO_EXTENSIONS:
            return "must be an MP3 or WAV file"
        if len(parts) < 2 or parts[0] not in PROJECT_DIRECTORIES or ".." in parts:
            return f"must be in one of the project folders: {', '.join(PROJECT_DIRECTORIES)}"
        if excluded_project_path(Path(*parts)) or not (self.project_root / Path(*parts)).is_file():
            return f"'{path.strip()}' doesn't exist in the project"
        return None

    def _read_connector_files(self) -> tuple[Dict[str, ConnectorFile], List[str]]:
        """Parse connectors/*.yaml, keyed by file name, with an error for each file that doesn't load."""
        if self.connectors_dir.is_symlink():
            return {}, [f"Symbolic links are not allowed: {self.connectors_dir}"]
        if not self.connectors_dir.is_dir():
            return {}, []

        connectors: Dict[str, ConnectorFile] = {}
        errors: List[str] = []
        for path in sorted(self.connectors_dir.rglob("*")):
            relative_path = path.relative_to(self.connectors_dir)
            if excluded_project_path(relative_path) or not path.is_file():
                continue
            relative = path.relative_to(self.project_root).as_posix()
            if path.suffix == ".yml":
                errors.append(f"{relative}: connector files must use the .yaml extension")
                continue
            if path.suffix != ".yaml":
                continue
            if len(relative_path.parts) > 1:
                errors.append(f"{relative}: connector files must be directly inside connectors/")
                continue
            try:
                with open(contained_source(path, self.connectors_dir), "r") as f:
                    data = yaml.safe_load(f)
                if not isinstance(data, dict):
                    raise ValueError("connector file must be a YAML mapping")
                if "key" in data:
                    raise ValueError("'key' comes from the file name and can't be set in the file")
                connectors[path.stem] = ConnectorFile.model_validate({**data, "key": path.stem})
            except Exception as e:
                errors.append(f"Failed to load connector: {relative}: {e}")
        return connectors, errors

    def load_connectors(self, agents: List[Agent]) -> Dict[str, ConnectorFile]:
        """
        Load the connectors declared in connectors/*.yaml, keyed by file name.

        A project without a connectors/ directory declares no connectors.
        Triggers, results and calls are checked against ``agents``.
        """
        connectors, errors = self._read_connector_files()
        self._load_errors.extend(errors)

        agents_by_name = {agent.config.name: agent for agent in agents}
        names: List[tuple[Optional[str], str, str]] = []
        actions: List[tuple[Optional[str], str, str, str]] = []
        for key, connector in connectors.items():
            location = f"connectors/{key}.yaml"
            for environment, spec in connector.specs():
                where = " (dev)" if environment == DEV else f" (environment '{environment}')" if environment else ""
                for trigger in spec["triggers"] if connector.type in CALL_TYPES else []:
                    hold_audio = trigger["settings"].get("hold_audio_path")
                    if isinstance(hold_audio, str) and hold_audio.strip() and "${" not in hold_audio:
                        error = self._project_audio_error(hold_audio)
                        if error:
                            self._load_errors.append(f"{location}{where}: hold_audio_path {error}")
                tool_agents = {action["agent"] for action in spec["actions"] if action["outbound"]["usage"] == "agent_tool"}
                for name in dict.fromkeys(entry["agent"] for section in (*SECTIONS, "actions") for entry in spec[section]):
                    agent = agents_by_name.get(name)
                    if agent is None:
                        self._load_errors.append(f"{location}{where}: agent '{name}' doesn't exist in agents/")
                    elif connector.type in CALL_TYPES and agent.config.voice_config is None:
                        self._load_errors.append(f"{location}{where}: agent '{name}' needs voice_config for phone calls")
                    elif name in tool_agents and agent.config.type != AgentType.LLM:
                        self._load_errors.append(
                            f"{location}{where}: agent '{name}' is a {agent.config.type.value} agent; "
                            "usage agent_tool needs an llm agent"
                        )
                for trigger in spec["triggers"] if connector.type == "connic" else []:
                    if len(self._connector_warnings) > MAX_CONNECTOR_WARNINGS:
                        break
                    for name in textarea_items(trigger["settings"].get("watched_agents")):
                        if "${" not in name and name not in agents_by_name:
                            if len(self._connector_warnings) == MAX_CONNECTOR_WARNINGS:
                                self._connector_warnings.append("Further watched agent warnings omitted")
                                break
                            self._connector_warnings.append(
                                f"{location}{where:.200}: watched agent '{name:.200}' of agent '{trigger['agent']:.200}' doesn't exist "
                                "in agents/, so it never starts the trigger"
                            )
                for result in spec["results"]:
                    for source_key in result["source"] or []:
                        source_connector = connectors.get(source_key)
                        if source_connector is None:
                            self._load_errors.append(
                                f"{location}{where}: source '{source_key}' of agent '{result['agent']}' isn't a "
                                "connector in connectors/"
                            )
                            continue
                        source_specs = (
                            [source_connector.for_environment(environment, dev=environment == DEV)]
                            if environment
                            else [source_spec for _, source_spec in source_connector.specs()]
                        )
                        if environment is None and source_connector.environments is not None:
                            self._load_errors.append(
                                f"{location}: source '{source_key}' is only deployed to "
                                f"{', '.join(source_connector.environments)}; list the same environments in this file"
                            )
                        if source_specs == [None]:
                            self._load_errors.append(
                                f"{location}{where}: source '{source_key}' isn't deployed to this environment"
                            )
                        elif any(
                            result["agent"] not in {trigger["agent"] for trigger in source_spec["triggers"]}
                            for source_spec in source_specs
                        ):
                            self._load_errors.append(
                                f"{location}{where}: source '{source_key}' has no trigger for agent '{result['agent']}'"
                            )
                for action in spec["actions"]:
                    action_name = action["outbound"]["action_name"]
                    for other_environment, other_agent, other_action, other_key in actions:
                        if (
                            other_key != key
                            and (other_agent, other_action) == (action["agent"], action_name)
                            and (environment is None or other_environment is None or environment == other_environment)
                        ):
                            self._load_errors.append(
                                f"{location}{where}: action '{action_name}' of agent '{action['agent']}' is also used by "
                                f"connectors/{other_key}.yaml"
                            )
                    actions.append((environment, action["agent"], action_name, key))
                for other_environment, other_name, other_key in names:
                    if (
                        other_key != key
                        and other_name == spec["name"]
                        and (environment is None or other_environment is None or environment == other_environment)
                    ):
                        self._load_errors.append(
                            f"{location}{where}: connector name '{spec['name']}' is also used by "
                            f"connectors/{other_key}.yaml"
                        )
                names.append((environment, spec["name"], key))

        return connectors

    def load_apps(
        self,
        connectors: Dict[str, ConnectorFile],
        check_sources: bool = True,
        agents: Optional[List[Agent]] = None,
    ) -> Dict[str, AppFile]:
        """
        Load the apps declared in apps/*.yaml, keyed by file name.

        Each app builds from the folder apps/<key>/. A project without an
        apps/ directory declares no apps. Connectors are checked against
        ``connectors`` and the ``apps`` of ``agents`` against the apps found.
        Pass ``check_sources=False`` for uploads that carry only apps/*.yaml,
        such as ``connic dev``.
        """
        if self.apps_dir.is_symlink():
            self._load_errors.append(f"Symbolic links are not allowed: {self.apps_dir}")
            return {}
        apps: Dict[str, AppFile] = {}
        folders = set()
        paths = sorted(self.apps_dir.iterdir()) if self.apps_dir.is_dir() else []
        for path in paths:
            if path.name.startswith("."):
                continue
            relative = path.relative_to(self.project_root).as_posix()
            if path.is_symlink():
                self._load_errors.append(f"Symbolic links are not allowed: {relative}")
                continue
            if path.is_dir():
                folders.add(path.name)
                continue
            if path.suffix == ".yml":
                self._load_errors.append(f"{relative}: app files must use the .yaml extension")
                continue
            if path.suffix != ".yaml":
                self._load_errors.append(f"{relative}: only apps/<key>.yaml files and apps/<key>/ folders belong in apps/")
                continue
            try:
                with open(contained_source(path, self.apps_dir), "r") as f:
                    data = yaml.safe_load(f)
                if not isinstance(data, dict):
                    raise ValueError("app file must be a YAML mapping")
                if "key" in data:
                    raise ValueError("'key' comes from the file name and can't be set in the file")
                app = AppFile.model_validate({**data, "key": path.stem})
            except Exception as e:
                self._load_errors.append(f"Failed to load app: {relative}: {e}")
                continue
            source = self.apps_dir / app.key
            if app.build is None:
                if source.exists():
                    self._load_errors.append(f"{relative}: apps/{app.key}/ is only built with build; add build or remove the folder")
            elif check_sources:
                if not source.is_dir() or source.is_symlink():
                    self._load_errors.append(f"{relative}: the app's source folder apps/{app.key}/ doesn't exist")
                elif not (source / "package.json").is_file():
                    self._load_errors.append(f"{relative}: apps/{app.key}/package.json doesn't exist")
                elif not any((source / lockfile).is_file() for lockfile in LOCKFILES):
                    self._load_errors.append(
                        f"{relative}: apps/{app.key}/ needs a lockfile ({', '.join(LOCKFILES)}) so builds are reproducible"
                    )
            apps[app.key] = app

        for folder in sorted(folders - set(apps)):
            self._load_errors.append(f"apps/{folder}/ has no apps/{folder}.yaml; add one or move the folder out of apps/")

        for key, app in apps.items():
            location = f"apps/{key}.yaml"
            for environment, spec in app.specs():
                where = " (dev)" if environment == DEV else f" (environment '{environment}')" if environment else ""
                for connector_key in spec["connectors"]:
                    connector = connectors.get(connector_key)
                    if connector is None:
                        self._load_errors.append(f"{location}{where}: connector '{connector_key}' isn't in connectors/")
                        continue
                    connector_specs = (
                        [connector.for_environment(environment, dev=environment == DEV)]
                        if environment
                        else [connector_spec for _, connector_spec in connector.specs()]
                    )
                    if connector.type not in APP_CONNECTOR_TYPES or not all(
                        waits_for_result(connector.type, connector_spec["config"])
                        for connector_spec in connector_specs
                        if connector_spec is not None
                    ):
                        self._load_errors.append(
                            f"{location}{where}: connector '{connector_key}' must be a websocket connector or an http "
                            "connector with config.sync true"
                        )
                    elif not connector.apps_only:
                        self._load_errors.append(
                            f"{location}{where}: connector '{connector_key}' needs apps_only: true in "
                            f"connectors/{connector_key}.yaml"
                        )
                    if environment is None and connector.environments is not None:
                        self._load_errors.append(
                            f"{location}: connector '{connector_key}' is only deployed to "
                            f"{', '.join(connector.environments)}; list the same environments in this file"
                        )
                    elif environment is not None and connector.for_environment(environment, dev=environment == DEV) is None:
                        self._load_errors.append(
                            f"{location}{where}: connector '{connector_key}' isn't deployed to this environment"
                        )

        for agent in agents or []:
            for entry in agent.config.apps:
                location = agent.config.source_path or f"agents/{agent.config.name}.yaml"
                app = apps.get(entry.app)
                if app is None:
                    self._load_errors.append(f"{location}: apps: app '{entry.app}' isn't in apps/")
                elif self._environment is not None and app.for_environment(self._environment, dev=self._dev) is None:
                    self._app_warnings.append(
                        f"{location}: apps: app '{entry.app}' isn't deployed to {self._environment}, "
                        "so the agent can't publish to it there"
                    )

        return apps

    def _parse_tool_entry(self, tool_entry: Any, label: str) -> tuple[str, Optional[str]]:
        if isinstance(tool_entry, str):
            return tool_entry, None
        if isinstance(tool_entry, dict):
            if len(tool_entry) != 1:
                raise ValueError(f"Conditional {label} entry must have exactly one key, got: {tool_entry}")
            return list(tool_entry.keys())[0], str(list(tool_entry.values())[0])

        field_name = "discoverable_tools" if label == "discoverable tool" else "tool"
        raise ValueError(f"Invalid {field_name} entry: {tool_entry}")

    def _resolve_agent_tool_entries(self, config: AgentConfig, entries: List[Any], label: str) -> List[Tool]:
        resolved_tools = []
        for tool_entry in entries:
            tool_ref, condition = self._parse_tool_entry(tool_entry, label)

            if condition:
                self._validate_condition(condition, tool_ref)

            try:
                resolved = self._resolve_tools(tool_ref)
            except Exception as e:
                self._load_errors.append(f"Agent '{config.name}': cannot resolve {label} '{tool_ref}': {e}")
                continue

            for tool in resolved:
                if condition:
                    tool.condition = condition
                resolved_tools.append(tool)

        return resolved_tools

    # Keys that must be set on each agent file itself.
    _AGENT_REQUIRED_KEYS = ("name", "description", "version")
    # Keys that may not appear in _defaults.yaml because they are per-agent identity
    # (allowing them would let multiple agents inherit the same name or description).
    # `version` is permitted in defaults so projects can pin a schema version once.
    _DEFAULTS_FORBIDDEN_KEYS = ("name", "description")

    def _load_defaults_for_directory(self, directory: Path) -> Optional[Dict[str, Any]]:
        """Load the _defaults.yaml for one directory, if present. Cached per-loader."""
        if directory in self._defaults_cache:
            return self._defaults_cache[directory]

        defaults_path = directory / "_defaults.yaml"
        if not defaults_path.is_file():
            self._defaults_cache[directory] = None
            return None

        with open(defaults_path, "r") as f:
            raw = yaml.safe_load(f)

        if raw is None:
            raw = {}

        rel = defaults_path.relative_to(self.project_root).as_posix()

        if not isinstance(raw, dict):
            raise ValueError(
                f"{rel}: defaults file must be a YAML mapping, got {type(raw).__name__}"
            )

        forbidden = sorted(k for k in self._DEFAULTS_FORBIDDEN_KEYS if k in raw)
        if forbidden:
            raise ValueError(
                f"{rel}: _defaults.yaml may not contain agent-identity fields "
                f"({', '.join(forbidden)}). These must be set on each agent file."
            )

        self._defaults_cache[directory] = raw
        return raw

    def _load_defaults_chain(self, agent_file: Path) -> List[Dict[str, Any]]:
        """Return the chain of _defaults dicts from agents_dir down to the agent file's parent."""
        rel_parent_parts = agent_file.parent.relative_to(self.agents_dir).parts
        directories = [self.agents_dir]
        current = self.agents_dir
        for part in rel_parent_parts:
            current = current / part
            directories.append(current)

        chain: List[Dict[str, Any]] = []
        for directory in directories:
            defaults = self._load_defaults_for_directory(directory)
            if defaults:
                chain.append(defaults)
        return chain

    def _merge_agent_dict(self, base: Dict[str, Any], overlay: Dict[str, Any], path: str = "") -> Dict[str, Any]:
        """Deep-merge two raw agent config dicts. Overlay wins on scalar collisions."""
        result: Dict[str, Any] = dict(base)
        for key, overlay_value in overlay.items():
            if key not in result:
                result[key] = overlay_value
                continue
            base_value = result[key]
            current_path = f"{path}.{key}" if path else key
            result[key] = self._merge_values(base_value, overlay_value, current_path)
        return result

    def _merge_values(self, base: Any, overlay: Any, path: str) -> Any:
        if isinstance(base, list) and isinstance(overlay, list):
            return self._merge_list(base, overlay, path)
        if isinstance(base, dict) and isinstance(overlay, dict):
            return self._merge_agent_dict(base, overlay, path)
        return overlay

    def _merge_list(self, base: List[Any], overlay: List[Any], path: str) -> List[Any]:
        if path in ("tools", "discoverable_tools", "approval.tools", "approval.inputs"):
            return self._merge_tool_list(base, overlay)
        if path == "mcp_servers":
            return self._merge_keyed_list(base, overlay, key="name")
        if path in ("guardrails.input", "guardrails.output") or path.startswith("guardrails.tools."):
            return self._merge_keyed_list(base, overlay, key="name")
        if path == "agents":
            # Sequential agents list of strings: dedup by string, preserving order.
            seen: List[Any] = []
            for item in list(base) + list(overlay):
                if item not in seen:
                    seen.append(item)
            return seen
        return list(overlay)

    @staticmethod
    def _tool_entry_ref(entry: Any) -> Optional[str]:
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict) and len(entry) == 1:
            return next(iter(entry.keys()))
        return None

    def _merge_tool_list(self, base: List[Any], overlay: List[Any]) -> List[Any]:
        overlay_refs = {self._tool_entry_ref(e) for e in overlay if self._tool_entry_ref(e) is not None}
        merged: List[Any] = []
        for entry in base:
            ref = self._tool_entry_ref(entry)
            if ref is not None and ref in overlay_refs:
                continue
            merged.append(entry)
        merged.extend(overlay)
        return merged

    @staticmethod
    def _merge_keyed_list(base: List[Any], overlay: List[Any], key: str) -> List[Any]:
        def name_of(entry: Any) -> Optional[str]:
            if isinstance(entry, dict):
                value = entry.get(key)
                return value if isinstance(value, str) else None
            return None

        overlay_names = {name_of(e) for e in overlay if name_of(e) is not None}
        merged: List[Any] = []
        for entry in base:
            n = name_of(entry)
            if n is not None and n in overlay_names:
                continue
            merged.append(entry)
        merged.extend(overlay)
        return merged

    def _load_single_agent(self, agent_file: Path, decisions: dict[str, dict]) -> Agent:
        """Load a single agent from a YAML file."""
        with open(agent_file, "r") as f:
            config_data = yaml.safe_load(f)

        if not config_data:
            raise ValueError(f"Empty configuration in {agent_file.name}")

        if not isinstance(config_data, dict):
            raise ValueError(f"Agent configuration must be a YAML mapping, got {type(config_data).__name__}")

        # Identity fields must be present in the agent file itself — they cannot
        # be inherited from a _defaults.yaml.
        missing_identity = [k for k in self._AGENT_REQUIRED_KEYS if k not in config_data]
        if missing_identity:
            raise ValueError(
                f"Agent file is missing required field(s): {', '.join(missing_identity)}. "
                "These must be set on the agent itself and cannot come from _defaults.yaml."
            )

        # Apply cascading _defaults.yaml files (root → deepest), then the agent's
        # own values on top.
        defaults_chain = self._load_defaults_chain(agent_file)
        if defaults_chain:
            merged: Dict[str, Any] = {}
            for defaults in defaults_chain:
                merged = self._merge_agent_dict(merged, defaults)
            # A workflow's steps replace an agents list inherited from _defaults.yaml.
            if config_data.get("type", merged.get("type")) == AgentType.WORKFLOW:
                merged.pop("agents", None)
            config_data = self._merge_agent_dict(merged, config_data)

        # Parse retry_options as its configuration model
        if "retry_options" in config_data and config_data["retry_options"]:
            config_data["retry_options"] = RetryOptions(**config_data["retry_options"])
        
        # Handle mcp_servers as list of nested objects
        if "mcp_servers" in config_data and config_data["mcp_servers"]:
            config_data["mcp_servers"] = [
                McpServerConfig(**server) if isinstance(server, dict) else server
                for server in config_data["mcp_servers"]
            ]
        
        # Handle database access config
        if "database" in config_data and config_data["database"]:
            db_raw = dict(config_data["database"])
            if "collections" in db_raw and isinstance(db_raw["collections"], list):
                # Simple format: flat list -> dict with empty per-collection permissions
                db_raw["collections"] = {name: CollectionPermissions() for name in db_raw["collections"]}
            elif "collections" in db_raw and isinstance(db_raw["collections"], dict):
                # Advanced format: dict with optional per-collection overrides
                db_raw["collections"] = {
                    name: CollectionPermissions(**(perms or {}))
                    for name, perms in db_raw["collections"].items()
                }
            config_data["database"] = DatabaseAccessConfig(**db_raw)

        # Handle retrieval access config
        retrieval_raw = config_data.get("retrieval")
        if retrieval_raw is None:
            retrieval_raw = config_data.get("knowledge")
        if retrieval_raw:
            rt_raw = dict(retrieval_raw)
            if "namespaces" in rt_raw and isinstance(rt_raw["namespaces"], list):
                # Simple format: flat list -> dict with empty per-namespace permissions
                rt_raw["namespaces"] = {name: NamespacePermissions() for name in rt_raw["namespaces"]}
            elif "namespaces" in rt_raw and isinstance(rt_raw["namespaces"], dict):
                # Advanced format: dict with optional per-namespace overrides
                rt_raw["namespaces"] = {
                    name: NamespacePermissions(**(perms or {}))
                    for name, perms in rt_raw["namespaces"].items()
                }
            config_data["retrieval"] = RetrievalAccessConfig(**rt_raw)
        config_data.pop("knowledge", None)

        # Handle files access config
        if "files" in config_data and config_data["files"]:
            files_raw = dict(config_data["files"])
            if "folders" in files_raw and isinstance(files_raw["folders"], list):
                # Simple format: flat list -> dict with empty per-folder permissions
                files_raw["folders"] = {name: FolderPermissions() for name in files_raw["folders"]}
            elif "folders" in files_raw and isinstance(files_raw["folders"], dict):
                # Advanced format: dict with optional per-folder overrides
                files_raw["folders"] = {
                    name: FolderPermissions(**(perms or {}))
                    for name, perms in files_raw["folders"].items()
                }
            config_data["files"] = FilesAccessConfig(**files_raw)

        # Convert type string to enum if present
        if "type" in config_data and isinstance(config_data["type"], str):
            config_data["type"] = AgentType(config_data["type"])
        
        # Parse config
        config = AgentConfig.model_validate(config_data, context={"decisions": decisions})
        config.source_path = agent_file.relative_to(self.project_root).as_posix()
        if config.approval and config.approval.tools:
            warnings.warn(
                f"{config.source_path}: approval.tools is deprecated. Use guardrails.tools or run connic lint --fix.",
                DeprecationWarning, stacklevel=2,
            )
        for step in config.steps:
            if isinstance(step, dict) and isinstance(step.get("decide"), str):
                resolve_decision_step(step, decisions)
        
        # Load output schema if specified (LLM agents only)
        if config.output_schema is not None:
            if config.type == AgentType.LLM:
                try:
                    config.output_schema_dict = self._load_schema(config.output_schema)
                except (OSError, ValueError) as exc:
                    raise ValueError(f"Cannot load output_schema '{config.output_schema}' for agent '{config.name}': {exc}") from exc
            else:
                print(escape_terminal_text(f"Warning: output_schema is only supported for LLM agents. Ignoring for '{config.name}' (type: {config.type.value})"))
        
        tools = []
        discoverable_tools = []

        if config.type == AgentType.LLM:
            tools = self._resolve_agent_tool_entries(config, config.tools, "tool")
            discoverable_tools = self._resolve_agent_tool_entries(
                config,
                config.discoverable_tools,
                "discoverable tool",
            )
            keypad = config.voice_config.keypad if config.voice_config else None
            for key, tool_ref in (keypad or {}).items():
                tool = next((tool for tool in tools if tool.ref == tool_ref), None)
                if tool and tool.parameters.get("required"):
                    self._load_errors.append(
                        f"Agent '{config.name}': voice_config.keypad key '{key}' runs '{tool_ref}' without arguments, "
                        "so the tool cannot have required parameters"
                    )

        elif config.type == AgentType.TOOL:
            # Tool agents: resolve the single tool_name
            if config.tool_name:
                if is_predefined_tool_name(config.tool_name):
                    self._load_errors.append(
                        f"Tool agent '{config.name}': tool_name must reference a custom tool under tools/. "
                        f"Predefined tool '{config.tool_name}' is not allowed as a tool agent body; "
                        "wrap it in a custom tool if you need to call it from a tool agent."
                    )
                elif config.tool_name.startswith("api:"):
                    self._load_errors.append(
                        f"Tool agent '{config.name}': tool_name must reference a custom tool under tools/. "
                        f"API spec tool '{config.tool_name}' is not allowed as a tool agent body."
                    )
                elif config.tool_name.startswith("connector:"):
                    self._load_errors.append(
                        f"Tool agent '{config.name}': tool_name must reference a custom tool under tools/. "
                        f"Connector tool '{config.tool_name}' is not allowed as a tool agent body."
                    )
                elif "*" in config.tool_name:
                    self._load_errors.append(
                        f"Tool agent '{config.name}': tool_name must reference one custom tool under tools/. "
                        f"Wildcard '{config.tool_name}' is not allowed as a tool agent body."
                    )
                else:
                    try:
                        resolved = self._resolve_tools(config.tool_name)
                        if len(resolved) != 1 or any(tool.is_predefined or tool.func is None for tool in resolved):
                            raise ValueError("tool_name must resolve to exactly one custom tool")
                        tools.extend(resolved)
                        sig_error = _tool_agent_signature_error(resolved[0].func)
                        if sig_error:
                            self._load_errors.append(
                                f"Tool agent '{config.name}': function '{config.tool_name}' {sig_error}. "
                                "The trigger payload is passed as payload=<dict>."
                            )
                    except Exception as e:
                        self._load_errors.append(f"Tool agent '{config.name}': cannot resolve tool '{config.tool_name}': {e}")

        tool_names = {t.name for t in tools}
        discoverable_names = {t.name for t in discoverable_tools}
        overlap = tool_names & discoverable_names
        if overlap:
            raise ValueError(
                f"Tools cannot appear in both 'tools' and 'discoverable_tools': {', '.join(sorted(overlap))}"
            )

        all_tools_for_dedup = tools + discoverable_tools
        duplicate_tool_names: Dict[str, List[str]] = {}
        for tool in all_tools_for_dedup:
            duplicate_tool_names.setdefault(tool.name, []).append(tool.ref or tool.name)
        if config.approval:
            for entry in config.approval.inputs:
                name = next(iter(entry))
                duplicate_tool_names.setdefault(name, []).append(name)
        if config.sandbox is not None and config.sandbox.enabled:
            duplicate_tool_names.setdefault("run_code", []).append("sandbox")

        collisions = {
            tool_name: refs
            for tool_name, refs in duplicate_tool_names.items()
            if len(refs) > 1
        }
        if collisions:
            messages = [
                f"'{tool_name}' via {', '.join(sorted(refs))}"
                for tool_name, refs in sorted(collisions.items())
            ]
            raise ValueError(
                "Agent exposes duplicate tool names. Tool function names must be unique within an agent: "
                + "; ".join(messages)
            )

        has_discoverable_mcp = any(mcp.discoverable for mcp in config.mcp_servers)

        if discoverable_tools or has_discoverable_mcp:
            existing_names = {t.name for t in tools}
            if "search_tools" not in existing_names:
                tools.append(self._create_predefined_tool_marker("search_tools"))
            if "use_tool" not in existing_names:
                tools.append(self._create_predefined_tool_marker("use_tool"))

        return Agent(config=config, tools=tools, discoverable_tools=discoverable_tools)

    def _resolve_tools(self, tool_ref: str) -> List[Tool]:
        """Resolve a tool reference to one or more Tool instances (file tools, api: spec, wildcards, predefined)."""
        if is_predefined_tool_name(tool_ref):
            return [self._create_predefined_tool_marker(tool_ref)]

        if tool_ref.startswith("api:"):
            return self._resolve_api_spec_tools(tool_ref[4:])

        if tool_ref.startswith("connector:"):
            return self._resolve_connector_tools(tool_ref[len("connector:"):])

        if "*" in tool_ref:
            return self._resolve_wildcard(tool_ref)

        parts = tool_ref.split(".")

        if len(parts) < 2:
            raise ValueError(
                f"Invalid tool reference '{tool_ref}'. "
                "Use 'module.function' or 'directory.module.function' format "
                "(e.g., 'calculator.add' or 'billing.calculator.add'), "
                "'api:spec_name.tool_name' for API spec tools, "
                "'connector:key.tool' for connector tools, "
                f"or a predefined tool name ({', '.join(sorted(PREDEFINED_TOOL_NAMES))})."
            )

        module_name = ".".join(parts[:-1])
        function_name = parts[-1]

        resolved_module_name = self._resolve_tool_module_name(module_name)
        module = self._load_tool_module(resolved_module_name)

        func = getattr(module, function_name, None)
        if func is None:
            raise ValueError(f"Function '{function_name}' not found in module '{resolved_module_name}'")

        if not callable(func):
            raise ValueError(f"'{function_name}' in module '{resolved_module_name}' is not callable")

        if getattr(func, "__module__", None) != f"tools.{resolved_module_name}":
            raise ValueError(
                f"Function '{function_name}' is not defined in module '{resolved_module_name}'"
            )

        is_async = asyncio.iscoroutinefunction(func)
        description = inspect.getdoc(func) or "No description provided."
        schema = self._generate_schema(func)

        return [Tool(
            name=function_name,
            description=description,
            func=func,
            is_async=is_async,
            parameters=schema,
            ref=f"{resolved_module_name}.{function_name}",
        )]

    def _resolve_wildcard(self, tool_ref: str) -> List[Tool]:
        """Match predefined names or file-based functions against a fnmatch pattern."""
        parts = tool_ref.split(".", 1)
        if len(parts) == 1:
            names = {
                name
                for name in PREDEFINED_TOOL_NAMES
                if fnmatch.fnmatch(name, tool_ref)
            }
            if not names:
                raise ValueError(f"Wildcard '{tool_ref}' matched no tools")
            return [self._create_predefined_tool_marker(name) for name in sorted(names)]

        module_part, pattern = parts

        matched_tools: List[Tool] = []

        tool_modules = self._discover_tool_modules()
        if module_part in tool_modules:
            try:
                module = self._load_tool_module(module_part)
                for func_name, func in inspect.getmembers(module, inspect.isfunction):
                    if func_name.startswith("_"):
                        continue
                    if getattr(func, "__module__", None) != f"tools.{module_part}":
                        continue
                    if not fnmatch.fnmatch(func_name, pattern):
                        continue

                    is_async = asyncio.iscoroutinefunction(func)
                    description = inspect.getdoc(func) or "No description provided."
                    schema = self._generate_schema(func)

                    matched_tools.append(Tool(
                        name=func_name,
                        description=description,
                        func=func,
                        is_async=is_async,
                        parameters=schema,
                        ref=f"{module_part}.{func_name}",
                    ))
            except Exception as e:
                self._load_errors.append(f"Wildcard '{tool_ref}': failed to load module '{module_part}': {e}")

        if not matched_tools:
            raise ValueError(f"Wildcard '{tool_ref}' matched no tools")

        return matched_tools

    def _resolve_api_spec_tools(self, stripped_ref: str) -> List[Tool]:
        """Resolve an api: prefixed tool reference (exact or wildcard) against the API spec registry."""
        if not self._api_spec_tools:
            self._api_spec_warnings.append(f"api:{stripped_ref}")
            return []

        if "*" in stripped_ref:
            parts = stripped_ref.split(".", 1)
            if len(parts) != 2:
                raise ValueError(
                    f"Invalid API spec wildcard 'api:{stripped_ref}'. "
                    "Use 'api:spec_name.pattern' format (e.g., 'api:my_api.*')"
                )
            spec_name, pattern = parts
            if spec_name not in self._api_spec_tools:
                raise ValueError(f"API spec '{spec_name}' not found in registry")

            matched = []
            for tool_name, tool_def in self._api_spec_tools[spec_name].items():
                if fnmatch.fnmatch(tool_name, pattern):
                    matched.append(self._make_api_spec_tool(spec_name, tool_name, tool_def))
            if not matched:
                raise ValueError(f"Wildcard 'api:{stripped_ref}' matched no tools")
            return matched

        parts = stripped_ref.split(".")
        if len(parts) < 2:
            raise ValueError(
                f"Invalid API spec tool reference 'api:{stripped_ref}'. "
                "Use 'api:spec_name.tool_name' format (e.g., 'api:my_api.users_get')"
            )

        spec_name = ".".join(parts[:-1])
        tool_name = parts[-1]

        if spec_name not in self._api_spec_tools:
            raise ValueError(f"API spec '{spec_name}' not found in registry")

        spec_tools = self._api_spec_tools[spec_name]
        if tool_name not in spec_tools:
            raise ValueError(
                f"Tool '{tool_name}' not found in API spec '{spec_name}'. "
                f"Available: {', '.join(sorted(spec_tools.keys()))}"
            )

        return [self._make_api_spec_tool(spec_name, tool_name, spec_tools[tool_name])]

    def _make_api_spec_tool(self, spec_name: str, tool_name: str, tool_def: Dict[str, Any]) -> Tool:
        return Tool(
            name=tool_name,
            description=tool_def.get("description", f"{tool_def.get('method', 'GET')} {tool_def.get('path', '')}"),
            func=None,
            is_async=True,
            parameters=tool_def.get("parameters", {"type": "object", "properties": {}, "required": []}),
            is_predefined=True,
            ref=f"api:{spec_name}.{tool_name}",
        )

    def _resolve_connector_tools(self, stripped_ref: str) -> List[Tool]:
        """Resolve a connector: tool reference (exact or wildcard) against the operations of the connector's type."""
        key, _, tool_name = stripped_ref.partition(".")
        if not CONNECTOR_KEY_PATTERN.fullmatch(key) or not _CONNECTOR_TOOL_RE.fullmatch(tool_name.replace("*", "x")):
            raise ValueError(
                f"Invalid connector tool reference 'connector:{stripped_ref}'. "
                "Use 'connector:key.tool' (e.g., 'connector:support-bot.get_chat') "
                "or a wildcard such as 'connector:support-bot.get_*'"
            )

        if self._connector_file_types is None:
            connectors, _ = self._read_connector_files()
            self._connector_file_types = {
                name: connector.type
                for name, connector in connectors.items()
                if self._environment is None or connector.for_environment(self._environment, dev=self._dev) is not None
            }
            self._connector_files_elsewhere = set(connectors) - set(self._connector_file_types)
        connector_type = self._connector_file_types.get(key) or (self._connector_types or {}).get(key)

        if connector_type is None:
            if key in self._connector_files_elsewhere:
                raise ValueError(f"Connector '{key}' in connectors/{key}.yaml isn't deployed to this environment")
            if (self.connectors_dir / f"{key}.yaml").is_file():
                # The file doesn't load; load_connectors reports why
                return [self._make_connector_tool(key, tool_name)]
            if self._connector_types is not None:
                raise ValueError(f"Connector '{key}' not found in connectors/ or the environment")
            self._connector_tool_warnings.append(
                f"connector:{stripped_ref}: connector '{key}' isn't in connectors/; the deploy checks it"
            )
            return [self._make_connector_tool(key, tool_name)]

        operations = TOOL_OPERATIONS.get(connector_type, frozenset())
        if "*" in tool_name:
            matched = sorted(operation for operation in operations if fnmatch.fnmatch(operation, tool_name))
            if not matched:
                raise ValueError(f"Wildcard 'connector:{stripped_ref}' matched no tools of {connector_type} connector '{key}'")
            return [self._make_connector_tool(key, operation) for operation in matched]

        if tool_name not in operations:
            raise ValueError(
                f"Tool '{tool_name}' not found in {connector_type} connector '{key}'. "
                f"Available: {', '.join(sorted(operations)) or 'none'}"
            )
        return [self._make_connector_tool(key, tool_name)]

    def _make_connector_tool(self, key: str, tool_name: str) -> Tool:
        """A connector tool the runner injects; a wildcard stays one deferred tool until the deploy expands it."""
        name = f"{key}__{tool_name}"
        if "*" not in tool_name and len(name) > MAX_CONNECTOR_TOOL_NAME_LENGTH:
            raise ValueError(
                f"The model sees this tool as '{name}', {len(name)} characters "
                f"(max: {MAX_CONNECTOR_TOOL_NAME_LENGTH}). Use a shorter connector key"
            )
        return Tool(
            name=name,
            description="",
            func=None,
            is_async=True,
            parameters={},
            is_predefined=True,
            ref=f"connector:{key}.{tool_name}",
        )

    def _validate_condition(self, condition: str, tool_ref: str) -> None:
        """Validate that a condition expression is syntactically valid Python."""
        try:
            ast.parse(condition, mode='eval')
        except SyntaxError as e:
            raise ValueError(
                f"Invalid condition syntax '{condition}' for tool '{tool_ref}': {e}"
            )

    def _create_predefined_tool_marker(self, tool_name: str) -> Tool:
        """
        Create a marker for a predefined tool.
        The actual implementation will be injected by the runner at build time.
        """
        return Tool(
            name=tool_name,
            description="",  # Will be set by runner
            func=None,       # Will be injected by runner
            is_async=True,   # Will be set by runner
            parameters={},   # Will be set by runner
            is_predefined=True,  # Marker for runner to inject implementation
            ref=tool_name,
        )

    def _load_schema(self, schema_name: str) -> Dict[str, Any]:
        """
        Load a JSON Schema file from the schemas/ directory.
        
        Args:
            schema_name: Name of the schema file (without .json extension)
            
        Returns:
            The parsed JSON Schema as a dictionary
            
        Raises:
            FileNotFoundError: If schema file doesn't exist
            json.JSONDecodeError: If schema file is not valid JSON
        """
        if not schema_name or schema_name.startswith(".") or any(char in schema_name for char in "/\\:\0"):
            raise ValueError(f"Schema '{schema_name}' must be a bare identifier (no path separators)")

        # Check cache first
        if schema_name in self._loaded_schemas:
            return self._loaded_schemas[schema_name]
        
        if self.schemas_dir.is_symlink():
            raise ValueError(f"Schema '{schema_name}' must stay within the project's schemas directory")
        schemas_root = contained_source(self.schemas_dir, self.project_root)
        schema_file = contained_source(schemas_root / f"{schema_name}.json", schemas_root)
        if not schema_file.exists():
            raise FileNotFoundError(f"Schema '{schema_name}' not found at {schema_file}")
        
        with open(schema_file, "r") as f:
            schema_dict = json.load(f)
        
        # Validate it's a valid JSON Schema structure
        if not isinstance(schema_dict, dict):
            raise ValueError(f"Schema '{schema_name}' must be a JSON object")
        
        if "type" not in schema_dict:
            raise ValueError(f"Schema '{schema_name}' must have a 'type' field")

        from jsonschema.exceptions import SchemaError
        from jsonschema.validators import validator_for

        try:
            validator_for(schema_dict).check_schema(schema_dict)
        except SchemaError as exc:
            raise ValueError(f"{exc.json_path}: {exc.message}") from exc

        # Cache the loaded schema
        self._loaded_schemas[schema_name] = schema_dict
        return schema_dict

    def discover_schemas(self) -> List[str]:
        """
        Discover all available schemas in the schemas/ directory.
        
        Returns:
            List of schema names (without .json extension)
        """
        if not self.schemas_dir.exists():
            return []
        
        schemas = []
        for schema_file in self.schemas_dir.glob("*.json"):
            if not schema_file.name.startswith("_"):
                schemas.append(schema_file.stem)
        
        return sorted(schemas)

    def _generate_schema(self, func) -> Dict[str, Any]:
        """
        Generate a JSON Schema for a function's parameters.
        
        Uses type hints and docstring to build a schema suitable for LLM function calling.
        """
        sig = inspect.signature(func)

        unsupported_kinds = {
            inspect.Parameter.POSITIONAL_ONLY: "positional-only",
            inspect.Parameter.VAR_POSITIONAL: "*args",
            inspect.Parameter.VAR_KEYWORD: "**kwargs",
        }
        unsupported = [
            f"{name} ({unsupported_kinds[param.kind]})"
            for name, param in sig.parameters.items()
            if param.kind in unsupported_kinds
        ]
        if unsupported:
            raise ValueError(
                "Tool functions must use named parameters; unsupported parameters: "
                + ", ".join(unsupported)
            )
        
        # Try to get type hints (handles forward references)
        try:
            hints = get_type_hints(func)
        except Exception:
            hints = {}
        
        # Parse docstring for parameter descriptions
        param_docs = self._parse_docstring_params(func.__doc__ or "")
        
        properties = {}
        required = []

        for name, param in sig.parameters.items():
            # Skip hidden parameters that are auto-injected at runtime
            if name == 'context':
                continue
            
            # Get type from hints or annotation
            annotation = hints.get(name, param.annotation)
            
            # Convert Python type to JSON Schema type
            prop_schema = self._type_to_schema(annotation)
            
            # Add description from docstring if available
            if name in param_docs:
                prop_schema["description"] = param_docs[name]
            
            properties[name] = prop_schema
            
            # Parameter is required if it has no default value
            if param.default == inspect.Parameter.empty:
                required.append(name)
                
        return {
            "type": "object",
            "properties": properties,
            "required": required
        }
    
    def _type_to_schema(self, annotation) -> Dict[str, Any]:
        """Convert a Python type annotation to JSON Schema."""
        if annotation == inspect.Parameter.empty:
            return {"type": "string"}
        
        # Handle None type
        if annotation is type(None):
            return {"type": "null"}
        
        # Basic type mapping
        type_map = {
            str: {"type": "string"},
            int: {"type": "integer"},
            float: {"type": "number"},
            bool: {"type": "boolean"},
            list: {"type": "array"},
            dict: {"type": "object"},
            type(None): {"type": "null"},
        }
        
        # Check for basic types first
        if annotation in type_map:
            return type_map[annotation].copy()
        
        # Handle generic types (List[X], Dict[K, V], Optional[X], etc.)
        origin = get_origin(annotation)
        args = get_args(annotation)

        if origin is Literal:
            schema = {"enum": list(args)}
            value_types = {type(value) for value in args}
            if len(value_types) == 1:
                schema.update(self._type_to_schema(type(args[0])))
            return schema
        
        if origin is Union or origin is types.UnionType:
            # Handle Optional[X] / X | None, which is Union[X, None]
            non_none_args = [a for a in args if a is not type(None)]
            if len(non_none_args) == 1:
                # This is Optional[X]
                return self._type_to_schema(non_none_args[0])
            if non_none_args:
                return {"anyOf": [self._type_to_schema(arg) for arg in non_none_args]}
            return {"type": "string"}
        
        if origin is list:
            schema: Dict[str, Any] = {"type": "array"}
            if args:
                schema["items"] = self._type_to_schema(args[0])
            return schema

        if origin is dict:
            schema: Dict[str, Any] = {"type": "object"}
            if len(args) >= 2:
                schema["additionalProperties"] = self._type_to_schema(args[1])
            return schema

        # Pydantic models, TypedDicts, dataclasses, Enums, Any; string for types it can't describe
        try:
            return _inline_schema_refs(TypeAdapter(annotation).json_schema())
        except (PydanticUserError, PydanticUndefinedAnnotation):
            return {"type": "string"}
    
    def _parse_docstring_params(self, docstring: str) -> Dict[str, str]:
        """
        Parse parameter descriptions from a docstring.
        
        Supports Google-style docstrings:
            Args:
                param_name: Description of the parameter
        """
        params = {}
        
        if not docstring:
            return params
        
        lines = docstring.split('\n')
        in_args_section = False
        current_param = None
        current_desc = []
        
        for line in lines:
            stripped = line.strip()
            
            # Check for Args: section start
            if stripped.lower() in ('args:', 'arguments:', 'parameters:'):
                in_args_section = True
                continue
            
            # Check for section end (Returns:, Raises:, etc.)
            if stripped.lower().endswith(':') and not stripped.startswith(' '):
                if in_args_section and current_param:
                    params[current_param] = ' '.join(current_desc).strip()
                in_args_section = False
                current_param = None
                current_desc = []
                continue
            
            if in_args_section and stripped:
                # Check if this is a new parameter (contains ':')
                if ':' in stripped and not stripped.startswith(' '):
                    # Save previous parameter
                    if current_param:
                        params[current_param] = ' '.join(current_desc).strip()
                    
                    # Parse new parameter
                    parts = stripped.split(':', 1)
                    # Handle "param_name (type)" format
                    param_part = parts[0].strip()
                    if '(' in param_part:
                        param_part = param_part.split('(')[0].strip()
                    current_param = param_part
                    current_desc = [parts[1].strip()] if len(parts) > 1 else []
                elif current_param:
                    # Continuation of previous parameter description
                    current_desc.append(stripped)
        
        # Don't forget the last parameter
        if current_param:
            params[current_param] = ' '.join(current_desc).strip()
        
        return params

    def _load_tool_module(self, module_name: str):
        """
        Dynamically loads a Python module from the tools/ directory.
        In validation mode, uses AST parsing to extract function metadata.

        Args:
            module_name: Exact dotted module name relative to tools/
            
        Returns:
            The loaded module object
        """
        tool_modules = self._discover_tool_modules()
        file_path = tool_modules.get(module_name)
        if file_path is None:
            raise FileNotFoundError(f"Tool module '{module_name}' not found under {self.tools_dir}")

        if self._validation_only:
            if module_name in self._loaded_modules:
                return self._loaded_modules[module_name]
            module = self._load_module_from_ast(f"tools.{module_name}", file_path)
            self._loaded_modules[module_name] = module
            return module

        with _TOOL_IMPORT_LOCK:
            self._activate_tool_imports()
            if module_name in self._loaded_modules:
                return self._loaded_modules[module_name]

            import_name = f"tools.{module_name}"
            spec = importlib.util.spec_from_file_location(import_name, file_path)
            if not spec or not spec.loader:
                raise ImportError(f"Could not load module spec for {file_path}")

            module = importlib.util.module_from_spec(spec)
            sys.modules[import_name] = module

            try:
                spec.loader.exec_module(module)
            except Exception:
                if sys.modules.get(import_name) is module:
                    del sys.modules[import_name]
                raise

            self._loaded_modules[module_name] = module
            self._remember_runtime_tool_modules()
            return module

    def _activate_tool_imports(self) -> None:
        global _ACTIVE_TOOL_PROJECT_PATH

        project_path = str(self.project_root)
        if _ACTIVE_TOOL_PROJECT_PATH == project_path:
            return

        if _ACTIVE_TOOL_PROJECT_PATH is not None:
            try:
                sys.path.remove(_ACTIVE_TOOL_PROJECT_PATH)
            except ValueError:
                pass
        sys.path.insert(0, project_path)

        for name in list(sys.modules):
            if name.split(".", 1)[0] in _PROJECT_PACKAGES:
                del sys.modules[name]

        importlib.invalidate_caches()
        for name, module in sorted(
            self._runtime_tool_modules.items(),
            key=lambda item: item[0].count("."),
        ):
            sys.modules[name] = module

        try:
            self._ensure_tool_package()
        except Exception:
            sys.path.remove(project_path)
            _ACTIVE_TOOL_PROJECT_PATH = None
            raise

        _ACTIVE_TOOL_PROJECT_PATH = project_path

    def _ensure_tool_package(self) -> None:
        tools_path = str(self.tools_dir.resolve())
        package = sys.modules.get("tools")
        if package is None:
            init_file = self.tools_dir / "__init__.py"
            if init_file.is_file():
                spec = importlib.util.spec_from_file_location(
                    "tools",
                    init_file,
                    submodule_search_locations=[tools_path],
                )
            else:
                spec = importlib.util.spec_from_loader("tools", loader=None, is_package=True)

            package = importlib.util.module_from_spec(spec)
            package.__path__ = [tools_path]
            spec.submodule_search_locations = package.__path__
            sys.modules["tools"] = package
            if spec.loader is not None:
                try:
                    spec.loader.exec_module(package)
                except Exception:
                    if sys.modules.get("tools") is package:
                        del sys.modules["tools"]
                    raise
        else:
            package.__path__ = [tools_path]
            package.__spec__.submodule_search_locations = package.__path__

        self._runtime_tool_modules["tools"] = package
        self._remember_runtime_tool_modules()

    def _remember_runtime_tool_modules(self) -> None:
        package_roots = {
            package: (self.project_root / package).resolve() for package in _PROJECT_PACKAGES
        }
        for name, module in list(sys.modules.items()):
            package_root = package_roots.get(name.split(".", 1)[0])
            if package_root is None:
                continue
            module_paths = []
            if getattr(module, "__file__", None):
                module_paths.append(module.__file__)
            module_paths.extend(getattr(module, "__path__", []))
            if any(Path(path).resolve().is_relative_to(package_root) for path in module_paths):
                self._runtime_tool_modules[name] = module

    def _load_module_from_ast(self, import_name: str, file_path: Path):
        """
        Parse a Python module via AST to extract function metadata without executing code.
        Creates a synthetic module with stub functions that have correct signatures,
        docstrings, and async flags for validation and schema generation.
        """
        source = file_path.read_bytes()
        tree = ast.parse(source, filename=str(file_path))

        module = types.ModuleType(import_name)
        module.__file__ = str(file_path)
        module.__name__ = import_name

        for node in ast.iter_child_nodes(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_"):
                continue

            stub = self._create_ast_stub(node, import_name)
            setattr(module, node.name, stub)

        return module

    def _create_ast_stub(self, node: ast.AST, module_name: str):
        """Create a stub function from an AST FunctionDef/AsyncFunctionDef node."""
        is_async = isinstance(node, ast.AsyncFunctionDef)

        if is_async:
            async def stub(**kwargs): pass
        else:
            def stub(**kwargs): pass

        stub.__name__ = node.name
        stub.__qualname__ = node.name
        stub.__module__ = module_name
        stub.__doc__ = ast.get_docstring(node)

        # Build inspect.Parameter list from AST args
        parameters = []
        args = node.args
        positional_args = [*args.posonlyargs, *args.args]
        first_default_idx = len(positional_args) - len(args.defaults)

        def append_parameter(arg, kind, default=inspect.Parameter.empty):
            annotation = inspect.Parameter.empty
            if arg.annotation:
                annotation = self._resolve_ast_annotation(arg.annotation)

            parameters.append(inspect.Parameter(
                name=arg.arg,
                kind=kind,
                default=default,
                annotation=annotation,
            ))

        for i, arg in enumerate(positional_args):
            kind = (
                inspect.Parameter.POSITIONAL_ONLY
                if i < len(args.posonlyargs)
                else inspect.Parameter.POSITIONAL_OR_KEYWORD
            )
            default = inspect.Parameter.empty
            if i >= first_default_idx:
                default = self._resolve_ast_default(args.defaults[i - first_default_idx])
            append_parameter(arg, kind, default)

        if args.vararg:
            append_parameter(args.vararg, inspect.Parameter.VAR_POSITIONAL)

        for arg, default_node in zip(args.kwonlyargs, args.kw_defaults):
            default = (
                inspect.Parameter.empty
                if default_node is None
                else self._resolve_ast_default(default_node)
            )
            append_parameter(arg, inspect.Parameter.KEYWORD_ONLY, default)

        if args.kwarg:
            append_parameter(args.kwarg, inspect.Parameter.VAR_KEYWORD)

        stub.__signature__ = inspect.Signature(parameters)

        annotations = {}
        for param in parameters:
            if param.annotation != inspect.Parameter.empty:
                annotations[param.name] = param.annotation
        stub.__annotations__ = annotations

        return stub

    _AST_BUILTIN_TYPES = {
        "str": str, "int": int, "float": float, "bool": bool,
        "list": list, "dict": dict, "None": type(None),
    }

    def _resolve_ast_annotation(self, node: ast.AST):
        """Map an AST annotation node to a Python type. Returns Parameter.empty for unresolvable types."""
        if isinstance(node, ast.Name):
            return self._AST_BUILTIN_TYPES.get(node.id, inspect.Parameter.empty)
        if isinstance(node, ast.Constant):
            if node.value is None:
                return type(None)
            if isinstance(node.value, str):
                return self._AST_BUILTIN_TYPES.get(node.value, inspect.Parameter.empty)
        if isinstance(node, ast.Attribute):
            return inspect.Parameter.empty
        if isinstance(node, ast.Subscript):
            # Handle Optional[X], List[X], Dict[K, V]
            if isinstance(node.value, ast.Name):
                base = node.value.id
                if base == "Optional":
                    # Optional[X] -> resolve X
                    return self._resolve_ast_annotation(node.slice)
                if base == "List" or base == "list":
                    return list
                if base == "Dict" or base == "dict":
                    return dict
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            # PEP 604 unions: ``X | None`` / ``X | Y``. Mirror the Optional /
            # Union handling in _type_to_schema -- drop None and resolve the
            # first real operand.
            for operand in self._flatten_union(node):
                resolved = self._resolve_ast_annotation(operand)
                if resolved is not inspect.Parameter.empty and resolved is not type(None):
                    return resolved
            return inspect.Parameter.empty
        return inspect.Parameter.empty

    def _flatten_union(self, node: ast.BinOp) -> List[ast.AST]:
        """Flatten a chain of PEP 604 ``|`` union operands into a flat list."""
        operands: List[ast.AST] = []
        for side in (node.left, node.right):
            if isinstance(side, ast.BinOp) and isinstance(side.op, ast.BitOr):
                operands.extend(self._flatten_union(side))
            else:
                operands.append(side)
        return operands

    def _resolve_ast_default(self, node: ast.AST):
        """Extract a literal default value from an AST node."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name) and node.id == "None":
            return None
        if isinstance(node, ast.List) and not node.elts:
            return []
        if isinstance(node, ast.Dict) and not node.keys:
            return {}
        # For complex defaults, return None to mark as "has a default"
        return None

    def _discover_tool_files(self) -> List[Path]:
        """Discover tool modules recursively under tools/."""
        if not self.tools_dir.exists():
            return []

        tool_files: List[Path] = []
        seen_paths = set()

        for tool_file in self.tools_dir.rglob("*.py"):
            if excluded_project_path(tool_file.relative_to(self.tools_dir)):
                continue
            if tool_file.name.startswith("_"):
                continue

            resolved_path = tool_file.resolve()
            if resolved_path in seen_paths:
                continue

            seen_paths.add(resolved_path)
            tool_files.append(tool_file)

        return sorted(tool_files, key=lambda path: path.relative_to(self.tools_dir).as_posix())

    def _tool_module_name_from_path(self, tool_file: Path) -> str:
        """Convert a tool path to a dotted module name."""
        relative_path = tool_file.relative_to(self.tools_dir)
        return ".".join(relative_path.with_suffix("").parts)

    def _discover_tool_modules(self) -> Dict[str, Path]:
        """Build an index of exact tool module names to paths."""
        if self._tool_modules is None:
            self._tool_modules = {
                self._tool_module_name_from_path(tool_file): tool_file
                for tool_file in self._discover_tool_files()
            }
        return self._tool_modules

    def _resolve_tool_module_name(self, module_name: str) -> str:
        """Resolve a tool module reference to its exact dotted module name."""
        tool_modules = self._discover_tool_modules()
        if module_name in tool_modules:
            return module_name

        raise FileNotFoundError(
            f"Tool module '{module_name}' not found under {self.tools_dir}. "
            "Use the exact dotted path relative to tools/ (for example, 'math.calculator')."
        )

    def discover_tools(self) -> Dict[str, List[str]]:
        """
        Discover all available tools in the project.
        
        Returns:
            Dict mapping dotted module names to lists of function names
        """
        if not self.tools_dir.exists():
            return {}
        
        tools = {}
        for tool_file in self._discover_tool_files():
            module_name = self._tool_module_name_from_path(tool_file)
            try:
                module = self._load_tool_module(module_name)
                functions = []
                for name, obj in inspect.getmembers(module, inspect.isfunction):
                    # Only include public functions defined in this module
                    if not name.startswith("_") and obj.__module__ == f"tools.{module_name}":
                        functions.append(name)
                if functions:
                    tools[module_name] = functions
            except Exception as e:
                self._load_errors.append(f"Tool module '{module_name}': failed to import: {e}")
        
        return tools

    def load_middleware(self, agent_name: str) -> Optional[Middleware]:
        """
        Load middleware for a specific agent by name.
        
        Middleware files are automatically discovered from the middleware/ directory.
        The file must be named after the agent (e.g., middleware/assistant.py for agent 'assistant').
        
        Args:
            agent_name: Name of the agent (matches YAML filename without extension)
            
        Returns:
            Middleware object with before/after/cleanup functions, or None if no middleware exists
        """
        # Check cache first
        if agent_name in self._loaded_middlewares:
            return self._loaded_middlewares[agent_name]
        
        middleware_file = self.middleware_dir / f"{agent_name}.py"
        if not middleware_file.exists():
            self._loaded_middlewares[agent_name] = None
            return None
        
        try:
            # Load the middleware module
            if self._validation_only:
                module = self._load_module_from_ast(f"middleware.{agent_name}", middleware_file)
            else:
                with _TOOL_IMPORT_LOCK:
                    self._activate_tool_imports()
                    spec = importlib.util.spec_from_file_location(
                        f"middleware.{agent_name}", middleware_file
                    )
                    if not spec or not spec.loader:
                        self._loaded_middlewares[agent_name] = None
                        return None

                    module = importlib.util.module_from_spec(spec)
                    sys.modules[f"middleware.{agent_name}"] = module
                    spec.loader.exec_module(module)
                    self._remember_runtime_tool_modules()
            
            # Extract before, after and cleanup functions
            before_func = getattr(module, 'before', None)
            after_func = getattr(module, 'after', None)
            cleanup_func = getattr(module, 'cleanup', None)

            # Validate they're callable if present
            if before_func is not None and not callable(before_func):
                before_func = None
            if after_func is not None and not callable(after_func):
                after_func = None
            if cleanup_func is not None and not callable(cleanup_func):
                cleanup_func = None

            # If none exists, return None
            if before_func is None and after_func is None and cleanup_func is None:
                self._loaded_middlewares[agent_name] = None
                return None

            middleware = Middleware(before=before_func, after=after_func, cleanup=cleanup_func)
            self._loaded_middlewares[agent_name] = middleware
            return middleware
            
        except Exception as e:
            raise RuntimeError(f"Failed to load middleware for {agent_name}: {e}") from e

    def discover_middlewares(self) -> Dict[str, List[str]]:
        """
        Discover all middleware files and their available hooks.
        
        Returns:
            Dict mapping agent names to lists of available hooks ('before', 'after', 'cleanup')
        """
        if not self.middleware_dir.exists():
            return {}
        
        middlewares = {}
        for mw_file in self.middleware_dir.glob("*.py"):
            if mw_file.name.startswith("_"):
                continue
            
            agent_name = mw_file.stem
            try:
                mw = self.load_middleware(agent_name)
                if mw:
                    hooks = []
                    if mw.before is not None:
                        hooks.append("before")
                    if mw.after is not None:
                        hooks.append("after")
                    if mw.cleanup is not None:
                        hooks.append("cleanup")
                    if hooks:
                        middlewares[agent_name] = hooks
            except Exception as e:
                print(escape_terminal_text(f"Warning: Could not discover middleware for {agent_name}: {e}"))
        
        return middlewares

    def load_tool_hooks(self, agent_name: str) -> Optional[ToolHook]:
        """
        Load tool hooks for a specific agent by name.

        Hook files are automatically discovered from the hooks/ directory.
        The file must be named after the agent (e.g., hooks/assistant.py for agent 'assistant').

        Args:
            agent_name: Name of the agent (matches YAML filename without extension)

        Returns:
            ToolHook object with before/after functions, or None if no hooks exist
        """
        if agent_name in self._loaded_tool_hooks:
            return self._loaded_tool_hooks[agent_name]

        hook_file = self.hooks_dir / f"{agent_name}.py"
        if not hook_file.exists():
            self._loaded_tool_hooks[agent_name] = None
            return None

        try:
            if self._validation_only:
                module = self._load_module_from_ast(f"hooks.{agent_name}", hook_file)
            else:
                with _TOOL_IMPORT_LOCK:
                    self._activate_tool_imports()
                    spec = importlib.util.spec_from_file_location(
                        f"hooks.{agent_name}", hook_file
                    )
                    if not spec or not spec.loader:
                        self._loaded_tool_hooks[agent_name] = None
                        return None

                    module = importlib.util.module_from_spec(spec)
                    sys.modules[f"hooks.{agent_name}"] = module
                    spec.loader.exec_module(module)
                    self._remember_runtime_tool_modules()

            before_func = getattr(module, 'before', None)
            after_func = getattr(module, 'after', None)

            if before_func is not None and not callable(before_func):
                before_func = None
            if after_func is not None and not callable(after_func):
                after_func = None

            if before_func is None and after_func is None:
                self._loaded_tool_hooks[agent_name] = None
                return None

            hook = ToolHook(before=before_func, after=after_func)
            self._loaded_tool_hooks[agent_name] = hook
            return hook

        except Exception as e:
            raise RuntimeError(f"Failed to load tool hooks for {agent_name}: {e}") from e

    def discover_tool_hooks(self) -> Dict[str, List[str]]:
        """
        Discover all hook files and their available hooks.

        Returns:
            Dict mapping agent names to lists of available hooks ('before', 'after')
        """
        if not self.hooks_dir.exists():
            return {}

        hooks = {}
        for hook_file in self.hooks_dir.glob("*.py"):
            if hook_file.name.startswith("_"):
                continue

            agent_name = hook_file.stem
            try:
                hook = self.load_tool_hooks(agent_name)
                if hook:
                    available = []
                    if hook.before is not None:
                        available.append("before")
                    if hook.after is not None:
                        available.append("after")
                    if available:
                        hooks[agent_name] = available
            except Exception as e:
                print(escape_terminal_text(f"Warning: Could not discover hooks for {agent_name}: {e}"))

        return hooks

    def load_guardrail(self, name: str) -> Optional[CustomGuardrail]:
        """
        Load a custom guardrail by name.
        
        Custom guardrail files live in the guardrails/ directory and must
        export a ``check(content: str, context: dict) -> GuardrailResult``
        function.
        
        Args:
            name: Name of the guardrail (matches filename without .py)
            
        Returns:
            CustomGuardrail object, or None if no guardrail file exists
        """
        if name in self._loaded_guardrails:
            return self._loaded_guardrails[name]

        if not name or name in {".", ".."} or any(char in name for char in "/\\:\0"):
            self._load_errors.append(
                f"Custom guardrail '{name}': name must be a bare filename (no path separators)"
            )
            self._loaded_guardrails[name] = None
            return None

        try:
            guardrails_root = self.guardrails_dir.resolve()
            guardrail_file = (guardrails_root / f"{name}.py").resolve()
            if (
                self.guardrails_dir.is_symlink()
                or not guardrails_root.is_relative_to(self.project_root)
                or not guardrail_file.is_relative_to(guardrails_root)
            ):
                self._load_errors.append(
                    f"Custom guardrail '{name}': file must stay within the project's guardrails directory"
                )
                self._loaded_guardrails[name] = None
                return None
            if not guardrail_file.exists():
                self._loaded_guardrails[name] = None
                return None

            with _TOOL_IMPORT_LOCK:
                self._activate_tool_imports()
                spec = importlib.util.spec_from_file_location(
                    f"guardrails.{name}", guardrail_file
                )
                if not spec or not spec.loader:
                    self._loaded_guardrails[name] = None
                    return None

                module = importlib.util.module_from_spec(spec)
                sys.modules[f"guardrails.{name}"] = module
                spec.loader.exec_module(module)
                self._remember_runtime_tool_modules()
            
            check_func = getattr(module, 'check', None)
            
            if check_func is None or not callable(check_func):
                self._load_errors.append(
                    f"Custom guardrail '{name}': missing or non-callable 'check' function"
                )
                self._loaded_guardrails[name] = None
                return None
            
            is_async = asyncio.iscoroutinefunction(check_func)
            guardrail = CustomGuardrail(name=name, check=check_func, is_async=is_async)
            self._loaded_guardrails[name] = guardrail
            return guardrail
            
        except Exception as e:
            print(f"Warning: Failed to load guardrail '{name}': {e}")
            self._loaded_guardrails[name] = None
            return None

    def discover_guardrails(self) -> List[str]:
        """
        Discover all custom guardrail files in the guardrails/ directory.
        
        Returns:
            List of guardrail names (filenames without .py extension)
        """
        if not self.guardrails_dir.exists():
            return []
        
        guardrails = []
        for gf in self.guardrails_dir.glob("*.py"):
            if not gf.name.startswith("_"):
                guardrails.append(gf.stem)
        
        return sorted(guardrails)
