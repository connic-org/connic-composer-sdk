"""Pydantic models for apps declared in code.

Each ``apps/<key>.yaml`` file declares one app: a static frontend that connic
builds from ``apps/<key>/`` on every deploy and serves on its own URL. The
filename stem is the app's key and identity.

Example::

    name: Support portal              # optional, defaults to the key
    build:
      command: npm run build
      output: dist                    # folder with index.html, relative to apps/<key>/
    auth:                             # optional, omit to manage sign-in in the dashboard
      mode: oidc                      # public, oidc or connic
      issuer: https://login.example.com
      client_id: ${PORTAL_CLIENT_ID}
      client_secret: ${PORTAL_CLIENT_SECRET}
      allowed_domains: [example.com]
    connectors:                       # apps_only connectors the app may call
      - support-chat
    embed:                            # sites that may show the app in an iframe
      origins: [https://app.example.com]
    allowed_ips: [203.0.113.0/24]     # addresses that may open the app; omit to manage in the dashboard
    lookups:                          # documents resolved once per request
      member:
        collection: members
        where: doc.email == user.email
    access:                           # what the browser may read and change; the rest is denied
      database:
        tickets:
          read: doc.author_id == user.id or member.role == "agent"
          insert: true
          set:
            author_id: user.id
      files:
        reports/:
          read: "'support' in user.groups"
      runs:
        read: run.context.end_user.id == user.id
      retrieval:                      # Retrieval namespaces visitors may search
        help:
          search: true
    environments:                     # omit to deploy to every environment
      Staging:
        auth:
          mode: connic
      Production: {}
    dev:                              # connic dev environments that environments doesn't name
      auth:
        mode: connic

Agents list app keys under ``apps`` in agents/<name>.yaml. Rules in
``access.apps`` control which instances agents can find, publish, edit or
delete. With ``instances_only: true`` the app serves only published
instances and ``build`` is optional.

``${VAR}`` references are resolved at deploy time from the target
environment's variables, in ``domain`` and the ``issuer``, ``client_id`` and
``client_secret`` of ``auth`` only.
"""

from __future__ import annotations

import ast
import keyword
import re
from pathlib import PurePosixPath
from typing import AbstractSet, Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator, model_validator

from .connector_schema import CONNECTOR_KEY_PATTERN, DEV, AllowedIps, _check_variables

APP_KEY_PATTERN = CONNECTOR_KEY_PATTERN
NODE_VERSIONS = ("22", "24")
LOCKFILES = ("package-lock.json", "pnpm-lock.yaml", "yarn.lock")
# Connector types an app can call through its /_connic/c/<key> path.
APP_CONNECTOR_TYPES = frozenset({"http", "websocket"})

# App sources are uploaded without their dependencies and build output.
APP_TEXT_EXTENSIONS = frozenset({
    ".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx", ".vue", ".svelte", ".astro",
    ".html", ".htm", ".css", ".scss", ".sass", ".less", ".json", ".jsonc", ".md", ".mdx", ".txt",
    ".yaml", ".yml", ".toml", ".svg", ".xml", ".webmanifest", ".graphql", ".gql", ".lock",
})
APP_BINARY_EXTENSIONS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".ico", ".woff", ".woff2", ".ttf", ".otf",
    ".mp3", ".mp4", ".webm", ".pdf",
})
APP_SKIPPED_FOLDERS = frozenset({"node_modules"})
# Build output folders directly inside apps/<key>/.
APP_BUILD_FOLDERS = frozenset({"dist", "build", "out", "coverage"})
MAX_APPS_SIZE = 20 * 1024 * 1024


def is_app_source(relative_parts: Tuple[str, ...]) -> bool:
    """Whether a path inside apps/ is app source that belongs in the upload."""
    if any(part.startswith(".") or part in APP_SKIPPED_FOLDERS for part in relative_parts):
        return False
    return not (len(relative_parts) > 2 and relative_parts[1] in APP_BUILD_FOLDERS)

_OUTPUT_PATTERN = re.compile(r"^\.?/?[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+)*/?$")
# Origins in a frame-ancestors source list: https with an optional *. wildcard label, or local http.
_EMBED_ORIGIN_PATTERN = re.compile(
    r"^(?:https://(?:\*\.)?[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+"
    r"|http://(?:127\.0\.0\.1|(?:\*\.)?(?:[a-z0-9-]+\.)*localhost))(?::\d{1,5})?$"
)
MAX_EMBED_ORIGINS = 20
_OIDC_FIELDS = frozenset({"issuer", "client_id", "client_secret", "allowed_domains", "allowed_groups", "groups_claim", "scopes"})
_CONNIC_FIELDS = frozenset({"groups"})

_LITERAL_NAMES = frozenset({"true", "false", "null"})
_RESERVED_LOOKUP_NAMES = frozenset({"user", "doc", "new", "file", "run", "session", "approval"}) | _LITERAL_NAMES
# What agent rules see besides lookups and records: the app visitor a run acts for, the run context and its session.
AGENT_NAMES = frozenset({"user", "context", "session"})
# Record names each operation's rule may use, on top of user (and the other agent names) and the lookups.
_RULE_NAMES = {
    "apps": {"read": {"instance"}, "insert": {"new"}, "update": {"instance", "new"}, "delete": {"instance"}},
    "database": {"read": {"doc"}, "insert": {"new"}, "update": {"doc", "new"}, "delete": {"doc"}},
    "files": {"read": {"file"}, "write": {"new"}, "update": {"file", "new"}, "delete": {"file"}},
    "runs": {"read": {"run"}, "cancel": {"run"}},
    "sessions": {"read": {"session"}, "delete": {"session"}},
    "approvals": {"read": {"approval"}, "decide": {"approval"}},
    "retrieval": {"search": set(), "store": set(), "delete": set()},
}
WILDCARD = "*"
MAX_LOOKUP_VALUES = 1000
# connic's condition grammar (shared/expression_filter.py): comparisons, and/or/not, paths and literals.
_RULE_NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Compare, ast.Name, ast.Load,
    ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Subscript, ast.Attribute, ast.Slice,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot,
)
_MAX_RULE_LENGTH = 2000
_MAX_RULE_NODES = 200
_MAX_RULE_DEPTH = 30


def _single_line(value: Optional[str], label: str) -> Optional[str]:
    if value is not None and ("\n" in value or "\r" in value):
        raise ValueError(f"{label} must be a single line")
    return value


def _is_variable(value: str) -> bool:
    return value.startswith("${") and value.endswith("}") and value.count("${") == 1


def _rule_text(value: Any) -> Any:
    return ("true" if value else "false") if isinstance(value, bool) else value


# A rule is an expression; YAML true and false become "true" and "false".
Rule = Annotated[str, BeforeValidator(_rule_text)]


def _depth(node: ast.AST, depth: int) -> int:
    return max((_depth(child, depth + 1) for child in ast.iter_child_nodes(node)), default=depth)


def _is_literal_singleton(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is None or node.value is True or node.value is False
    return isinstance(node, ast.Name) and node.id in _LITERAL_NAMES


def _check_rule(
    rule: str, path: str, allowed: AbstractSet[str], known: AbstractSet[str] = _RESERVED_LOOKUP_NAMES,
    *, access_rule: bool = True,
) -> ast.expr:
    """Check a rule against connic's condition grammar and the names it may use."""
    if len(rule) > _MAX_RULE_LENGTH:
        raise ValueError(f"{path}: rules are limited to {_MAX_RULE_LENGTH} characters")
    try:
        tree = ast.parse(rule.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"{path}: {exc.msg}") from None
    # Access rules count the Expression wrapper. The runner starts at the body at depth zero.
    root = tree if access_rule else tree.body
    nodes = list(ast.walk(root))
    if len(nodes) > _MAX_RULE_NODES or _depth(root, 1 if access_rule else 0) > _MAX_RULE_DEPTH:
        raise ValueError(f"{path}: rule is too complex")
    for node in nodes:
        if not isinstance(node, _RULE_NODES):
            raise ValueError(f"{path}: unsupported expression element {type(node).__name__}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"{path}: private attribute '{node.attr}' isn't allowed")
        if isinstance(node, ast.Name) and node.id not in allowed and node.id not in _LITERAL_NAMES:
            if node.id in known:
                raise ValueError(f"{path}: '{node.id}' isn't available here; use {', '.join(sorted(allowed))}")
            raise ValueError(f"{path}: unknown name '{node.id}'")
        if access_rule and isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for index, op in enumerate(node.ops):
                if isinstance(op, (ast.Is, ast.IsNot)) and not any(map(_is_literal_singleton, operands[index:index + 2])):
                    raise ValueError(f"{path}: use is and is not only with null, true or false")
    return tree.body


class AppBuild(BaseModel):
    """How connic builds the app."""

    model_config = ConfigDict(extra="forbid")

    command: str = Field(min_length=1, max_length=500)
    output: str = Field(min_length=1, max_length=200, description="Build output folder, relative to apps/<key>/.")
    install: Optional[str] = Field(
        default=None, min_length=1, max_length=500, description="Defaults to the install command for the lockfile.",
    )
    node: Literal["22", "24"] = "24"

    @field_validator("node", mode="before")
    @classmethod
    def _node_as_text(cls, v: Any) -> Any:
        return str(v) if type(v) is int else v

    @field_validator("command", "install")
    @classmethod
    def _check_command(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and "${" in v:
            raise ValueError("build commands can't use ${...}; read settings from /_connic/config.json at runtime")
        return _single_line(v, "build commands")

    @field_validator("output")
    @classmethod
    def _check_output(cls, v: str) -> str:
        path = PurePosixPath(v)
        if (
            not _OUTPUT_PATTERN.fullmatch(v) or path.is_absolute() or ".." in path.parts
            or path.parts in ((), (".",))
        ):
            raise ValueError("build.output must be a folder inside the app, such as dist")
        return path.as_posix()


class AppEmbed(BaseModel):
    """Sites that may show the app in an iframe."""

    model_config = ConfigDict(extra="forbid")

    origins: List[str] = Field(
        min_length=1,
        max_length=MAX_EMBED_ORIGINS,
        description="Origins such as https://app.example.com or https://*.example.com.",
    )

    @field_validator("origins")
    @classmethod
    def _check_origins(cls, origins: List[str]) -> List[str]:
        normalized = []
        for origin in origins:
            value = origin.strip().lower().rstrip("/")
            if not _EMBED_ORIGIN_PATTERN.fullmatch(value):
                raise ValueError(f"embed.origins: '{origin}' must be an origin such as https://app.example.com")
            if value in normalized:
                raise ValueError(f"embed.origins: '{origin}' is listed twice")
            normalized.append(value)
        return normalized


class AppAuth(BaseModel):
    """Who can open the app."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["public", "oidc", "connic"]
    issuer: Optional[str] = Field(default=None, min_length=1)
    client_id: Optional[str] = Field(default=None, min_length=1)
    client_secret: Optional[str] = Field(default=None, min_length=1)
    allowed_domains: List[str] = Field(default_factory=list)
    allowed_groups: List[str] = Field(default_factory=list)
    groups_claim: str = Field(default="groups", min_length=1)
    scopes: List[str] = Field(default_factory=list)
    groups: List[str] = Field(default_factory=list, description="Permission groups that may open a connic app.")

    @model_validator(mode="after")
    def _check_mode(self) -> "AppAuth":
        allowed = {"oidc": _OIDC_FIELDS, "connic": _CONNIC_FIELDS}.get(self.mode, frozenset())
        extra = sorted(self.model_fields_set - allowed - {"mode"})
        if extra:
            raise ValueError(f"auth.{extra[0]} doesn't apply to {self.mode} apps")
        if self.mode != "oidc":
            return self
        for field in ("issuer", "client_id", "client_secret"):
            if getattr(self, field) is None:
                raise ValueError(f"auth.{field} is required for oidc apps")
            _check_variables(getattr(self, field), f"auth.{field}")
        if not _is_variable(self.client_secret):
            raise ValueError("auth.client_secret is a secret; reference a variable such as ${APP_CLIENT_SECRET} instead")
        if "${" not in self.issuer and not self.issuer.startswith("https://"):
            raise ValueError("auth.issuer must be an https:// URL")
        for domain in self.allowed_domains:
            if not domain or "@" in domain or "${" in domain:
                raise ValueError(f"auth.allowed_domains must list email domains such as example.com; '{domain}' isn't one")
        return self


def normalize_folders(folders: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Folder keys without leading and trailing slashes."""
    if folders is None:
        return None
    normalized = {}
    for name, permissions in folders.items():
        folder = name.strip("/")
        if not folder or any(part in {"", ".", ".."} for part in folder.split("/")):
            raise ValueError(f"Invalid files folder '{name}'")
        normalized[folder] = permissions
    return normalized


class AppLookup(BaseModel):
    """A database document resolved once per request, available to rules under the lookup's name."""

    model_config = ConfigDict(extra="forbid")

    collection: str = Field(min_length=1)
    where: Rule = Field(description="Matches the document; may use doc and user. The first match wins.")
    values: Optional[str] = Field(
        default=None,
        min_length=1,
        description=f"A field: the lookup is then the list of its values in every matching document, at most {MAX_LOOKUP_VALUES}.",
    )


class SetField(BaseModel):
    """A field ``set`` writes, and the writes it applies to."""

    model_config = ConfigDict(extra="forbid")

    value: Rule
    writes: List[Literal["insert", "update"]] = Field(default_factory=lambda: ["insert"], min_length=1)

    @field_validator("writes")
    @classmethod
    def _unique(cls, v: List[str]) -> List[str]:
        if len(set(v)) != len(v):
            raise ValueError("writes lists insert and update at most once each")
        return v


SetRule = Union[SetField, Rule]


def _set_rule(entry: SetRule) -> str:
    return entry.value if isinstance(entry, SetField) else entry


class AppCollectionAccess(BaseModel):
    """Rules for one database collection."""

    model_config = ConfigDict(extra="forbid")

    read: Optional[Rule] = None
    insert: Optional[Rule] = None
    update: Optional[Rule] = None
    delete: Optional[Rule] = None
    set: Optional[Dict[str, SetRule]] = Field(
        default=None,
        description="Fields connic writes, on insert unless writes says otherwise; writes can't send them. May use user and lookups.",
    )
    fields: Optional[Dict[str, Rule]] = Field(
        default=None, description="Rules per field: a field is read and changed only where its rule holds for doc.",
    )


class AppFolderAccess(BaseModel):
    """Rules for one files folder and everything below it."""

    model_config = ConfigDict(extra="forbid")

    read: Optional[Rule] = None
    write: Optional[Rule] = None
    update: Optional[Rule] = None
    delete: Optional[Rule] = None
    set: Optional[Dict[str, SetRule]] = Field(
        default=None, description="Metadata fields connic writes, on upload unless writes says otherwise.",
    )


class AgentInstanceAccess(BaseModel):
    """Rules for an agent's access to the instances of one app."""

    model_config = ConfigDict(extra="forbid")

    read: Optional[Rule] = None
    insert: Optional[Rule] = None
    update: Optional[Rule] = None
    delete: Optional[Rule] = None
    set: Optional[Dict[str, SetRule]] = Field(
        default=None, description="Instance metadata connic sets on insert or on the specified writes.",
    )


class AppRunAccess(BaseModel):
    """Rules for agent runs."""

    model_config = ConfigDict(extra="forbid")

    read: Optional[Rule] = None
    cancel: Optional[Rule] = None


class AppSessionAccess(BaseModel):
    """Rules for agent sessions."""

    model_config = ConfigDict(extra="forbid")

    read: Optional[Rule] = None
    delete: Optional[Rule] = None


class AppApprovalAccess(BaseModel):
    """Rules for approvals."""

    model_config = ConfigDict(extra="forbid")

    read: Optional[Rule] = None
    decide: Optional[Rule] = None


class AppRetrievalAccess(BaseModel):
    """Rules for one Retrieval namespace and the namespaces below it."""

    model_config = ConfigDict(extra="forbid")

    search: Optional[Rule] = None


def _check_access(access: BaseModel, lookups: AbstractSet[str], names: AbstractSet[str]) -> None:
    """Check every rule's syntax and names; ``lookups`` are the lookup names declared next to it."""
    allowed = {*names, *lookups}
    scopes = [
        *((f"access.apps.{name}", "apps", rules) for name, rules in (getattr(access, "apps", None) or {}).items()),
        *((f"access.database.{name}", "database", rules) for name, rules in (access.database or {}).items()),
        *((f"access.files.{folder}", "files", rules) for folder, rules in (access.files or {}).items()),
        *((f"access.{resource}", resource, getattr(access, resource, None)) for resource in ("runs", "sessions", "approvals")),
        *((f"access.retrieval.{namespace}", "retrieval", rules) for namespace, rules in (access.retrieval or {}).items()),
    ]
    for path, resource, rules in scopes:
        if rules is None:
            continue
        for operation, record_names in _RULE_NAMES[resource].items():
            rule = getattr(rules, operation, None)
            if rule is not None:
                _check_rule(rule, f"{path}.{operation}", allowed | record_names)
    for resource in ("database", "files", "apps"):
        for name, rules in (getattr(access, resource, None) or {}).items():
            for field, entry in (rules.set or {}).items():
                _check_field_name(field, f"access.{resource}.{name}.set")
                _check_rule(_set_rule(entry), f"access.{resource}.{name}.set.{field}", allowed)
            for field, rule in (getattr(rules, "fields", None) or {}).items():
                _check_field_name(field, f"access.{resource}.{name}.fields")
                _check_rule(rule, f"access.{resource}.{name}.fields.{field}", allowed | {"doc"})


def _check_field_name(name: str, path: str) -> None:
    if not name or "." in name or name.startswith(("_", "$")):
        raise ValueError(f"{path}: '{name}' must be a field name without dots that doesn't start with _ or $")


class AppAccess(BaseModel):
    """What the browser may read and change. A missing resource or operation is denied."""

    model_config = ConfigDict(extra="forbid")

    database: Optional[Dict[str, AppCollectionAccess]] = Field(
        default=None, description='Collections, and "*" for every collection without an entry of its own.',
    )
    files: Optional[Dict[str, AppFolderAccess]] = Field(
        default=None, description='Folders cover everything below them; the most specific folder wins and "*" covers all.',
    )
    runs: Optional[AppRunAccess] = None
    sessions: Optional[AppSessionAccess] = None
    approvals: Optional[AppApprovalAccess] = None
    retrieval: Optional[Dict[str, AppRetrievalAccess]] = Field(
        default=None, description='Namespaces visitors may search; each covers the namespaces below it, "*" all of them.',
    )

    @field_validator("files")
    @classmethod
    def _normalize_folders(cls, folders: Optional[Dict[str, AppFolderAccess]]) -> Optional[Dict[str, AppFolderAccess]]:
        return normalize_folders(folders)

    def check_rules(self, lookups: AbstractSet[str]) -> None:
        _check_access(self, lookups, {"user"})


class AgentRetrievalAccess(BaseModel):
    """Rules for one Retrieval namespace and the namespaces below it."""

    model_config = ConfigDict(extra="forbid")

    search: Optional[Rule] = None
    store: Optional[Rule] = None
    delete: Optional[Rule] = None


class AgentAccess(BaseModel):
    """Rules for an agent's database, file, Retrieval and app instance tools."""

    model_config = ConfigDict(extra="forbid")

    apps: Optional[Dict[str, AgentInstanceAccess]] = Field(
        default=None, description='Instance rules by declared app key. A named entry takes precedence over "*".',
    )
    database: Optional[Dict[str, AppCollectionAccess]] = Field(
        default=None, description='Collections, and "*" for every collection without an entry of its own.',
    )
    files: Optional[Dict[str, AppFolderAccess]] = Field(
        default=None, description='Folders cover everything below them; the most specific folder wins and "*" covers all.',
    )
    retrieval: Optional[Dict[str, AgentRetrievalAccess]] = Field(
        default=None,
        description='Namespaces; the most specific one wins, "*" covers all, and a search covers the namespaces below it.',
    )

    @field_validator("files")
    @classmethod
    def _normalize_folders(cls, folders: Optional[Dict[str, AppFolderAccess]]) -> Optional[Dict[str, AppFolderAccess]]:
        return normalize_folders(folders)

    def check_rules(self, lookups: AbstractSet[str]) -> None:
        _check_access(self, lookups, AGENT_NAMES)


def check_lookups(lookups: Dict[str, AppLookup], names: AbstractSet[str], reserved: AbstractSet[str]) -> None:
    """Check lookup names and where rules; ``names`` are what a where may use besides doc."""
    for name, lookup in lookups.items():
        if not (name.isascii() and name.isidentifier()) or keyword.iskeyword(name):
            raise ValueError(f"lookups: '{name}' must be a name such as member")
        if name in reserved:
            raise ValueError(f"lookups: '{name}' is reserved; choose another name")
        _check_rule(lookup.where, f"lookups.{name}.where", {"doc", *names}, reserved | set(lookups))
        if lookup.values is not None:
            for part in lookup.values.split("."):
                _check_field_name(part, f"lookups.{name}.values")


class AppOverride(BaseModel):
    """Per-environment changes to an app. Each field replaces the value from the top of the file."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    auth: Optional[AppAuth] = None
    connectors: Optional[List[str]] = None
    domain: Optional[str] = Field(default=None, min_length=1)
    content_security_policy: Optional[str] = Field(default=None, min_length=1, max_length=4000)
    embed: Optional[AppEmbed] = None
    allowed_ips: Optional[AllowedIps] = None
    lookups: Optional[Dict[str, AppLookup]] = None
    access: Optional[AppAccess] = None


class AppFile(BaseModel):
    """Parsed contents of one ``apps/<key>.yaml`` file."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(description="Taken from the filename stem.")
    name: Optional[str] = Field(default=None, min_length=1, max_length=200, description="Defaults to the key.")
    build: Optional[AppBuild] = Field(default=None, description="Required unless instances_only is set.")
    instances_only: bool = Field(
        default=False,
        description="Serve only the instances agents publish; every other page answers 404.",
    )
    auth: Optional[AppAuth] = Field(default=None, description="Omit to manage sign-in in the dashboard.")
    connectors: List[str] = Field(default_factory=list)
    domain: Optional[str] = Field(default=None, min_length=1)
    content_security_policy: Optional[str] = Field(
        default=None, min_length=1, max_length=4000, description="Replaces connic's default Content-Security-Policy.",
    )
    embed: Optional[AppEmbed] = Field(
        default=None, description="Sites that may show the app in an iframe. Omit to manage them in the dashboard.",
    )
    allowed_ips: Optional[AllowedIps] = Field(
        default=None, description="IP addresses and ranges that may open the app. Omit to manage them in the dashboard.",
    )
    lookups: Optional[Dict[str, AppLookup]] = Field(
        default=None, description="Documents resolved once per request, available to access rules by name.",
    )
    access: Optional[AppAccess] = Field(
        default=None, description="Data the browser may read and change. Everything else is denied.",
    )
    environments: Optional[Dict[str, Optional[AppOverride]]] = Field(
        default=None,
        description="Environment names the app is deployed to, with optional overrides. Omit for all.",
    )
    dev: Optional[AppOverride] = Field(
        default=None,
        description="Overrides for connic dev environments that environments doesn't name. With environments, "
        "those get the app only when dev is set.",
    )

    @field_validator("key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        if not APP_KEY_PATTERN.fullmatch(v):
            raise ValueError(
                f"file name '{v}' must start with a letter or digit and use only letters, digits, '-' or '_' "
                "(100 characters max)"
            )
        return v

    @model_validator(mode="after")
    def _validate_app(self) -> "AppFile":
        if self.build is None and not self.instances_only:
            raise ValueError("build is required unless instances_only is true")
        if self.environments is not None:
            if not self.environments:
                raise ValueError("environments must list at least one environment; omit it to deploy everywhere")
            for environment in list(self.environments):
                if "${" in environment:
                    raise ValueError(f"environment '{environment}' can't use ${{...}}")
                if self.environments[environment] is None:
                    self.environments[environment] = AppOverride()
        if "dev" in self.model_fields_set and self.dev is None:
            self.dev = AppOverride()

        for environment, spec in self.specs():
            where = "dev: " if environment == DEV else f"environment '{environment}': " if environment else ""
            try:
                self._validate_spec(spec)
            except ValueError as exc:
                raise ValueError(f"{where}{exc}") from None
        return self

    @staticmethod
    def _validate_spec(spec: Dict[str, Any]) -> None:
        if "${" in spec["name"]:
            raise ValueError("name can't use ${...}")
        _check_variables(spec["domain"], "domain")
        _single_line(spec["content_security_policy"], "content_security_policy")
        seen = set()
        for key in spec["connectors"]:
            if not CONNECTOR_KEY_PATTERN.fullmatch(key):
                raise ValueError(f"connectors: '{key}' isn't a connector key")
            if key in seen:
                raise ValueError(f"connector '{key}' is listed twice")
            seen.add(key)

        lookups = spec["lookups"] or {}
        check_lookups(lookups, {"user"}, _RESERVED_LOOKUP_NAMES)
        if spec["access"] is not None:
            spec["access"].check_rules(set(lookups))

    def specs(self) -> List[Tuple[Optional[str], Dict[str, Any]]]:
        """Every variant of the app. The environment is None when it deploys everywhere and DEV for ``dev``."""
        if self.environments is None:
            specs = [(None, self._merge(AppOverride()))]
        else:
            specs = [(environment, self._merge(override)) for environment, override in self.environments.items()]
        if self.dev is not None:
            specs.append((DEV, self._merge(self.dev)))
        return specs

    def for_environment(self, environment: str, dev: bool = False) -> Optional[Dict[str, Any]]:
        """The app as deployed to ``environment``, or None when it isn't declared there.

        A connic dev environment (``dev``) that ``environments`` doesn't name gets the ``dev`` overrides.
        """
        if self.environments is not None and environment in self.environments:
            return self._merge(self.environments[environment])
        if dev and self.dev is not None:
            return self._merge(self.dev)
        return self._merge(AppOverride()) if self.environments is None else None

    def _merge(self, override: AppOverride) -> Dict[str, Any]:
        # An override set to null removes the value from the top of the file.
        def pick(field: str) -> Any:
            return getattr(override, field) if field in override.model_fields_set else getattr(self, field)

        return {
            "key": self.key,
            "name": override.name or self.name or self.key,
            "build": self.build,
            "instances_only": self.instances_only,
            "auth": override.auth or self.auth,
            "connectors": override.connectors if override.connectors is not None else self.connectors,
            "domain": pick("domain"),
            "content_security_policy": pick("content_security_policy"),
            "embed": pick("embed"),
            "allowed_ips": pick("allowed_ips"),
            "lookups": pick("lookups"),
            "access": pick("access"),
        }
