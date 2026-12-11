"""Pydantic models for connectors declared in code.

Each ``connectors/<key>.yaml`` file declares one connector. The filename stem
is the connector's key and identity; renaming the file replaces the connector.

Example::

    type: telegram
    name: Support bot                 # optional, defaults to the key
    connection: support-bot           # saved Connection, by name or ID; it holds the Bridge too
    config: {}                        # connector settings, same names as the REST API
    triggers:                         # agents the connector starts; a string is an agent name
      - agent: telegram-assistant
        allowed_user_ids: ["123456789"]   # trigger settings sit on the entry
        files_required: true
    results:                          # agents whose results the connector sends
      - telegram-assistant
      - agent: order-processor
        chat_id: "-1001234567890"     # result settings sit on the entry
        source: [acme-jira]           # only runs these connectors started; omit for every run
    environments:                     # omit to deploy to every environment
      Staging: {}
      Production:
        connection: support-bot-prod
    dev:                              # connic dev environments that environments doesn't name
      results: []

Voice numbers (twilio, telnyx, sip) answer calls with the one voice agent
under ``triggers`` and dial out for the voice agents under ``calls``. An
override may set ``name``, ``connection``, ``bridge``, ``domain``,
``allowed_ips`` and ``config``, which merges into the file's, and ``triggers``,
``results`` and ``calls``, which replace the file's.

Until April 30, 2027 a file may still use the old shape, ``mode`` plus
``agents``; it's converted to the new one and ``deprecations()`` says how to
write it. A file can't mix both shapes.

``${VAR}`` references are resolved at deploy time from the target
environment's variables, in ``config``, ``connection``, ``bridge``, ``domain``
and the settings of triggers, results and calls only. Values that connic
generates, such as webhook secrets, are never part of the file.

``specs()`` and ``for_environment()`` return each variant of a connector in
one shape, whichever shape its file uses::

    {
        "key": str,
        "type": str,
        "name": str,
        "connection": str | None,
        "bridge": str | None,
        "domain": str | None,
        "allowed_ips": [str] | None,  # normalized CIDR ranges; None allows every address
        "config": {...},          # connector settings as written, ${VAR} unresolved
        "triggers": [{"agent": str, "settings": {...}, "files_required": bool}],
        "results": [{"agent": str, "settings": {...}, "source": [str] | None}],
        "calls": [{"agent": str, "settings": {...}}],
        # agent_tool and middleware links of old-shape files, until April 30, 2027
        "actions": [{"agent": str, "outbound": {"usage": str, "action_name": str}, "settings": {...}}],
        "apps_only": bool,
    }

Settings are the entry's values as written, ``${VAR}`` unresolved; the
settings of actions are the result settings of their old outbound file.
``source`` lists connector keys, None for every run.
"""

from __future__ import annotations

import re
from ipaddress import ip_network
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .connector_fields import (
    CONFIG_FIELDS,
    CONNECTOR_SECTIONS,
    DEPRECATED_CONFIG_FIELDS,
    FILE_TYPES,
    INLINE_CONNECTION_FIELDS,
    SECTION_LEVELS,
    check_config,
    check_destination,
    check_entry,
    check_routes,
    split_config,
)

CONNECTOR_KEY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,99}$")
# Label of the ``dev`` variant in ``specs()``.
DEV = "connic dev"
_VARIABLE_PATTERN = re.compile(r"\$\{([^}]*)\}")
_VARIABLE_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ACTION_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# A voice number in E.164 format or as the provider's ID.
_VOICE_NUMBER_PATTERNS = {
    "twilio": re.compile(r"^(\+[1-9][0-9]{6,14}|PN[0-9a-fA-F]{32})$"),
    "telnyx": re.compile(r"^(\+[1-9][0-9]{6,14}|[0-9]+)$"),
}
_VOICE_NUMBER_IDS = {"twilio": "Twilio SID starting with PN", "telnyx": "Telnyx ID"}
_E164_PATTERN = re.compile(r"^\+[1-9][0-9]{1,14}$")
_TELEGRAM_USER_ID_PATTERN = re.compile(r"^[1-9][0-9]*$")
_TELEGRAM_CHAT_ID_PATTERN = re.compile(r"^-?[1-9][0-9]*$")

_TYPE_ALIASES = {"webhook": "http"}
SECTIONS = ("triggers", "results", "calls")
# Modes of old-shape files, by type; the types not listed had inbound and outbound. connic never had the old shape.
_LEGACY_MODES: Dict[str, Tuple[str, ...]] = {
    "http": ("inbound", "outbound", "sync"),
    "cron": ("inbound",),
    "websocket": ("sync",),
    "mcp": ("inbound", "sync"),
    "s3": ("inbound",),
    "postgres": ("inbound",),
    "stripe": ("inbound",),
    "twilio": ("sync", "outbound"),
    "telnyx": ("sync", "outbound"),
    "sip": ("sync", "outbound"),
}
# Voice connector files from before outbound calls name no mode; they answer calls.
_MODE_WHEN_OMITTED = {"twilio": "sync", "telnyx": "sync", "sip": "sync"}

CONNECTION_TYPES = frozenset({
    "kafka", "sqs", "s3", "postgres", "email", "twilio", "twilio_messaging", "telnyx", "telnyx_messaging", "slack", "github",
    "outlook", "rabbitmq", "mqtt", "azure_service_bus", "jira", "linear", "shopify", "pipedrive", "teams", "gmail", "google_sheets",
    "google_pubsub", "gitlab", "whatsapp", "instagram", "notion", "stripe", "telegram", "connic",
})
# Types whose Bridge belongs to their Connection; a connector-level bridge is deprecated until April 30, 2027.
CONNECTION_BRIDGE_TYPES = frozenset({"kafka", "sqs", "s3", "postgres", "email", "rabbitmq", "mqtt"})
DEPRECATION_SUNSET = "April 30, 2027"
VOICE_TYPES = frozenset({"twilio", "telnyx"})
# Connectors that answer or place phone calls.
CALL_TYPES = VOICE_TYPES | {"sip"}

GENERATED_FIELDS: Dict[str, frozenset[str]] = {
    "sip": frozenset({"sip_address", "trunk_username", "trunk_password"}),
    "http": frozenset({"secret", "webhook_secret"}),
    "websocket": frozenset({"secret"}),
    "mcp": frozenset({"secret"}),
    "s3": frozenset({"webhook_secret"}),
    "telegram": frozenset({"secret_token"}),
    "twilio": frozenset({"webhook_url"}),
    "twilio_messaging": frozenset({"webhook_url", "sender_sid"}),
    "telnyx": frozenset({"webhook_url", "application_id", "application_name"}),
    "telnyx_messaging": frozenset({"webhook_url", "sender_id", "messaging_profile_id", "setup_mode"}),
    "jira": frozenset({"webhook_secret", "webhook_id", "account_id"}),
    "linear": frozenset({"webhook_id", "webhook_secret", "team_id"}),
    "notion": frozenset({"data_source_id", "data_source_name", "title_property"}),
    "gitlab": frozenset({"webhook_secret", "signing_token", "webhook_id", "project_id", "signed"}),
    "shopify": frozenset({"subscription_ids"}),
    "pipedrive": frozenset({"webhook_id", "webhook_password"}),
    "google_pubsub": frozenset({"push_endpoint"}),
    "whatsapp": frozenset({"webhook_url", "display_phone_number"}),
    "instagram": frozenset({"account_id", "username", "subscribed_fields"}),
}

# Config keys that have a dedicated place in the file.
_RELOCATED_CONFIG_KEYS = {
    "mode": "triggers, results and calls",
    "connection_id": "connection",
    "bridge_id": "bridge",
    "domain_id": "domain",
    "phone_number_sid": "config.phone_number",
    "phone_number_id": "config.phone_number",
}


def _check_variables(value: Any, label: str) -> None:
    if isinstance(value, str):
        for match in _VARIABLE_PATTERN.finditer(value):
            if not _VARIABLE_NAME_PATTERN.fullmatch(match.group(1)):
                raise ValueError(
                    f"{label}: '${{{match.group(1)}}}' is not a variable reference; "
                    "use ${NAME} with letters, digits and underscores"
                )
        if "${" in _VARIABLE_PATTERN.sub("", value):
            raise ValueError(f"{label}: unterminated '${{' variable reference")
    elif isinstance(value, dict):
        for key, item in value.items():
            _check_variables(item, f"{label}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_variables(item, f"{label}[{index}]")


def check_allowed_ips(values: List[str]) -> List[str]:
    """IP addresses and ranges in CIDR notation, normalized; a single address becomes a /32 or /128 range."""
    if not values:
        raise ValueError("allowed_ips must list at least one address; omit it to allow every address")
    networks: List[str] = []
    for value in values:
        text = value.strip()
        try:
            network = str(ip_network(text))
        except ValueError:
            try:
                network = str(ip_network(text, strict=False))
            except ValueError:
                raise ValueError(
                    f"allowed_ips: '{value}' isn't an IP address or a range such as 203.0.113.0/24"
                ) from None
            raise ValueError(f"allowed_ips: '{value}' has host bits set; use {network}") from None
        if network in networks:
            raise ValueError(f"allowed_ips: '{value}' is listed twice")
        networks.append(network)
    return networks


MAX_ALLOWED_IPS = 100
AllowedIps = Annotated[List[str], Field(max_length=MAX_ALLOWED_IPS), AfterValidator(check_allowed_ips)]


def _reject_variables(value: Optional[str], label: str) -> None:
    if value is not None and "${" in value:
        raise ValueError(
            f"{label} can't use ${{...}}; variables only work in config, connection, bridge, domain and the settings "
            "of triggers, results and calls"
        )


def _normalize_entries(value: Any, key: str) -> Any:
    if isinstance(value, list):
        return [{key: item} if isinstance(item, str) else item for item in value]
    return value


def _sections(spec: Dict[str, Any]) -> Dict[str, List[Any]]:
    """The triggers, results and calls of a spec as a file of the current shape writes them."""
    sections = {}
    for section in SECTIONS:
        entries = []
        for entry in spec[section]:
            extra = {**entry["settings"]}
            if entry.get("files_required"):
                extra["files_required"] = True
            if entry.get("source") is not None:
                extra["source"] = entry["source"]
            entries.append({"agent": entry["agent"], **extra} if extra else entry["agent"])
        if entries:
            sections[section] = entries
    return sections


def _check_telegram_ids(settings: Dict[str, Any]) -> None:
    """Telegram user and chat IDs are numbers. Values with ${NAME} are checked on deploy."""
    users = settings.get("allowed_user_ids") or []
    items = users.replace("\n", ",").split(",") if isinstance(users, str) else users if isinstance(users, list) else [users]
    for item in items:
        user_id = str(item).strip()
        if user_id and "${" not in user_id and not _TELEGRAM_USER_ID_PATTERN.fullmatch(user_id):
            raise ValueError(
                f"allowed_user_ids must list numeric Telegram user IDs such as 123456789; '{user_id}' isn't one"
            )
    chat_id = str(settings.get("chat_id") or "").strip()
    if chat_id and "${" not in chat_id and not _TELEGRAM_CHAT_ID_PATTERN.fullmatch(chat_id):
        raise ValueError(
            f"chat_id must be a numeric Telegram chat ID such as 123456789 or -1001234567890; '{chat_id}' isn't one"
        )


def _check_allowed_callers(settings: Dict[str, Any]) -> None:
    """Allowed callers are E.164 numbers. Values with ${NAME} are checked on deploy."""
    callers = settings.get("allowed_callers") or []
    items = callers.replace("\n", ",").split(",") if isinstance(callers, str) else callers if isinstance(callers, list) else [callers]
    for item in items:
        number = str(item).strip()
        if number and "${" not in number and not _E164_PATTERN.fullmatch(number):
            raise ValueError(f"allowed_callers must list E.164 numbers such as +4930123456; '{number}' isn't one")


def waits_for_result(connector_type: str, config: Dict[str, Any]) -> bool:
    """Whether requests to the connector's endpoint wait for the run's result: websocket always, http and mcp with
    config.sync. A ${NAME} reference counts as true until the deploy substitutes it."""
    if connector_type == "websocket":
        return True
    if connector_type not in ("http", "mcp"):
        return False
    sync = check_config(connector_type, config)["sync"]
    return sync is True or isinstance(sync, str)


class _Entry(BaseModel):
    model_config = ConfigDict(extra="allow")

    agent: str = Field(min_length=1)

    @property
    def settings(self) -> Dict[str, Any]:
        """The entry's own settings, those of its level in ``CONFIG_FIELDS``."""
        return {name: value for name, value in (self.model_extra or {}).items() if value is not None}


class Trigger(_Entry):
    """An agent the connector starts, with the trigger's settings inline."""

    files_required: StrictBool = False


class Result(_Entry):
    """An agent whose results the connector sends, with the result's settings inline."""

    source: Optional[List[str]] = Field(
        default=None,
        description="Keys of connectors with triggers for the same agent; only runs they start send results here. "
        "Omit for every run.",
    )


class Call(_Entry):
    """A voice agent whose runs place a call from this number, with the call's settings inline."""


class OutboundLink(BaseModel):
    """How a linked agent uses an outbound connector in an old-shape file."""

    model_config = ConfigDict(extra="forbid")

    usage: Literal["automatic", "agent_tool", "middleware"]
    action_name: Optional[str] = None
    source: Optional[List[str]] = Field(
        default=None,
        description="Connector keys whose runs trigger this automatic outbound connector. Omit for all runs.",
    )

    @model_validator(mode="after")
    def _check_usage(self) -> "OutboundLink":
        if self.usage == "automatic":
            if self.action_name is not None:
                raise ValueError("automatic outbound links can't set action_name")
            if self.source is not None and not self.source:
                raise ValueError("source must list at least one connector key; omit it to use every run")
            return self
        if self.source is not None:
            raise ValueError(f"{self.usage} outbound links can't set source")
        if self.action_name is None or not _ACTION_NAME_PATTERN.fullmatch(self.action_name):
            raise ValueError(
                "action_name must start with a lowercase letter and contain only lowercase letters, "
                "numbers or underscores (64 characters max)"
            )
        return self


class AgentLink(BaseModel):
    """An agent linked to the connector in an old-shape file."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    files_required: StrictBool = False
    outbound: Optional[OutboundLink] = None


class ConnectorOverride(BaseModel):
    """Per-environment changes to a connector."""

    model_config = ConfigDict(extra="forbid")

    name: Optional[str] = Field(default=None, min_length=1, max_length=200)
    connection: Optional[str] = Field(default=None, min_length=1)
    bridge: Optional[str] = Field(default=None, min_length=1)
    domain: Optional[str] = Field(default=None, min_length=1)
    allowed_ips: Optional[AllowedIps] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    triggers: Optional[List[Trigger]] = None
    results: Optional[List[Result]] = None
    calls: Optional[List[Call]] = None
    agents: Optional[List[AgentLink]] = Field(default=None, description="Deprecated; use triggers, results and calls.")

    @field_validator("triggers", "results", "calls", mode="before")
    @classmethod
    def _normalize_entries(cls, v: Any) -> Any:
        return _normalize_entries(v, "agent")

    @field_validator("agents", mode="before")
    @classmethod
    def _normalize_agents(cls, v: Any) -> Any:
        return _normalize_entries(v, "name")


class ConnectorFile(BaseModel):
    """Parsed contents of one ``connectors/<key>.yaml`` file."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(description="Taken from the filename stem.")
    type: str
    name: Optional[str] = Field(default=None, min_length=1, max_length=200, description="Defaults to the key.")
    connection: Optional[str] = Field(default=None, min_length=1)
    bridge: Optional[str] = Field(default=None, min_length=1)
    domain: Optional[str] = Field(default=None, min_length=1)
    allowed_ips: Optional[AllowedIps] = Field(
        default=None, description="IP addresses and ranges that may call the connector. Omit to allow every address.",
    )
    config: Dict[str, Any] = Field(default_factory=dict)
    triggers: List[Trigger] = Field(default_factory=list)
    results: List[Result] = Field(default_factory=list)
    calls: List[Call] = Field(default_factory=list)
    apps_only: StrictBool = Field(
        default=False, description="Accept requests only from the apps in apps/ that list this connector.",
    )
    environments: Optional[Dict[str, Optional[ConnectorOverride]]] = Field(
        default=None,
        description="Environment names the connector is deployed to, with optional overrides. Omit for all.",
    )
    dev: Optional[ConnectorOverride] = Field(
        default=None,
        description="Overrides for connic dev environments that environments doesn't name. With environments, "
        "those get the connector only when dev is set.",
    )
    mode: Optional[str] = Field(
        default=None, description=f"Deprecated until {DEPRECATION_SUNSET}; use triggers, results and calls.",
    )
    agents: Optional[List[AgentLink]] = Field(
        default=None, description=f"Deprecated until {DEPRECATION_SUNSET}; use triggers, results and calls.",
    )

    @field_validator("triggers", "results", "calls", mode="before")
    @classmethod
    def _normalize_entries(cls, v: Any) -> Any:
        return _normalize_entries(v, "agent")

    @field_validator("agents", mode="before")
    @classmethod
    def _normalize_agents(cls, v: Any) -> Any:
        return _normalize_entries(v, "name")

    @field_validator("key")
    @classmethod
    def _validate_key(cls, v: str) -> str:
        if not CONNECTOR_KEY_PATTERN.fullmatch(v):
            raise ValueError(
                f"file name '{v}' must start with a letter or digit and use only letters, digits, '-' or '_' "
                "(100 characters max)"
            )
        return v

    @field_validator("type", mode="before")
    @classmethod
    def _validate_type(cls, v: Any) -> Any:
        if not isinstance(v, str):
            return v
        v = _TYPE_ALIASES.get(v, v)
        if v not in CONNECTOR_SECTIONS:
            known = sorted({*CONNECTOR_SECTIONS, *_TYPE_ALIASES} - {"http"})
            raise ValueError(f"unknown connector type '{v}'. Known types: {', '.join(known)}")
        return v

    @model_validator(mode="after")
    def _validate_connector(self) -> "ConnectorFile":
        if self.environments is not None:
            if not self.environments:
                raise ValueError("environments must list at least one environment; omit it to deploy everywhere")
            for environment in list(self.environments):
                _reject_variables(environment, f"environment '{environment}'")
                if self.environments[environment] is None:
                    self.environments[environment] = ConnectorOverride()
        if "dev" in self.model_fields_set and self.dev is None:
            self.dev = ConnectorOverride()

        overrides = [override for _, override in self._variants()]
        old = {"mode", "agents"} & self.model_fields_set or any(override.agents is not None for override in overrides)
        new = set(SECTIONS) & self.model_fields_set or any(
            getattr(override, section) is not None for override in overrides for section in SECTIONS
        )
        if old and new:
            raise ValueError(
                "the file mixes mode and agents with triggers, results and calls; use only triggers, results and calls"
            )
        if old and self.type == "connic":
            raise ValueError("connic connectors don't use mode and agents; list the agents they start under triggers")
        if old:
            modes = _LEGACY_MODES.get(self.type, ("inbound", "outbound"))
            if self.mode is None:
                if len(modes) > 1 and self.type not in _MODE_WHEN_OMITTED:
                    raise ValueError(f"mode is required for {self.type} connectors: {', '.join(modes)}")
                self.mode = _MODE_WHEN_OMITTED.get(self.type, modes[0])
            elif self.mode not in modes:
                raise ValueError(f"{self.type} connectors support mode {', '.join(modes)}, not '{self.mode}'")

        for environment, override in self._variants():
            where = "dev: " if environment == DEV else f"environment '{environment}': " if environment else ""
            try:
                self._validate_spec(self._merge(override))
            except ValueError as exc:
                raise ValueError(f"{where}{exc}") from None
        return self

    def _validate_spec(self, spec: Dict[str, Any]) -> None:
        _reject_variables(spec["name"], "name")
        for field in ("connection", "bridge", "domain"):
            _check_variables(spec[field], field)
        _check_variables(spec["config"], "config")

        for section in ("results", "calls"):
            if spec[section] and section not in CONNECTOR_SECTIONS[self.type]:
                if section == "calls":
                    raise ValueError(f"{self.type} connectors can't place calls; calls are for twilio, telnyx and sip")
                raise ValueError(f"{self.type} connectors can't send results")
        if self.type in CALL_TYPES and len(spec["triggers"]) > 1:
            raise ValueError(f"{self.type} connectors answer calls with one voice agent; list only one under triggers")

        # S3 triggers only need credentials to download file content; that's checked with the config.
        # Stripe checks webhooks with the signing secret. Pub/Sub push requests carry Google's token, so only
        # publishing results needs a connection.
        sends = bool(spec["results"] or spec["actions"])
        optional = self.type in ("s3", "stripe") or (self.type == "google_pubsub" and not sends)
        inline = sorted(set(spec["config"]) & INLINE_CONNECTION_FIELDS.get(self.type, frozenset()))
        if inline and spec["connection"] is not None:
            raise ValueError(f"config.{inline[0]} belongs to the connection; set it on the Connection instead")
        if self.type in CONNECTION_TYPES and not optional and not inline and spec["connection"] is None:
            raise ValueError(f"{self.type} connectors need a connection")
        if self.type not in CONNECTION_TYPES and spec["connection"] is not None:
            raise ValueError(f"{self.type} connectors don't use a connection")
        check_routes(
            self.type, spec["config"], bridge=spec["bridge"], domain=spec["domain"], allowed_ips=spec["allowed_ips"],
        )

        generated = GENERATED_FIELDS.get(self.type, frozenset())
        for key in spec["config"]:
            if key in generated:
                raise ValueError(f"config.{key} is generated by connic; remove it from the file")
            if key == "bridge_id" and self.type in CONNECTION_BRIDGE_TYPES:
                raise ValueError("config.bridge_id isn't allowed; set the Bridge on the connection instead")
            # A type's own setting may share a name with another type's relocated key, like WhatsApp's phone_number_id.
            if key in _RELOCATED_CONFIG_KEYS and key not in CONFIG_FIELDS.get(self.type, {}):
                raise ValueError(f"config.{key} isn't allowed; use {_RELOCATED_CONFIG_KEYS[key]} instead")
            if key.startswith("_"):
                raise ValueError(f"config.{key} is reserved for connic")
        sections = {section for section in SECTIONS if spec[section]} | ({"results"} if sends else set())
        config = check_config(self.type, spec["config"], sections=sections)
        check_destination(self.type, config, bridge=spec["bridge"])
        if self.type == "s3" and config.get("include_content") is True:
            if not config.get("region"):
                raise ValueError("config.region is required when config.include_content is true")
            if spec["connection"] is None:
                raise ValueError("s3 connectors need a connection to include file content")
        if self.type in VOICE_TYPES:
            phone_number = spec["config"]["phone_number"]
            if "${" not in phone_number and not _VOICE_NUMBER_PATTERNS[self.type].fullmatch(phone_number):
                raise ValueError(
                    f"config.phone_number '{phone_number}' must be in E.164 format such as +4930123456, "
                    f"or the number's {_VOICE_NUMBER_IDS[self.type]}"
                )
        if self.apps_only and (self.type not in ("http", "websocket") or not waits_for_result(self.type, spec["config"])):
            raise ValueError("apps_only needs a websocket connector or an http connector with config.sync true")

        for section in SECTIONS:
            seen = set()
            for entry in spec[section]:
                _reject_variables(entry["agent"], "agent name")
                if entry["agent"] in seen:
                    raise ValueError(f"{section}: agent '{entry['agent']}' is listed twice")
                seen.add(entry["agent"])
                try:
                    self._validate_entry(SECTION_LEVELS[section], entry, config)
                except ValueError as exc:
                    raise ValueError(f"{section}: agent '{entry['agent']}': {exc}") from None
        for action in spec["actions"]:
            try:
                self._validate_entry("result", action, config)
            except ValueError as exc:
                raise ValueError(f"agent '{action['agent']}': {exc}") from None

    def _validate_entry(self, level: str, entry: Dict[str, Any], config: Dict[str, Any]) -> None:
        for name, value in entry["settings"].items():
            _check_variables(value, name)
        settings = check_entry(self.type, level, entry["settings"], config=config)
        if self.type == "telegram":
            _check_telegram_ids(settings)
        if level == "trigger":
            if self.type in CALL_TYPES:
                _check_allowed_callers(settings)
            if entry["files_required"] and self.type not in FILE_TYPES:
                raise ValueError(f"{self.type} connectors don't receive files, so files_required can't be true")
        source = entry.get("source")
        if source is not None:
            if not source:
                raise ValueError("source must list at least one connector key; omit it to use every run")
            for key in source:
                _reject_variables(key, "source")
                if source.count(key) > 1:
                    raise ValueError(f"source lists '{key}' twice")

    def _convert(self, config: Dict[str, Any], agents: List[AgentLink]) -> Dict[str, Any]:
        """The connector settings and entries of an old-shape file, whose config holds the settings of every level.

        Settings of another level than the mode's stay in config, where the config check reports them.
        """
        if not agents:
            raise ValueError("link at least one agent")
        levels = split_config(self.type, config)
        receives = self.mode in ("inbound", "sync")
        spec: Dict[str, Any] = {"config": dict(levels["connector"]), "triggers": [], "results": [], "calls": [], "actions": []}
        entry_level = "trigger" if receives else "call" if self.type in CALL_TYPES else "result"
        for level in ("trigger", "result", "call"):
            if level != entry_level:
                spec["config"].update(levels[level])
        if self.type in ("http", "mcp") and receives:
            spec["config"]["sync"] = self.mode == "sync"

        seen = set()
        for link in agents:
            _reject_variables(link.name, "agent name")
            if link.name in seen:
                raise ValueError(f"agent '{link.name}' is linked twice")
            seen.add(link.name)
            if link.outbound is not None and receives:
                raise ValueError(f"agent '{link.name}': outbound settings need an outbound connector")
            if link.outbound is not None and self.type in CALL_TYPES:
                raise ValueError(f"agent '{link.name}': voice connectors have no outbound settings; every run places a call")
            if link.files_required and (not receives or self.type not in FILE_TYPES):
                kind = "outbound" if self.mode == "outbound" else self.type
                raise ValueError(f"agent '{link.name}': {kind} connectors don't receive files, so files_required can't be true")
            settings = dict(levels[entry_level])
            if receives:
                spec["triggers"].append({"agent": link.name, "settings": settings, "files_required": link.files_required})
            elif self.type in CALL_TYPES:
                spec["calls"].append({"agent": link.name, "settings": settings})
            elif link.outbound is None or link.outbound.usage == "automatic":
                source = link.outbound.source if link.outbound else None
                spec["results"].append({"agent": link.name, "settings": settings, "source": source})
            else:
                outbound = {"usage": link.outbound.usage, "action_name": link.outbound.action_name}
                spec["actions"].append({"agent": link.name, "outbound": outbound, "settings": settings})
        return spec

    def deprecations(self) -> List[str]:
        """Deprecated settings the file uses, one warning per setting."""
        warnings = []
        if self.mode is not None:
            warnings.append(self._shape_deprecation())
        if self.type in CONNECTION_BRIDGE_TYPES and any(spec["bridge"] is not None for _, spec in self.specs()):
            warnings.append(
                f"bridge is deprecated for {self.type} connectors; set the Bridge on the connection instead. "
                f"Until {DEPRECATION_SUNSET} the deploy accepts it only when it matches the connection's Bridge."
            )
        for name in sorted(DEPRECATED_CONFIG_FIELDS.get(self.type, ())):
            if any(name in spec["config"] for _, spec in self.specs()):
                warnings.append(
                    f"config.{name} is deprecated for {self.type} connectors; set it on the connection instead. "
                    f"Until {DEPRECATION_SUNSET} the deploy accepts it only when it matches the connection's value."
                )
        for name in sorted(INLINE_CONNECTION_FIELDS.get(self.type, ())):
            if any(name in spec["config"] for _, spec in self.specs()):
                warnings.append(
                    f"config.{name} is deprecated for {self.type} connectors; put it on a {self.type} connection and "
                    f"name it with connection. The deploy accepts it until {DEPRECATION_SUNSET}."
                )
        return warnings

    def _shape_deprecation(self) -> str:
        specs = self.specs()
        variants = [(environment, _sections(spec)) for environment, spec in specs]
        shape: Dict[str, Any] = {}
        if "sync" in specs[0][1]["config"]:
            shape["config"] = {"sync": specs[0][1]["config"]["sync"]}
        if all(sections == variants[0][1] for _, sections in variants):
            shape.update(variants[0][1])
        else:
            # Agents that differ by environment go in each environment's override.
            for environment, sections in variants:
                if environment is None:
                    shape.update(sections)
                elif environment == DEV:
                    shape["dev"] = sections
                else:
                    shape.setdefault("environments", {})[environment] = sections
        moved = sorted({
            name for _, spec in specs for section in SECTIONS for entry in spec[section] for name in entry["settings"]
        })
        lines = [
            f"mode and agents are deprecated; the deploy converts them until {DEPRECATION_SUNSET}. "
            "Replace them with:",
            *(f"  {line}" for line in yaml.safe_dump(shape, sort_keys=False, allow_unicode=True).splitlines()),
        ]
        if moved:
            lines.append(f"and remove {', '.join(moved)} from config.")
        if any(spec["actions"] for _, spec in specs):
            lines.append(
                "usage agent_tool and middleware have no new shape: list the connector's tools in the agent's tools "
                f"as connector:{self.key}.<tool>, or call connector(\"{self.key}\") from middleware."
            )
        return "\n".join(lines)

    def _variants(self) -> List[Tuple[Optional[str], ConnectorOverride]]:
        if self.environments is None:
            variants = [(None, ConnectorOverride())]
        else:
            variants = list(self.environments.items())
        if self.dev is not None:
            variants.append((DEV, self.dev))
        return variants

    def specs(self) -> List[Tuple[Optional[str], Dict[str, Any]]]:
        """Every variant of the connector. The environment is None when it deploys everywhere and DEV for ``dev``."""
        return [(environment, self._merge(override)) for environment, override in self._variants()]

    def for_environment(self, environment: str, dev: bool = False) -> Optional[Dict[str, Any]]:
        """The connector as deployed to ``environment``, or None when it isn't declared there.

        A connic dev environment (``dev``) that ``environments`` doesn't name gets the ``dev`` overrides.
        """
        if self.environments is not None and environment in self.environments:
            return self._merge(self.environments[environment])
        if dev and self.dev is not None:
            return self._merge(self.dev)
        return self._merge(ConnectorOverride()) if self.environments is None else None

    def _merge(self, override: ConnectorOverride) -> Dict[str, Any]:
        # An override set to null removes the value from the top of the file.
        def pick(field: str) -> Any:
            return getattr(override, field) if field in override.model_fields_set else getattr(self, field)

        config = {key: value for key, value in {**self.config, **override.config}.items() if value is not None}
        spec: Dict[str, Any] = {
            "key": self.key,
            "type": self.type,
            "name": override.name or self.name or self.key,
            "connection": pick("connection"),
            "bridge": pick("bridge"),
            "domain": pick("domain"),
            "allowed_ips": pick("allowed_ips"),
        }
        if self.mode is not None:
            agents = override.agents if override.agents is not None else self.agents or []
            spec.update(self._convert(config, agents))
        else:
            def entries(section: str) -> List[Any]:
                items = getattr(override, section)
                return items if items is not None else getattr(self, section)

            spec.update(
                config=config,
                triggers=[
                    {"agent": item.agent, "settings": item.settings, "files_required": item.files_required}
                    for item in entries("triggers")
                ],
                results=[{"agent": item.agent, "settings": item.settings, "source": item.source} for item in entries("results")],
                calls=[{"agent": item.agent, "settings": item.settings} for item in entries("calls")],
                actions=[],
            )
        spec["apps_only"] = self.apps_only
        return spec
