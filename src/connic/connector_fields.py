"""Config fields of connectors declared in code.

The generated catalog describes the settings a ``connectors/<key>.yaml``
file can declare. Each field has a
``level``: ``connector`` fields (the level when a field names none) go under
``config``, ``trigger``, ``result`` and ``call`` fields on each entry under
``triggers``, ``results`` and ``calls``. A connector field with
``required_for`` is required once the connector has entries in one of those
sections. Credentials belong to the Connection, and ``connection``, ``bridge``
and ``domain`` have their own place in the file.
"""

from __future__ import annotations

import re
from typing import AbstractSet, Any, Dict, List, Optional
from urllib.parse import urlsplit

from ._connector_catalog import (
    ALLOWED_IPS_TYPES,
    BRIDGE_TYPES,
    CONFIG_FIELDS,
    CONNECTION_FIELDS,
    DOMAIN_TYPES,
)
from ._connector_catalog import (
    CONNECTOR_SECTIONS as CONNECTOR_SECTIONS,
)
from ._connector_catalog import (
    TOOL_OPERATIONS as TOOL_OPERATIONS,
)

_VARIABLE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_INTEGER = re.compile(r"-?[0-9]+")

# connectors/*.yaml groups the rate limit fields under one ``rate_limit`` block.
RATE_LIMIT_BLOCK = {
    "total": "rate_limit_per_minute",
    "per_ip": "rate_limit_per_ip_per_minute",
    "key": "rate_limit_key",
    "per_key": "rate_limit_per_key_per_minute",
}
_RATE_LIMIT_LABELS = {name: f"rate_limit.{key}" for key, name in RATE_LIMIT_BLOCK.items()}


# The file section that holds each level's fields.
LEVEL_SECTIONS = {"connector": "config", "trigger": "triggers", "result": "results", "call": "calls"}
SECTION_LEVELS = {"triggers": "trigger", "results": "result", "calls": "call"}

# Settings that moved to the Connection. Until April 30, 2027 a file may keep them when they match the
# Connection's; the deploy checks that.
DEPRECATED_CONFIG_FIELDS: Dict[str, frozenset[str]] = {"s3": frozenset({"endpoint_url"})}

# Credentials of types that gained Connections later. Until April 30, 2027 a file without a connection may keep
# them in its config, as before.
INLINE_CONNECTION_FIELDS: Dict[str, frozenset[str]] = {"telegram": frozenset({"bot_token"})}

# Types whose events can carry files, so their triggers can set files_required.
FILE_TYPES = frozenset({
    "http", "mcp", "websocket", "email", "s3", "kafka", "sqs", "telegram", "twilio_messaging", "telnyx_messaging",
    "outlook", "rabbitmq", "mqtt", "azure_service_bus", "gmail", "whatsapp", "instagram",
})


_CRON_MACROS = frozenset({"@yearly", "@annually", "@monthly", "@weekly", "@daily", "@midnight", "@hourly"})


def check_routes(
    connector_type: str,
    config: Dict[str, Any],
    *,
    bridge: Optional[str],
    domain: Optional[str],
    allowed_ips: Optional[List[str]] = None,
) -> None:
    """Custom domains serve and allowed_ips limit the endpoint of the types that have one; an http connector uses
    a bridge only to reach its outbound_url."""
    if allowed_ips and connector_type not in ALLOWED_IPS_TYPES:
        raise ValueError(f"{connector_type} connectors have no endpoint that allowed_ips could limit")
    if bridge is not None:
        if connector_type not in BRIDGE_TYPES:
            raise ValueError(f"{connector_type} connectors don't support a bridge")
        if connector_type == "http" and not config.get("outbound_url"):
            raise ValueError("http connectors use a bridge only to reach config.outbound_url")
    if domain is not None and connector_type not in DOMAIN_TYPES:
        raise ValueError(f"{connector_type} connectors don't support a custom domain")


def check_destination(connector_type: str, config: Dict[str, Any], *, bridge: Optional[str]) -> None:
    """Without a bridge, an HTTP connector sends results to an HTTPS URL on port 443.

    Whether its host resolves to a public address is checked when the connector is saved.
    """
    url = config.get("outbound_url")
    if connector_type != "http" or bridge or not isinstance(url, str) or _has_variable(url):
        return
    parsed = urlsplit(url.strip())
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError("config.outbound_url must be an https:// URL; use a bridge to reach other destinations")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("config.outbound_url must not include credentials")
    try:
        port = parsed.port
    except ValueError:
        raise ValueError("config.outbound_url has an invalid port") from None
    if port not in (None, 443):
        raise ValueError("config.outbound_url must use port 443; use a bridge to reach other ports")


def _has_variable(value: Any) -> bool:
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, dict):
        return any(_has_variable(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_variable(item) for item in value)
    return False


def _level(field: Dict[str, Any]) -> str:
    return field.get("level", "connector")


def split_config(connector_type: str, config: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Split a config that holds the settings of every level, as connectors had before triggers, results and calls,
    by the level of its fields. Keys that aren't fields stay at the connector level."""
    fields = CONFIG_FIELDS[connector_type]
    levels: Dict[str, Dict[str, Any]] = {level: {} for level in LEVEL_SECTIONS}
    for name, value in config.items():
        levels[_level(fields.get(name, {}))][name] = value
    return levels


def _belongs(connector_type: str, name: str, level: str, label: str, ignored: Optional[List[str]]) -> bool:
    """Whether ``name`` is a field of ``level``. Other names fail, or with ``ignored`` are listed there."""
    if name in CONNECTION_FIELDS.get(connector_type, ()):
        raise ValueError(f"{label} belongs to the connection; set it on the Connection instead")
    field = CONFIG_FIELDS[connector_type].get(name)
    if field is not None and _level(field) == level:
        return True
    if ignored is not None:
        ignored.append(label)
        return False
    if field is None:
        raise ValueError(f"{label} isn't a {connector_type} {level} field")
    raise ValueError(f"{label} is a {_level(field)} setting; put it under {LEVEL_SECTIONS[_level(field)]}")


def _flatten(connector_type: str, config: Dict[str, Any], ignored: Optional[List[str]]) -> Dict[str, Any]:
    fields = CONFIG_FIELDS[connector_type]
    values: Dict[str, Any] = {}
    for name, value in config.items():
        if name == "rate_limit" and "rate_limit_per_minute" in fields:
            if not isinstance(value, dict):
                raise ValueError("config.rate_limit must be a mapping with total, per_ip, key or per_key")
            for key, item in value.items():
                if key not in RATE_LIMIT_BLOCK:
                    raise ValueError(f"config.rate_limit.{key} isn't a rate limit field; use total, per_ip, key or per_key")
                if item is not None:
                    values[RATE_LIMIT_BLOCK[key]] = item
        elif name in _RATE_LIMIT_LABELS and name in fields:
            raise ValueError(f"config.{name} isn't allowed; use config.{_RATE_LIMIT_LABELS[name]} instead")
        elif name in DEPRECATED_CONFIG_FIELDS.get(connector_type, ()):
            continue
        elif name in INLINE_CONNECTION_FIELDS.get(connector_type, ()):
            values[name] = value
        elif _belongs(connector_type, name, "connector", f"config.{name}", ignored):
            values[name] = value
    return values


def textarea_items(value: Any) -> List[str]:
    """The items of a textarea: a list, or a string with one item per line or comma. Blank items are left out."""
    items = value.replace(",", "\n").splitlines() if isinstance(value, str) else value if isinstance(value, list) else []
    return [str(item).strip() for item in items if str(item).strip()]


def _condition_failure(
    field: Dict[str, Any], values: Dict[str, Any], config: Dict[str, Any], fields: Dict[str, Any],
) -> Optional[str]:
    """Why the field doesn't apply, or None. Conditions read ``values`` first, then the connector's ``config``;
    ones that still hold a ${NAME} reference count as met. A condition on a textarea is met when one of its items is
    expected."""
    for key, expected in (field.get("show_when") or {}).items():
        actual = values[key] if key in values else config.get(key, fields[key].get("default"))
        label = f"config.{key}" if _level(fields[key]) == "connector" else key
        if fields[key]["type"] == "textarea":
            if _has_variable(actual) or set(textarea_items(actual)) & set(expected):
                continue
            return f"only applies when {label} include {' or '.join(expected)}"
        if _has_variable(actual) or actual in expected:
            continue
        allowed = (str(item).lower() if isinstance(item, bool) else item for item in expected)
        return f"only applies when {label} is {' or '.join(allowed)}"
    return None


def _is_cron(value: str) -> bool:
    """Five fields or a macro; a sixth field would be read as seconds at the end, not the start."""
    value = value.strip()
    return value in _CRON_MACROS if value.startswith("@") else len(value.split()) == 5


# How messages name one item of a textarea with options.
_OPTION_ITEMS = {"events": "event", "statuses": "run status"}


def _value(name: str, label: str, field: Dict[str, Any], value: Any) -> Any:
    kind = field["type"]
    if kind == "number":
        if isinstance(value, str) and _INTEGER.fullmatch(value.strip()):
            value = int(value)
        if type(value) is not int:
            raise ValueError(f"{label} must be a whole number")
        if not field["min"] <= value <= field["max"]:
            raise ValueError(f"{label} must be between {field['min']} and {field['max']}")
    elif kind == "boolean":
        if isinstance(value, str) and value.strip().lower() in ("true", "false"):
            value = value.strip().lower() == "true"
        if not isinstance(value, bool):
            raise ValueError(f"{label} must be true or false")
    elif kind == "select":
        if value not in field["options"]:
            raise ValueError(f"{label} must be one of {', '.join(field['options'])}")
    elif kind == "textarea":
        if isinstance(value, list):
            for index, item in enumerate(value):
                if not isinstance(item, str):
                    raise ValueError(f"{label}[{index}] must be a string; put it in quotes")
        elif "options" in field and not isinstance(value, str):
            raise ValueError(f"{label} must be a list")
        elif not isinstance(value, (str, dict)):
            raise ValueError(f"{label} must be a string, a list or a mapping")
        if "options" in field:
            item_name = _OPTION_ITEMS.get(name, name)
            items = textarea_items(value)
            for item in items:
                if "${" not in item and item not in field["options"]:
                    raise ValueError(f"unknown {item_name} '{item}'. Use {', '.join(field['options'])}")
            # Left empty, an optional field takes its default.
            if not items and (value or field.get("required")):
                raise ValueError(f"pick at least one {item_name}")
    elif field.get("accepts_integer") and type(value) is int:
        value = str(value)
    elif not isinstance(value, str):
        raise ValueError(f"{label} must be a string; put values such as phone numbers and IDs in quotes")
    elif kind == "cron" and not _is_cron(value):
        raise ValueError(
            f"{label} must have five fields (minute, hour, day of month, month, day of week) "
            "or be a macro such as @daily"
        )
    return value


def _check_fields(
    connector_type: str,
    level: str,
    values: Dict[str, Any],
    config: Dict[str, Any],
    *,
    prefix: str,
    sections: AbstractSet[str],
    resolved: bool,
    ignored: Optional[List[str]],
) -> Dict[str, Any]:
    fields = CONFIG_FIELDS[connector_type]
    for name, value in list(values.items()):
        label = f"{prefix}{_RATE_LIMIT_LABELS.get(name, name)}"
        if name in INLINE_CONNECTION_FIELDS.get(connector_type, ()):
            if not resolved and not (isinstance(value, str) and _VARIABLE.fullmatch(value)):
                raise ValueError(f"{label} is a secret; reference a variable such as ${{{name.upper()}}} instead")
            continue
        field = fields[name]
        failure = _condition_failure(field, values, config, fields)
        if failure and ignored is not None:
            ignored.append(label)
            del values[name]
            continue
        if failure:
            # An empty value counts as unset.
            if value in ("", []):
                continue
            raise ValueError(f"{label} {failure}")
        if field.get("sensitive") and not resolved:
            if not (isinstance(value, str) and _VARIABLE.fullmatch(value)):
                raise ValueError(f"{label} is a secret; reference a variable such as ${{{name.upper()}}} instead")
        elif resolved or not (isinstance(value, str) and _has_variable(value)):
            values[name] = _value(name, label, field, value)

    for name, field in fields.items():
        if _level(field) != level or name in values or _condition_failure(field, values, config, fields):
            continue
        label = f"{prefix}{_RATE_LIMIT_LABELS.get(name, name)}"
        needed_by = [section for section in field.get("required_for", ()) if section in sections]
        if "default" in field:
            values[name] = field["default"]
        elif field.get("required"):
            raise ValueError(f"{label} is required")
        elif needed_by:
            raise ValueError(f"{label} is required for {needed_by[0]}")
    return values


def check_config(
    connector_type: str,
    config: Dict[str, Any],
    *,
    sections: AbstractSet[str] = frozenset(),
    resolved: bool = False,
    ignored: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Check a connector's ``config`` and return the settings it declares, with defaults for the rest.

    ``sections`` names the sections the connector has entries in (triggers, results, calls); fields
    with ``required_for`` one of them are required. Rate limits come back as flat fields and values
    as their field type. Until ``resolved``, values may still hold ``${NAME}`` references; the deploy
    checks them again once they are substituted. With ``ignored``, unknown fields, fields of another
    level and fields whose conditions don't hold are left out of the result and listed there instead
    of failing the check.
    """
    values = _check_fields(
        connector_type, "connector", _flatten(connector_type, config, ignored), {},
        prefix="config.", sections=sections, resolved=resolved, ignored=ignored,
    )
    per_key, key = values.get("rate_limit_per_key_per_minute"), values.get("rate_limit_key")
    if type(per_key) is int and per_key > 0 and not (isinstance(key, str) and key.strip()):
        raise ValueError("config.rate_limit.key is required when config.rate_limit.per_key is set")
    return values


def check_entry(
    connector_type: str,
    level: str,
    settings: Dict[str, Any],
    *,
    config: Optional[Dict[str, Any]] = None,
    resolved: bool = False,
    ignored: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Check the settings of one trigger, result or call (``level``) and return them with defaults for the rest.

    Conditions on connector fields, like the channel of telnyx_messaging, read ``config``, the
    connector's settings. Values, ``resolved`` and ``ignored`` work as in :func:`check_config`.
    """
    values = {name: value for name, value in settings.items() if _belongs(connector_type, name, level, name, ignored)}
    return _check_fields(
        connector_type, level, values, config or {}, prefix="", sections=frozenset(), resolved=resolved, ignored=ignored,
    )
