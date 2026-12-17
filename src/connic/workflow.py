"""Workflow step syntax, dependencies and static references."""

import ast
import re
from collections import Counter

from pydantic import TypeAdapter

from .app_schema import _check_rule, _rule_text
from .decisions import DecisionDefinition, Key, Thresholds, UncertainActions, resolve_decision

_ROOTS = {"context", "input", "original_input", "steps"}
_REFERENCE = re.compile(r"^(?:context|input|original_input|steps)(?:\.|\[|$)")
_AGENT_FIELDS = {"agent", "condition", "input", "id"}
_DECISION_FIELDS = {"decide", "id", "condition", "input", "min_confidence", "on_uncertain"}
_key = TypeAdapter(Key)
_thresholds = TypeAdapter(Thresholds)
_actions = TypeAdapter(UncertainActions)


def is_reference(value: object) -> bool:
    return isinstance(value, str) and _REFERENCE.match(value) is not None


def _normalize_condition(entry: dict) -> dict:
    if "condition" in entry:
        return {**entry, "condition": _rule_text(entry["condition"])}
    return entry


def _agent_step(entry, path: str) -> dict:
    if isinstance(entry, str):
        entry = {"agent": entry}
    elif isinstance(entry, dict) and len(entry) == 1 and entry.keys().isdisjoint(_AGENT_FIELDS | {"choose", "stop", "decide"}):
        agent, condition = next(iter(entry.items()))
        entry = {"agent": agent, "condition": condition}
    if not isinstance(entry, dict) or entry.keys() - _AGENT_FIELDS:
        raise ValueError(f"{path}: expected an agent name or an agent with optional id, condition and input")
    if not isinstance(entry.get("agent"), str) or not entry["agent"].strip():
        raise ValueError(f"{path}: agent must be a non-empty name")
    if "id" in entry and (not isinstance(entry["id"], str) or not entry["id"].strip()):
        raise ValueError(f"{path}: id must be a non-empty string")
    return _normalize_condition(entry)


def resolve_decision_step(entry: dict, definitions: dict[str, dict]) -> dict:
    """Apply workflow overrides by question, preserving defaults for the remaining questions."""
    data = resolve_decision(entry["decide"], definitions)
    for field in ("min_confidence", "on_uncertain"):
        if field in entry:
            data[field] = {**data.get(field, {}), **entry[field]}
    return DecisionDefinition.model_validate(data).model_dump(exclude_none=True)


def _decision_step(entry: dict, path: str) -> dict:
    if entry.keys() - _DECISION_FIELDS:
        raise ValueError(f"{path}: unexpected decision fields: {sorted(entry.keys() - _DECISION_FIELDS)}")
    if not isinstance(entry.get("id"), str) or not entry["id"].strip():
        raise ValueError(f"{path}: decide requires a non-empty id")
    spec = entry["decide"]
    try:
        if "min_confidence" in entry:
            _thresholds.validate_python(entry["min_confidence"])
        if "on_uncertain" in entry:
            _actions.validate_python(entry["on_uncertain"])
        if isinstance(spec, str):
            _key.validate_python(spec)
        else:
            resolve_decision_step(entry, {})
    except ValueError as exc:
        raise ValueError(f"{path}.decide: {exc}") from exc
    return _normalize_condition(entry)


def normalize_steps(steps: list) -> list[dict]:
    """Expand shorthand without changing the project's original step definitions."""
    normalized = []
    for index, entry in enumerate(steps):
        path = f"steps[{index}]"
        if isinstance(entry, dict) and "choose" in entry:
            choices = entry["choose"]
            if len(entry) != 1 or not isinstance(choices, list) or not choices:
                raise ValueError(f"{path}: choose requires a non-empty list of agents")
            branches = [_agent_step(choice, f"{path}.choose[{i}]") for i, choice in enumerate(choices)]
            if "condition" in branches[-1] or any("condition" not in branch for branch in branches[:-1]):
                raise ValueError(f"{path}: choose requires exactly one unconditional fallback as its last entry")
            normalized.append({"choose": branches})
        elif isinstance(entry, dict) and "decide" in entry:
            normalized.append(_decision_step(entry, path))
        elif isinstance(entry, dict) and "stop" in entry:
            stop = entry["stop"]
            if isinstance(stop, (str, bool)):
                stop = {"condition": stop}
            if len(entry) != 1 or not isinstance(stop, dict) or "condition" not in stop or stop.keys() - {"condition", "output", "status"}:
                raise ValueError(f"{path}: stop requires a condition and accepts an optional output and status")
            if "status" in stop and stop["status"] not in ("completed", "skipped"):
                raise ValueError(f"{path}: stop.status must be completed or skipped")
            normalized.append({"stop": _normalize_condition(stop)})
        else:
            normalized.append(_agent_step(entry, path))
    return normalized


def _field(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return node.slice.value
    return None


def _check_expression(value, path: str, ids: Counter[str], previous: set[str], *, reference: bool = False) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{path}: expected a condition expression")
    expr = _check_rule(value, path, _ROOTS, access_rule=False)
    if reference:
        root = expr
        while isinstance(root, (ast.Attribute, ast.Subscript)):
            if isinstance(root, ast.Subscript) and not (
                isinstance(root.slice, ast.Constant) and type(root.slice.value) in (str, int)
            ):
                raise ValueError(f"{path}: references require a field name or integer index")
            root = root.value
        if not isinstance(root, ast.Name):
            raise ValueError(f"{path}: expected a reference, got '{value}'")

    nodes = list(ast.walk(expr))
    accessors = {node.value: node for node in nodes if isinstance(node, (ast.Attribute, ast.Subscript))}
    for node in nodes:
        if not isinstance(node, ast.Name) or node.id != "steps":
            continue
        step = accessors.get(node)
        name = _field(step)
        if not name or not ids[name]:
            raise ValueError(f"{path}: unknown workflow step in '{value}'")
        if ids[name] > 1:
            raise ValueError(f"{path}: ambiguous step '{name}', assign unique ids to repeated agents")
        if name not in previous:
            raise ValueError(f"{path}: '{name}' must be an earlier workflow step")
        if _field(accessors.get(step)) not in {"output", "status", "run_id"}:
            raise ValueError(f"{path}: step '{name}' exposes output, status and run_id")


def _check_mapping(value, path: str, ids: Counter[str], previous: set[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _check_mapping(child, f"{path}.{key}", ids, previous)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _check_mapping(child, f"{path}[{index}]", ids, previous)
    elif is_reference(value):
        _check_expression(value, path, ids, previous, reference=True)


def workflow_agents(steps: list) -> list[str]:
    """Validate all paths and return child names in dispatch index order, including each alternative."""
    normalized = normalize_steps(steps)
    results = [entry for step in normalized if "stop" not in step for entry in step.get("choose", [step])]
    ids = Counter(entry.get("id") or entry["agent"] for entry in results)
    for entry in results:
        if "id" in entry and ids[entry["id"]] > 1:
            raise ValueError(f"Duplicate workflow step id '{entry['id']}'")

    previous: set[str] = set()
    for index, step in enumerate(normalized):
        entries = step.get("choose", [step])
        for branch, entry in enumerate(entries):
            path = f"steps[{index}]"
            if "choose" in step:
                path += f".choose[{branch}]"
            if "stop" in entry:
                path += ".stop"
                entry = entry["stop"]
            if "condition" in entry:
                _check_expression(entry["condition"], f"{path}.condition", ids, previous)
            for key in ("input", "output"):
                if key in entry:
                    _check_mapping(entry[key], f"{path}.{key}", ids, previous)
        previous.update(entry.get("id") or entry["agent"] for entry in entries if "stop" not in entry)
    return [entry["agent"] for entry in results if "agent" in entry]
