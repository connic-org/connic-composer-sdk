from __future__ import annotations

import ast
import re
import shutil
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from string import Formatter
from typing import Callable
from unicodedata import decimal

import click
import yaml

from .loader import PREDEFINED_TOOL_ALIASES, PREDEFINED_TOOL_NAMES
from .project_paths import contained_source

MIGRATION_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "dist",
    "build",
}
MIGRATION_DEFAULT_MODEL = "gemini/gemini-2.5-flash"
MIGRATION_DEFAULT_PROMPT = (
    "You are a migrated agent. Review MIGRATION_REPORT.md and update this prompt before production use."
)
MIGRATION_MODEL_PROVIDER_MAP = {
    "anthropic": "anthropic",
    "claude": "anthropic",
    "openai": "openai",
    "gpt": "openai",
    "azure_openai": "azure",
    "azure": "azure",
    "google_genai": "gemini",
    "google": "gemini",
    "gemini": "gemini",
    "openrouter": "openrouter",
}
ADK_YAML_AGENT_KEYS = {
    "instruction",
    "system_instruction",
    "system_prompt",
    "model",
    "tools",
    "sub_agents",
    "agents",
}
LANGCHAIN_AGENT_CALLS = {"create_agent", "create_react_agent"}
MAX_FORMAT_DIMENSION = 4096
MAX_FORMAT_OUTPUT = 1024 * 1024


class _FormatLimitError(ValueError):
    pass


class _MigrationFormatter(Formatter):
    def __init__(self):
        self.output_length = 0

    def format_field(self, value, format_spec):
        for number in re.findall(r"\d+", format_spec):
            number = "".join(str(decimal(character)) for character in number).lstrip("0") or "0"
            if len(number) > 4 or int(number) > MAX_FORMAT_DIMENSION:
                raise _FormatLimitError("Migration format width or precision exceeds the limit")
        if isinstance(value, str) and len(value) > MAX_FORMAT_OUTPUT:
            raise _FormatLimitError("Migration format output exceeds the limit")
        result = super().format_field(value, format_spec)
        self.output_length += len(result)
        if self.output_length > MAX_FORMAT_OUTPUT:
            raise _FormatLimitError("Migration format output exceeds the limit")
        return result

    def format(self, format_string, /, *args, **kwargs):
        if len(format_string) > MAX_FORMAT_OUTPUT:
            raise _FormatLimitError("Migration format output exceeds the limit")
        result = super().format(format_string, *args, **kwargs)
        if len(result) > MAX_FORMAT_OUTPUT:
            raise _FormatLimitError("Migration format output exceeds the limit")
        return result


@dataclass
class ImportBinding:
    kind: str
    module: str | None
    name: str | None = None
    level: int = 0


@dataclass
class ModuleInfo:
    path: Path
    source: str
    tree: ast.Module
    imports: dict[str, ImportBinding] = field(default_factory=dict)
    import_bindings: list[ImportBinding] = field(default_factory=list)
    assignments: dict[str, ast.AST] = field(default_factory=dict)
    functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = field(default_factory=dict)
    classes: dict[str, ast.ClassDef] = field(default_factory=dict)


@dataclass
class ModuleLookup:
    by_name: dict[str, Path] = field(default_factory=dict)
    by_path: dict[Path, Path] = field(default_factory=dict)


@dataclass
class ToolCandidate:
    function_name: str
    source_file: Path | None = None
    ref: str | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class AgentCandidate:
    source_id: str
    framework: str
    source_file: Path | None
    name: str
    agent_type: str
    description: str | None = None
    model: str | None = None
    system_prompt: str | None = None
    tool_candidates: list[ToolCandidate] = field(default_factory=list)
    agent_ref_keys: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    source_aliases: list[str] = field(default_factory=list)


@dataclass
class AgentWrapperRewrite:
    source_agent_name: str
    target_agent_name: str
    payload_expr: ast.expr


WriteEssentialFiles = Callable[[Path, bool], None]
RunLint = Callable[..., bool]


def _is_hidden_or_skipped(path: Path, root: Path) -> bool:
    relative_parts = path.relative_to(root).parts
    return any(part.startswith(".") or part in MIGRATION_SKIP_DIRS for part in relative_parts)


def _collect_python_files(root: Path) -> list[Path]:
    files = []
    for file_path in root.rglob("*.py"):
        if _is_hidden_or_skipped(file_path, root):
            continue
        contained_source(file_path, root)
        files.append(file_path)
    return sorted(files)


def _collect_yaml_files(root: Path) -> list[Path]:
    files = []
    for file_path in root.rglob("*.yaml"):
        if _is_hidden_or_skipped(file_path, root):
            continue
        contained_source(file_path, root)
        files.append(file_path)
    return sorted(set(files))


def _build_module_name_variants(root: Path, file_path: Path) -> list[str]:
    relative = file_path.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    variants: list[list[str]] = [parts]
    if parts and parts[0] == "src":
        variants.append(parts[1:])

    names = []
    for variant in variants:
        if not variant:
            continue
        current = list(variant)
        if current[-1] == "__init__":
            current = current[:-1]
        if current:
            dotted = ".".join(current)
            if dotted not in names:
                names.append(dotted)
    return names


def _build_module_lookup(root: Path, python_files: list[Path]) -> ModuleLookup:
    module_lookup = ModuleLookup(by_path={path.absolute(): path for path in python_files})
    for file_path in python_files:
        for module_name in _build_module_name_variants(root, file_path):
            module_lookup.by_name.setdefault(module_name, file_path)
    return module_lookup


def _parse_module_info(file_path: Path) -> ModuleInfo | None:
    try:
        source = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        source = file_path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    info = ModuleInfo(path=file_path, source=source, tree=tree)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                alias_name = alias.asname or alias.name.split(".")[0]
                binding = ImportBinding(kind="import", module=alias.name)
                info.imports[alias_name] = binding
                info.import_bindings.append(binding)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "*":
                    continue
                alias_name = alias.asname or alias.name
                binding = ImportBinding(
                    kind="from",
                    module=node.module,
                    name=alias.name,
                    level=node.level,
                )
                info.imports[alias_name] = binding
                info.import_bindings.append(binding)
        elif isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                continue
            info.assignments[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            info.assignments[node.target.id] = node.value
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.functions[node.name] = node
        elif isinstance(node, ast.ClassDef):
            info.classes[node.name] = node
    return info


def _get_cached_module_info(file_path: Path, module_cache: dict[Path, ModuleInfo | None]) -> ModuleInfo | None:
    if file_path not in module_cache:
        module_cache[file_path] = _parse_module_info(file_path)
    return module_cache[file_path]


def _get_call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _get_full_attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _get_full_attr_name(node.value)
        if parent:
            return f"{parent}.{node.attr}"
        return node.attr
    return None


def _resolve_function_return_string(
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_info: ModuleInfo,
    module_lookup: ModuleLookup,
    module_cache: dict[Path, ModuleInfo | None],
    seen: set[tuple[Path, str]],
) -> str | None:
    for child in ast.walk(function_node):
        if isinstance(child, ast.Return) and child.value is not None:
            resolved = _resolve_string_expr(child.value, module_info, module_lookup, module_cache, seen.copy())
            if resolved:
                return resolved
    return None


def _resolve_literal_from_binding(
    binding: ImportBinding,
    current_file: Path,
    module_lookup: ModuleLookup,
    module_cache: dict[Path, ModuleInfo | None],
    seen: set[tuple[Path, str]],
) -> str | int | float | None:
    source_file, symbol_name = _resolve_imported_symbol_source(binding, current_file, module_lookup)
    if not source_file or not symbol_name:
        return None
    other_module = _get_cached_module_info(source_file, module_cache)
    seen_key = (source_file.resolve(), symbol_name)
    if other_module is None or seen_key in seen:
        return None
    seen.add(seen_key)
    assigned = other_module.assignments.get(symbol_name)
    if assigned is not None:
        return _resolve_literal_expr(assigned, other_module, module_lookup, module_cache, seen)
    reexport = other_module.imports.get(symbol_name)
    if reexport is not None:
        return _resolve_literal_from_binding(reexport, other_module.path, module_lookup, module_cache, seen)
    return None


def _resolve_literal_expr(
    expr: ast.AST | None,
    module_info: ModuleInfo,
    module_lookup: ModuleLookup,
    module_cache: dict[Path, ModuleInfo | None],
    seen: set[tuple[Path, str]],
) -> str | int | float | None:
    if expr is None:
        return None
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (str, int, float)):
        return expr.value
    if isinstance(expr, ast.Name):
        seen_key = (module_info.path.resolve(), expr.id)
        if seen_key in seen:
            return None
        seen.add(seen_key)
        assigned = module_info.assignments.get(expr.id)
        if assigned is not None:
            return _resolve_literal_expr(assigned, module_info, module_lookup, module_cache, seen)
        binding = module_info.imports.get(expr.id)
        if binding:
            return _resolve_literal_from_binding(binding, module_info.path, module_lookup, module_cache, seen)
    return None


def _resolve_string_from_binding(
    binding: ImportBinding,
    current_file: Path,
    module_lookup: ModuleLookup,
    module_cache: dict[Path, ModuleInfo | None],
    seen: set[tuple[Path, str]],
) -> str | None:
    source_file, symbol_name = _resolve_imported_symbol_source(binding, current_file, module_lookup)
    if not source_file or not symbol_name:
        return None
    other_module = _get_cached_module_info(source_file, module_cache)
    seen_key = (source_file.resolve(), symbol_name)
    if other_module is None or seen_key in seen:
        return None
    seen.add(seen_key)
    assigned = other_module.assignments.get(symbol_name)
    if assigned is not None:
        return _resolve_string_expr(assigned, other_module, module_lookup, module_cache, seen)
    function_node = other_module.functions.get(symbol_name)
    if function_node is not None:
        return _resolve_function_return_string(function_node, other_module, module_lookup, module_cache, seen)
    reexport = other_module.imports.get(symbol_name)
    if reexport is not None:
        return _resolve_string_from_binding(reexport, other_module.path, module_lookup, module_cache, seen)
    return None


def _resolve_string_expr(
    expr: ast.AST | None,
    module_info: ModuleInfo,
    module_lookup: ModuleLookup,
    module_cache: dict[Path, ModuleInfo | None],
    seen: set[tuple[Path, str]] | None = None,
) -> str | None:
    if expr is None:
        return None
    if seen is None:
        seen = set()
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value.strip()
    if isinstance(expr, ast.JoinedStr):
        parts = []
        for value in expr.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                return None
        return "".join(parts).strip()
    if isinstance(expr, ast.Name):
        assigned = module_info.assignments.get(expr.id)
        if assigned is not None:
            seen_key = (module_info.path.resolve(), expr.id)
            if seen_key in seen:
                return None
            seen.add(seen_key)
            return _resolve_string_expr(assigned, module_info, module_lookup, module_cache, seen)
        binding = module_info.imports.get(expr.id)
        if binding:
            return _resolve_string_from_binding(binding, module_info.path, module_lookup, module_cache, seen)
        return None
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        binding = module_info.imports.get(expr.value.id)
        if binding:
            source_file = _resolve_module_alias_source(binding, module_info.path, module_lookup)
            other_module = _get_cached_module_info(source_file, module_cache) if source_file else None
            seen_key = (other_module.path.resolve(), expr.attr) if other_module else None
            if other_module is None or seen_key in seen:
                return None
            seen.add(seen_key)
            assigned = other_module.assignments.get(expr.attr)
            if assigned is not None:
                return _resolve_string_expr(assigned, other_module, module_lookup, module_cache, seen)
            function_node = other_module.functions.get(expr.attr)
            if function_node is not None:
                return _resolve_function_return_string(function_node, other_module, module_lookup, module_cache, seen)
            reexport = other_module.imports.get(expr.attr)
            if reexport is not None:
                return _resolve_string_from_binding(reexport, other_module.path, module_lookup, module_cache, seen)
    if isinstance(expr, ast.Call):
        call_name = _get_call_name(expr.func)
        if call_name == "init_chat_model" and expr.args:
            return _resolve_string_expr(expr.args[0], module_info, module_lookup, module_cache, seen)
        if call_name == "getenv" and len(expr.args) >= 2:
            return _resolve_string_expr(expr.args[1], module_info, module_lookup, module_cache, seen)
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "format":
            base = _resolve_string_expr(expr.func.value, module_info, module_lookup, module_cache, seen.copy())
            if base is not None:
                format_args = [
                    _resolve_literal_expr(arg, module_info, module_lookup, module_cache, seen.copy())
                    for arg in expr.args
                ]
                format_kwargs = {
                    keyword.arg: _resolve_literal_expr(keyword.value, module_info, module_lookup, module_cache, seen.copy())
                    for keyword in expr.keywords
                    if keyword.arg
                }
                if all(arg is not None for arg in format_args) and all(value is not None for value in format_kwargs.values()):
                    try:
                        return _MigrationFormatter().format(base, *format_args, **format_kwargs)
                    except _FormatLimitError:
                        raise
                    except Exception:
                        return base
                return base
        if not expr.args and not expr.keywords:
            if isinstance(expr.func, ast.Name):
                if expr.func.id in module_info.functions:
                    return _resolve_function_return_string(module_info.functions[expr.func.id], module_info, module_lookup, module_cache, seen)
                binding = module_info.imports.get(expr.func.id)
                if binding:
                    return _resolve_string_from_binding(binding, module_info.path, module_lookup, module_cache, seen)
            if isinstance(expr.func, ast.Attribute) and isinstance(expr.func.value, ast.Name):
                binding = module_info.imports.get(expr.func.value.id)
                if binding:
                    source_file = _resolve_module_alias_source(binding, module_info.path, module_lookup)
                    other_module = _get_cached_module_info(source_file, module_cache) if source_file else None
                    if other_module:
                        seen_key = (other_module.path.resolve(), expr.func.attr)
                        if seen_key in seen:
                            return None
                        seen.add(seen_key)
                        if expr.func.attr in other_module.functions:
                            return _resolve_function_return_string(other_module.functions[expr.func.attr], other_module, module_lookup, module_cache, seen)
                        reexport = other_module.imports.get(expr.func.attr)
                        if reexport is not None:
                            return _resolve_string_from_binding(reexport, other_module.path, module_lookup, module_cache, seen)
        for keyword in expr.keywords:
            if keyword.arg == "model":
                return _resolve_string_expr(keyword.value, module_info, module_lookup, module_cache, seen)
    return None


def _normalize_model_name(raw_model: str | None) -> str | None:
    if not raw_model:
        return None
    model = raw_model.strip()
    if not model:
        return None
    if "/" in model and model.split("/", 1)[0] in {"openai", "azure", "anthropic", "gemini", "openrouter"}:
        return model
    if ":" in model:
        provider, model_name = model.split(":", 1)
        mapped_provider = MIGRATION_MODEL_PROVIDER_MAP.get(provider, provider)
        return f"{mapped_provider}/{model_name}"
    lowered = model.lower()
    for key, provider in MIGRATION_MODEL_PROVIDER_MAP.items():
        if lowered.startswith(key):
            if provider == key and lowered == key:
                return model
            return f"{provider}/{model}"
    if lowered.startswith("gpt-"):
        return f"openai/{model}"
    if lowered.startswith("claude"):
        return f"anthropic/{model}"
    if lowered.startswith("gemini"):
        return f"gemini/{model}"
    return model


def _sanitize_agent_name(value: str | None, fallback: str) -> str:
    raw = value or fallback
    slug = re.sub(r"[^a-z0-9-]+", "-", raw.lower().replace("_", "-"))
    slug = re.sub(r"-+", "-", slug).strip("-")
    if not slug:
        slug = fallback
    if not re.match(r"^[a-z0-9]", slug):
        slug = f"agent-{slug}"
    if not re.search(r"[a-z0-9]$", slug):
        slug = f"{slug}0"
    return slug


def _dedupe_agent_names(agents: list[AgentCandidate]) -> dict[str, str]:
    used: set[str] = set()
    source_key_map: dict[str, str] = {}
    for index, agent in enumerate(agents, start=1):
        base_name = _sanitize_agent_name(agent.name, f"migrated-agent-{index}")
        unique_name = base_name
        suffix = 2
        while unique_name in used:
            unique_name = f"{base_name}-{suffix}"
            suffix += 1
        agent.name = unique_name
        used.add(unique_name)
        source_key_map[agent.source_id] = unique_name
        for source_alias in agent.source_aliases:
            source_key_map.setdefault(source_alias, unique_name)
        source_key_map.setdefault(base_name, unique_name)
    for agent in agents:
        resolved_refs = []
        for ref in agent.agent_ref_keys:
            resolved_refs.append(source_key_map.get(ref, _sanitize_agent_name(ref, ref)))
        agent.agent_ref_keys = resolved_refs
    return source_key_map


def _resolve_absolute_module_path(module_name: str | None, module_lookup: ModuleLookup) -> Path | None:
    if not module_name:
        return None
    return module_lookup.by_name.get(module_name)


def _resolve_neighbor_module_path(current_file: Path, module_name: str | None, module_lookup: ModuleLookup) -> Path | None:
    if not module_name:
        return None
    target = current_file.parent.joinpath(*module_name.split("."))
    for candidate in (target.with_suffix(".py"), target / "__init__.py"):
        if source := module_lookup.by_path.get(candidate.absolute()):
            return source
    return None


def _resolve_relative_module_path(current_file: Path, level: int, module_name: str | None, module_lookup: ModuleLookup) -> Path | None:
    base_dir = current_file.parent
    for _ in range(max(level - 1, 0)):
        base_dir = base_dir.parent
    target = base_dir
    if module_name:
        target = target.joinpath(*module_name.split("."))
    for candidate in (target.with_suffix(".py"), target / "__init__.py"):
        if source := module_lookup.by_path.get(candidate.absolute()):
            return source
    return None


def _resolve_imported_symbol_source(
    binding: ImportBinding,
    current_file: Path,
    module_lookup: ModuleLookup,
) -> tuple[Path | None, str | None]:
    if binding.kind != "from":
        return None, None
    if binding.level:
        module_path = _resolve_relative_module_path(current_file, binding.level, binding.module, module_lookup)
        return module_path, binding.name
    module_path = _resolve_absolute_module_path(binding.module, module_lookup)
    if module_path is None:
        module_path = _resolve_neighbor_module_path(current_file, binding.module, module_lookup)
    return module_path, binding.name


def _resolve_imported_tool_source(
    binding: ImportBinding,
    current_file: Path,
    module_lookup: ModuleLookup,
    seen: set[tuple[Path, str]] | None = None,
) -> tuple[Path | None, str | None]:
    source_file, function_name = _resolve_imported_symbol_source(binding, current_file, module_lookup)
    if source_file is None or function_name is None:
        return source_file, function_name

    seen = seen or set()
    key = (source_file.resolve(), function_name)
    if key in seen:
        return None, None
    seen.add(key)

    module_info = _parse_module_info(source_file)
    if module_info is not None:
        if function_name in module_info.functions:
            return source_file, function_name
        reexport = module_info.imports.get(function_name)
        if reexport is not None:
            resolved = _resolve_imported_tool_source(reexport, source_file, module_lookup, seen)
            if resolved != (None, None):
                return resolved

    return source_file, function_name


def _resolve_module_alias_source(
    binding: ImportBinding,
    current_file: Path,
    module_lookup: ModuleLookup,
) -> Path | None:
    if binding.kind == "import":
        return _resolve_absolute_module_path(binding.module, module_lookup) or _resolve_neighbor_module_path(current_file, binding.module, module_lookup)
    if binding.level:
        target = binding.name if not binding.module else f"{binding.module}.{binding.name}"
        return _resolve_relative_module_path(current_file, binding.level, target, module_lookup)
    if binding.module and binding.name:
        return _resolve_absolute_module_path(f"{binding.module}.{binding.name}", module_lookup)
    return None


def _predefined_tool_candidate(name: str) -> ToolCandidate | None:
    alias_map = {"google_search": "web_search", **PREDEFINED_TOOL_ALIASES}
    mapped = alias_map.get(name, name)
    if mapped in PREDEFINED_TOOL_NAMES:
        return ToolCandidate(function_name=mapped, ref=mapped)
    return None


def _agent_tool_target_name(expr: ast.Call, module_info: ModuleInfo) -> str | None:
    agent_expr = _get_keyword(expr, "agent") or (expr.args[0] if expr.args else None)
    if isinstance(agent_expr, ast.Name):
        assigned = module_info.assignments.get(agent_expr.id)
        if isinstance(assigned, ast.Call):
            literal_name = _get_keyword(assigned, "name")
            if isinstance(literal_name, ast.Constant) and isinstance(literal_name.value, str):
                return _sanitize_agent_name(literal_name.value, agent_expr.id)
        return _sanitize_agent_name(agent_expr.id, agent_expr.id)
    if isinstance(agent_expr, ast.Constant) and isinstance(agent_expr.value, str):
        return _sanitize_agent_name(agent_expr.value, agent_expr.value)
    return None


def _unique_tool_candidates(candidates: list[ToolCandidate]) -> list[ToolCandidate]:
    unique = []
    seen = set()
    for candidate in candidates:
        key = (candidate.source_file, candidate.function_name, candidate.ref)
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _resolve_tool_candidates(
    expr: ast.AST | None,
    module_info: ModuleInfo,
    module_lookup: ModuleLookup,
    notes: list[str],
    seen_names: set[str] | None = None,
) -> list[ToolCandidate]:
    if expr is None:
        return []
    if seen_names is None:
        seen_names = set()

    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        tools = []
        for item in expr.elts:
            tools.extend(_resolve_tool_candidates(item, module_info, module_lookup, notes, seen_names))
        return _unique_tool_candidates(tools)

    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        predefined = _predefined_tool_candidate(expr.value)
        if predefined:
            return [predefined]
        notes.append(f"Could not migrate string-based tool reference '{expr.value}'.")
        return []

    if isinstance(expr, ast.Name):
        if expr.id in seen_names:
            return []
        seen_names.add(expr.id)
        predefined = _predefined_tool_candidate(expr.id)
        if predefined:
            return [predefined]
        if expr.id in module_info.functions:
            return [ToolCandidate(function_name=expr.id, source_file=module_info.path)]
        assigned = module_info.assignments.get(expr.id)
        if assigned is not None:
            return _resolve_tool_candidates(assigned, module_info, module_lookup, notes, seen_names)
        binding = module_info.imports.get(expr.id)
        if binding:
            source_file, function_name = _resolve_imported_tool_source(binding, module_info.path, module_lookup)
            if source_file and function_name:
                return [ToolCandidate(function_name=function_name, source_file=source_file)]
            predefined = _predefined_tool_candidate(binding.name or expr.id)
            if predefined:
                return [predefined]
        notes.append(f"Could not resolve tool reference '{expr.id}' in {module_info.path.name}.")
        return []

    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        binding = module_info.imports.get(expr.value.id)
        if binding:
            source_file = _resolve_module_alias_source(binding, module_info.path, module_lookup)
            if source_file:
                return [ToolCandidate(function_name=expr.attr, source_file=source_file)]
        predefined = _predefined_tool_candidate(expr.attr)
        if predefined:
            return [predefined]
        notes.append(f"Could not resolve tool attribute '{expr.value.id}.{expr.attr}'.")
        return []

    if isinstance(expr, ast.Call):
        call_name = _get_call_name(expr.func)
        if call_name == "FunctionTool":
            wrapped = _get_keyword(expr, "func") or (expr.args[0] if expr.args else None)
            return _resolve_tool_candidates(wrapped, module_info, module_lookup, notes, seen_names)
        if call_name == "AgentTool":
            target_name = _agent_tool_target_name(expr, module_info)
            if target_name:
                notes.append(
                    "Mapped ADK AgentTool wrapper to connic trigger_agent. "
                    f"Review calls to make sure they pass agent_name='{target_name}'."
                )
            else:
                notes.append(
                    "Mapped ADK AgentTool wrapper to connic trigger_agent. "
                    "Review calls to make sure they pass the intended agent_name."
                )
            return [ToolCandidate(function_name="trigger_agent", ref="trigger_agent")]
        if call_name == "MCPToolset":
            notes.append("Skipped ADK MCPToolset because it requires manual MCP server mapping in connic.")
            return []
        notes.append(
            f"Could not safely migrate dynamic tool expression '{ast.unparse(expr)}'. Replace it with a connic tool manually."
        )
        return []

    return []


def _get_keyword(call: ast.Call, name: str) -> ast.AST | None:
    for keyword in call.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _extract_description(prompt: str | None, fallback: str) -> str:
    if not prompt:
        return fallback
    first_line = next((line.strip() for line in prompt.splitlines() if line.strip()), "")
    if not first_line:
        return fallback
    return first_line[:140]


def _extract_langchain_agents(module_info: ModuleInfo, module_lookup: ModuleLookup) -> list[AgentCandidate]:
    agents: list[AgentCandidate] = []
    module_cache: dict[Path, ModuleInfo | None] = {module_info.path: module_info}
    for node in module_info.tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        call_name = _get_call_name(node.value.func)
        if call_name not in LANGCHAIN_AGENT_CALLS:
            continue
        target_names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        target_name = target_names[0] if target_names else module_info.path.stem
        tools_expr = _get_keyword(node.value, "tools")
        if tools_expr is None and len(node.value.args) >= 2:
            tools_expr = node.value.args[1]
        model_expr = _get_keyword(node.value, "model") or (node.value.args[0] if node.value.args else None)
        prompt_expr = _get_keyword(node.value, "system_prompt") or _get_keyword(node.value, "prompt")
        configured_name = _resolve_string_expr(_get_keyword(node.value, "name"), module_info, module_lookup, module_cache)

        notes: list[str] = []
        system_prompt = _resolve_string_expr(prompt_expr, module_info, module_lookup, module_cache)
        model = _normalize_model_name(_resolve_string_expr(model_expr, module_info, module_lookup, module_cache))
        tools = _resolve_tool_candidates(tools_expr, module_info, module_lookup, notes)
        fallback_name = configured_name or target_name
        fallback_description = f"Migrated from LangChain agent '{fallback_name}'."
        agents.append(
            AgentCandidate(
                source_id=target_name,
                framework="langchain",
                source_file=module_info.path,
                name=fallback_name,
                agent_type="llm",
                description=_extract_description(system_prompt, fallback_description),
                model=model,
                system_prompt=system_prompt,
                tool_candidates=tools,
                notes=notes,
            )
        )
    return agents


def _python_agent_source_id(path: Path, name: str) -> str:
    return f"python:{path.resolve()}#{name}"


def _resolve_name_list(
    expr: ast.AST | None,
    module_info: ModuleInfo,
    module_lookup: ModuleLookup,
    seen: set[str] | None = None,
) -> list[str]:
    if expr is None:
        return []
    if seen is None:
        seen = set()
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        values = []
        for item in expr.elts:
            values.extend(_resolve_name_list(item, module_info, module_lookup, set(seen)))
        return values
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    if isinstance(expr, ast.Name):
        if expr.id in seen:
            return []
        seen.add(expr.id)
        assigned = module_info.assignments.get(expr.id)
        if assigned is not None:
            if isinstance(assigned, ast.Call) and _get_call_name(assigned.func) in {
                "Agent",
                "LlmAgent",
                "SequentialAgent",
                "ParallelAgent",
                "LoopAgent",
            }:
                return [_python_agent_source_id(module_info.path, expr.id)]
            return _resolve_name_list(assigned, module_info, module_lookup, seen)
        binding = module_info.imports.get(expr.id)
        if binding:
            source_file, source_name = _resolve_imported_symbol_source(binding, module_info.path, module_lookup)
            if source_file and source_name:
                return [_python_agent_source_id(source_file, source_name)]
        return [expr.id]
    if isinstance(expr, ast.Attribute):
        full_name = _get_full_attr_name(expr)
        root_name = full_name.split(".", 1)[0] if full_name else None
        binding = module_info.imports.get(root_name) if root_name else None
        if binding:
            source_file = _resolve_module_alias_source(binding, module_info.path, module_lookup)
            if source_file:
                return [_python_agent_source_id(source_file, expr.attr)]
    return []


def _extract_adk_agents(module_info: ModuleInfo, module_lookup: ModuleLookup) -> list[AgentCandidate]:
    agents: list[AgentCandidate] = []
    module_cache: dict[Path, ModuleInfo | None] = {module_info.path: module_info}
    module_names = [name for name, path in module_lookup.by_name.items() if path == module_info.path]
    supported_calls = {"Agent", "LlmAgent", "SequentialAgent", "ParallelAgent", "LoopAgent"}
    for node in module_info.tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        call_name = _get_call_name(node.value.func)
        if call_name not in supported_calls:
            continue
        target_names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        target_name = target_names[0] if target_names else module_info.path.stem
        source_name = _resolve_string_expr(_get_keyword(node.value, "name"), module_info, module_lookup, module_cache) or target_name
        instruction = _resolve_string_expr(
            _get_keyword(node.value, "instruction") or _get_keyword(node.value, "system_instruction"),
            module_info,
            module_lookup,
            module_cache,
        )
        description = _resolve_string_expr(_get_keyword(node.value, "description"), module_info, module_lookup, module_cache)
        model = _normalize_model_name(_resolve_string_expr(_get_keyword(node.value, "model"), module_info, module_lookup, module_cache))
        notes: list[str] = []
        tools = _resolve_tool_candidates(_get_keyword(node.value, "tools"), module_info, module_lookup, notes)
        sub_agents = _resolve_name_list(
            _get_keyword(node.value, "sub_agents") or _get_keyword(node.value, "agents"),
            module_info,
            module_lookup,
        )
        agent_type = "llm"
        if call_name in {"SequentialAgent", "ParallelAgent", "LoopAgent"} and sub_agents:
            agent_type = "workflow"
            if call_name != "SequentialAgent":
                notes.append(f"Original ADK agent used {call_name}. Review the connic workflow, which runs each step once in order.")
        elif sub_agents and not model:
            agent_type = "workflow"
            notes.append("ADK sub_agents were migrated as a sequential connic workflow.")
        elif sub_agents:
            notes.append(
                "Mapped ADK sub_agents to connic trigger_agent for delegation. Review the listed agent refs and update prompts as needed."
            )
            tools.append(ToolCandidate(function_name="trigger_agent", ref="trigger_agent"))

        fallback_description = description or f"Migrated from ADK agent '{source_name}'."
        agents.append(
            AgentCandidate(
                source_id=_python_agent_source_id(module_info.path, target_name),
                framework="adk",
                source_file=module_info.path,
                name=source_name,
                agent_type=agent_type,
                description=fallback_description,
                model=model,
                system_prompt=instruction,
                tool_candidates=tools,
                agent_ref_keys=sub_agents,
                notes=notes,
                source_aliases=[target_name, *(f"code:{module_name}.{target_name}" for module_name in module_names)],
            )
        )
    return agents


def _adk_yaml_source_id(path: Path) -> str:
    return f"yaml:{path.resolve()}"


def _extract_adk_yaml_agents(yaml_files: list[Path]) -> list[AgentCandidate]:
    agents: list[AgentCandidate] = []
    for yaml_file in yaml_files:
        try:
            data = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        lower_name = yaml_file.name.lower()
        has_signature_key = any(key in data for key in ADK_YAML_AGENT_KEYS)
        looks_like_agent_file = "agent" in lower_name or lower_name == "root_agent.yaml"
        if not has_signature_key and not looks_like_agent_file:
            continue
        if not has_signature_key:
            continue
        name = data.get("name") or data.get("agent_name") or data.get("id") or yaml_file.stem
        instruction = data.get("instruction") or data.get("system_instruction") or data.get("system_prompt")
        description = data.get("description") or f"Migrated from ADK YAML agent '{name}'."
        model = _normalize_model_name(data.get("model"))
        tool_candidates = []
        notes = []
        raw_tools = data.get("tools")
        if isinstance(raw_tools, list):
            for item in raw_tools:
                tool_name = item.get("name") if isinstance(item, dict) else item
                if not isinstance(tool_name, str):
                    continue
                predefined = _predefined_tool_candidate(tool_name)
                if predefined:
                    tool_candidates.append(predefined)
                else:
                    notes.append(f"Could not migrate YAML tool reference '{tool_name}'.")
        raw_agent_refs = data.get("sub_agents") or data.get("agents") or []
        agent_refs = []
        if isinstance(raw_agent_refs, list):
            for item in raw_agent_refs:
                if isinstance(item, str):
                    agent_refs.append(item)
                elif isinstance(item, dict) and isinstance(item.get("config_path"), str):
                    agent_refs.append(_adk_yaml_source_id(yaml_file.parent / item["config_path"]))
                elif isinstance(item, dict) and isinstance(item.get("code"), str):
                    agent_refs.append(f"code:{item['code']}")
        raw_agent_class = data.get("agent_class")
        agent_class = raw_agent_class.rsplit(".", 1)[-1] if isinstance(raw_agent_class, str) else None
        workflow_classes = {"SequentialAgent", "ParallelAgent", "LoopAgent"}
        is_llm_with_children = bool(agent_refs) and (agent_class in {"Agent", "LlmAgent"} or model)
        agent_type = "llm" if is_llm_with_children or not agent_refs else "workflow"
        if agent_class in workflow_classes:
            agent_type = "workflow"
            if agent_class != "SequentialAgent":
                notes.append(f"Original ADK YAML agent used {agent_class}. Review the connic workflow, which runs each step once in order.")
        elif agent_refs and agent_type == "llm":
            notes.append(
                "Mapped ADK sub_agents to connic trigger_agent for delegation. "
                "Review the listed agent refs and update prompts as needed."
            )
            tool_candidates.append(ToolCandidate(function_name="trigger_agent", ref="trigger_agent"))
        agents.append(
            AgentCandidate(
                source_id=_adk_yaml_source_id(yaml_file),
                framework="adk",
                source_file=yaml_file,
                name=name,
                agent_type=agent_type,
                description=description,
                model=model,
                system_prompt=instruction,
                tool_candidates=_unique_tool_candidates(tool_candidates),
                agent_ref_keys=agent_refs,
                notes=notes,
            )
        )
    return agents


def _detect_custom_adk_patterns(module_infos: dict[Path, ModuleInfo]) -> list[str]:
    custom_agent_classes: set[str] = set()
    dynamic_registration_files: set[str] = set()
    custom_wrapper_calls: set[str] = set()

    for module_info in module_infos.values():
        for class_name, class_node in module_info.classes.items():
            for base in class_node.bases:
                base_name = _get_full_attr_name(base)
                if base_name in {"LlmAgent", "Agent", "google.adk.agents.LlmAgent", "google.adk.agents.Agent"}:
                    custom_agent_classes.add(class_name)

    if not custom_agent_classes:
        return []

    for module_info in module_infos.values():
        for node in ast.walk(module_info.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "register_agent":
                if any(
                    isinstance(child, ast.Call) and _get_call_name(child.func) in custom_agent_classes
                    for child in ast.walk(node)
                ):
                    dynamic_registration_files.add(module_info.path.name)

            if isinstance(node, ast.Call):
                call_name = _get_call_name(node.func)
                if call_name in custom_agent_classes:
                    custom_wrapper_calls.add(call_name)

    notes: list[str] = []
    if dynamic_registration_files:
        wrapper_list = ", ".join(sorted(custom_wrapper_calls)) or "custom ADK wrappers"
        file_list = ", ".join(sorted(dynamic_registration_files))
        notes.append(
            f"Detected dynamically registered custom ADK agent wrappers ({wrapper_list}) in {file_list}. "
            "`connic migrate` currently auto-migrates only explicit top-level ADK agent definitions."
        )
    return notes


def _detect_framework(source_root: Path, python_files: list[Path], yaml_files: list[Path]) -> tuple[str, list[str]]:
    notes: list[str] = []
    has_adk = any(path.name == "root_agent.yaml" for path in yaml_files)
    has_langchain = False
    for file_path in python_files:
        try:
            source = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if "google.adk" in source or "adk " in source or "root_agent" in source and "Agent(" in source:
            has_adk = True
        if "langchain" in source or "langgraph" in source or "langsmith" in source or "create_agent(" in source:
            has_langchain = True
    if has_adk and not has_langchain:
        notes.append("Detected Google ADK project structure and imports.")
        return "adk", notes
    if has_langchain and not has_adk:
        notes.append("Detected LangChain/LangGraph/LangSmith imports.")
        return "langchain", notes
    if has_adk and has_langchain:
        notes.append("Detected both ADK and LangChain signals. Defaulting to LangChain migration heuristics.")
        return "langchain", notes
    notes.append("Could not confidently detect the source framework. Using generic LangChain-style heuristics.")
    return "unknown", notes


def _is_framework_tool_decorator(decorator: ast.expr, module_info: ModuleInfo) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    full_name = _get_full_attr_name(target)
    framework_modules = {"langchain.tools", "langchain_core.tools"}
    framework_decorators = {f"{module}.tool" for module in framework_modules}
    if full_name in framework_decorators:
        return True
    root = target
    while isinstance(root, ast.Attribute):
        root = root.value
    if not isinstance(root, ast.Name):
        return False
    binding = module_info.imports.get(root.id)
    if binding is None or binding.module is None:
        return False
    imported_name = binding.module
    if binding.kind == "from" and binding.name:
        imported_name = f"{imported_name}.{binding.name}"
    if isinstance(target, ast.Name):
        return imported_name in framework_decorators
    return target.attr == "tool" and imported_name in framework_modules


def _preserved_decorators(module_info: ModuleInfo, node: ast.AST) -> list[ast.expr]:
    decorators = list(getattr(node, "decorator_list", []))
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return decorators
    return [
        decorator
        for decorator in decorators
        if not _is_framework_tool_decorator(decorator, module_info)
    ]


def _gather_local_dependency_names(module_info: ModuleInfo, node: ast.AST) -> set[str]:
    names = set()
    preserved_decorators = _preserved_decorators(module_info, node)
    decorator_nodes = {
        id(child)
        for decorator in getattr(node, "decorator_list", [])
        if decorator not in preserved_decorators
        for child in ast.walk(decorator)
    }
    for child in ast.walk(node):
        if id(child) in decorator_nodes:
            continue
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
            names.add(child.id)
    return names


def _source_with_preserved_decorators(module_info: ModuleInfo, node: ast.AST) -> str | None:
    segment = ast.get_source_segment(module_info.source, node)
    if not segment:
        return None
    decorator_segments = []
    for decorator in _preserved_decorators(module_info, node):
        decorator_segment = ast.get_source_segment(module_info.source, decorator)
        if decorator_segment:
            decorator_segments.append(f"@{decorator_segment}")
    return "\n".join([*decorator_segments, segment])


def _langchain_wrapper_payload(expr: ast.expr, parameter_names: set[str]) -> ast.expr | None:
    if isinstance(expr, ast.Name) and expr.id in parameter_names:
        return expr
    if not isinstance(expr, ast.Dict) or len(expr.keys) != 1:
        return None
    if not isinstance(expr.keys[0], ast.Constant) or expr.keys[0].value != "messages":
        return None
    messages = expr.values[0]
    if not isinstance(messages, (ast.List, ast.Tuple)) or len(messages.elts) != 1:
        return None
    message = messages.elts[0]
    if not isinstance(message, ast.Dict) or len(message.keys) != 2:
        return None
    message_values = {
        key.value: value
        for key, value in zip(message.keys, message.values)
        if isinstance(key, ast.Constant) and isinstance(key.value, str)
    }
    role = message_values.get("role")
    content = message_values.get("content")
    if not isinstance(role, ast.Constant) or role.value != "user":
        return None
    if not isinstance(content, ast.Name) or content.id not in parameter_names:
        return None
    return content


def _returns_langchain_message_content(expr: ast.expr, result_name: str) -> bool:
    if not isinstance(expr, ast.Attribute) or expr.attr not in {"text", "content"}:
        return False
    last_message = expr.value
    if not isinstance(last_message, ast.Subscript):
        return False
    last_index = last_message.slice
    if not (
        isinstance(last_index, ast.UnaryOp)
        and isinstance(last_index.op, ast.USub)
        and isinstance(last_index.operand, ast.Constant)
        and last_index.operand.value == 1
    ):
        return False
    messages = last_message.value
    return (
        isinstance(messages, ast.Subscript)
        and isinstance(messages.value, ast.Name)
        and messages.value.id == result_name
        and isinstance(messages.slice, ast.Constant)
        and messages.slice.value == "messages"
    )


def _match_langchain_agent_wrapper(
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_info: ModuleInfo,
) -> tuple[str, ast.expr] | None:
    if _preserved_decorators(module_info, function_node):
        return None
    body = list(function_node.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if len(body) != 2 or not isinstance(body[1], ast.Return) or body[1].value is None:
        return None

    assignment = body[0]
    if isinstance(assignment, ast.Assign) and len(assignment.targets) == 1 and isinstance(assignment.targets[0], ast.Name):
        result_name = assignment.targets[0].id
        invocation = assignment.value
    elif isinstance(assignment, ast.AnnAssign) and isinstance(assignment.target, ast.Name) and assignment.value is not None:
        result_name = assignment.target.id
        invocation = assignment.value
    else:
        return None

    if isinstance(invocation, ast.Await):
        invocation = invocation.value
    if (
        not isinstance(invocation, ast.Call)
        or not isinstance(invocation.func, ast.Attribute)
        or invocation.func.attr not in {"invoke", "ainvoke"}
        or not isinstance(invocation.func.value, ast.Name)
        or len(invocation.args) != 1
        or invocation.keywords
        or not _returns_langchain_message_content(body[1].value, result_name)
    ):
        return None

    source_agent_name = invocation.func.value.id
    agent_assignment = module_info.assignments.get(source_agent_name)
    if not isinstance(agent_assignment, ast.Call) or _get_call_name(agent_assignment.func) not in LANGCHAIN_AGENT_CALLS:
        return None

    parameter_names = {
        argument.arg
        for argument in [
            *function_node.args.posonlyargs,
            *function_node.args.args,
            *function_node.args.kwonlyargs,
        ]
    }
    payload_expr = _langchain_wrapper_payload(invocation.args[0], parameter_names)
    if payload_expr is None:
        return None
    return source_agent_name, payload_expr


def _render_langchain_agent_wrapper(
    module_info: ModuleInfo,
    function_node: ast.FunctionDef | ast.AsyncFunctionDef,
    rewrite: AgentWrapperRewrite,
) -> str:
    signature = ast.unparse(function_node.args)
    return_annotation = f" -> {ast.unparse(function_node.returns)}" if function_node.returns else ""
    lines = [f"async def {function_node.name}({signature}){return_annotation}:"]
    if function_node.body and isinstance(function_node.body[0], ast.Expr):
        docstring = ast.get_source_segment(module_info.source, function_node.body[0])
        if docstring and isinstance(function_node.body[0].value, ast.Constant) and isinstance(function_node.body[0].value.value, str):
            lines.append(textwrap.indent(docstring, "    "))
    lines.extend(
        [
            "    result = await _connic_trigger_agent(",
            f"        agent_name={rewrite.target_agent_name!r},",
            f"        payload={ast.unparse(rewrite.payload_expr)},",
            "    )",
            '    return result["response"]',
        ]
    )
    return "\n".join(lines)


def _find_assignment_node(module_info: ModuleInfo, name: str) -> ast.Assign | ast.AnnAssign | None:
    for node in module_info.tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return node
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node
    return None


def _extract_module_subset(
    module_info: ModuleInfo,
    function_names: set[str],
    wrapper_rewrites: dict[str, AgentWrapperRewrite] | None = None,
) -> tuple[str, list[str]]:
    wrapper_rewrites = wrapper_rewrites or {}
    selected_functions: set[str] = set()
    selected_assignments: set[str] = set()
    selected_classes: set[str] = set()
    used_import_names: set[str] = set()
    notes: list[str] = []

    def collect_assignment(name: str):
        if name in selected_assignments:
            return
        assignment = module_info.assignments.get(name)
        if assignment is None:
            return
        selected_assignments.add(name)
        assignment_node = _find_assignment_node(module_info, name)
        for dependency in _gather_local_dependency_names(module_info, assignment_node or assignment):
            if dependency in module_info.functions:
                collect_function(dependency)
            elif dependency in module_info.assignments:
                collect_assignment(dependency)
            elif dependency in module_info.classes:
                collect_class(dependency)
            elif dependency in module_info.imports:
                used_import_names.add(dependency)

    def collect_function(name: str):
        if name in selected_functions:
            return
        function_node = module_info.functions.get(name)
        if function_node is None:
            notes.append(f"Missing source for tool function '{name}'.")
            return
        selected_functions.add(name)
        wrapper_rewrite = wrapper_rewrites.get(name)
        for dependency in _gather_local_dependency_names(module_info, function_node):
            if wrapper_rewrite and dependency == wrapper_rewrite.source_agent_name:
                continue
            if dependency in module_info.functions:
                collect_function(dependency)
            elif dependency in module_info.assignments:
                collect_assignment(dependency)
            elif dependency in module_info.classes:
                collect_class(dependency)
            elif dependency in module_info.imports:
                used_import_names.add(dependency)

    def collect_class(name: str):
        if name in selected_classes:
            return
        class_node = module_info.classes.get(name)
        if class_node is None:
            return
        selected_classes.add(name)
        for dependency in _gather_local_dependency_names(module_info, class_node):
            if dependency in module_info.functions:
                collect_function(dependency)
            elif dependency in module_info.assignments:
                collect_assignment(dependency)
            elif dependency in module_info.classes:
                collect_class(dependency)
            elif dependency in module_info.imports:
                used_import_names.add(dependency)

    for function_name in function_names:
        collect_function(function_name)

    import_nodes = []
    for node in module_info.tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        aliases = [alias.asname or alias.name.split(".")[0] for alias in node.names]
        if (isinstance(node, ast.ImportFrom) and node.module == "__future__") or used_import_names.intersection(aliases):
            import_nodes.append(node)

    ordered_nodes: list[tuple[int, str]] = []
    if wrapper_rewrites:
        ordered_nodes.append((0, "from connic.tools import trigger_agent as _connic_trigger_agent"))
    for node in import_nodes:
        if isinstance(node, ast.ImportFrom) and node.level:
            notes.append(
                f"Relative import '{ast.get_source_segment(module_info.source, node) or ''}' may need manual review."
            )
        segment = ast.get_source_segment(module_info.source, node)
        if segment:
            order = -1 if isinstance(node, ast.ImportFrom) and node.module == "__future__" else node.lineno
            ordered_nodes.append((order, segment))

    for name in selected_assignments:
        parent = _find_assignment_node(module_info, name)
        if parent is None:
            continue
        segment = ast.get_source_segment(module_info.source, parent)
        if segment:
            ordered_nodes.append((parent.lineno, segment))

    for name in selected_functions:
        function_node = module_info.functions.get(name)
        if function_node is None:
            continue
        rewrite = wrapper_rewrites.get(name)
        if rewrite:
            segment = _render_langchain_agent_wrapper(module_info, function_node, rewrite)
        else:
            segment = _source_with_preserved_decorators(module_info, function_node)
        if segment:
            ordered_nodes.append((function_node.lineno, segment))

    for name in selected_classes:
        class_node = module_info.classes.get(name)
        if class_node is None:
            continue
        segment = _source_with_preserved_decorators(module_info, class_node)
        if segment:
            ordered_nodes.append((class_node.lineno, segment))

    ordered_nodes.sort(key=lambda item: item[0])
    unique_segments = []
    seen_segments = set()
    for _, segment in ordered_nodes:
        normalized = segment.strip()
        if not normalized or normalized in seen_segments:
            continue
        seen_segments.add(normalized)
        unique_segments.append(segment.rstrip())

    module_text = "\n\n".join(unique_segments).strip() + "\n"
    return module_text, notes


def _tool_destination_relative(source_root: Path, source_file: Path) -> Path:
    relative = source_file.relative_to(source_root)
    if relative.name == "__init__.py":
        relative = relative.parent / "module.py"
    return relative


def _tool_module_name_from_relative(relative: Path) -> str:
    return ".".join(relative.with_suffix("").parts)


def _rewrite_local_imports(
    source: str,
    source_file: Path,
    source_root: Path,
    module_lookup: ModuleLookup,
) -> str:
    tree = ast.parse(source)
    encoded = source.encode()
    line_offsets = [0]
    for line in source.splitlines(keepends=True):
        line_offsets.append(line_offsets[-1] + len(line.encode()))

    replacements: list[tuple[int, int, bytes]] = []
    for node in ast.walk(tree):
        rewritten: str | None = None
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            dependency_path = _resolve_absolute_module_path(node.module, module_lookup)
            if dependency_path is None:
                dependency_path = _resolve_neighbor_module_path(source_file, node.module, module_lookup)
            if dependency_path is not None and dependency_path.is_relative_to(source_root):
                destination_relative = _tool_destination_relative(source_root, dependency_path)
                migrated_module = f"tools.{_tool_module_name_from_relative(destination_relative)}"
                rewritten = ast.unparse(ast.ImportFrom(module=migrated_module, names=node.names, level=0))
        elif isinstance(node, ast.Import):
            rewritten_imports = []
            changed = False
            for alias in node.names:
                dependency_path = _resolve_absolute_module_path(alias.name, module_lookup)
                if dependency_path is None:
                    dependency_path = _resolve_neighbor_module_path(source_file, alias.name, module_lookup)
                if dependency_path is None or not dependency_path.is_relative_to(source_root):
                    rewritten_imports.append(ast.unparse(ast.Import(names=[alias])))
                    continue
                changed = True
                destination_relative = _tool_destination_relative(source_root, dependency_path)
                migrated_module = f"tools.{_tool_module_name_from_relative(destination_relative)}"
                if alias.asname:
                    migrated_alias = ast.alias(name=migrated_module, asname=alias.asname)
                    rewritten_imports.append(ast.unparse(ast.Import(names=[migrated_alias])))
                elif "." not in alias.name:
                    migrated_alias = ast.alias(name=migrated_module, asname=alias.name)
                    rewritten_imports.append(ast.unparse(ast.Import(names=[migrated_alias])))
                else:
                    source_parts = alias.name.split(".")
                    migrated_parts = migrated_module.split(".")
                    source_root_index = len(migrated_parts) - len(source_parts)
                    migrated_parent = ".".join(migrated_parts[:source_root_index])
                    rewritten_imports.append(f"import {migrated_module}")
                    rewritten_imports.append(f"from {migrated_parent} import {source_parts[0]}")
            if changed:
                rewritten = "\n".join(dict.fromkeys(rewritten_imports))
        if rewritten is None:
            continue
        indentation = " " * node.col_offset
        rewritten_bytes = rewritten.replace("\n", f"\n{indentation}").encode()
        start = line_offsets[node.lineno - 1] + node.col_offset
        end = line_offsets[node.end_lineno - 1] + node.end_col_offset
        replacements.append((start, end, rewritten_bytes))

    for start, end, replacement in sorted(replacements, reverse=True):
        encoded = encoded[:start] + replacement + encoded[end:]
    return encoded.decode()


def _collect_local_module_dependencies(
    source_file: Path,
    source_root: Path,
    module_lookup: ModuleLookup,
    module_cache: dict[Path, ModuleInfo | None],
    seen: set[Path] | None = None,
) -> set[Path]:
    if seen is None:
        seen = set()
    if source_file in seen:
        return set()
    seen.add(source_file)

    module_info = _get_cached_module_info(source_file, module_cache)
    if module_info is None:
        return set()

    dependencies: set[Path] = set()
    for binding in module_info.import_bindings:
        dependency_path: Path | None = None
        if binding.kind == "import":
            dependency_path = _resolve_absolute_module_path(binding.module, module_lookup)
        else:
            dependency_path, _ = _resolve_imported_symbol_source(binding, source_file, module_lookup)
        if dependency_path is None:
            continue
        try:
            dependency_path.relative_to(source_root)
        except ValueError:
            continue
        if dependency_path == source_file:
            continue
        dependencies.add(dependency_path)
        dependencies.update(
            _collect_local_module_dependencies(dependency_path, source_root, module_lookup, module_cache, seen)
        )
    return dependencies


def _write_migration_readme(destination_root: Path, framework: str, agents: list[AgentCandidate]) -> None:
    readme = textwrap.dedent(
        f"""\
        # Migrated connic Project

        This project was generated by `connic migrate` from a {framework} codebase.

        ## Structure

        ```
        ├── agents/        # Migrated connic agent YAML files
        ├── tools/         # Migrated Python tools
        ├── middleware/    # Add connic middleware here if needed
        ├── schemas/       # Add structured output schemas here if needed
        ├── requirements.txt
        └── MIGRATION_REPORT.md
        ```

        ## Next steps

        1. Review `MIGRATION_REPORT.md` for anything that still needs manual work.
        2. Inspect the generated agent YAML files under `agents/`.
        3. Run `connic lint` to validate the migrated project.
        4. Add credentials and deploy with `connic test` or `connic deploy` when ready.

        ## Migrated agents

        {chr(10).join(f"- {agent.name}" for agent in agents) or "- None"}
        """
    )
    (destination_root / "README.md").write_text(readme)


def _write_requirements_file(source_root: Path, destination_root: Path, report_notes: list[str]) -> None:
    source_requirements = source_root / "requirements.txt"
    if source_requirements.exists():
        shutil.copy2(contained_source(source_requirements, source_root), destination_root / "requirements.txt")
        return
    (destination_root / "requirements.txt").write_text(
        "# Review and add the dependencies required by your migrated tools\n"
    )
    report_notes.append("No source requirements.txt found. Review dependencies manually.")


def _write_migration_report(
    destination_root: Path,
    framework: str,
    detection_notes: list[str],
    agents: list[AgentCandidate],
    report_notes: list[str],
) -> None:
    lines = [
        "# Migration Report",
        "",
        f"- Source framework: `{framework}`",
        f"- Generated agents: {len(agents)}",
        "",
        "## Detection Notes",
    ]
    for note in detection_notes:
        lines.append(f"- {note}")

    lines.extend(["", "## Agents"])
    for agent in agents:
        lines.append(f"- `{agent.name}` ({agent.agent_type})")
        if agent.source_file:
            lines.append(f"  - Source: `{agent.source_file}`")
        if agent.model:
            lines.append(f"  - Model: `{agent.model}`")
        if agent.tool_candidates:
            tool_refs = [tool.ref or tool.function_name for tool in agent.tool_candidates]
            lines.append(f"  - Tools: {', '.join(tool_refs)}")
        if agent.agent_ref_keys:
            lines.append(f"  - Agent refs: {', '.join(agent.agent_ref_keys)}")
        for note in agent.notes:
            lines.append(f"  - Note: {note}")

    lines.extend(["", "## Follow-up Items"])
    if report_notes or any(agent.notes for agent in agents):
        for note in report_notes:
            lines.append(f"- {note}")
    else:
        lines.append("- No additional follow-up items were detected.")

    (destination_root / "MIGRATION_REPORT.md").write_text("\n".join(lines).rstrip() + "\n")


def _render_agent_yaml(agent: AgentCandidate) -> str:
    data: dict[str, object] = {
        "version": "1.0",
        "name": agent.name,
        "type": agent.agent_type,
        "description": agent.description or f"Migrated from {agent.framework}.",
    }
    if agent.agent_type == "llm":
        data["model"] = agent.model or MIGRATION_DEFAULT_MODEL
        data["system_prompt"] = agent.system_prompt or MIGRATION_DEFAULT_PROMPT
        if agent.tool_candidates:
            tool_refs = [tool.ref for tool in agent.tool_candidates if tool.ref]
            if tool_refs:
                data["tools"] = tool_refs
    elif agent.agent_type == "workflow":
        data["steps"] = agent.agent_ref_keys or []
    else:
        data["model"] = agent.model or MIGRATION_DEFAULT_MODEL
        data["system_prompt"] = agent.system_prompt or MIGRATION_DEFAULT_PROMPT
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=False)


def _is_same_or_nested_path(candidate: Path, parent: Path) -> bool:
    try:
        candidate.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _build_migration_candidates(source_root: Path) -> tuple[str, list[str], list[AgentCandidate], dict[Path, ModuleInfo]]:
    python_files = _collect_python_files(source_root)
    yaml_files = _collect_yaml_files(source_root)
    module_lookup = _build_module_lookup(source_root, python_files)
    module_infos = {
        file_path: module_info
        for file_path in python_files
        if (module_info := _parse_module_info(file_path)) is not None
    }
    framework, detection_notes = _detect_framework(source_root, python_files, yaml_files)

    candidates: list[AgentCandidate] = []
    if framework in {"langchain", "unknown"}:
        for module_info in module_infos.values():
            candidates.extend(_extract_langchain_agents(module_info, module_lookup))

    if framework == "adk" or (framework == "unknown" and not candidates):
        for module_info in module_infos.values():
            candidates.extend(_extract_adk_agents(module_info, module_lookup))
        candidates.extend(_extract_adk_yaml_agents(yaml_files))
        if not candidates:
            detection_notes.extend(_detect_custom_adk_patterns(module_infos))

    _dedupe_agent_names(candidates)
    valid_names = {agent.name for agent in candidates}
    for agent in candidates:
        if agent.agent_type == "workflow":
            filtered_refs = []
            for ref in agent.agent_ref_keys:
                if ref in valid_names and ref != agent.name:
                    filtered_refs.append(ref)
                else:
                    agent.notes.append(f"Removed unresolved workflow reference '{ref}'.")
            agent.agent_ref_keys = filtered_refs
            if not agent.agent_ref_keys:
                agent.agent_type = "llm"
                agent.notes.append("Converted unsupported workflow to an LLM placeholder because no valid connic agent chain was recovered.")
        if agent.agent_type == "llm" and not agent.model:
            agent.notes.append(f"No model could be extracted. Defaulted to {MIGRATION_DEFAULT_MODEL}.")
        if agent.agent_type == "llm" and not agent.system_prompt:
            agent.notes.append("No static system prompt could be extracted. Added a placeholder prompt.")

    return framework, detection_notes, candidates, module_infos


def _write_migrated_tools(
    source_root: Path,
    destination_root: Path,
    agents: list[AgentCandidate],
    module_infos: dict[Path, ModuleInfo],
    report_notes: list[str],
) -> None:
    python_files = _collect_python_files(source_root)
    module_lookup = _build_module_lookup(source_root, python_files)
    module_cache: dict[Path, ModuleInfo | None] = dict(module_infos)
    source_to_functions: dict[Path, set[str]] = {}
    source_agent_names = {
        (agent.source_file, agent.source_id): agent.name
        for agent in agents
        if agent.source_file is not None
    }
    wrapper_rewrites: dict[Path, dict[str, AgentWrapperRewrite]] = {}
    for agent in agents:
        for tool in agent.tool_candidates:
            if tool.ref and tool.source_file is None:
                continue
            if tool.source_file is None:
                continue
            source_to_functions.setdefault(tool.source_file, set()).add(tool.function_name)
            module_info = module_infos.get(tool.source_file)
            function_node = module_info.functions.get(tool.function_name) if module_info else None
            wrapper_match = _match_langchain_agent_wrapper(function_node, module_info) if function_node and module_info else None
            if wrapper_match is None:
                continue
            source_agent_name, payload_expr = wrapper_match
            target_agent_name = source_agent_names.get((tool.source_file, source_agent_name))
            if target_agent_name is None:
                continue
            wrapper_rewrites.setdefault(tool.source_file, {})[tool.function_name] = AgentWrapperRewrite(
                source_agent_name=source_agent_name,
                target_agent_name=target_agent_name,
                payload_expr=payload_expr,
            )
            note = (
                f"Rewrote LangChain sub-agent tool wrapper '{tool.function_name}' to call "
                f"connic agent '{target_agent_name}' via trigger_agent."
            )
            if note not in agent.notes:
                agent.notes.append(note)

    module_name_map: dict[Path, str] = {}
    for source_file, function_names in source_to_functions.items():
        module_info = module_infos.get(source_file)
        if module_info is None:
            report_notes.append(f"Could not parse tool module '{source_file}'.")
            continue
        module_text, extraction_notes = _extract_module_subset(
            module_info,
            function_names,
            wrapper_rewrites.get(source_file),
        )
        module_text = _rewrite_local_imports(module_text, source_file, source_root, module_lookup)
        report_notes.extend(f"{source_file.name}: {note}" for note in extraction_notes)
        if not module_text.strip():
            report_notes.append(f"No tool code was extracted from '{source_file}'.")
            continue
        destination_relative = _tool_destination_relative(source_root, source_file)
        destination_path = destination_root / "tools" / destination_relative
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        destination_path.write_text(module_text)
        module_name_map[source_file] = _tool_module_name_from_relative(destination_relative)

        support_dependencies = _collect_local_module_dependencies(source_file, source_root, module_lookup, module_cache)
        for dependency_path in sorted(support_dependencies):
            if dependency_path in source_to_functions:
                continue
            dependency_relative = _tool_destination_relative(source_root, dependency_path)
            dependency_destination = destination_root / "tools" / dependency_relative
            if dependency_destination.exists():
                continue
            dependency_destination.parent.mkdir(parents=True, exist_ok=True)
            dependency_source = dependency_path.read_text(encoding="utf-8", errors="ignore")
            rewritten_dependency = _rewrite_local_imports(dependency_source, dependency_path, source_root, module_lookup)
            shutil.copy2(dependency_path, dependency_destination)
            if rewritten_dependency != dependency_source:
                dependency_destination.write_text(rewritten_dependency)

    for agent in agents:
        resolved_tools = []
        for tool in agent.tool_candidates:
            if tool.ref and tool.source_file is None:
                resolved_tools.append(tool)
                continue
            if tool.source_file is None:
                continue
            module_name = module_name_map.get(tool.source_file)
            if not module_name:
                report_notes.append(
                    f"Tool '{tool.function_name}' from '{tool.source_file}' could not be written to the connic project."
                )
                continue
            tool.ref = f"{module_name}.{tool.function_name}"
            resolved_tools.append(tool)
        agent.tool_candidates = _unique_tool_candidates(resolved_tools)


def _write_migrated_agents(destination_root: Path, agents: list[AgentCandidate]) -> None:
    for agent in agents:
        agent_yaml = _render_agent_yaml(agent)
        (destination_root / "agents" / f"{agent.name}.yaml").write_text(agent_yaml)


def _generate_migrated_project(
    source_root: Path,
    destination_root: Path,
    framework: str,
    detection_notes: list[str],
    agents: list[AgentCandidate],
    module_infos: dict[Path, ModuleInfo],
    write_essential_files: WriteEssentialFiles,
) -> list[str]:
    report_notes: list[str] = []
    destination_root.mkdir(parents=True, exist_ok=True)
    for directory in ("agents", "tools", "middleware", "schemas"):
        (destination_root / directory).mkdir(exist_ok=True)

    write_essential_files(destination_root, quiet=True)
    _write_requirements_file(source_root, destination_root, report_notes)
    _write_migrated_tools(source_root, destination_root, agents, module_infos, report_notes)
    _write_migrated_agents(destination_root, agents)
    _write_migration_readme(destination_root, framework, agents)
    report_notes.append("Custom guardrails are not migrated automatically. Recreate them manually if needed.")
    report_notes.append("Review migrated dependencies in requirements.txt before testing or deployment.")
    _write_migration_report(destination_root, framework, detection_notes, agents, report_notes)
    return report_notes


def register_migrate_command(main: click.Group, write_essential_files: WriteEssentialFiles, run_lint: RunLint) -> None:
    from .cli import _done, _fail_and_exit, _h1, _info, _ok, _step, _warn

    @main.command()
    @click.option("--source", "source_path", type=click.Path(path_type=Path, file_okay=False), default=None, help="Path to the existing LangChain or ADK project")
    @click.option("--dest", "destination_path", type=click.Path(path_type=Path, file_okay=False), default=None, help="Path for the new connic project")
    def migrate(source_path: Path | None, destination_path: Path | None):
        """Migrate a LangChain or ADK project into a connic project."""
        _h1("Migrate")

        if source_path is None:
            source_path = click.prompt(click.style("  Existing project path", fg="yellow"), type=click.Path(path_type=Path, file_okay=False))
        if destination_path is None:
            destination_path = click.prompt(click.style("  New connic project path", fg="yellow"), type=click.Path(path_type=Path, file_okay=False))

        if source_path is None or destination_path is None:
            _fail_and_exit("Source path and destination path are required.")

        source_root = source_path.expanduser().resolve()
        destination_root = destination_path.expanduser().resolve()

        if not source_root.exists():
            _fail_and_exit(f"Source path '{source_root}' does not exist.")
        if not source_root.is_dir():
            _fail_and_exit(f"Source path '{source_root}' is not a directory.")
        if source_root == destination_root:
            _fail_and_exit("Source path and destination path must be different.")
        if _is_same_or_nested_path(destination_root, source_root):
            _fail_and_exit("Destination path cannot be inside the source project.")
        if destination_root.exists() and any(destination_root.iterdir()):
            _fail_and_exit(f"Destination path '{destination_root}' already exists and is not empty.")

        _step("Scanning source project...")
        framework, detection_notes, agents, module_infos = _build_migration_candidates(source_root)

        if not agents:
            _warn("No migratable agents were found. Generating an empty scaffold for manual migration.")

        tool_count = len({tool.ref or (str(tool.source_file), tool.function_name) for agent in agents for tool in agent.tool_candidates})
        _ok(f"Framework: {framework}")
        _ok(f"Agents found: {len(agents)}")
        _ok(f"Tools found: {tool_count}")
        for note in detection_notes:
            _info(f"- {note}")

        _step("Generating connic project...")
        report_notes = _generate_migrated_project(
            source_root,
            destination_root,
            framework,
            detection_notes,
            agents,
            module_infos,
            write_essential_files,
        )
        _ok(f"Generated at {destination_root}")

        _step("Running connic lint on the migrated project...")
        lint_ok = run_lint(quiet=True, project_root=str(destination_root))

        _info(f"Project: {destination_root}")
        _info(f"Report:  {destination_root / 'MIGRATION_REPORT.md'}")
        if report_notes:
            _info("Follow-up items were recorded in the migration report.")

        if lint_ok:
            _done("Migration complete.")
        else:
            _warn("Migration completed with lint issues.")
            click.echo()
